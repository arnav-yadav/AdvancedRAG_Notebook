/**
 * Retrieval-quality eval for the RAG pipeline in ../lib, on one PDF.
 *
 * Re-run:  cd /Users/arnav/AdvancedRAG_Notebook && npx tsx eval/run_eval.ts [--fresh] [--no-e]
 *
 * REUSED from ../lib (the shipped code): chunker (chunkDocument, 1000/200), embedder
 * (embedDocuments/embedQuery, Gemini), bm25 (BM25), rrf (fuseRRF, k=60), reranker (rerank,
 * ms-marco MiniLM cross-encoder), judge (gradeChunks, Groq, see lib/config.ts), queryTranslation
 * (translateQuery), hyde (generateHypotheticalDocument), config, plus pdf-parse the way
 * app/api/upload/route.ts calls it.
 * REIMPLEMENTED here: the dense search (in-memory cosine instead of Qdrant), the stage-3 retrieve
 * wiring of orchestrator.ts (orchestrator itself needs Qdrant), the metrics, pacing/retry/caching.
 * Secrets: read only via process.loadEnvFile(.env); never printed or written.
 * Responses (embeddings, LLM outputs) are cached in eval/data/cache.json so re-runs cost ~0 calls;
 * --fresh ignores the cache. Latencies are the live-measured ones stored with each cache entry.
 */
import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";

const ROOT = path.resolve(__dirname, "..");
const EVAL = __dirname;
process.loadEnvFile(path.join(ROOT, ".env"));

const FRESH = process.argv.includes("--fresh");
const SKIP_E = process.argv.includes("--no-e");
const CALL_CAP = 600;
const CACHE_FILE = path.join(EVAL, "data", "cache.json");
const cache: { embed: Record<string, { v: number[]; ms: number }>; llm: Record<string, { content: string; ms: number }> } =
  !FRESH && fs.existsSync(CACHE_FILE) ? JSON.parse(fs.readFileSync(CACHE_FILE, "utf8")) : { embed: {}, llm: {} };
const sha = (s: string) => crypto.createHash("sha1").update(s).digest("hex");
const saveCache = () => fs.writeFileSync(CACHE_FILE, JSON.stringify(cache));
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

const calls = { embedBatch: 0, embedQuery: 0, groq: 0, groqFailedAfterRetries: 0, retries: 0 };
const totalCalls = () => calls.embedBatch + calls.embedQuery + calls.groq;
function budget() {
  if (totalCalls() >= CALL_CAP) throw new Error(`call cap ${CALL_CAP} reached`);
}

async function withRetry<T>(fn: () => Promise<T>, label: string): Promise<T> {
  let delay = 4000;
  for (let attempt = 0; ; attempt++) {
    try {
      return await fn();
    } catch (e: any) {
      if (attempt >= 6) throw e;
      calls.retries++;
      console.log(`  retry ${attempt + 1} (${label}): ${String(e?.status ?? e?.message ?? e).slice(0, 80)}`);
      await sleep(delay);
      delay = Math.min(delay * 2, 60000);
    }
  }
}

let lastGroq = 0;
let lastEmbed = 0;
const lastLlmMs = { v: 0 };

function median(a: number[]) {
  if (!a.length) return null;
  const s = [...a].sort((x, y) => x - y);
  const m = Math.floor(s.length / 2);
  return Math.round(s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2);
}
const norm = (s: string) => s.replace(/\s+/g, "").toLowerCase();

async function main() {
  // Everything that imports lib comes after env is loaded.
  const Groq = require("groq-sdk") as any; // CJS build: same class object lib/llm.ts gets under tsx
  const { chunkDocument } = await import("../lib/chunker");
  const { embedDocuments, embedQuery } = await import("../lib/embedder");
  const { BM25 } = await import("../lib/bm25");
  const { fuseRRF } = await import("../lib/rrf");
  const { rerank } = await import("../lib/reranker");
  const { gradeChunks } = await import("../lib/judge");
  const { translateQuery } = await import("../lib/queryTranslation");
  const { generateHypotheticalDocument } = await import("../lib/hyde");
  const { RETRIEVAL, LLM } = await import("../lib/config");
  // The original Llama ids (llama-3.3-70b-versatile / llama-3.1-8b-instant) return 404 on Groq now, so
  // lib/config.ts ships these gpt-oss ids; the defaults below match it. Override via env EVAL_QUALITY/EVAL_FAST.
  (LLM.groq as any).quality = process.env.EVAL_QUALITY ?? "openai/gpt-oss-120b";
  (LLM.groq as any).fast = process.env.EVAL_FAST ?? "openai/gpt-oss-20b";
  type RC = import("../lib/types").RetrievedChunk;

  // Wrap Groq chat.completions.create: cache + pace + retry + count (so the judge's silent
  // catch-all fallback is only reachable after 6 retries, and is counted when it happens).
  const proto = Groq.Chat.Completions.prototype;
  const origCreate = proto.create;
  proto.create = async function (body: any, opts?: any) {
    const key = sha(JSON.stringify([body.model, body.temperature, body.response_format, body.max_tokens, body.messages]));
    if (cache.llm[key]) {
      lastLlmMs.v = cache.llm[key].ms;
      return { choices: [{ message: { content: cache.llm[key].content } }] };
    }
    budget();
    try {
      const res = await withRetry(async () => {
        const wait = 2500 - (Date.now() - lastGroq);
        if (wait > 0) await sleep(wait);
        calls.groq++;
        const t0 = Date.now();
        const r = await origCreate.call(this, body, opts);
        lastGroq = Date.now();
        lastLlmMs.v = lastGroq - t0;
        return r;
      }, "groq");
      cache.llm[key] = { content: res.choices[0]?.message?.content ?? "", ms: lastLlmMs.v };
      return res;
    } catch (e) {
      calls.groqFailedAfterRetries++;
      throw e;
    }
  };

  // ---- 1. Ingest with the repo's own PDF + chunk path ----
  const pdfParse = (await import("pdf-parse/lib/pdf-parse.js" as any)).default;
  const pdfBuf = fs.readFileSync(path.join(EVAL, "data/attention/attention.pdf"));
  const parsed = await pdfParse(pdfBuf);
  const chunks = await chunkDocument(parsed.text, "attention.pdf", "pdf");
  console.log(`chars=${parsed.text.length} chunks=${chunks.length}`);

  // ---- 2. Questions + programmatic gold labels ----
  const qfile = JSON.parse(fs.readFileSync(path.join(EVAL, "questions.json"), "utf8"));
  const normChunks = chunks.map((c) => norm(c.text));
  for (const q of qfile.answerable) {
    q.goldChunks = normChunks.map((t, i) => (t.includes(norm(q.evidence)) ? i : -1)).filter((i) => i >= 0);
    if (!q.goldChunks.length) throw new Error(`evidence not found in any chunk for ${q.id}`);
  }
  fs.writeFileSync(path.join(EVAL, "questions.json"), JSON.stringify(qfile, null, 2) + "\n");
  const A: { id: string; question: string; evidence: string; goldChunks: number[] }[] = qfile.answerable;
  const U: { id: string; question: string }[] = qfile.unanswerable;

  // ---- 3. Embeddings (repo embedder; cached) ----
  const docKeys = chunks.map((c) => "D" + sha(c.text));
  const missing = chunks.map((c, i) => i).filter((i) => !cache.embed[docKeys[i]]);
  if (missing.length) {
    budget();
    const vecs = await withRetry(async () => {
      calls.embedBatch += Math.ceil(missing.length / 20);
      return embedDocuments(missing.map((i) => chunks[i].text));
    }, "embedDocuments");
    missing.forEach((ci, k) => (cache.embed[docKeys[ci]] = { v: vecs[k], ms: 0 }));
    saveCache();
  }
  const docVecs = chunks.map((_, i) => cache.embed[docKeys[i]].v);

  const embedLatencies: number[] = [];
  async function embedQ(text: string): Promise<number[]> {
    const key = "Q" + sha(text);
    if (!cache.embed[key]) {
      budget();
      const v = await withRetry(async () => {
        const wait = 700 - (Date.now() - lastEmbed);
        if (wait > 0) await sleep(wait);
        calls.embedQuery++;
        const t0 = Date.now();
        const r = await embedQuery(text);
        lastEmbed = Date.now();
        cache.embed[key] = { v: r, ms: lastEmbed - t0 };
        return r;
      }, "embedQuery");
      void v;
    }
    embedLatencies.push(cache.embed[key].ms);
    return cache.embed[key].v;
  }

  const cosine = (a: number[], b: number[]) => {
    let d = 0, na = 0, nb = 0;
    for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    return d / (Math.sqrt(na) * Math.sqrt(nb));
  };
  const toRC = (i: number, score: number): RC => ({ ...chunks[i], score });
  const lat: Record<string, number[]> = {
    dense_search_inmem: [], bm25_index_and_search: [], rrf: [], rerank_pool20: [], judge: [],
    query_translation: [], hyde: [],
  };
  const timeSync = <T,>(k: string, f: () => T): T => { const t = performance.now(); const r = f(); lat[k].push(performance.now() - t); return r; };

  function denseList(vec: number[], n: number): RC[] {
    return timeSync("dense_search_inmem", () =>
      docVecs.map((v, i) => ({ i, s: cosine(vec, v) })).sort((a, b) => b.s - a.s).slice(0, n).map((x) => toRC(x.i, x.s)));
  }
  function bm25Lists(probes: string[], n: number): RC[][] {
    // Orchestrator builds the index per query over the whole doc; index build is included.
    return timeSync("bm25_index_and_search", () => {
      const bm = new BM25(chunks.map((c) => c.text));
      return probes.map((p) => bm.topK(p, n).map(({ index, score }) => toRC(index, score)));
    });
  }
  const fuse = (lists: RC[][], limit: number) => timeSync("rrf", () => fuseRRF(lists, limit));
  const idx = (l: RC[]) => l.map((c) => c.metadata.chunkIndex);

  // Warm the cross-encoder (model download/load) so it is not counted as per-query latency.
  await rerank("warmup", [toRC(0, 0)], 1);

  const judgeOut = async (qid: string, question: string, top: RC[]) => {
    const j = await gradeChunks(question, top, RETRIEVAL.minRelevantChunks);
    lat.judge.push(lastLlmMs.v);
    return { enough: j.enoughEvidence, relevantIdx: idx(j.relevant) , allRelevant: j.graded.every((g) => g.relevant) };
  };
  void judgeOut;

  type Row = Record<string, any>;
  const rows: Row[] = [];
  const all = [...A.map((q) => ({ ...q, answerable: true })), ...U.map((q) => ({ ...q, answerable: false, goldChunks: [] as number[], evidence: "" }))];

  for (const q of all) {
    const row: Row = { id: q.id, answerable: q.answerable, question: q.question, gold: q.goldChunks };
    const qvec = await embedQ(q.question);
    const dense20 = denseList(qvec, 20);
    const bm20 = bm25Lists([q.question], 20)[0];
    const hybrid20 = fuse([dense20, bm20], 20);
    // "Shipped" no-rerank config: perProbe = topK = 5 per list, fuse to 5.
    const hybridShipped5 = fuse([dense20.slice(0, 5), bm20.slice(0, 5)], 5);
    const t0 = performance.now();
    const rr = await rerank(q.question, hybrid20, 20);
    lat.rerank_pool20.push(performance.now() - t0);
    row.dense = idx(dense20); row.bm25 = idx(bm20); row.hybrid = idx(hybrid20);
    row.hybridShipped5 = idx(hybridShipped5); row.rerank = idx(rr);

    // Judge gate on final top-5 of (c) hybrid, (d) hybrid+rerank.
    for (const [name, top] of [["hybrid", hybrid20.slice(0, 5)], ["rerank", rr.slice(0, 5)]] as [string, RC[]][]) {
      const j = await gradeChunks(q.question, top, RETRIEVAL.minRelevantChunks);
      lat.judge.push(lastLlmMs.v);
      row["judge_" + name] = { enough: j.enoughEvidence, top5: idx(top), kept: idx(j.relevant) };
    }

    if (!SKIP_E) {
      const tq = await translateQuery(q.question); lat.query_translation.push(lastLlmMs.v);
      const hy = await generateHypotheticalDocument(q.question); lat.hyde.push(lastLlmMs.v);
      const probes = [...tq.searchQueries, hy];
      const perProbe = Math.max(RETRIEVAL.topK, Math.ceil(RETRIEVAL.candidatePool / probes.length));
      const lists: RC[][] = [];
      for (const p of probes) lists.push(denseList(await embedQ(p), perProbe));
      lists.push(...bm25Lists(probes, perProbe));
      const pool = fuse(lists, 20);
      const rr2 = await rerank(q.question, pool, 20);
      row.e_pool = idx(pool); row.e_rerank = idx(rr2);
      row.e_nProbes = probes.length;
      const top = rr2.slice(0, 5);
      const j = await gradeChunks(q.question, top, RETRIEVAL.minRelevantChunks);
      lat.judge.push(lastLlmMs.v);
      row.judge_e = { enough: j.enoughEvidence, top5: idx(top), kept: idx(j.relevant) };
    }
    rows.push(row);
    saveCache();
    console.log(`${q.id} done (calls so far ${totalCalls()}, groqFailed=${calls.groqFailedAfterRetries})`);
  }

  // ---- 4. Metrics ----
  const firstRank = (list: number[], gold: number[]) => { const p = list.findIndex((c) => gold.includes(c)); return p < 0 ? 0 : p + 1; };
  const ar = rows.filter((r) => r.answerable);
  const ur = rows.filter((r) => !r.answerable);
  const metric = (key: string, depthMetrics = 5) => {
    const ranks = ar.map((r) => firstRank(r[key] ?? [], r.gold));
    return {
      recall5: ranks.filter((x) => x > 0 && x <= depthMetrics).length / ar.length,
      mrr: ranks.reduce((s, x) => s + (x ? 1 / x : 0), 0) / ar.length,
      recallAtDepth: ranks.filter((x) => x > 0).length / ar.length,
      depth: Math.max(...ar.map((r) => (r[key] ?? []).length)),
    };
  };
  const retrieval: Record<string, any> = {
    a_dense: metric("dense"), b_bm25: metric("bm25"), c_hybrid_rrf: metric("hybrid"),
    c2_hybrid_rrf_shipped_5deep: metric("hybridShipped5"), d_hybrid_rerank: metric("rerank"),
  };
  if (!SKIP_E) { retrieval.e_translation_hyde_hybrid_rerank = metric("e_rerank"); retrieval.e_pool_before_rerank = metric("e_pool"); }
  const gate = (k: string) => ({
    refusalRateUnanswerable: ur.filter((r) => !r[k].enough).length / ur.length,
    falseRefusalRateAnswerable: ar.filter((r) => !r[k].enough).length / ar.length,
    answerableGoldInTop5: ar.filter((r) => r[k].top5.some((c: number) => r.gold.includes(c))).length,
    answerableGoldSurvivesJudge: ar.filter((r) => r[k].kept.some((c: number) => r.gold.includes(c))).length,
    unanswerableRefused: ur.filter((r) => !r[k].enough).map((r) => r.id),
    answerableFalselyRefused: ar.filter((r) => !r[k].enough).map((r) => r.id),
  });
  const gates: Record<string, any> = { c_hybrid: gate("judge_hybrid"), d_hybrid_rerank: gate("judge_rerank") };
  if (!SKIP_E) gates.e_translation_hyde = gate("judge_e");

  const latency_ms_median: Record<string, number | null> = { embed_query_gemini: median(embedLatencies) };
  for (const [k, v] of Object.entries(lat)) latency_ms_median[k] = median(v);

  const results = {
    generatedAt: new Date().toISOString(),
    document: "arXiv:1706.03762v7 (Attention Is All You Need)", pdfChars: parsed.text.length, chunks: chunks.length,
    chunking: "repo chunker 1000/200", nAnswerable: A.length, nUnanswerable: U.length,
    questionsAuthoredBy: "AI (Claude); not human-reviewed",
    llmModelsUsed: { quality_judge: (LLM.groq as any).quality, fast_translation_hyde: (LLM.groq as any).fast, shippedModelsStatus: "404 on this account at eval time" },
    retrieval, judgeGate: gates, latency_ms_median,
    liveCallsThisRun: { ...calls, total: totalCalls() }, cacheUsed: !FRESH,
    note_latency: "Stage latencies are those measured live when each response was first fetched (stored in cache). Dense search is in-memory here, NOT Qdrant, so it is not representative of shipped dense latency. Judge/translation/HyDE are Groq round-trips (pacing sleeps excluded).",
    perQuestion: rows,
  };
  fs.writeFileSync(path.join(EVAL, "results.json"), JSON.stringify(results, null, 2));

  // ---- 5. RESULTS.md (table generated; interpretation read from eval/interpretation.md) ----
  const f = (x: number) => x.toFixed(2);
  const names: Record<string, string> = {
    a_dense: "(a) Dense only (Gemini embeddings, cosine)", b_bm25: "(b) BM25 only",
    c_hybrid_rrf: "(c) Hybrid dense+BM25, RRF k=60 (20-deep lists)", c2_hybrid_rrf_shipped_5deep: "(c') Hybrid RRF, 5-deep lists (as shipped w/o rerank)",
    d_hybrid_rerank: "(d) (c) pool of 20 -> cross-encoder -> top 5",
    e_translation_hyde_hybrid_rerank: "(e) translation + HyDE + hybrid + rerank", e_pool_before_rerank: "(e-pre) (e) fused pool, before rerank",
  };
  let md = `# Retrieval eval: "Attention Is All You Need" (${chunks.length} chunks, 1000/200)\n\n`;
  md += `Questions were **authored by an AI (Claude) and are not human-reviewed**. ${A.length} answerable, ${U.length} unanswerable. A retrieved chunk counts as a hit if it contains the verbatim evidence string.\n\n`;
  md += `| Config | Recall@5 | MRR (full list, depth) | Recall@depth |\n|---|---|---|---|\n`;
  for (const [k, v] of Object.entries(retrieval)) md += `| ${names[k]} | ${f(v.recall5)} (${Math.round(v.recall5 * A.length)}/${A.length}) | ${f(v.mrr)} (${v.depth}) | ${f(v.recallAtDepth)} |\n`;
  md += `\n## Judge gate (${(LLM.groq as any).quality} relevance judge, repo prompt, over top-5; shipped llama model ids 404; "refuse" = no chunk judged relevant)\n\n| Config | Refusal rate, unanswerable (n=${U.length}) | False-refusal rate, answerable (n=${A.length}) | Answerable w/ gold in top5 | ...gold kept by judge |\n|---|---|---|---|---|\n`;
  for (const [k, g] of Object.entries(gates)) md += `| ${k} | ${f(g.refusalRateUnanswerable)} (${g.unanswerableRefused.length}/${U.length}) | ${f(g.falseRefusalRateAnswerable)} (${g.answerableFalselyRefused.length}/${A.length}) | ${g.answerableGoldInTop5} | ${g.answerableGoldSurvivesJudge} |\n`;
  md += `\nJudge calls that failed after all retries (silently treated as "all relevant" by the repo's judge): ${calls.groqFailedAfterRetries} (this run's live calls only).\n`;
  md += `\n## Median latency per stage (ms)\n\n| Stage | Median ms |\n|---|---|\n`;
  for (const [k, v] of Object.entries(latency_ms_median)) md += `| ${k} | ${v} |\n`;
  md += `\n${results.note_latency}\n`;
  const ip = path.join(EVAL, "interpretation.md");
  if (fs.existsSync(ip)) md += "\n" + fs.readFileSync(ip, "utf8");
  fs.writeFileSync(path.join(EVAL, "RESULTS.md"), md);
  saveCache();
  console.log(JSON.stringify({ retrieval, gates: Object.fromEntries(Object.entries(gates).map(([k, g]: any) => [k, { ref: g.refusalRateUnanswerable, falseRef: g.falseRefusalRateAnswerable }])), latency_ms_median, calls: { ...calls, total: totalCalls() } }, null, 1));
}

main().catch((e) => { console.error("FAILED:", e?.message ?? e); saveCache(); process.exit(1); });
