import { RETRIEVAL } from "./config";
import type { PipelineToggles } from "./config";
import type { RetrievedChunk, TraceEvent } from "./types";
import { embedQuery } from "./embedder";
import { search, getAllChunks } from "./vectorStore";
import { BM25 } from "./bm25";
import { fuseRRF } from "./rrf";
import { translateQuery } from "./queryTranslation";
import { generateHypotheticalDocument } from "./hyde";
import { rerank } from "./reranker";
import { gradeChunks } from "./judge";

/**
 * The advanced RAG query pipeline, with every stage individually toggleable
 * and individually timed. Stages run in order:
 *
 *   1. Query Translation  (rewrite + sub-query + multi-query)        [toggle]
 *   2. HyDE               (hypothetical answer doc as a search probe) [toggle]
 *   3. Retrieve           (over-fetch candidate pool, union, dedupe)
 *   4. Re-rank            (cross-encoder picks the precise top-K)     [toggle]
 *   5. Corrective RAG     (LLM judge grades relevance, may refuse)    [toggle]
 *
 * Each stage calls `emit` with a `running` then a `done`/`skipped` TraceEvent
 * so the UI can render a live, timed trace of exactly what happened. This is
 * what turns the project into a teaching tool: flip a toggle and watch latency
 * and answer quality change.
 */

type Emit = (event: TraceEvent) => void;

async function timed<T>(
  stage: string,
  emit: Emit,
  fn: () => Promise<T>,
  describe: (result: T) => string
): Promise<T> {
  emit({ stage, status: "running" });
  const start = Date.now();
  const result = await fn();
  emit({ stage, status: "done", ms: Date.now() - start, detail: describe(result) });
  return result;
}

export interface PipelineResult {
  chunks: RetrievedChunk[];
  enoughEvidence: boolean;
}

export async function runRetrievalPipeline(
  question: string,
  collectionId: string,
  toggles: PipelineToggles,
  emit: Emit
): Promise<PipelineResult> {
  // ── Stage 1: Query Translation ──────────────────────────────────────────
  let searchQueries = [question];
  if (toggles.queryTranslation) {
    const translated = await timed(
      "Query Translation",
      emit,
      () => translateQuery(question),
      (t) =>
        `Rewrote query, generated ${t.subQueries.length} sub-quer${
          t.subQueries.length === 1 ? "y" : "ies"
        } and ${t.searchQueries.length} total search variant(s).`
    );
    searchQueries = translated.searchQueries;
  } else {
    emit({ stage: "Query Translation", status: "skipped" });
  }

  // ── Stage 2: HyDE ───────────────────────────────────────────────────────
  // The hypothetical doc becomes an ADDITIONAL search probe alongside the
  // real queries.
  const probes = [...searchQueries];
  if (toggles.hyde) {
    const hypothetical = await timed(
      "HyDE",
      emit,
      () => generateHypotheticalDocument(question),
      () => "Generated a hypothetical answer document to search against."
    );
    probes.push(hypothetical);
  } else {
    emit({ stage: "HyDE", status: "skipped" });
  }

  // ── Stage 3: Retrieve (hybrid, RRF-fused) ───────────────────────────────
  // Dense (vector) search for every probe; when hybrid is on, also a BM25
  // sparse search over the WHOLE document for every probe. All ranked lists
  // are fused with Reciprocal Rank Fusion — robust to the fact that cosine and
  // BM25 scores live on different scales. Over-fetch a wide pool when
  // re-ranking will refine it; otherwise fuse straight down to top-K.
  const fuseLimit = toggles.reranking ? RETRIEVAL.candidatePool : RETRIEVAL.topK;
  const perProbe = toggles.reranking
    ? Math.max(RETRIEVAL.topK, Math.ceil(RETRIEVAL.candidatePool / probes.length))
    : RETRIEVAL.topK;

  let candidates = await timed(
    "Retrieve" + (toggles.hybrid ? " (hybrid + RRF)" : " (RRF)"),
    emit,
    async () => {
      const lists: RetrievedChunk[][] = [];

      // Dense: one ranked list per probe.
      for (const probe of probes) {
        const vec = await embedQuery(probe);
        lists.push(await search(collectionId, vec, perProbe));
      }

      // Sparse (BM25): build the index over the full document once, then one
      // ranked list per probe. Metadata is carried through so BM25-only hits
      // keep their citations.
      if (toggles.hybrid) {
        const corpus = await getAllChunks(collectionId);
        if (corpus.length > 0) {
          const bm25 = new BM25(corpus.map((c) => c.text));
          for (const probe of probes) {
            lists.push(
              bm25.topK(probe, perProbe).map(({ index, score }) => ({
                ...corpus[index],
                score,
              }))
            );
          }
        }
      }

      return fuseRRF(lists, fuseLimit);
    },
    (c) =>
      `${toggles.hybrid ? "Dense + BM25" : "Dense"} retrieval over ${probes.length} probe(s), ` +
      `RRF-fused to ${c.length} candidate(s).`
  );

  // ── Stage 4: Re-rank (cross-encoder) ────────────────────────────────────
  if (toggles.reranking && candidates.length > 0) {
    candidates = await timed(
      "Re-rank (cross-encoder)",
      emit,
      () => rerank(question, candidates, RETRIEVAL.topK),
      (c) => `Cross-encoder scored the pool and kept the top ${c.length}.`
    );
  } else {
    if (!toggles.reranking) emit({ stage: "Re-rank (cross-encoder)", status: "skipped" });
    candidates = candidates.slice(0, RETRIEVAL.topK);
  }

  // ── Stage 5: Corrective RAG (LLM judge) ─────────────────────────────────
  let enoughEvidence = true;
  if (toggles.correctiveRag) {
    const judged = await timed(
      "Corrective RAG (LLM judge)",
      emit,
      () => gradeChunks(question, candidates, RETRIEVAL.minRelevantChunks),
      (j) =>
        j.enoughEvidence
          ? `Judge kept ${j.relevant.length}/${j.graded.length} chunk(s) as relevant.`
          : `Judge found no relevant context — will answer honestly that it's not in the document.`
    );
    candidates = judged.relevant.length > 0 ? judged.relevant : judged.graded;
    enoughEvidence = judged.enoughEvidence;
  } else {
    emit({ stage: "Corrective RAG (LLM judge)", status: "skipped" });
  }

  return { chunks: candidates, enoughEvidence };
}
