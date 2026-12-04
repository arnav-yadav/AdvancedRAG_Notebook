# RetrievAI **Advanced** — an Instrumented RAG Pipeline

> Upload a PDF, `.txt`, or `.csv` and chat with it. Every answer is grounded in your document, with full source citations — but unlike a basic RAG app, the retrieval pipeline is **advanced and fully instrumented**: query translation, HyDE, hybrid (dense + BM25) retrieval with RRF fusion, cross-encoder re-ranking, and Corrective RAG, with each technique toggleable and every stage timed in a live trace.

![Next.js](https://img.shields.io/badge/Next.js-14-black?style=flat-square&logo=next.js)
![TypeScript](https://img.shields.io/badge/TypeScript-5-blue?style=flat-square&logo=typescript)
![Google Gemini](https://img.shields.io/badge/Gemini-embeddings-orange?style=flat-square&logo=google)
![Groq](https://img.shields.io/badge/Groq-LLM-f55036?style=flat-square)
![Qdrant](https://img.shields.io/badge/Qdrant-Cloud-purple?style=flat-square)
![Cross-Encoder](https://img.shields.io/badge/Re--rank-cross--encoder-29d3c2?style=flat-square)

This project was built to **demonstrate**, not just use, the concepts from the RAG sessions. The defining design choice is that **every advanced technique is a UI toggle with a live, per-stage timing trace** — so you can flip Query Translation, HyDE, Hybrid Retrieval, Re-ranking, or Corrective RAG on and off and watch the **speed↔accuracy tradeoff** and the **bottlenecks** appear in real time. That turns the app into a teaching instrument: Basic RAG vs Advanced RAG, side by side, on your own document.

---

## Table of Contents

1. [What is RAG and why it exists](#1-what-is-rag-and-why-it-exists)
2. [RAG vs Fine-tuning — a decision framework](#2-rag-vs-fine-tuning--a-decision-framework)
3. [Vector databases & why Qdrant](#3-vector-databases--why-qdrant)
4. [Embeddings & indexing](#4-embeddings--indexing)
5. [Chunking strategies](#5-chunking-strategies)
6. [The basic retrieval → generation flow](#6-the-basic-retrieval--generation-flow)
7. [Advanced RAG: the bottlenecks we're fixing](#7-advanced-rag-the-bottlenecks-were-fixing)
8. [Query Translation (rewrite · sub-query · multi-query)](#8-query-translation)
9. [HyDE — Hypothetical Document Embeddings](#9-hyde--hypothetical-document-embeddings)
10. [Hybrid retrieval — dense + sparse (BM25) with RRF fusion](#10-hybrid-retrieval--dense--sparse-bm25-with-rrf-fusion)
11. [Re-ranking with a cross-encoder](#11-re-ranking-with-a-cross-encoder)
12. [Corrective RAG + the LLM judge](#12-corrective-rag--the-llm-judge)
13. [Context window & token bottlenecks](#13-context-window--token-bottlenecks)
14. [Architecture](#architecture)
15. [Setup](#setup)
16. [Demo guide — what to try](#demo-guide--what-to-try)
17. [Project structure](#project-structure)
18. [Concept → code map](#concept--code-map)
19. [Known limitations & next steps](#known-limitations--next-steps)

---

## 1. What is RAG and why it exists

A Large Language Model only knows what was in its training data, frozen at its cutoff. Ask it about *your* PDF and it will either say it doesn't know or, worse, **hallucinate** a confident-sounding wrong answer. **Retrieval-Augmented Generation** fixes this by splitting the problem in two:

1. **Retrieve** the passages from your document most relevant to the question.
2. **Generate** an answer *grounded in those passages*, instructing the model to use only that context.

The model's language ability is reused, but the *facts* come from your data at query time. No retraining, always up to date, and — critically — **citable and auditable**.

## 2. RAG vs Fine-tuning — a decision framework

| | **RAG** | **Fine-tuning** |
|---|---|---|
| Adds **new knowledge** | ✅ yes, at query time | ⚠️ slowly, and it forgets |
| Changes **style / format / behavior** | ⚠️ via prompting only | ✅ this is its strength |
| **Freshness** | ✅ swap the document, done | ❌ retrain to update |
| **Citations / auditability** | ✅ you know which chunk | ❌ opaque |
| **Cost to update** | one upload | a training run |
| **Hallucination risk** | low (grounded) | unchanged |

**Rule of thumb:** use **RAG to give the model *knowledge*** (facts, documents, current data) and **fine-tuning to give it a *skill or style*** (always output JSON, adopt a brand voice, follow a niche format). They compose — but for "answer questions about this document," RAG is the right tool, which is why this project is pure RAG.

## 3. Vector databases & why Qdrant

A vector database stores embeddings and answers *nearest-neighbour* queries fast (approximate nearest neighbour, ANN), so "find the 20 chunks closest to this query vector" stays milliseconds even at scale.

| | Chroma | Pinecone | **Qdrant** |
|---|---|---|---|
| Hosting | local / embedded | managed only | **managed *or* self-host** |
| Free tier | local is free | limited | **free cloud, no card** |
| Filtering | basic | good | **rich payload filters** |
| Best for | prototyping locally | turnkey SaaS | **free managed + portable** |

We use **Qdrant Cloud**: a free managed tier, cosine distance that matches our normalized embeddings, and **one collection per uploaded document** (UUID-named) so documents stay isolated and cleanup is trivial. → [`lib/vectorStore.ts`](lib/vectorStore.ts)

## 4. Embeddings & indexing

An **embedding** maps text to a vector such that *semantically similar text lands nearby*. We use Google's **`gemini-embedding-001`** on the free tier, pinned to **768 dimensions** — the model defaults to 3072, so we explicitly request 768 via `outputDimensionality` so the vectors match the 768-dim Qdrant collection we create.

The single most important rule: **the same model must embed both the documents (at ingestion) and the query (at search)** — cosine similarity is only meaningful when both vectors live in the *identical* semantic space (same model *and* same dimensionality). We go one better and pass Gemini's task-type hint (`RETRIEVAL_DOCUMENT` vs `RETRIEVAL_QUERY`) so it knows which side it's embedding. Document embeddings are **batched in groups of 20** to stay within rate limits. → [`lib/embedder.ts`](lib/embedder.ts)

**Indexing** is just: chunk → embed → upsert each vector (with its text + metadata payload) into Qdrant, which builds the ANN index for fast search.

## 5. Chunking strategies

You can't embed a whole document as one vector — the signal washes out. You chunk it. The session covered four strategies; this project implements the two that matter for these file types:

| Strategy | What it does | Trade-off |
|---|---|---|
| **Fixed-size** | cut every N chars | simplest, but slices mid-sentence |
| **Sentence** | split on sentence boundaries | clean, but uneven sizes |
| **Semantic** | split where meaning shifts | best coherence, expensive |
| **Recursive** ✅ | try separators in priority order | the practical sweet spot |

We use **Recursive Character splitting** for prose (PDF/TXT), implemented natively in [`lib/chunker.ts`](lib/chunker.ts). It tries separators in priority order — `\n\n` (paragraph) → `\n` (line) → `". "` (sentence) → `" "` (word) → `""` (char) — recursing to a finer separator only when a piece is still too big. So splits land on the cleanest available boundary and **never cut a word in half**.

**Chunk size & overlap tradeoffs** (centralized in [`lib/config.ts`](lib/config.ts)):

- **`chunkSize: 1000`** chars (~150–180 words). Too small (200–300) → noisy, fragment-level embeddings; too large (4000+) → the vector must represent too much and the signal dilutes. 1000 is the sweet spot.
- **`chunkOverlap: 200`** chars. Without overlap, a fact sitting on a chunk boundary is orphaned. Carrying the last 200 chars of chunk *N* into chunk *N+1* means both contain the transitional context, so either can be retrieved. **No meaning is lost at the seam.**

**CSV → Row-Group chunking.** CSV rows are atomic — splitting by character count would destroy the row↔column relationship. So we group **50 rows per chunk**, **repeat the header in every chunk** (the LLM always knows what each column means), and format each row as readable `Name: Alice | Age: 30 | Role: Engineer` key-value pairs. Row ranges are stored in metadata for precise citation.

## 6. The basic retrieval → generation flow

The baseline (which you get by turning **all five toggles off**) is:

```
question → embed query → cosine search top-k=5 → stuff chunks into prompt → generate
```

Grounding is enforced by a strict system prompt (answer only from context, cite passages, refuse honestly if absent) plus **`temperature: 0.1`** to minimize creative/hallucinated generation. → [`lib/generator.ts`](lib/generator.ts)

This works — but it has well-known failure modes, which is what "Advanced RAG" exists to fix.

---

## 7. Advanced RAG: the bottlenecks we're fixing

Basic RAG breaks in predictable ways:

- The user's **phrasing** doesn't match how the answer is written → retrieval misses it.
- A **question vector** is a poor match for an **answer passage** (they're written differently).
- The vector search returns the *closest* chunks, but "closest" ≠ "most relevant" — ranking is approximate.
- The store **always returns something**, even when nothing is actually relevant → the model hallucinates from junk context.

Each advanced technique below targets one of these. And each is a **toggle** in the UI with its **own timing in the trace**, so you can directly observe the **speed↔accuracy tradeoff**: every technique adds latency (an extra LLM call, a model inference) in exchange for better answers. Turn them off for speed; turn them on for accuracy.

## 8. Query Translation

**Concept: query rewriting with an SLM · sub-query decomposition · multi-query expansion.**

A single cheap, fast model call (Gemini Flash playing the **"small language model"** role, at higher temperature for variety) reshapes the raw question into better *search* queries:

- **Rewrite** — clean the conversational question into a keyword-rich search query (resolve "it"/"that", drop chit-chat).
- **Sub-query** — decompose a multi-part question into independent sub-questions, each retrieving its own evidence.
- **Multi-query** — generate paraphrases; different phrasings surface different chunks, widening recall.

All search variants are then used as retrieval probes. → [`lib/queryTranslation.ts`](lib/queryTranslation.ts)

## 9. HyDE — Hypothetical Document Embeddings

**Concept: the HyDE principle.**

A question and its answer are written very differently, so the *question* vector is often a mediocre match for the *answer* passage. HyDE flips it: ask the LLM to **hallucinate a plausible answer** ("hypothetical document"), then embed *that* and search with it. The fake answer is phrased like the real passage, so it lands much closer in embedding space.

The hypothetical doc is **never shown to the user and never used for generation** — it exists purely as a better retrieval probe. Even when its facts are wrong, its *shape and vocabulary* steer retrieval to the right neighbourhood. → [`lib/hyde.ts`](lib/hyde.ts)

## 10. Hybrid retrieval — dense + sparse (BM25) with RRF fusion

**Concept: hybrid (dense + sparse) retrieval · Reciprocal Rank Fusion.**

Pure vector search captures *meaning* but is weak on exact, rare tokens — names, IDs, acronyms, error codes, version numbers — because those don't reliably embed close to the query. A classic keyword scorer like **BM25** nails exactly those. Hybrid retrieval runs both and fuses the results, so you get semantic recall *and* keyword precision.

- **Sparse (BM25):** implemented natively in [`lib/bm25.ts`](lib/bm25.ts), built over the **entire document** (via a Qdrant scroll in [`getAllChunks`](lib/vectorStore.ts)) — not just the chunks the vector search already returned — so keyword search can recover what dense retrieval *missed*. Metadata is carried through, so a BM25-only hit keeps its page/source citation.
- **Fusion (RRF):** dense and BM25 scores live on completely different scales (cosine ~0.8 vs BM25 ~7.0), so you can't just sort them together. **Reciprocal Rank Fusion** ([`lib/rrf.ts`](lib/rrf.ts)) ignores the raw scores and fuses on *rank* — `score = Σ 1/(k + rank)` across every ranked list, with the standard `k=60`. A chunk that ranks high across many lists (dense *and* sparse, across all query variants) rises to the top. Robust and scale-agnostic.

RRF also replaces what used to be a naive "concatenate every probe's results and sort by raw cosine" step — so even with BM25 toggled *off*, multi-query results are now fused properly by rank rather than by incomparable scores.

## 11. Re-ranking with a cross-encoder

**Concept: re-ranking strategies (cross-encoders).**

Retrieval uses a **bi-encoder**: it embeds the query and each chunk *separately*, then compares vectors. Fast, but the query and chunk never "see" each other, so the ranking is approximate.

A **cross-encoder** feeds the `(query, chunk)` **pair through one transformer together** and outputs a single relevance score — far more accurate, but too slow to run over the whole corpus. So we use the classic two-stage pattern:

1. **Retrieve** a wide candidate pool (`candidatePool: 20`) with the fast bi-encoder → **recall**.
2. **Re-rank** that pool with the cross-encoder and keep the precise **`topK: 5`** → **precision**.

Model: **`Xenova/ms-marco-MiniLM-L-6-v2`**, a real MS-MARCO cross-encoder running **locally in Node via [transformers.js](https://github.com/xenova/transformers.js) (ONNX)** — no external API, no extra key, staying on the free-tier ethos. → [`lib/reranker.ts`](lib/reranker.ts)

## 12. Corrective RAG + the LLM judge

**Concept: Corrective RAG · LLM judges.**

The vector store always returns *something*. Stuffing irrelevant top-ranked chunks into the prompt ("answer from this context" + irrelevant context) directly invites hallucination.

**Corrective RAG** inserts a grading step: a cheap **LLM judge** scores each retrieved chunk for *actual* relevance to the question (strictly — sharing a keyword isn't enough). Then:

- keep only the chunks judged relevant, and
- if too few survive the bar (`minRelevantChunks`), **short-circuit to an honest "I couldn't find that in the document"** instead of fabricating an answer.

This is the LLM-judge concept applied to retrieval quality, and it's what keeps the system honest. → [`lib/judge.ts`](lib/judge.ts)

> **Scope note:** this is a *CRAG-style relevance gate*, a simplification of the CRAG paper (Yan et al., 2024). It filters chunks and refuses; it does not re-retrieve with a rewritten query, fall back to web search, or refine knowledge. If the judge call itself fails, all chunks are kept (fail-open).

**Partial answers, not all-or-nothing.** Grounding shouldn't mean throwing away a good half-answer. The generator ([`lib/generator.ts`](lib/generator.ts)) is instructed to answer **every part of the question the context supports**, cite it, and **explicitly name what's missing** — e.g. for *"compare a rate limiter vs a URL shortener"* against a doc that only covers rate limiters, it answers the rate-limiter half and notes the URL-shortener half isn't present. It emits the honest "couldn't find it" refusal only when *nothing* in the question is supported. This still never hallucinates — it just stops refusing questions it can partly answer.

## 13. Context window & token bottlenecks

Why keep only `k=5` chunks instead of dumping everything into Gemini's 1M-token window "just in case"?

- **Tokens cost money and latency** — every retrieved chunk is input tokens on every turn.
- **More context ≠ better answers** — irrelevant chunks are *distractors* that measurably degrade answer quality ("lost in the middle").
- **5 × ~1000 chars ≈ 5k chars** is enough to answer most questions while keeping the prompt tight.

The whole advanced pipeline is, in one sense, a **token-efficiency strategy**: over-fetch broadly, then aggressively *narrow* (re-rank → judge) so only the highest-signal tokens reach the generator. The trace panel shows you exactly how many candidates each stage kept.

### A related bottleneck: request-rate limits

There's a second, more practical bottleneck. The advanced pipeline fires **~4 LLM calls per question** (translation + HyDE + judge + generation). Gemini Flash's free tier allows only ~10 requests/minute, so a couple of quick questions trip a `429`.

So the **LLM/generation roles run on [Groq](https://groq.com)** when `GROQ_API_KEY` is set — its free tier has far higher RPM limits, and its LPU inference is fast enough that the extra advanced stages stay snappy in the trace. Two tiers are used: `openai/gpt-oss-20b` for the cheap "SLM" roles (query translation, HyDE) and `openai/gpt-oss-120b` for the quality-sensitive ones (judge, final answer). (The project started on Llama 3.1 8B / 3.3 70B; Groq has since retired those ids.) If no Groq key is present, everything falls back to Gemini Flash automatically.

**Embeddings always stay on Gemini** — Groq has no embeddings endpoint, and embeddings must use one consistent model across ingestion and query anyway. The provider split lives behind [`lib/llm.ts`](lib/llm.ts), so the four call sites are provider-agnostic.

---

## Architecture

```
INGESTION  (POST /api/upload)
────────────────────────────
upload PDF / TXT / CSV
   └─ parse  → pdf-parse (PDF) · UTF-8 (TXT) · csv-parse (CSV)
   └─ chunk  → Recursive (prose, 1000/200) · Row-Group (CSV, 50 rows)
   └─ embed  → gemini-embedding-001 (768-d), batched ×20
   └─ store  → Qdrant Cloud, new UUID collection → { collectionId, chunkCount }

QUERY  (POST /api/chat — streamed NDJSON: trace · sources · tokens)
──────────────────────────────────────────────────────────────────
question + collectionId + toggles
   1. Query Translation   rewrite + sub-query + multi-query        [toggle]
   2. HyDE                hypothetical answer doc as a probe        [toggle]
   3. Retrieve            dense + BM25 sparse, fused with RRF       [toggle: hybrid]
   4. Re-rank             cross-encoder → precise top-5            [toggle]
   5. Corrective RAG      LLM judge grades relevance, may refuse   [toggle]
   6. Generate            grounded, streamed, cited (temp 0.1)
        every stage emits {status, ms, detail} → live UI trace
```

The orchestrator ([`lib/orchestrator.ts`](lib/orchestrator.ts)) runs only the toggled stages and times each one, emitting trace events the frontend renders live.

## Setup

1. **Install dependencies** (a peer-dep workaround keeps installs clean):
   ```bash
   npm install --legacy-peer-deps
   ```
2. **Configure environment:**
   ```bash
   cp .env.example .env
   ```
3. **Add API keys to `.env`:**
   - `GOOGLE_API_KEY` — from [Google AI Studio](https://aistudio.google.com/app/apikey) (free). **Always** used for embeddings.
   - `GROQ_API_KEY` — from [Groq Console](https://console.groq.com/keys) (free). *Optional but recommended* — see below.
   - `QDRANT_URL` + `QDRANT_API_KEY` — from [Qdrant Cloud](https://cloud.qdrant.io) (free tier, no card).
4. **Run locally:**
   ```bash
   npm run dev
   ```
   The first query downloads the cross-encoder model (~25 MB) once, then caches it — so the **first question is slower**; the rest are fast.

## Demo guide — what to try

The point isn't just to get answers — it's to *see each technique earn its place*. Upload a document, then run these:

| Try this | Demonstrates | Watch for in the trace / sources |
|---|---|---|
| A factual lookup you know is in the doc | Baseline grounding + citations | Streamed answer with `[n]` citations; expand **Sources** to confirm each maps to a real chunk |
| A **multi-part / comparison** question where the doc covers only one part | Partial grounded answers (§12) | It answers the covered part, cites it, and names the missing part — instead of refusing |
| A question **not in the document** ("who is the CEO of Google?") | Corrective RAG honest refusal | "Judge found no relevant context", every source `judged irrelevant` with strongly negative re-rank scores → honest refusal, no hallucination |
| An exact rare term / component name, with **Hybrid OFF then ON** | Hybrid (BM25) value | The `Retrieve` row flips between `(RRF)` and `(hybrid + RRF)`; keyword-heavy queries often retrieve better with it on |
| A vague/conceptual question, with **HyDE OFF then ON** | HyDE value | The hypothetical-document probe usually pulls more on-topic chunks |
| The same question with **all toggles OFF**, then **all ON** | The headline speed↔accuracy tradeoff | Baseline = fewer trace rows + lower total ms; advanced = slower but handles harder phrasing |
| A **CSV** instead of a PDF | Row-Group chunking | Citations read "rows 1–50" instead of "~Page 3" |

> The most convincing single demo is **all-off vs all-on on one tricky question** — it makes the entire "why Advanced RAG exists" argument in about ten seconds.

## Project structure

```
AdvancedRAG_Notebook/
├── app/
│   ├── page.tsx                # Workbench UI — toggles, chat, trace, sources
│   ├── layout.tsx              # Fonts (Sora, DM Sans, JetBrains Mono) + SEO
│   ├── globals.css             # "Obsidian Intelligence" design system
│   └── api/
│       ├── upload/route.ts     # parse → chunk → embed → store
│       └── chat/route.ts       # streamed retrieval pipeline + generation
├── components/
│   ├── UploadPanel.tsx         # drag-drop upload + processing stepper
│   ├── PipelineTrace.tsx       # live per-stage timing trace (teaching centerpiece)
│   └── SourcesAccordion.tsx    # retrieved chunks with relevance scores
├── lib/
│   ├── config.ts               # every tunable knob (chunk size, k, models, provider)
│   ├── llm.ts                  # LLM provider abstraction (Groq ↔ Gemini fallback)
│   ├── chunker.ts              # Recursive (native) + Row-Group CSV chunking
│   ├── embedder.ts             # gemini-embedding-001, batched (always Gemini)
│   ├── vectorStore.ts          # Qdrant store / search
│   ├── queryTranslation.ts     # ① rewrite · sub-query · multi-query
│   ├── hyde.ts                 # ② HyDE
│   ├── bm25.ts                 # ③ BM25 sparse retrieval (native)
│   ├── rrf.ts                  # ③ Reciprocal Rank Fusion
│   ├── reranker.ts             # ④ cross-encoder re-ranking
│   ├── judge.ts                # ⑤ Corrective RAG / LLM judge
│   ├── orchestrator.ts         # toggled, timed retrieval pipeline
│   └── generator.ts            # grounded streaming generation
└── .env.example
```

## Concept → code map

| Session concept | Where it lives |
|---|---|
| What RAG is / basic retrieval→generation | [`orchestrator.ts`](lib/orchestrator.ts) + [`generator.ts`](lib/generator.ts) |
| Vector databases (Qdrant) | [`vectorStore.ts`](lib/vectorStore.ts) |
| Embeddings & indexing | [`embedder.ts`](lib/embedder.ts) |
| Chunking (recursive) + size/overlap tradeoffs | [`chunker.ts`](lib/chunker.ts) + [`config.ts`](lib/config.ts) |
| Query rewriting (SLM) · query translation · sub-query · multi-query | [`queryTranslation.ts`](lib/queryTranslation.ts) |
| HyDE principle | [`hyde.ts`](lib/hyde.ts) |
| Hybrid retrieval (dense + sparse BM25) · RRF fusion | [`bm25.ts`](lib/bm25.ts) + [`rrf.ts`](lib/rrf.ts) |
| Re-ranking / cross-encoders | [`reranker.ts`](lib/reranker.ts) |
| Corrective RAG · LLM judge | [`judge.ts`](lib/judge.ts) |
| Speed↔accuracy tradeoff · bottlenecks | UI toggles + [`PipelineTrace.tsx`](components/PipelineTrace.tsx) |
| Context window & token bottlenecks | `topK` / `candidatePool` in [`config.ts`](lib/config.ts) |

## Known limitations & next steps

Honest notes on where this stops, and the obvious improvements — most of which the live trace itself points at:

- **Retrieve is the slowest stage.** The trace shows `Retrieve` at ~10 s on a full query while everything else is sub-second. The cause is that the query probes (rewrite + sub-queries + paraphrases + HyDE) are **embedded one at a time**, sequentially — N separate Gemini round-trips. Batching them into a single embedding call and running the vector searches with `Promise.all` would cut this to ~1–2 s with identical results. *(The embedder already supports batching; this is the highest-value next change.)*
- **First-query cold start.** The cross-encoder (`ms-marco-MiniLM-L-6-v2`, ~25 MB) downloads on first use, then caches. The first question is slow; the rest aren't.
- **Re-ranker is English-optimized.** `ms-marco-MiniLM` is an English MS-MARCO model; non-English documents would want a multilingual cross-encoder (or a hosted re-ranker).
- **BM25 indexes up to 2,000 chunks per query** (a cap in [`getAllChunks`](lib/vectorStore.ts)) — ample for typical documents, but very large corpora would want a persistent sparse index rather than an in-memory rebuild per query.
- **No auth or multi-user isolation.** Each upload creates its own Qdrant collection, but collections persist until manually deleted — fine for a single-user demo, not a shared deployment.
- **Nice-to-haves:** example-question buttons for live demos; an optional hosted re-ranker (e.g. Cohere) behind the existing toggle for higher precision when a key is available.

---

Built with Next.js 14 (App Router), Groq (gpt-oss-20b / gpt-oss-120b) for generation, Google `gemini-embedding-001` for embeddings, Qdrant Cloud, and transformers.js for the cross-encoder.

## Evaluation (small, and read the caveats)

[`eval/`](eval/) is a re-runnable retrieval eval on one paper ("Attention Is All You Need", 52 chunks): 25 answerable and 10 unanswerable questions, a chunk counts as a hit if it contains the labelled evidence string. Full tables and caveats: [`eval/RESULTS.md`](eval/RESULTS.md).

| Config | Recall@5 | MRR |
|---|---|---|
| Dense only | 0.96 | 0.87 |
| BM25 only | 0.96 | 0.87 |
| Hybrid (RRF, k=60) | 1.00 | 0.91 |
| Hybrid + cross-encoder rerank | 0.96 | 0.91 |

- The relevance gate refused **10/10** unanswerable questions, and falsely refused **2/25** answerable ones.
- **Hybrid beats dense by one question out of 25, which is within noise.** Re-ranking and query translation + HyDE did not improve on plain hybrid here.
- The questions were written by an AI that had read the chunks, so they are lexically close to the evidence (which favours BM25), and the corpus is tiny. Treat these as a sanity check, not evidence that any stage helps in general.
