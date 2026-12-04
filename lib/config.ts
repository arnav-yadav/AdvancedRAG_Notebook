/**
 * Central configuration for the RAG pipeline.
 *
 * Every tunable knob the lecture discussed (chunk size, overlap, k, model
 * names) lives here so the tradeoffs are visible in one place rather than
 * scattered across modules.
 */

export const MODELS = {
  // Same embedding model for ingestion AND query — vectors must live in the
  // identical semantic space for cosine similarity to be meaningful.
  // EMBEDDINGS ALWAYS USE GEMINI: Groq has no embeddings endpoint.
  embedding: "gemini-embedding-001",
  embeddingDim: 768,

  // Gemini fallback for generation/LLM roles when no Groq key is present.
  geminiGeneration: "gemini-2.5-flash",
} as const;

/**
 * LLM provider for the *generation* roles (query translation, HyDE, judge,
 * final answer). Embeddings always stay on Gemini regardless of this setting.
 *
 * Groq is preferred when a key is present: its free tier has far higher
 * request-per-minute limits than Gemini Flash, which matters because the
 * advanced pipeline fires ~4 LLM calls per question — enough to trip Gemini's
 * ~10 RPM free-tier limit after just a couple of questions. Groq's LPU latency
 * also makes the speed↔accuracy trace look better.
 *
 * We use two tiers: a small/fast model for the cheap "SLM" roles (query
 * translation, HyDE) and a stronger model for the quality-sensitive ones
 * (judge, final generation).
 */
export const LLM = {
  groq: {
    // Groq retired the Llama 3.x ids this project started with (they now return 404),
    // so these are the current open-weight models available on the free tier.
    fast: "openai/gpt-oss-20b",
    quality: "openai/gpt-oss-120b",
  },
} as const;

export type LlmTier = "fast" | "quality";

/** Resolved at call time so a key added to .env takes effect on next request. */
export function llmProvider(): "groq" | "gemini" {
  return process.env.GROQ_API_KEY ? "groq" : "gemini";
}

export const CHUNKING = {
  // ~150-180 words. Small enough to keep the embedding signal focused,
  // large enough to be a coherent semantic unit. See README for the tradeoff.
  chunkSize: 1000,
  chunkOverlap: 200,
  separators: ["\n\n", "\n", ". ", " ", ""],

  // CSV row-group chunking: rows are atomic, so we group instead of splitting
  // by character count.
  csvRowsPerChunk: 50,
} as const;

export const RETRIEVAL = {
  // Final number of chunks fed to the generator. 5 × ~1000 chars ≈ 5k chars,
  // well within Gemini's context window and enough to answer most questions.
  topK: 5,

  // Over-fetch for the candidate pool BEFORE re-ranking. We retrieve a wider
  // net (recall) then let the cross-encoder pick the precise top-K (precision).
  candidatePool: 20,

  // Multi-query expansion: how many paraphrases of the query to generate.
  multiQueryCount: 3,

  // Cross-encoder model (runs locally in Node via transformers.js).
  rerankerModel: "Xenova/ms-marco-MiniLM-L-6-v2",

  // Corrective RAG: minimum number of chunks the LLM judge must deem relevant
  // before we trust the context enough to answer.
  minRelevantChunks: 1,
} as const;

export const GENERATION = {
  // Low temperature minimizes creative (hallucinated) generation. Grounding
  // wants faithfulness, not invention.
  temperature: 0.1,
  // Higher temperature for the "SLM" rewriting steps where we WANT variety
  // (multi-query, HyDE) to widen retrieval coverage.
  rewriteTemperature: 0.7,
} as const;

/** The advanced techniques the UI can toggle on/off per query. */
export type PipelineToggles = {
  queryTranslation: boolean;
  hyde: boolean;
  hybrid: boolean; // dense + BM25 sparse retrieval, fused with RRF
  reranking: boolean;
  correctiveRag: boolean;
};

export const DEFAULT_TOGGLES: PipelineToggles = {
  queryTranslation: true,
  hyde: true,
  hybrid: true,
  reranking: true,
  correctiveRag: true,
};
