import { RETRIEVAL } from "./config";
import type { RetrievedChunk } from "./types";

/**
 * RE-RANKING with a CROSS-ENCODER.
 *
 * Retrieval (bi-encoder) embeds the query and each chunk SEPARATELY, then
 * compares vectors. Fast, but it never lets the query and chunk "see" each
 * other, so the ranking is approximate.
 *
 * A cross-encoder feeds the (query, chunk) PAIR through one transformer
 * together and outputs a single relevance score. Much more accurate, but too
 * slow to run over the whole corpus — so we use it as a second stage: retrieve
 * a wide candidate pool with the fast bi-encoder, then re-rank that pool with
 * the cross-encoder and keep the precise top-K. Recall from stage 1, precision
 * from stage 2.
 *
 * Model: Xenova/ms-marco-MiniLM-L-6-v2 — a real MS-MARCO cross-encoder running
 * locally in Node via transformers.js (ONNX). No external API, no extra key.
 */

// Lazily import & cache the model — loading is heavy, do it once per process.
let tokenizerPromise: Promise<any> | null = null;
let modelPromise: Promise<any> | null = null;

async function getModel() {
  if (!tokenizerPromise || !modelPromise) {
    const { AutoTokenizer, AutoModelForSequenceClassification, env } = await import(
      "@xenova/transformers"
    );
    // Cache the model in node_modules so cold starts after the first are fast.
    env.allowLocalModels = false;
    tokenizerPromise = AutoTokenizer.from_pretrained(RETRIEVAL.rerankerModel);
    modelPromise = AutoModelForSequenceClassification.from_pretrained(
      RETRIEVAL.rerankerModel,
      { quantized: true }
    );
  }
  const [tokenizer, model] = await Promise.all([tokenizerPromise, modelPromise]);
  return { tokenizer, model };
}

/**
 * Score and sort candidates by cross-encoder relevance, returning the top
 * `topK`. The cross-encoder logit is stored on `rerankScore`; `score` is
 * overwritten with it so the rest of the pipeline ranks by the better signal.
 */
export async function rerank(
  query: string,
  candidates: RetrievedChunk[],
  topK: number = RETRIEVAL.topK
): Promise<RetrievedChunk[]> {
  if (candidates.length === 0) return [];

  const { tokenizer, model } = await getModel();

  // Tokenize each (query, passage) pair. text_pair is what makes it a
  // cross-encoder: both sequences go in together, separated by [SEP].
  const scored: RetrievedChunk[] = [];
  for (const cand of candidates) {
    const inputs = tokenizer(query, {
      text_pair: cand.text,
      padding: true,
      truncation: true,
    });
    const { logits } = await model(inputs);
    // ms-marco-MiniLM outputs a single relevance logit.
    const score = Number(logits.data[0]);
    scored.push({ ...cand, rerankScore: score, score });
  }

  scored.sort((a, b) => (b.rerankScore ?? 0) - (a.rerankScore ?? 0));
  return scored.slice(0, topK);
}
