import { getGemini } from "./gemini";
import { MODELS } from "./config";
import { TaskType } from "@google/generative-ai";

/**
 * Embeddings via gemini-embedding-001.
 *
 * The SAME model embeds both documents (at ingestion) and queries (at search
 * time) — cosine similarity is only meaningful when both vectors live in the
 * identical semantic space. We use Gemini's task-type hint so the model knows
 * whether it is embedding a stored document or a search query.
 *
 * NOTE: gemini-embedding-001 defaults to 3072 dimensions. We pin it to
 * `MODELS.embeddingDim` (768) via `outputDimensionality` so the vectors match
 * the Qdrant collection we create at that size. Both documents and queries go
 * through this one function, so they always share the same dimensionality.
 */

const BATCH_SIZE = 20;

async function embed(texts: string[], taskType: TaskType): Promise<number[][]> {
  const model = getGemini().getGenerativeModel({ model: MODELS.embedding });
  const out: number[][] = [];

  // Batch to stay within rate limits and avoid one giant request.
  for (let i = 0; i < texts.length; i += BATCH_SIZE) {
    const batch = texts.slice(i, i + BATCH_SIZE);
    const res = await model.batchEmbedContents({
      requests: batch.map((text) => ({
        content: { role: "user", parts: [{ text }] },
        taskType,
        outputDimensionality: MODELS.embeddingDim,
      })),
    });
    out.push(...res.embeddings.map((e) => e.values));
  }

  return out;
}

/** Embed document chunks for storage. */
export function embedDocuments(texts: string[]): Promise<number[][]> {
  return embed(texts, TaskType.RETRIEVAL_DOCUMENT);
}

/** Embed a single query (or HyDE doc) for search. */
export async function embedQuery(text: string): Promise<number[]> {
  const [vec] = await embed([text], TaskType.RETRIEVAL_QUERY);
  return vec;
}
