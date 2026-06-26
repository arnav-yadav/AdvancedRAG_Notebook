import { QdrantClient } from "@qdrant/js-client-rest";
import { randomUUID } from "crypto";
import { MODELS } from "./config";
import type { Chunk, RetrievedChunk } from "./types";

/**
 * Qdrant Cloud vector store.
 *
 * One collection per uploaded document (UUID-named) keeps documents isolated
 * and makes cleanup trivial. Cosine distance matches our normalized embedding
 * space.
 */

let client: QdrantClient | null = null;

function getClient(): QdrantClient {
  if (client) return client;
  const url = process.env.QDRANT_URL;
  const apiKey = process.env.QDRANT_API_KEY;
  if (!url) {
    throw new Error(
      "QDRANT_URL is not set. Add your Qdrant Cloud cluster URL to .env."
    );
  }
  client = new QdrantClient({ url, apiKey });
  return client;
}

/** Create a fresh collection and upsert the embedded chunks. */
export async function storeChunks(
  chunks: Chunk[],
  vectors: number[][]
): Promise<{ collectionId: string; chunkCount: number }> {
  const qdrant = getClient();
  const collectionId = `doc_${randomUUID().replace(/-/g, "")}`;

  await qdrant.createCollection(collectionId, {
    vectors: { size: MODELS.embeddingDim, distance: "Cosine" },
  });

  await qdrant.upsert(collectionId, {
    wait: true,
    points: chunks.map((chunk, i) => ({
      id: i,
      vector: vectors[i],
      payload: { text: chunk.text, ...chunk.metadata },
    })),
  });

  return { collectionId, chunkCount: chunks.length };
}

function payloadToChunk(payload: Record<string, unknown>, score: number): RetrievedChunk {
  return {
    text: String(payload.text ?? ""),
    score,
    metadata: {
      source: String(payload.source ?? "document"),
      chunkIndex: Number(payload.chunkIndex ?? 0),
      page: payload.page as number | undefined,
      rowStart: payload.rowStart as number | undefined,
      rowEnd: payload.rowEnd as number | undefined,
    },
  };
}

/**
 * Fetch ALL chunks in a collection (paginated scroll). Needed to build the
 * BM25 sparse index over the *entire* document — not just the chunks a vector
 * search already surfaced — so keyword search can recover what dense retrieval
 * missed. Metadata is preserved so BM25-only hits keep their citations.
 */
export async function getAllChunks(
  collectionId: string,
  cap = 2000
): Promise<RetrievedChunk[]> {
  const qdrant = getClient();
  const out: RetrievedChunk[] = [];
  let offset: string | number | undefined | null = undefined;

  while (out.length < cap) {
    const res = await qdrant.scroll(collectionId, {
      limit: 256,
      with_payload: true,
      with_vector: false,
      offset: offset ?? undefined,
    });
    for (const pt of res.points) {
      out.push(payloadToChunk((pt.payload ?? {}) as Record<string, unknown>, 0));
    }
    offset = res.next_page_offset as string | number | null;
    if (!offset) break;
  }
  return out;
}

/** Cosine-similarity search. Returns the top `limit` chunks for a query vector. */
export async function search(
  collectionId: string,
  queryVector: number[],
  limit: number
): Promise<RetrievedChunk[]> {
  const qdrant = getClient();
  const results = await qdrant.search(collectionId, {
    vector: queryVector,
    limit,
    with_payload: true,
  });

  return results.map((r) =>
    payloadToChunk((r.payload ?? {}) as Record<string, unknown>, r.score)
  );
}
