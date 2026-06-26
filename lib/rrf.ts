import type { RetrievedChunk } from "./types";

/**
 * RECIPROCAL RANK FUSION (RRF).
 *
 * We retrieve several ranked lists — one per query variant (multi-query), and
 * when hybrid search is on, also a BM25 list per variant. They need to be
 * merged into a single ranking. Naively concatenating and sorting by raw score
 * is wrong: a cosine similarity (~0.8) and a BM25 score (~7.0) aren't on the
 * same scale, and even two cosine lists from different queries aren't directly
 * comparable.
 *
 * RRF sidesteps this by ignoring the scores entirely and fusing on *rank*:
 *   rrf(chunk) = Σ over lists  1 / (k + rank_in_that_list)
 * with the standard k=60. A chunk that ranks high across many lists wins.
 * Robust, score-scale-agnostic, and the de-facto standard for hybrid fusion.
 */

const K = 60;

function key(c: RetrievedChunk): string {
  return `${c.metadata.source}#${c.metadata.chunkIndex}`;
}

export function fuseRRF(
  lists: RetrievedChunk[][],
  limit: number
): RetrievedChunk[] {
  const acc = new Map<string, { chunk: RetrievedChunk; rrf: number }>();

  for (const list of lists) {
    list.forEach((chunk, rank) => {
      const id = key(chunk);
      const contribution = 1 / (K + rank);
      const existing = acc.get(id);
      if (existing) {
        existing.rrf += contribution;
        // Keep the best raw similarity score we've seen for display purposes.
        if (chunk.score > existing.chunk.score) existing.chunk = chunk;
      } else {
        acc.set(id, { chunk: { ...chunk }, rrf: contribution });
      }
    });
  }

  return Array.from(acc.values())
    .sort((a, b) => b.rrf - a.rrf)
    .slice(0, limit)
    .map(({ chunk, rrf }) => ({ ...chunk, rrfScore: rrf }));
}
