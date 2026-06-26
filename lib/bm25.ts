/**
 * Okapi BM25 — sparse (keyword) retrieval, implemented natively.
 *
 * Why add this on top of vector search? Dense embeddings capture *meaning* but
 * are weak on exact, rare tokens — names, IDs, acronyms, error codes, version
 * numbers. Those are precisely the terms a keyword scorer like BM25 nails. So
 * we run BM25 in parallel with the vector search and fuse the two rankings
 * (see `rrf.ts`). This is the "sparse" half of hybrid retrieval.
 *
 * BM25 ranks a document d for query q as:
 *   score(d,q) = Σ_t  idf(t) · ( f(t,d)·(k1+1) ) / ( f(t,d) + k1·(1 - b + b·|d|/avgdl) )
 * where f(t,d) is term frequency, |d| the doc length, avgdl the average, and
 * idf(t) the inverse document frequency. k1/b are the standard knobs.
 */

const K1 = 1.5;
const B = 0.75;

function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter(Boolean);
}

export class BM25 {
  private docs: string[][];
  private docLen: number[];
  private avgdl: number;
  private idf: Map<string, number>;

  constructor(corpus: string[]) {
    this.docs = corpus.map(tokenize);
    this.docLen = this.docs.map((d) => d.length);
    const N = this.docs.length || 1;
    this.avgdl = this.docLen.reduce((a, b) => a + b, 0) / N;

    // Document frequency per term, then idf.
    const df = new Map<string, number>();
    for (const doc of this.docs) {
      for (const term of new Set(doc)) {
        df.set(term, (df.get(term) ?? 0) + 1);
      }
    }
    this.idf = new Map();
    for (const [term, freq] of df) {
      // The classic BM25 idf with the +1 guard so it never goes negative.
      this.idf.set(term, Math.log(1 + (N - freq + 0.5) / (freq + 0.5)));
    }
  }

  /** Raw BM25 score of every document for the query. */
  scoreAll(query: string): number[] {
    const qTerms = tokenize(query);
    return this.docs.map((doc, i) => {
      // Term frequencies for this doc.
      const tf = new Map<string, number>();
      for (const t of doc) tf.set(t, (tf.get(t) ?? 0) + 1);

      let score = 0;
      const norm = K1 * (1 - B + (B * this.docLen[i]) / (this.avgdl || 1));
      for (const t of qTerms) {
        const f = tf.get(t);
        if (!f) continue;
        const idf = this.idf.get(t) ?? 0;
        score += idf * ((f * (K1 + 1)) / (f + norm));
      }
      return score;
    });
  }

  /** Top-`n` document indices (with score > 0) ranked by BM25. */
  topK(query: string, n: number): { index: number; score: number }[] {
    return this.scoreAll(query)
      .map((score, index) => ({ index, score }))
      .filter((x) => x.score > 0)
      .sort((a, b) => b.score - a.score)
      .slice(0, n);
  }
}
