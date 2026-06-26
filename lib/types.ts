/** Shared types across the ingestion and query pipelines. */

/** A chunk of a document, ready to embed and store. */
export interface Chunk {
  text: string;
  metadata: {
    source: string; // original filename
    chunkIndex: number;
    // PDFs: approximate page. CSVs: row range. Plain text: undefined.
    page?: number;
    rowStart?: number;
    rowEnd?: number;
  };
}

/** A chunk returned from retrieval, carrying its relevance score. */
export interface RetrievedChunk extends Chunk {
  score: number; // cosine similarity (retrieval) or rerank score after re-ranking
  rerankScore?: number; // cross-encoder score, if re-ranking ran
  rrfScore?: number; // Reciprocal Rank Fusion score, if hybrid/multi-query fusion ran
  // Corrective-RAG verdict, if the judge ran.
  relevant?: boolean;
}

/** One stage of the query pipeline, surfaced to the UI trace panel. */
export interface TraceEvent {
  stage: string; // e.g. "Query Translation"
  status: "running" | "done" | "skipped";
  ms?: number; // wall-clock duration
  detail?: string; // human-readable summary of what happened
}

/** Server-Sent-Event payloads streamed from /api/chat to the client. */
export type ChatStreamEvent =
  | { type: "trace"; event: TraceEvent }
  | { type: "sources"; sources: RetrievedChunk[] }
  | { type: "token"; text: string }
  | { type: "done" }
  | { type: "error"; message: string };
