"use client";

import type { RetrievedChunk } from "@/lib/types";

/** Collapsible list of the chunks that actually fed the answer, with scores. */
export default function SourcesAccordion({ sources }: { sources: RetrievedChunk[] }) {
  if (sources.length === 0) return null;

  return (
    <div>
      <div className="muted" style={{ marginBottom: 6 }}>
        Sources ({sources.length})
      </div>
      {sources.map((s, i) => {
        const loc =
          s.metadata.page != null
            ? `~Page ${s.metadata.page}`
            : s.metadata.rowStart != null
              ? `rows ${s.metadata.rowStart}-${s.metadata.rowEnd}`
              : `chunk ${s.metadata.chunkIndex}`;
        const score = s.rerankScore ?? s.score;
        return (
          <details className="source" key={i}>
            <summary>
              <span>
                <strong>[{i + 1}]</strong> {s.metadata.source}{" "}
                <span className="faint">· {loc}</span>
                {s.relevant === false && (
                  <span className="faint"> · judged irrelevant</span>
                )}
              </span>
              <span className="score">{score.toFixed(3)}</span>
            </summary>
            <div className="body">{s.text}</div>
          </details>
        );
      })}
    </div>
  );
}
