"use client";

import type { TraceEvent } from "@/lib/types";

/**
 * Live, timed view of the query pipeline. This is the teaching centerpiece:
 * each advanced stage shows whether it ran, was skipped, and how long it took,
 * plus a one-line summary of what it did.
 */
export default function PipelineTrace({ events }: { events: TraceEvent[] }) {
  if (events.length === 0) return null;

  // Collapse duplicate stages (running → done) into their latest state.
  const byStage = new Map<string, TraceEvent>();
  for (const e of events) byStage.set(e.stage, e);
  const rows = Array.from(byStage.values());

  const total = rows.reduce((sum, r) => sum + (r.ms ?? 0), 0);

  return (
    <div>
      <div
        className="muted"
        style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}
      >
        <span>Pipeline trace</span>
        <span className="faint" style={{ fontFamily: "var(--mono)" }}>
          {total} ms total
        </span>
      </div>
      <div className="trace">
        {rows.map((r) => {
          const icon =
            r.status === "done" ? "done" : r.status === "skipped" ? "skip" : "run";
          const glyph =
            r.status === "done" ? "✓" : r.status === "skipped" ? "–" : "•";
          return (
            <div key={r.stage}>
              <div className="trace-row">
                <span className={`stage-icon ${icon}`}>{glyph}</span>
                <span
                  className="stage"
                  style={{
                    opacity: r.status === "skipped" ? 0.5 : 1,
                    textDecoration: r.status === "skipped" ? "line-through" : "none",
                  }}
                >
                  {r.stage}
                </span>
                <span className="ms">
                  {r.status === "running" ? "…" : r.ms != null ? `${r.ms} ms` : ""}
                </span>
                {r.detail && <span className="detail">{r.detail}</span>}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
