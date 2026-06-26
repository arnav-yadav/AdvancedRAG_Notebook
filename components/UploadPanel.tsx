"use client";

import { useRef, useState } from "react";

export interface UploadedDoc {
  collectionId: string;
  chunkCount: number;
  filename: string;
  kind: string;
}

const STEPS = ["Parsing", "Chunking", "Embedding", "Indexing"] as const;

export default function UploadPanel({
  onUploaded,
  doc,
}: {
  onUploaded: (doc: UploadedDoc) => void;
  doc: UploadedDoc | null;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [drag, setDrag] = useState(false);
  const [stepIdx, setStepIdx] = useState(-1);
  const inputRef = useRef<HTMLInputElement>(null);

  async function handleFile(file: File) {
    setError(null);
    setBusy(true);
    setStepIdx(0);

    // The server does parse→chunk→embed→store in one call; we animate the
    // stepper optimistically so the user sees progress.
    const ticker = setInterval(
      () => setStepIdx((i) => Math.min(i + 1, STEPS.length - 1)),
      700
    );

    try {
      const form = new FormData();
      form.append("file", file);
      const res = await fetch("/api/upload", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error ?? "Upload failed.");
      clearInterval(ticker);
      setStepIdx(STEPS.length);
      onUploaded(data as UploadedDoc);
    } catch (e) {
      clearInterval(ticker);
      setStepIdx(-1);
      setError(e instanceof Error ? e.message : "Upload failed.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="panel">
      <h2>
        <span className="dot" /> Document
      </h2>

      {doc ? (
        <div>
          <p className="muted" style={{ marginTop: 0 }}>
            Indexed and ready to query.
          </p>
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <div style={{ fontSize: 14, fontWeight: 600 }}>{doc.filename}</div>
            <div className="faint" style={{ fontSize: 12.5 }}>
              <span className="badge">{doc.kind.toUpperCase()}</span>{" "}
              {doc.chunkCount} chunks · collection{" "}
              <code style={{ fontSize: 11 }}>{doc.collectionId.slice(0, 14)}…</code>
            </div>
          </div>
          <button
            className="btn"
            style={{ marginTop: 16, width: "100%" }}
            onClick={() => inputRef.current?.click()}
            disabled={busy}
          >
            Replace document
          </button>
        </div>
      ) : (
        <div
          className={`dropzone ${drag ? "drag" : ""}`}
          onClick={() => inputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setDrag(true);
          }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDrag(false);
            const f = e.dataTransfer.files?.[0];
            if (f) handleFile(f);
          }}
        >
          {busy ? (
            <span>Processing…</span>
          ) : (
            <>
              <div style={{ fontWeight: 600, color: "var(--text)" }}>
                Drop a PDF, TXT, or CSV
              </div>
              <div style={{ fontSize: 12.5, marginTop: 4 }}>or click to browse</div>
            </>
          )}
        </div>
      )}

      <input
        ref={inputRef}
        type="file"
        accept=".pdf,.txt,.csv"
        hidden
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) handleFile(f);
          e.target.value = "";
        }}
      />

      {busy && (
        <div className="stepper">
          {STEPS.map((s, i) => (
            <div
              key={s}
              className="step"
              data-state={stepIdx > i ? "done" : stepIdx === i ? "active" : ""}
            >
              {stepIdx === i ? (
                <span className="spinner" />
              ) : stepIdx > i ? (
                <span>✓</span>
              ) : (
                <span>○</span>
              )}
              {s}
            </div>
          ))}
        </div>
      )}

      {error && (
        <p style={{ color: "var(--danger)", fontSize: 13, marginBottom: 0 }}>{error}</p>
      )}
    </div>
  );
}
