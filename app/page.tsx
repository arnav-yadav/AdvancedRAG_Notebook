"use client";

import { useState, useRef, useEffect } from "react";
import UploadPanel, { type UploadedDoc } from "@/components/UploadPanel";
import PipelineTrace from "@/components/PipelineTrace";
import SourcesAccordion from "@/components/SourcesAccordion";
import { DEFAULT_TOGGLES, type PipelineToggles } from "@/lib/config";
import type { ChatStreamEvent, TraceEvent, RetrievedChunk } from "@/lib/types";

interface Message {
  role: "user" | "ai";
  text: string;
}

const TOGGLE_META: { key: keyof PipelineToggles; label: string }[] = [
  { key: "queryTranslation", label: "Query Translation" },
  { key: "hyde", label: "HyDE" },
  { key: "hybrid", label: "Hybrid Retrieval (BM25 + RRF)" },
  { key: "reranking", label: "Cross-Encoder Re-rank" },
  { key: "correctiveRag", label: "Corrective RAG" },
];

export default function Home() {
  const [doc, setDoc] = useState<UploadedDoc | null>(null);
  const [toggles, setToggles] = useState<PipelineToggles>(DEFAULT_TOGGLES);
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [trace, setTrace] = useState<TraceEvent[]>([]);
  const [sources, setSources] = useState<RetrievedChunk[]>([]);
  const [busy, setBusy] = useState(false);
  const streamRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    streamRef.current?.scrollTo({ top: streamRef.current.scrollHeight });
  }, [messages, trace]);

  async function ask() {
    const q = question.trim();
    if (!q || !doc || busy) return;

    setBusy(true);
    setQuestion("");
    setTrace([]);
    setSources([]);
    setMessages((m) => [...m, { role: "user", text: q }, { role: "ai", text: "" }]);

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q, collectionId: doc.collectionId, toggles }),
      });
      if (!res.body) throw new Error("No response stream.");

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() ?? "";

        for (const line of lines) {
          if (!line.trim()) continue;
          const evt = JSON.parse(line) as ChatStreamEvent;
          handleEvent(evt);
        }
      }
    } catch (e) {
      const msg = e instanceof Error ? e.message : "Request failed.";
      appendToLastAi(`\n\n⚠️ ${msg}`);
    } finally {
      setBusy(false);
    }
  }

  function handleEvent(evt: ChatStreamEvent) {
    switch (evt.type) {
      case "trace":
        setTrace((t) => [...t, evt.event]);
        break;
      case "sources":
        setSources(evt.sources);
        break;
      case "token":
        appendToLastAi(evt.text);
        break;
      case "error":
        appendToLastAi(`⚠️ ${evt.message}`);
        break;
      case "done":
        break;
    }
  }

  function appendToLastAi(text: string) {
    setMessages((m) => {
      const copy = [...m];
      for (let i = copy.length - 1; i >= 0; i--) {
        if (copy[i].role === "ai") {
          copy[i] = { ...copy[i], text: copy[i].text + text };
          break;
        }
      }
      return copy;
    });
  }

  const activeCount = Object.values(toggles).filter(Boolean).length;

  return (
    <main className="app-shell">
      <div className="masthead">
        <h1>RetrievAI Advanced</h1>
        <span className="badge">instrumented RAG</span>
      </div>
      <p className="tagline">
        Upload a document and watch an advanced retrieval pipeline answer your
        questions — query translation, HyDE, hybrid (BM25 + RRF) retrieval,
        cross-encoder re-ranking, and Corrective RAG. Toggle any technique on or
        off and see latency and answer quality change in the live trace below.
      </p>

      <div className="grid">
        {/* Left column */}
        <div style={{ display: "flex", flexDirection: "column", gap: 22 }}>
          <UploadPanel doc={doc} onUploaded={setDoc} />

          <div className="panel">
            <h2>
              <span className="dot" /> Pipeline ({activeCount}/5)
            </h2>
            <p className="muted" style={{ marginTop: 0 }}>
              Each toggle is one Advanced RAG technique. Turn them off to compare
              against a basic <code>retrieve → generate</code> baseline.
            </p>
            <div className="toggles" style={{ flexDirection: "column", alignItems: "stretch" }}>
              {TOGGLE_META.map(({ key, label }) => (
                <button
                  key={key}
                  className="chip"
                  data-on={toggles[key]}
                  style={{ justifyContent: "space-between" }}
                  onClick={() => setToggles((t) => ({ ...t, [key]: !t[key] }))}
                  disabled={busy}
                >
                  {label}
                  <span className="tick" />
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Right column */}
        <div className="panel">
          <h2>
            <span className="dot" /> Chat
          </h2>

          <div className="chat-stream" ref={streamRef} style={{ maxHeight: 340, overflowY: "auto" }}>
            {messages.length === 0 && (
              <p className="faint" style={{ fontSize: 14 }}>
                {doc
                  ? "Ask anything about your document."
                  : "Upload a document to begin."}
              </p>
            )}
            {messages.map((m, i) => (
              <div
                key={i}
                className={`bubble ${m.role}`}
                style={m.text === "" ? { opacity: 0.5 } : undefined}
              >
                {m.text || (busy ? "…" : "")}
              </div>
            ))}
          </div>

          {trace.length > 0 && <PipelineTrace events={trace} />}
          {sources.length > 0 && <SourcesAccordion sources={sources} />}

          <div style={{ display: "flex", gap: 10, marginTop: 14 }}>
            <textarea
              rows={1}
              placeholder={doc ? "Ask a question…" : "Upload a document first"}
              value={question}
              disabled={!doc || busy}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  ask();
                }
              }}
            />
            <button className="btn" onClick={ask} disabled={!doc || busy || !question.trim()}>
              {busy ? "…" : "Ask"}
            </button>
          </div>
        </div>
      </div>
    </main>
  );
}
