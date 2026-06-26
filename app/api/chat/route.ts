import { NextRequest } from "next/server";
import { DEFAULT_TOGGLES } from "@/lib/config";
import type { PipelineToggles } from "@/lib/config";
import type { ChatStreamEvent, TraceEvent } from "@/lib/types";
import { runRetrievalPipeline } from "@/lib/orchestrator";
import { generateAnswer } from "@/lib/generator";

export const runtime = "nodejs";
export const maxDuration = 120;

/**
 * QUERY PIPELINE (streaming).
 *
 * Streams newline-delimited JSON events to the client:
 *   - trace:   per-stage progress + timing (drives the live pipeline trace)
 *   - sources: the final retrieved/re-ranked/graded chunks
 *   - token:   streamed answer text
 *   - done / error
 */
export async function POST(req: NextRequest) {
  const body = await req.json().catch(() => ({}));
  const question: string = (body.question ?? "").toString().trim();
  const collectionId: string = (body.collectionId ?? "").toString();
  const toggles: PipelineToggles = { ...DEFAULT_TOGGLES, ...(body.toggles ?? {}) };

  const encoder = new TextEncoder();

  const stream = new ReadableStream({
    async start(controller) {
      const send = (event: ChatStreamEvent) =>
        controller.enqueue(encoder.encode(JSON.stringify(event) + "\n"));

      try {
        if (!question) throw new Error("Question is empty.");
        if (!collectionId) throw new Error("No document uploaded yet.");

        const emit = (event: TraceEvent) => send({ type: "trace", event });

        // Run the (toggled, timed) retrieval pipeline.
        const { chunks, enoughEvidence } = await runRetrievalPipeline(
          question,
          collectionId,
          toggles,
          emit
        );

        send({ type: "sources", sources: chunks });

        // Stream the grounded answer.
        emit({ stage: "Generate", status: "running" });
        const genStart = Date.now();
        for await (const token of generateAnswer(question, chunks, enoughEvidence)) {
          send({ type: "token", text: token });
        }
        emit({
          stage: "Generate",
          status: "done",
          ms: Date.now() - genStart,
          detail: enoughEvidence
            ? "Streamed a grounded answer from the retrieved context."
            : "No relevant context — returned an honest 'not found' answer.",
        });

        send({ type: "done" });
      } catch (err) {
        const message = err instanceof Error ? err.message : "Something went wrong.";
        send({ type: "error", message });
      } finally {
        controller.close();
      }
    },
  });

  return new Response(stream, {
    headers: {
      "Content-Type": "application/x-ndjson; charset=utf-8",
      "Cache-Control": "no-cache, no-transform",
      Connection: "keep-alive",
    },
  });
}
