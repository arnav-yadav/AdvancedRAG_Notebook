import { generateStream } from "./llm";
import { GENERATION } from "./config";
import type { RetrievedChunk } from "./types";

/**
 * GROUNDED GENERATION.
 *
 * The system prompt enforces grounding: answer ONLY from the provided context,
 * cite sources, and refuse honestly when the answer isn't present. temperature
 * 0.1 keeps the model faithful rather than creative.
 */

export const SYSTEM_PROMPT = `You are a precise document assistant. Your ONLY job is to answer questions based on the document excerpts provided to you below as context.

Rules:
1. ONLY use information from the provided context.
2. Answer every part of the question that the context DOES support. For a multi-part or comparison question where the context covers only some parts, answer the parts you can and explicitly note which part is not covered (e.g. "The document covers X but doesn't discuss Y."). Partial grounded answers are encouraged — do not refuse the whole question just because one part is missing.
3. ONLY if the context supports NONE of the question, reply with exactly: "I couldn't find information about that in the uploaded document."
4. Cite which passage(s) your answer comes from using their [number].
5. Be concise but complete.
6. Never make up facts not present in the context.`;

const REFUSAL = "I couldn't find information about that in the uploaded document.";

function buildContext(chunks: RetrievedChunk[]): string {
  return chunks
    .map((c, i) => {
      const loc =
        c.metadata.page != null
          ? `~Page ${c.metadata.page}`
          : c.metadata.rowStart != null
            ? `rows ${c.metadata.rowStart}-${c.metadata.rowEnd}`
            : "";
      return `[${i + 1}] Source: ${c.metadata.source}${loc ? ` | ${loc}` : ""}\n"${c.text}"`;
    })
    .join("\n\n");
}

/**
 * Stream a grounded answer token-by-token. If `enoughEvidence` is false
 * (Corrective RAG found no relevant context), short-circuit to an honest
 * refusal instead of asking the model to answer from nothing.
 */
export async function* generateAnswer(
  question: string,
  chunks: RetrievedChunk[],
  enoughEvidence: boolean
): AsyncGenerator<string> {
  if (!enoughEvidence || chunks.length === 0) {
    yield REFUSAL;
    return;
  }

  const prompt = `--- DOCUMENT CONTEXT ---
${buildContext(chunks)}
--- END CONTEXT ---

Question: ${question}`;

  // Quality tier: the final grounded answer is the user-facing output.
  yield* generateStream({
    prompt,
    system: SYSTEM_PROMPT,
    temperature: GENERATION.temperature,
    tier: "quality",
  });
}
