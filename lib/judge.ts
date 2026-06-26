import { generateText } from "./llm";
import type { RetrievedChunk } from "./types";

/**
 * CORRECTIVE RAG (CRAG) via an LLM JUDGE.
 *
 * Retrieval can return chunks that are top-ranked yet still irrelevant — the
 * vector store always returns *something*. Naively stuffing those into the
 * prompt invites hallucination ("answer from this context" + irrelevant
 * context = made-up answer).
 *
 * Corrective RAG inserts a grading step: a cheap LLM judges each retrieved
 * chunk for actual relevance to the question. We then:
 *   - keep only the chunks judged relevant, and
 *   - if too few survive, signal the caller to take a corrective action
 *     (rewrite the query and re-retrieve, or honestly answer "not in the
 *     document") instead of fabricating.
 *
 * This is the "LLM judge" concept applied to retrieval quality.
 */

export interface JudgeResult {
  graded: RetrievedChunk[]; // every candidate, annotated with `relevant`
  relevant: RetrievedChunk[]; // the subset judged relevant
  enoughEvidence: boolean; // did we clear the minimum-relevant threshold?
}

function extractJson(raw: string): unknown {
  const cleaned = raw.replace(/```json/gi, "").replace(/```/g, "").trim();
  const start = cleaned.indexOf("{");
  const end = cleaned.lastIndexOf("}");
  if (start === -1 || end === -1) throw new Error("no json");
  return JSON.parse(cleaned.slice(start, end + 1));
}

export async function gradeChunks(
  question: string,
  chunks: RetrievedChunk[],
  minRelevant: number
): Promise<JudgeResult> {
  if (chunks.length === 0) {
    return { graded: [], relevant: [], enoughEvidence: false };
  }

  const numbered = chunks
    .map((c, i) => `[${i}] ${c.text.slice(0, 600)}`)
    .join("\n\n");

  const prompt = `You are a strict relevance grader for a retrieval system.
For each numbered passage, decide whether it contains information that helps answer the question. Be strict: a passage that merely shares a keyword but does not actually answer the question is NOT relevant.

Question: "${question}"

Passages:
${numbered}

Return STRICT JSON: { "verdicts": [ { "index": 0, "relevant": true|false } ] } — one verdict per passage.`;

  try {
    // Quality tier + temp 0: grading relevance is accuracy-sensitive.
    const raw = await generateText({
      prompt,
      temperature: 0,
      tier: "quality",
      json: true,
    });
    const parsed = extractJson(raw) as {
      verdicts?: { index: number; relevant: boolean }[];
    };
    const verdictMap = new Map(
      (parsed.verdicts ?? []).map((v) => [v.index, !!v.relevant])
    );

    const graded = chunks.map((c, i) => ({
      ...c,
      relevant: verdictMap.get(i) ?? false,
    }));
    const relevant = graded.filter((c) => c.relevant);

    return {
      graded,
      relevant,
      enoughEvidence: relevant.length >= minRelevant,
    };
  } catch {
    // If grading fails, don't block the answer — treat all as relevant.
    const graded = chunks.map((c) => ({ ...c, relevant: true }));
    return { graded, relevant: graded, enoughEvidence: true };
  }
}
