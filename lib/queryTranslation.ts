import { generateText } from "./llm";
import { GENERATION, RETRIEVAL } from "./config";

/**
 * QUERY TRANSLATION — using a small/cheap LLM (the fast tier: gpt-oss-20b on
 * Groq, or Gemini Flash when no Groq key is set; it plays the "SLM"
 * role) to reshape the raw user question into better retrieval queries.
 *
 * Three sub-techniques, all in one cheap call:
 *   - Rewrite:   clean up the conversational query into a keyword-rich search
 *                query (resolve "it"/"that", drop chit-chat).
 *   - Sub-query: decompose a multi-part question into independent sub-questions
 *                so each can retrieve its own evidence.
 *   - Multi-query: generate paraphrases to widen recall — different phrasings
 *                surface different chunks.
 *
 * Why bother? The user's literal phrasing is often a poor match for how the
 * answer is written in the document. Translating the query first is one of the
 * cheapest, highest-leverage RAG upgrades.
 */

export interface TranslatedQuery {
  rewritten: string;
  subQueries: string[];
  /** All distinct search strings to retrieve against (rewritten + sub + paraphrases). */
  searchQueries: string[];
}

function extractJson(raw: string): unknown {
  // Gemini sometimes wraps JSON in ```json fences. Strip and parse defensively.
  const cleaned = raw
    .replace(/```json/gi, "")
    .replace(/```/g, "")
    .trim();
  const start = cleaned.indexOf("{");
  const end = cleaned.lastIndexOf("}");
  if (start === -1 || end === -1) throw new Error("no json object found");
  return JSON.parse(cleaned.slice(start, end + 1));
}

export async function translateQuery(
  question: string
): Promise<TranslatedQuery> {
  const prompt = `You are a query-optimization assistant for a document retrieval system.
Given a user's question, produce search queries that will retrieve the most relevant passages.

Return STRICT JSON with this shape:
{
  "rewritten": "a single, cleaned, keyword-rich version of the question",
  "subQueries": ["if the question has multiple distinct parts, one focused sub-question each; otherwise an empty array"],
  "paraphrases": ["${RETRIEVAL.multiQueryCount} alternative phrasings of the question that might match differently-worded passages"]
}

User question: "${question}"`;

  try {
    // "SLM" role: cheap/fast tier is plenty for query rewriting.
    const raw = await generateText({
      prompt,
      temperature: GENERATION.rewriteTemperature,
      tier: "fast",
      json: true,
    });
    const parsed = extractJson(raw) as {
      rewritten?: string;
      subQueries?: string[];
      paraphrases?: string[];
    };

    const rewritten = parsed.rewritten?.trim() || question;
    const subQueries = (parsed.subQueries ?? []).filter(Boolean);
    const paraphrases = (parsed.paraphrases ?? []).filter(Boolean);

    // Dedupe while preserving order; always include the original as a safety net.
    const searchQueries = Array.from(
      new Set([rewritten, ...subQueries, ...paraphrases, question].map((s) => s.trim()))
    ).filter(Boolean);

    return { rewritten, subQueries, searchQueries };
  } catch (err) {
    console.warn("[queryTranslation] failed, using the raw question:", String(err).slice(0, 160));
    // If translation fails, degrade gracefully to the raw question.
    return { rewritten: question, subQueries: [], searchQueries: [question] };
  }
}
