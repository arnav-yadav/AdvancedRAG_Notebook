import { generateText } from "./llm";
import { GENERATION } from "./config";

/**
 * HyDE — Hypothetical Document Embeddings.
 *
 * The insight: a question and its answer are written very differently, so a
 * question vector is often a mediocre match for the answer passage. Instead,
 * we ask the LLM to HALLUCINATE a plausible answer (a "hypothetical document"),
 * then embed THAT and search with it. The fake answer is phrased like the real
 * passage, so it lands much closer in embedding space.
 *
 * The hypothetical doc is never shown to the user and never used for
 * generation — it exists purely as a better retrieval probe. Even when its
 * facts are wrong, its *shape* and *vocabulary* steer retrieval to the right
 * neighborhood of the vector space.
 */

export async function generateHypotheticalDocument(
  question: string
): Promise<string> {
  const prompt = `Write a short, factual passage (2-4 sentences) that directly answers the question below, as if it were an excerpt from a reference document. Do not hedge, do not say "I don't know" — write a confident, document-style answer even if you must guess. This passage is used only to improve search; accuracy is not required, plausible phrasing is.

Question: ${question}

Passage:`;

  try {
    // "SLM" role: cheap/fast tier; the doc is only a search probe.
    const text = (
      await generateText({
        prompt,
        temperature: GENERATION.rewriteTemperature,
        maxTokens: 220,
        tier: "fast",
      })
    ).trim();
    return text || question;
  } catch (err) {
    console.warn("[hyde] failed, using the raw question:", String(err).slice(0, 160));
    return question; // degrade to the raw question if generation fails
  }
}
