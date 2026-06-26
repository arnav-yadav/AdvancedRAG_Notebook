import Groq from "groq-sdk";
import { getGemini } from "./gemini";
import { MODELS, LLM, llmProvider, type LlmTier } from "./config";

/**
 * LLM provider abstraction for the GENERATION roles only.
 *
 * Query translation, HyDE, the Corrective-RAG judge, and the final answer all
 * route through here. Embeddings do NOT — Groq has no embeddings endpoint, so
 * `embedder.ts` always talks to Gemini directly.
 *
 * Provider is chosen by `llmProvider()`: Groq when GROQ_API_KEY is set
 * (preferred — generous free-tier RPM), otherwise Gemini Flash as a fallback.
 * Either way the four call sites are provider-agnostic.
 */

let groqClient: Groq | null = null;
function getGroq(): Groq {
  if (groqClient) return groqClient;
  groqClient = new Groq({ apiKey: process.env.GROQ_API_KEY });
  return groqClient;
}

interface GenOptions {
  prompt: string;
  system?: string;
  temperature: number;
  maxTokens?: number;
  tier?: LlmTier;
  /** Ask the provider to return strict JSON (provider-native JSON mode). */
  json?: boolean;
}

function groqModel(tier: LlmTier): string {
  return tier === "quality" ? LLM.groq.quality : LLM.groq.fast;
}

/** Non-streaming completion → full text (or JSON string when `json` is set). */
export async function generateText(opts: GenOptions): Promise<string> {
  const { prompt, system, temperature, maxTokens, tier = "fast", json } = opts;

  if (llmProvider() === "groq") {
    const groq = getGroq();
    const res = await groq.chat.completions.create({
      model: groqModel(tier),
      temperature,
      max_tokens: maxTokens,
      response_format: json ? { type: "json_object" } : undefined,
      messages: [
        ...(system ? [{ role: "system" as const, content: system }] : []),
        { role: "user" as const, content: prompt },
      ],
    });
    return res.choices[0]?.message?.content ?? "";
  }

  // Gemini fallback.
  const model = getGemini().getGenerativeModel({
    model: MODELS.geminiGeneration,
    systemInstruction: system,
    generationConfig: {
      temperature,
      maxOutputTokens: maxTokens,
      responseMimeType: json ? "application/json" : undefined,
    },
  });
  const res = await model.generateContent(prompt);
  return res.response.text();
}

/** Streaming completion → yields text deltas as they arrive. */
export async function* generateStream(opts: GenOptions): AsyncGenerator<string> {
  const { prompt, system, temperature, maxTokens, tier = "quality" } = opts;

  if (llmProvider() === "groq") {
    const groq = getGroq();
    const stream = await groq.chat.completions.create({
      model: groqModel(tier),
      temperature,
      max_tokens: maxTokens,
      stream: true,
      messages: [
        ...(system ? [{ role: "system" as const, content: system }] : []),
        { role: "user" as const, content: prompt },
      ],
    });
    for await (const chunk of stream) {
      const delta = chunk.choices[0]?.delta?.content;
      if (delta) yield delta;
    }
    return;
  }

  // Gemini fallback.
  const model = getGemini().getGenerativeModel({
    model: MODELS.geminiGeneration,
    systemInstruction: system,
    generationConfig: { temperature, maxOutputTokens: maxTokens },
  });
  const result = await model.generateContentStream(prompt);
  for await (const chunk of result.stream) {
    const text = chunk.text();
    if (text) yield text;
  }
}
