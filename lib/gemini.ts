import { GoogleGenerativeAI } from "@google/generative-ai";

/**
 * Single shared Google Generative AI client. Throws early with a clear message
 * if the key is missing, rather than failing deep inside a request.
 */
let client: GoogleGenerativeAI | null = null;

export function getGemini(): GoogleGenerativeAI {
  if (client) return client;
  const key = process.env.GOOGLE_API_KEY;
  if (!key) {
    throw new Error(
      "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your Google AI Studio key."
    );
  }
  client = new GoogleGenerativeAI(key);
  return client;
}
