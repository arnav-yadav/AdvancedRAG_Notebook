import { NextRequest, NextResponse } from "next/server";
import { chunkDocument } from "@/lib/chunker";
import { embedDocuments } from "@/lib/embedder";
import { storeChunks } from "@/lib/vectorStore";

export const runtime = "nodejs";
export const maxDuration = 60;

/**
 * INGESTION PIPELINE
 *   parse → chunk → embed → store
 *
 * Returns { collectionId, chunkCount } which the client passes back on every
 * subsequent /api/chat request.
 */
export async function POST(req: NextRequest) {
  try {
    const form = await req.formData();
    const file = form.get("file");
    if (!(file instanceof File)) {
      return NextResponse.json({ error: "No file uploaded." }, { status: 400 });
    }

    const name = file.name;
    const lower = name.toLowerCase();
    const buffer = Buffer.from(await file.arrayBuffer());

    // ── Parse ──────────────────────────────────────────────────────────────
    let text: string;
    let kind: "pdf" | "txt" | "csv";

    if (lower.endsWith(".pdf")) {
      kind = "pdf";
      // pdf-parse is CommonJS; import the implementation directly to avoid its
      // debug-harness index that reads a sample file at import time.
      const pdfParse = (await import("pdf-parse/lib/pdf-parse.js")).default;
      const parsed = await pdfParse(buffer);
      text = parsed.text;
    } else if (lower.endsWith(".csv")) {
      kind = "csv";
      text = buffer.toString("utf-8");
    } else if (lower.endsWith(".txt")) {
      kind = "txt";
      text = buffer.toString("utf-8");
    } else {
      return NextResponse.json(
        { error: "Unsupported file type. Upload a PDF, TXT, or CSV." },
        { status: 400 }
      );
    }

    if (!text.trim()) {
      return NextResponse.json(
        { error: "Could not extract any text from the file." },
        { status: 422 }
      );
    }

    // ── Chunk → Embed → Store ────────────────────────────────────────────────
    const chunks = await chunkDocument(text, name, kind);
    if (chunks.length === 0) {
      return NextResponse.json(
        { error: "Document produced no chunks." },
        { status: 422 }
      );
    }

    const vectors = await embedDocuments(chunks.map((c) => c.text));
    const { collectionId, chunkCount } = await storeChunks(chunks, vectors);

    return NextResponse.json({ collectionId, chunkCount, filename: name, kind });
  } catch (err) {
    const message = err instanceof Error ? err.message : "Upload failed.";
    return NextResponse.json({ error: message }, { status: 500 });
  }
}
