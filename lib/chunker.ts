import { parse } from "csv-parse/sync";
import { CHUNKING } from "./config";
import type { Chunk } from "./types";

/**
 * Recursive character text splitting (the LangChain algorithm, implemented
 * natively to avoid a heavy dependency).
 *
 * Tries each separator in priority order. For a piece still larger than
 * `chunkSize`, it recurses with the next-finer separator — so splits land on
 * the cleanest available boundary (paragraph → line → sentence → word → char)
 * and avoid cutting words in half. Adjacent pieces are then merged back up to
 * `chunkSize`, carrying `chunkOverlap` characters across each seam so context
 * is never orphaned between chunks.
 */
function splitRecursively(
  text: string,
  separators: string[],
  chunkSize: number
): string[] {
  const sep = separators.find((s) => s !== "" && text.includes(s)) ?? "";
  const pieces = sep === "" ? text.split("") : text.split(sep);
  const rest = separators.slice(separators.indexOf(sep) + 1);

  const out: string[] = [];
  for (const piece of pieces) {
    const withSep = sep === "" ? piece : piece + sep;
    if (withSep.length <= chunkSize) {
      out.push(withSep);
    } else if (rest.length > 0) {
      out.push(...splitRecursively(piece, rest, chunkSize));
    } else {
      out.push(withSep);
    }
  }
  return out;
}

function mergeWithOverlap(
  pieces: string[],
  chunkSize: number,
  overlap: number
): string[] {
  const chunks: string[] = [];
  let current = "";
  for (const piece of pieces) {
    if (current.length + piece.length > chunkSize && current.length > 0) {
      chunks.push(current.trim());
      // Carry the last `overlap` characters into the next chunk.
      current = current.slice(Math.max(0, current.length - overlap));
    }
    current += piece;
  }
  if (current.trim()) chunks.push(current.trim());
  return chunks.filter(Boolean);
}

function recursiveSplit(text: string): string[] {
  const pieces = splitRecursively(text, [...CHUNKING.separators], CHUNKING.chunkSize);
  return mergeWithOverlap(pieces, CHUNKING.chunkSize, CHUNKING.chunkOverlap);
}

/**
 * Document chunking strategies.
 *
 * Two strategies, chosen by file type:
 *   1. RecursiveCharacterTextSplitter for prose (PDF / TXT) — tries separators
 *      in priority order so chunks land on semantic boundaries. (The overlap
 *      carried across a seam is a raw character slice, so a chunk can begin
 *      mid-word.)
 *   2. Row-Group chunking for CSV — rows are atomic units of meaning; splitting
 *      by character count would destroy the row↔column relationship.
 */

/** Recursive character splitting for prose. ~1 page of a PDF ≈ 3000 chars. */
export async function chunkProse(
  text: string,
  source: string,
  charsPerPage = 3000
): Promise<Chunk[]> {
  const pieces = recursiveSplit(text);

  let runningOffset = 0;
  return pieces.map((piece, i) => {
    // Approximate the page by where this chunk starts in the document. Cheap,
    // but enough to give the user a "~Page 3" citation hint.
    const start = text.indexOf(piece, runningOffset);
    if (start >= 0) runningOffset = start;
    const page = Math.floor(runningOffset / charsPerPage) + 1;

    return {
      text: piece,
      metadata: { source, chunkIndex: i, page },
    };
  });
}

/**
 * Row-Group chunking for CSV. Groups N rows per chunk, repeating the header
 * in every chunk so the LLM always knows what each column means, and formats
 * each row as readable `Col: value | Col: value` key-value pairs.
 */
export function chunkCSV(text: string, source: string): Chunk[] {
  const records: string[][] = parse(text, {
    skip_empty_lines: true,
    relax_column_count: true,
  });

  if (records.length === 0) return [];

  const header = records[0];
  const rows = records.slice(1);
  const headerLine = `CSV Columns: ${header.join(", ")}`;

  const chunks: Chunk[] = [];
  for (let i = 0; i < rows.length; i += CHUNKING.csvRowsPerChunk) {
    const group = rows.slice(i, i + CHUNKING.csvRowsPerChunk);

    const formatted = group
      .map((row) =>
        header.map((col, c) => `${col}: ${row[c] ?? ""}`).join(" | ")
      )
      .join("\n");

    chunks.push({
      text: `${headerLine}\n\n${formatted}`,
      metadata: {
        source,
        chunkIndex: chunks.length,
        rowStart: i + 1, // 1-indexed, excluding header
        rowEnd: i + group.length,
      },
    });
  }

  return chunks;
}

/** Dispatch on file type. `mime`/extension decides the strategy. */
export async function chunkDocument(
  text: string,
  source: string,
  kind: "pdf" | "txt" | "csv"
): Promise<Chunk[]> {
  if (kind === "csv") return chunkCSV(text, source);
  return chunkProse(text, source);
}
