"""Phase 2: load PDFs page by page, clean the text, and split it into chunks.

Run from the project root:
    python -m src.ingest              # build data/processed/chunks.jsonl
    python -m src.ingest --show 5     # also print 5 random chunks to inspect

Every chunk keeps its metadata (file, page, section) so later phases can
cite exactly where an answer came from.
"""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from pypdf import PdfReader

from src.config import DATA_PROCESSED, DATA_RAW

CHUNKS_FILE = DATA_PROCESSED / "chunks.jsonl"

# Chunk size is counted in words. German averages ~1.5-2 tokens per word,
# so 300 words is roughly 500-600 tokens. Experiment with this in Phase 6!
CHUNK_SIZE_WORDS = 300
CHUNK_OVERLAP_WORDS = 50

# A real heading is "§ 15" alone on a line or "§ 15 Masterarbeit" (capitalised title).
# Cross-references that happen to start a line - "§ 16 Abs. 2 gilt entsprechend",
# "§ 24 Abs. 2 HochSchG" - must NOT be taken as a new section.
SECTION_PATTERN = re.compile(
    r"^\s*(§\s*\d+[a-z]?)"
    r"(?:\s*$|\s+(?!(?:Abs|Satz|Nr|S|Halbsatz|HochSchG|BGB|VwVfG)\b)[A-ZÄÖÜ])"
)


# ---------- 1. Loading ----------

def load_pdf_pages(pdf_path: Path) -> list[str]:
    """Return the raw text of each page (index 0 = page 1)."""
    reader = PdfReader(str(pdf_path))
    return [page.extract_text() or "" for page in reader.pages]


# ---------- 2. Cleaning ----------

def find_repeated_lines(pages: list[str], min_share: float = 0.5) -> set[str]:
    """Lines that appear on most pages are headers/footers (e.g. 'VERKÜNDUNGSBLATT ...')."""
    if len(pages) < 3:
        return set()
    counts = Counter()
    for page in pages:
        lines = [line.strip() for line in page.splitlines() if line.strip()]
        # Headers/footers live at the top or bottom of a page, so only look there.
        edge_lines = lines[:3] + lines[-3:]
        # Normalise digits so 'Seite 24' and 'Seite 25' count as the same line.
        normalised = {re.sub(r"\d+", "#", line) for line in edge_lines}
        counts.update(normalised)
    return {line for line, n in counts.items() if n / len(pages) >= min_share}


def clean_page(text: str, repeated: set[str]) -> str:
    lines = [
        line for line in text.splitlines()
        # Never drop '§ n' headings, even if they look like a repeated header.
        if SECTION_PATTERN.match(line) or re.sub(r"\d+", "#", line.strip()) not in repeated
    ]
    text = "\n".join(lines)
    # Re-join words split by hyphenation at line ends: 'Prüfungs-\nanspruch' -> 'Prüfungsanspruch'
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Collapse whitespace but keep paragraph breaks.
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------- 3. Chunking ----------

def chunk_words(words: list[str], size: int, overlap: int) -> list[list[str]]:
    """Split a word list into overlapping windows."""
    if size <= overlap:
        raise ValueError("chunk size must be larger than overlap")
    if not words:
        return []
    chunks, start = [], 0
    while start < len(words):
        chunks.append(words[start:start + size])
        if start + size >= len(words):
            break
        start += size - overlap
    return chunks


def chunk_page(text: str, current_section: str) -> tuple[list[dict], str]:
    """Chunk one page. Tracks the latest '§ n' heading so each chunk knows its section.

    Returns the chunks and the section that is active at the end of the page
    (sections often continue onto the next page).
    """
    words_with_section: list[tuple[str, str]] = []
    for line in text.splitlines():
        match = SECTION_PATTERN.match(line)
        if match:
            current_section = re.sub(r"§\s*", "§ ", match.group(1))  # '§4' -> '§ 4'
        for word in line.split():
            words_with_section.append((word, current_section))

    results = []
    for window in chunk_words(words_with_section, CHUNK_SIZE_WORDS, CHUNK_OVERLAP_WORDS):
        sections = list(dict.fromkeys(s for _, s in window if s))  # unique, in order
        results.append({
            "text": " ".join(w for w, _ in window),
            "sections": sections,
        })
    return results, current_section


def build_chunks(pdf_path: Path) -> list[dict]:
    pages = load_pdf_pages(pdf_path)
    repeated = find_repeated_lines(pages)
    chunks, section = [], ""
    for page_number, raw in enumerate(pages, start=1):
        cleaned = clean_page(raw, repeated)
        page_chunks, section = chunk_page(cleaned, section)
        for i, chunk in enumerate(page_chunks):
            chunks.append({
                "chunk_id": f"{pdf_path.stem}_p{page_number}_c{i}",
                "file_name": pdf_path.name,
                "page": page_number,
                "sections": chunk["sections"],
                "n_words": len(chunk["text"].split()),
                "text": chunk["text"],
            })
    return chunks


# ---------- 4. Run ----------

def main(show: int = 0) -> None:
    pdfs = sorted(DATA_RAW.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {DATA_RAW}. Run: python -m src.download_docs")
        return

    all_chunks = []
    for pdf in pdfs:
        chunks = build_chunks(pdf)
        all_chunks.extend(chunks)
        print(f"{pdf.name}: {len(chunks)} chunks")

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    with CHUNKS_FILE.open("w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    sizes = [c["n_words"] for c in all_chunks]
    print(f"\nTotal: {len(all_chunks)} chunks from {len(pdfs)} PDFs -> {CHUNKS_FILE}")
    if sizes:
        print(f"Words per chunk: min {min(sizes)}, avg {sum(sizes) // len(sizes)}, max {max(sizes)}")

    for chunk in random.sample(all_chunks, min(show, len(all_chunks))):
        print("\n" + "=" * 80)
        print(f"{chunk['chunk_id']} | page {chunk['page']} | {', '.join(chunk['sections']) or 'no section'}")
        print("-" * 80)
        print(chunk["text"][:800] + ("..." if len(chunk["text"]) > 800 else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load and chunk PDFs from data/raw.")
    parser.add_argument("--show", type=int, default=0, help="print N random chunks to inspect")
    main(parser.parse_args().show)
