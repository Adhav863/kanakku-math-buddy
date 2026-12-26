"""Step 1 of RAG: cut documents into small pieces ("chunks").

Notes are cut at ## headings, so each chunk is one complete idea.
PDFs have no reliable headings, so they use a sliding window with overlap.
"""
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass
class Chunk:
    id: int
    title: str   # e.g. "Quadratic Equations: The discriminant"
    source: str  # shown to the student as the citation
    text: str


def chunk_markdown(text: str) -> list[tuple[str, str]]:
    """Returns (title, body) for each ## section."""
    doc_title, heading, body, out = "Notes", None, [], []

    def flush():
        joined = "\n".join(body).strip()
        if heading and joined:
            out.append((f"{doc_title}: {heading}", joined))

    for line in text.splitlines():
        if line.startswith("## "):
            flush()
            heading, body = line[3:].strip(), []
        elif line.startswith("# "):
            doc_title = line[2:].strip()
        else:
            body.append(line)
    flush()
    return out


def chunk_words(text: str, size: int = 180, overlap: int = 40) -> list[str]:
    """Sliding window. Overlap keeps a sentence cut at one edge whole in the next chunk."""
    words, out, start = text.split(), [], 0
    while start < len(words):
        out.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
        start += size - overlap
    return out


def load_chunks(notes_dir: Path, pdf_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []

    def add(title, source, text):
        chunks.append(Chunk(len(chunks), title, source, text))

    for path in sorted(notes_dir.glob("*.md")):
        for title, body in chunk_markdown(path.read_text(encoding="utf-8")):
            add(title, title, body)
    for path in sorted(pdf_dir.glob("*.pdf")):
        for page_no, page in enumerate(PdfReader(path).pages, start=1):
            for piece in chunk_words(page.extract_text() or ""):
                add(path.stem, f"{path.stem}, page {page_no}", piece)
    return chunks
