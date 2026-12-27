"""Step 1 of RAG: cut documents into small pieces ("chunks").

Notes are cut at ## headings, so each chunk is one complete idea.
PDFs have no reliable headings, so they use a sliding window with overlap.

Every chunk also carries metadata: its topic and the classes it is for.
Search uses that to keep Class 12 calculus away from a Class 5 question.
"""
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass
class Chunk:
    id: int
    topic: str       # e.g. "Quadratic Equations"
    source: str      # shown as the citation, e.g. "Quadratic Equations: The discriminant"
    text: str
    first_class: int
    last_class: int


def parse_note(text: str) -> tuple[str, int, int, list[tuple[str, str]]]:
    """A note starts with '# Topic' and 'Classes: 8-10'. Returns topic, classes, (heading, body) list."""
    topic = re.search(r"^# (.+)$", text, re.M)
    classes = re.search(r"^Classes: (\d+)-(\d+)$", text, re.M)
    if not topic or not classes:
        raise ValueError("A note needs a '# Topic' line and a 'Classes: 8-10' line")
    sections = []
    for part in re.split(r"^## ", text, flags=re.M)[1:]:
        heading, _, body = part.partition("\n")
        if body.strip():
            sections.append((heading.strip(), body.strip()))
    return topic[1].strip(), int(classes[1]), int(classes[2]), sections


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

    def add(*fields):
        chunks.append(Chunk(len(chunks), *fields))

    for path in sorted(notes_dir.glob("*.md")):
        try:
            topic, first, last, sections = parse_note(path.read_text(encoding="utf-8"))
        except ValueError as e:
            raise ValueError(f"{path.name}: {e}") from None
        for heading, body in sections:
            add(topic, f"{topic}: {heading}", body, first, last)

    for path in sorted(pdf_dir.glob("*.pdf")):
        # Name a PDF class10-something.pdf to mark its class. Otherwise it is used for every class.
        named = re.match(r"class(\d+)", path.stem, re.I)
        first, last = (int(named[1]), int(named[1])) if named else (1, 12)
        for page_no, page in enumerate(PdfReader(path).pages, start=1):
            for piece in chunk_words(page.extract_text() or ""):
                add("Other", f"{path.stem}, page {page_no}", piece, first, last)
    return chunks


def topics_by_class(notes_dir: Path) -> dict[int, list[str]]:
    """For the front page: which topics each class covers."""
    notes = [parse_note(p.read_text(encoding="utf-8")) for p in sorted(notes_dir.glob("*.md"))]
    return {c: [topic for topic, first, last, _ in sorted(notes, key=lambda n: (-n[1], n[0]))
                if first <= c <= last] for c in range(1, 13)}
