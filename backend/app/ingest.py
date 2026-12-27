"""Build the search index. Run again whenever the notes or PDFs change:

    python -m app.ingest

Gemini's free plan allows 100 embeddings a minute, so this:
  - reuses the vectors of chunks that haven't changed since last time
  - waits and carries on when Gemini says to slow down
"""
import json
import time

import numpy as np
from google.genai import errors

from .chunking import load_chunks
from .config import settings
from .llm import GeminiLLM
from .retrieval import Index

BATCH = 20
MAX_WAITS = 5  # in a row, so that a used-up daily limit doesn't wait forever


def saved_vectors() -> dict[tuple[str, str], np.ndarray]:
    """(source, text) -> vector from the last run. Empty if the embedding settings changed."""
    try:
        meta = json.loads((settings.storage_dir / "chunks.json").read_text(encoding="utf-8"))
        vectors = np.load(settings.storage_dir / "vectors.npy")
        if meta["embed_model"] != settings.embed_model or vectors.shape != (len(meta["chunks"]), settings.embed_dims):
            return {}
        # The first version of this project called the source "title".
        return {(c.get("source") or c["title"], c["text"]): v for c, v in zip(meta["chunks"], vectors)}
    except (OSError, ValueError, KeyError):
        return {}


def wait_time(error: errors.APIError) -> float | None:
    """Seconds Gemini asks us to wait, or None if waiting won't help."""
    if error.code != 429 or "PerDay" in str(error.details):
        return None
    details = (error.details or {}).get("error", {}).get("details", [])
    delays = [d["retryDelay"] for d in details if "retryDelay" in d]
    return float(delays[0].rstrip("s")) + 2 if delays else 60


def embed_all(llm, items: list[tuple[str, str]], sleep=time.sleep) -> np.ndarray:
    done, waits = [], 0
    while len(done) < len(items):
        try:
            done.extend(llm.embed_documents(items[len(done):len(done) + BATCH]))
            waits = 0
            print(f"  {len(done)} of {len(items)} done")
        except errors.APIError as e:
            seconds = wait_time(e)
            waits += 1
            if seconds is None or waits > MAX_WAITS:
                raise
            print(f"  Free limit reached. Waiting {seconds:.0f} seconds, then carrying on...")
            sleep(seconds)
    return np.array(done, dtype=np.float32)


def main() -> None:
    chunks = load_chunks(settings.notes_dir, settings.pdf_dir)
    if not chunks:
        raise SystemExit("Nothing to index. Add .md files to data/notes or PDFs to data/pdfs.")
    vectors = saved_vectors()
    new = [key for c in chunks if (key := (c.source, c.text)) not in vectors]
    print(f"{len(chunks)} chunks: {len(chunks) - len(new)} unchanged, {len(new)} to embed with {settings.embed_model}")
    if new:
        llm = GeminiLLM(settings.gemini_api_key, settings.chat_model, settings.embed_model,
                        settings.embed_dims, attempts=1)
        try:
            vectors.update(zip(new, embed_all(llm, new)))
        except errors.APIError as e:
            if e.code == 429:
                raise SystemExit("Gemini's free limit is used up for now. Try again later, or tomorrow.") from None
            raise
    Index(chunks, np.array([vectors[c.source, c.text] for c in chunks]), settings.embed_model).save(settings.storage_dir)
    print(f"Saved to {settings.storage_dir}. Restart the server to use it.")


if __name__ == "__main__":
    main()
