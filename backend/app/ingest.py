"""Put the notes and their vectors in the database. Run again whenever the notes or PDFs change:

    python -m app.ingest
    python -m app.ingest --if-empty     does nothing if the notes are already there

Gemini's free plan allows 100 embeddings a minute, so this:
  - reuses the vectors of chunks that haven't changed since last time
  - waits and carries on when Gemini says to slow down
"""
import json
import sys
import time

import numpy as np
from google.genai import errors

from . import vector_store
from .chunking import load_chunks
from .config import settings
from .db import Database
from .llm import GeminiLLM

BATCH = 20
MAX_WAITS = 5  # in a row, so that a used-up daily limit doesn't wait forever


def saved_vectors(db) -> dict[tuple[str, str], np.ndarray]:
    """(source, text) -> vector from the last run. Empty if the embedding settings changed."""
    info = vector_store.info(db)
    if info:
        same = (info["embed_model"], info["dims"]) == (settings.embed_model, settings.embed_dims)
        return vector_store.load_vectors(db) if same else {}
    return vectors_from_files()


def vectors_from_files() -> dict[tuple[str, str], np.ndarray]:
    """Before pgvector, the index was two files in storage/. Reuse them once, to save quota."""
    try:
        meta = json.loads((settings.storage_dir / "chunks.json").read_text(encoding="utf-8"))
        vectors = np.load(settings.storage_dir / "vectors.npy")
        if meta["embed_model"] != settings.embed_model or vectors.shape != (len(meta["chunks"]), settings.embed_dims):
            return {}
        return {(c["source"], c["text"]): v for c, v in zip(meta["chunks"], vectors)}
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


def main(db: Database, only_if_empty: bool = False) -> None:
    if only_if_empty and db.index_info():
        print("The notes are already in the database.")
        return
    chunks = load_chunks(settings.notes_dir, settings.pdf_dir)
    if not chunks:
        raise SystemExit("Nothing to index. Add .md files to data/notes or PDFs to data/pdfs.")
    with db.pool.connection() as conn:
        vectors = saved_vectors(conn)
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
    with db.pool.connection() as conn:
        vector_store.replace_all(conn, chunks, np.array([vectors[c.source, c.text] for c in chunks]), settings.embed_model)
    print("Saved to the database. A running server picks it up with the next question.")


if __name__ == "__main__":
    main(Database(settings.database_url, settings.embed_dims), only_if_empty="--if-empty" in sys.argv)
