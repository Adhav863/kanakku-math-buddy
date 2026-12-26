"""Build the search index. Run again whenever the notes or PDFs change:

    python -m app.ingest
"""
from .chunking import load_chunks
from .config import settings
from .llm import GeminiLLM
from .retrieval import Index


def main() -> None:
    chunks = load_chunks(settings.notes_dir, settings.pdf_dir)
    if not chunks:
        raise SystemExit("Nothing to index. Add .md files to data/notes or PDFs to data/pdfs.")
    print(f"Embedding {len(chunks)} chunks with {settings.embed_model}...")
    llm = GeminiLLM(settings.gemini_api_key, settings.chat_model, settings.embed_model, settings.embed_dims)
    vectors = llm.embed_documents([(c.title, c.text) for c in chunks])
    Index(chunks, vectors, settings.embed_model).save(settings.storage_dir)
    print(f"Saved to {settings.storage_dir}. Restart the server to use it.")


if __name__ == "__main__":
    main()
