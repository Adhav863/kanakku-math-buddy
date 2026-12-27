"""The notes and their vectors, in PostgreSQL with the pgvector extension.

pgvector adds a `vector` column type, and operators that compare vectors:
    a <=> b    cosine distance: 0 means the same direction, bigger means less alike

There is no approximate index such as HNSW. With a few hundred notes PostgreSQL
can compare every one in about a millisecond, and the result is exact.

Each function takes an open connection, so the caller decides when to commit.
"""
import json

import numpy as np
import psycopg

from .chunking import Chunk

FIELDS = "id, topic, source, text, first_class, last_class"


def create_tables(db: psycopg.Connection, dims: int) -> None:
    db.execute("CREATE EXTENSION IF NOT EXISTS vector")
    db.execute(f"""
        CREATE TABLE IF NOT EXISTS chunks (
            id          int PRIMARY KEY,
            topic       text NOT NULL,
            source      text NOT NULL,
            text        text NOT NULL,
            first_class smallint NOT NULL,
            last_class  smallint NOT NULL,
            embedding   vector({int(dims)}) NOT NULL);
        -- One row that says how the vectors were made, and when.
        CREATE TABLE IF NOT EXISTS index_info (
            only_row    boolean PRIMARY KEY DEFAULT true CHECK (only_row),
            embed_model text NOT NULL,
            dims        int NOT NULL,
            built_at    timestamptz NOT NULL DEFAULT clock_timestamp());""")


def to_sql(vector: np.ndarray) -> str:
    """pgvector reads a vector as text: [0.1,0.2,...]"""
    return "[" + ",".join(str(float(x)) for x in vector) + "]"


def info(db: psycopg.Connection) -> dict | None:
    return db.execute("SELECT embed_model, dims, built_at FROM index_info").fetchone()


def replace_all(db: psycopg.Connection, chunks: list[Chunk], vectors: np.ndarray, embed_model: str) -> None:
    """Swap the whole index in one transaction, so a search never sees half of it."""
    dims = vectors.shape[1]
    old = info(db)
    db.execute("DELETE FROM chunks")
    if old and old["dims"] != dims:
        db.execute(f"ALTER TABLE chunks ALTER COLUMN embedding TYPE vector({int(dims)})")
    with db.cursor() as cur:
        cur.executemany(f"INSERT INTO chunks ({FIELDS}, embedding) VALUES (%s, %s, %s, %s, %s, %s, %s::vector)",
                        [(c.id, c.topic, c.source, c.text, c.first_class, c.last_class, to_sql(v))
                         for c, v in zip(chunks, vectors)])
    db.execute("INSERT INTO index_info (embed_model, dims) VALUES (%s, %s) ON CONFLICT (only_row) DO UPDATE "
               "SET embed_model = excluded.embed_model, dims = excluded.dims, built_at = clock_timestamp()",
               (embed_model, dims))


def load_chunks(db: psycopg.Connection) -> list[Chunk]:
    """The text only. The vectors stay in the database."""
    return [Chunk(**row) for row in db.execute(f"SELECT {FIELDS} FROM chunks ORDER BY id").fetchall()]


def load_vectors(db: psycopg.Connection) -> dict[tuple[str, str], np.ndarray]:
    """(source, text) -> vector, so that ingest can skip notes that haven't changed."""
    rows = db.execute("SELECT source, text, embedding::text AS v FROM chunks").fetchall()
    return {(r["source"], r["text"]): np.array(json.loads(r["v"]), dtype=np.float32) for r in rows}


def nearest(db: psycopg.Connection, query_vector: np.ndarray, class_level: int | None, n: int) -> list[int]:
    """Ids of the notes closest in meaning, best first.

    WHERE removes the higher classes before LIMIT picks the top n. The other way
    round could leave nothing.
    """
    rows = db.execute("SELECT id FROM chunks WHERE %s::int IS NULL OR first_class <= %s "
                      "ORDER BY embedding <=> %s::vector, id LIMIT %s",
                      (class_level, class_level, to_sql(query_vector), n)).fetchall()
    return [r["id"] for r in rows]
