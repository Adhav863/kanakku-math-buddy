"""Everything that touches PostgreSQL.

    users ──< sessions
      ├────< conversations ──< messages
      └────< attempts

ON DELETE CASCADE means deleting a chat also deletes its messages.
A guest is a row in users with no email and an expiry time. Signing up fills in
the email and password on that same row, so the chats already belong to them.

The %s placeholders keep user text as data, which prevents SQL injection.
"""
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from . import vector_store
from .retrieval import Index

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    email         text NOT NULL UNIQUE,
    password_hash text NOT NULL,
    created_at    timestamptz NOT NULL DEFAULT now());

-- Added with guest access. Safe to run again on a database that already has them.
ALTER TABLE users ALTER COLUMN email DROP NOT NULL;
ALTER TABLE users ALTER COLUMN password_hash DROP NOT NULL;
ALTER TABLE users ADD COLUMN IF NOT EXISTS expires_at timestamptz;  -- only guests have one

CREATE TABLE IF NOT EXISTS sessions (
    token_hash text PRIMARY KEY,
    user_id    uuid NOT NULL REFERENCES users ON DELETE CASCADE,
    expires_at timestamptz NOT NULL);

CREATE TABLE IF NOT EXISTS conversations (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id     uuid NOT NULL REFERENCES users ON DELETE CASCADE,
    title       text NOT NULL,
    class_level smallint CHECK (class_level BETWEEN 1 AND 12),
    updated_at  timestamptz NOT NULL DEFAULT now());
CREATE INDEX IF NOT EXISTS conversations_by_user ON conversations (user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS messages (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    conversation_id uuid NOT NULL REFERENCES conversations ON DELETE CASCADE,
    role            text NOT NULL CHECK (role IN ('user', 'model')),
    text            text NOT NULL,
    steps           jsonb NOT NULL DEFAULT '[]',
    sources         jsonb NOT NULL DEFAULT '[]');
CREATE INDEX IF NOT EXISTS messages_by_conversation ON messages (conversation_id, id);

CREATE TABLE IF NOT EXISTS attempts (
    id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id    uuid NOT NULL REFERENCES users ON DELETE CASCADE,
    topic      text NOT NULL,
    problem    text NOT NULL,
    correct    boolean NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now());
CREATE INDEX IF NOT EXISTS attempts_by_user ON attempts (user_id, topic, id DESC);

CREATE TABLE IF NOT EXISTS guest_usage (
    day   date NOT NULL,
    key   text NOT NULL,
    count int  NOT NULL,
    PRIMARY KEY (day, key));
"""
TODAY = "(now() AT TIME ZONE 'Asia/Kolkata')::date"  # daily limits reset at midnight in India
RECENT = 10  # mastery looks at the last 10 attempts, so old mistakes fade


class Database:
    def __init__(self, url: str, embed_dims: int = 768):
        if not url:
            raise RuntimeError("DATABASE_URL is missing. Add your Neon connection string to backend/.env")
        # prepare_threshold=None: Neon's pooled address doesn't keep prepared statements.
        options = {"row_factory": dict_row, "prepare_threshold": None, "connect_timeout": 15}
        with psycopg.connect(url, **options) as db:
            db.execute(SCHEMA)
            vector_store.create_tables(db, embed_dims)
        # min_size=0 lets Neon sleep when nobody is using the site. The check
        # replaces connections that Neon closed while it slept.
        self.pool = ConnectionPool(url, min_size=0, max_size=5, max_idle=120, timeout=15, kwargs=options,
                                   check=ConnectionPool.check_connection, open=True)

    def _all(self, sql: str, *args) -> list[dict]:
        with self.pool.connection() as db:  # commits on success, rolls back on error
            return db.execute(sql, args).fetchall()

    def _one(self, sql: str, *args) -> dict | None:
        rows = self._all(sql, *args)
        return rows[0] if rows else None

    def _run(self, sql: str, *args) -> int:
        with self.pool.connection() as db:
            return db.execute(sql, args).rowcount

    # --- notes (the SQL is in vector_store.py) ---
    def index_info(self) -> dict | None:
        with self.pool.connection() as db:
            return vector_store.info(db)

    def load_index(self) -> Index:
        def nearest(query_vector, class_level, n):
            with self.pool.connection() as db:
                return vector_store.nearest(db, query_vector, class_level, n)

        with self.pool.connection() as db:
            return Index(vector_store.load_chunks(db), nearest)

    # --- users and sessions ---
    def create_user(self, email: str, password_hash: str) -> dict | None:
        """None if the email is taken. The UNIQUE rule decides, so two sign-ups can't race."""
        return self._one("INSERT INTO users (email, password_hash) VALUES (%s, %s) "
                         "ON CONFLICT (email) DO NOTHING RETURNING id, email, expires_at", email, password_hash)

    def find_user(self, email: str) -> dict | None:
        return self._one("SELECT id, email, password_hash, expires_at FROM users WHERE email = %s", email)

    def delete_user(self, user_id: UUID) -> None:
        self._run("DELETE FROM users WHERE id = %s", user_id)

    def create_guest(self, hours: int) -> dict:
        return self._one("INSERT INTO users (expires_at) VALUES (now() + make_interval(hours => %s)) "
                         "RETURNING id, email, expires_at", hours)

    def upgrade_guest(self, guest_id: UUID, email: str, password_hash: str) -> dict | None:
        """Turn a guest into an account. None if the email is taken."""
        try:
            return self._one("UPDATE users SET email = %s, password_hash = %s, expires_at = NULL "
                             "WHERE id = %s AND email IS NULL RETURNING id, email, expires_at",
                             email, password_hash, guest_id)
        except psycopg.errors.UniqueViolation:
            return None

    def merge_guest(self, guest_id: UUID, user_id: UUID) -> None:
        """Move a guest's chats and progress to an account, then remove the guest. All or nothing."""
        with self.pool.connection() as db:
            db.execute("UPDATE conversations SET user_id = %s WHERE user_id = %s", (user_id, guest_id))
            db.execute("UPDATE attempts SET user_id = %s WHERE user_id = %s", (user_id, guest_id))
            db.execute("DELETE FROM users WHERE id = %s AND email IS NULL", (guest_id,))

    def delete_expired(self) -> None:
        self._run("DELETE FROM sessions WHERE expires_at < now()")
        self._run("DELETE FROM users WHERE expires_at < now()")  # guests only, and their chats with them
        self._run(f"DELETE FROM guest_usage WHERE day < {TODAY}")

    # --- guest limits ---
    def use_guest_message(self, limits: dict[str, int]) -> bool:
        """Count one message against every limit, or against none if any is used up.

        Counting before the answer, in one transaction, means that sending many
        messages at once can't slip past the limit.
        """
        with self.pool.connection() as db, db.transaction() as tx:
            for key, most in sorted(limits.items()):  # always the same order, so requests can't deadlock
                count = db.execute(f"INSERT INTO guest_usage VALUES ({TODAY}, %s, 1) ON CONFLICT (day, key) "
                                   "DO UPDATE SET count = guest_usage.count + 1 RETURNING count", (key,)).fetchone()["count"]
                if count > most:
                    raise psycopg.Rollback(tx)
            return True
        return False

    def return_guest_message(self, keys: list[str]) -> None:
        """Give the message back when the AI failed to answer."""
        self._run(f"UPDATE guest_usage SET count = count - 1 WHERE day = {TODAY} AND key = ANY(%s) AND count > 0", keys)

    def guest_messages_used(self, key: str) -> int:
        row = self._one(f"SELECT count FROM guest_usage WHERE day = {TODAY} AND key = %s", key)
        return row["count"] if row else 0

    def add_session(self, token_hash: str, user_id: UUID, hours: int) -> None:
        self._run("INSERT INTO sessions VALUES (%s, %s, now() + make_interval(hours => %s))",
                  token_hash, user_id, hours)

    def session_user(self, token_hash: str) -> dict | None:
        return self._one("SELECT u.id, u.email, u.expires_at FROM sessions s JOIN users u ON u.id = s.user_id "
                         "WHERE s.token_hash = %s AND s.expires_at > now() "
                         "AND (u.expires_at IS NULL OR u.expires_at > now())", token_hash)

    def delete_session(self, token_hash: str) -> None:
        self._run("DELETE FROM sessions WHERE token_hash = %s", token_hash)

    # --- conversations. Every query includes user_id, so nobody can reach another user's chat ---
    def conversations(self, user_id: UUID) -> list[dict]:
        return self._all("SELECT id, title, class_level FROM conversations "
                         "WHERE user_id = %s ORDER BY updated_at DESC LIMIT 200", user_id)

    def conversation(self, user_id: UUID, conversation_id: UUID) -> dict | None:
        return self._one("SELECT id, title, class_level FROM conversations WHERE id = %s AND user_id = %s",
                         conversation_id, user_id)

    def rename_conversation(self, user_id: UUID, conversation_id: UUID, title: str) -> bool:
        return self._run("UPDATE conversations SET title = %s WHERE id = %s AND user_id = %s",
                         title, conversation_id, user_id) > 0

    def delete_conversation(self, user_id: UUID, conversation_id: UUID) -> bool:
        return self._run("DELETE FROM conversations WHERE id = %s AND user_id = %s",
                         conversation_id, user_id) > 0

    def messages(self, conversation_id: UUID, limit: int | None = None) -> list[dict]:
        """Oldest first. With a limit, only the most recent ones."""
        rows = self._all("SELECT role, text, steps, sources FROM messages WHERE conversation_id = %s "
                         "ORDER BY id DESC LIMIT %s", conversation_id, limit)
        return rows[::-1]

    def save_turn(self, user_id: UUID, conversation_id: UUID | None, title: str, class_level: int | None,
                  question: str, answer: str, steps: list, sources: list) -> dict | None:
        """Save a question and its answer together, or neither. Starts a chat if there isn't one."""
        with self.pool.connection() as db:
            if conversation_id is None:
                chat = db.execute("INSERT INTO conversations (user_id, title, class_level) VALUES (%s, %s, %s) "
                                  "RETURNING id, title, class_level", (user_id, title, class_level)).fetchone()
            else:
                chat = db.execute("UPDATE conversations SET class_level = %s, updated_at = now() "
                                  "WHERE id = %s AND user_id = %s RETURNING id, title, class_level",
                                  (class_level, conversation_id, user_id)).fetchone()
            if chat is None:  # deleted in another tab while the answer was being written
                return None
            db.execute("INSERT INTO messages (conversation_id, role, text) VALUES (%s, 'user', %s)",
                       (chat["id"], question))
            db.execute("INSERT INTO messages (conversation_id, role, text, steps, sources) "
                       "VALUES (%s, 'model', %s, %s, %s)", (chat["id"], answer, Jsonb(steps), Jsonb(sources)))
            return chat

    # --- progress ---
    def add_attempt(self, user_id: UUID, topic: str, problem: str, correct: bool) -> None:
        self._run("INSERT INTO attempts (user_id, topic, problem, correct) VALUES (%s, %s, %s, %s)",
                  user_id, topic, problem, correct)

    def progress(self, user_id: UUID) -> list[dict]:
        """Per topic: recent attempts and mastery %, weakest topic first."""
        return self._all("""
            SELECT topic, count(*)::int AS attempts, round(100 * avg(correct::int))::int AS mastery
            FROM (SELECT topic, correct, row_number() OVER (PARTITION BY topic ORDER BY id DESC) AS n
                  FROM attempts WHERE user_id = %s) recent
            WHERE n <= %s GROUP BY topic ORDER BY mastery, topic""", user_id, RECENT)
