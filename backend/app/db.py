"""Student progress and chat history in SQLite (one file, nothing to install)."""
import sqlite3
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY, student_id TEXT NOT NULL, topic TEXT NOT NULL,
    problem TEXT NOT NULL, correct INTEGER NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE INDEX IF NOT EXISTS attempts_student ON attempts(student_id, topic);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY, student_id TEXT NOT NULL, session_id TEXT NOT NULL,
    role TEXT NOT NULL, text TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS messages_session ON messages(student_id, session_id);
"""
RECENT = 10  # mastery looks at the last 10 attempts, so old mistakes fade


class Database:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with self._connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        try:
            with db:  # commits on success, rolls back on error
                yield db
        finally:
            db.close()

    # The ? placeholders keep user text as data, which prevents SQL injection.
    def add_attempt(self, student_id: str, topic: str, problem: str, correct: bool) -> None:
        with self._connect() as db:
            db.execute("INSERT INTO attempts(student_id, topic, problem, correct) VALUES (?,?,?,?)",
                       (student_id, topic, problem, int(correct)))

    def progress(self, student_id: str) -> list[dict]:
        """Per topic: attempts and mastery %, weakest topic first."""
        with self._connect() as db:
            rows = db.execute("""
                SELECT topic, COUNT(*) AS attempts, ROUND(100.0 * AVG(correct)) AS mastery
                FROM (SELECT topic, correct, ROW_NUMBER() OVER
                        (PARTITION BY topic ORDER BY id DESC) AS n
                      FROM attempts WHERE student_id = ?)
                WHERE n <= ? GROUP BY topic ORDER BY mastery, topic""",
                (student_id, RECENT)).fetchall()
        return [{"topic": r["topic"], "attempts": r["attempts"], "mastery": int(r["mastery"])} for r in rows]

    def add_message(self, student_id: str, session_id: str, role: str, text: str) -> None:
        with self._connect() as db:
            db.execute("INSERT INTO messages(student_id, session_id, role, text) VALUES (?,?,?,?)",
                       (student_id, session_id, role, text))

    def history(self, student_id: str, session_id: str, limit: int) -> list[dict]:
        with self._connect() as db:
            rows = db.execute("SELECT role, text FROM messages WHERE student_id=? AND session_id=? "
                              "ORDER BY id DESC LIMIT ?", (student_id, session_id, limit)).fetchall()
        return [dict(r) for r in reversed(rows)]
