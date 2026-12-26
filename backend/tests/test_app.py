"""Run with: pytest      No API key needed: a scripted fake replaces Gemini."""
import json
import re
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from google.genai import types

from app import main, maths
from app.agent import run_agent
from app.chunking import chunk_markdown, chunk_words, load_chunks
from app.config import settings
from app.db import Database
from app.retrieval import Index, rrf, tokenize
from app.tools import TOPICS, Toolbox

S, C = "student-1", "session-1"


class FakeLLM:
    """Replies from a script. Embeds text by counting hashed words."""

    def __init__(self, *script):
        self.script, self.seen = list(script), []

    def generate(self, contents, system, tools=None, allow_tools=True):
        self.seen.append((list(contents), allow_tools))
        item = self.script.pop(0)
        part = (types.Part(text=item) if isinstance(item, str) else
                types.Part(function_call=types.FunctionCall(id="c1", name=item[0], args=item[1])))
        return types.Content(role="model", parts=[part])

    def embed_query(self, q):
        v = np.zeros(64, dtype=np.float32)
        for w in tokenize(q):
            v[sum(map(ord, w)) % 64] += 1
        return v

    def embed_documents(self, items):
        return np.array([self.embed_query(f"{a} {b}") for a, b in items])


@pytest.fixture
def index():
    chunks = load_chunks(settings.notes_dir, settings.pdf_dir)
    return Index(chunks, FakeLLM().embed_documents([(c.title, c.text) for c in chunks]), "fake")


@pytest.fixture
def db(tmp_path):
    return Database(tmp_path / "t.db")


# --- maths engine ---
@pytest.mark.parametrize("text,expected", [
    ("15% * 240", "36"), ("2(3+4)", "14"), ("0.1+0.2", "3/10"), ("√16", "4"), ("1,00,000/4", "25000"),
    ("(x^2-9)/(x-3)", "x + 3"), ("sin(30*pi/180)", "1/2"), ("-2^2", "-4"), ("tan(45°)", "1")])
def test_calculate(text, expected):
    assert maths.calculate(text)["result"] == expected


@pytest.mark.parametrize("eq,roots", [
    ("3x+5=20", ["5"]), ("x^2-5x+6=0", ["2", "3"]), ("(x^2-4)/(x-2)=0", ["-2"]), ("x+1=x+2", [])])
def test_solve(eq, roots):
    assert maths.solve_equation(eq)["solutions"] == roots


@pytest.mark.parametrize("problem,answer,ok", [
    ("x^2-5x+6=0", "x=2 or x=3", True), ("x^2-5x+6=0", "3, 2", True), ("x^2-5x+6=0", "2", False),
    ("x^2-5x+6=0", "2,3", True), ("1/3", "0.33", True), ("1/3", "0.4", False), ("100000/4", "25,000", True),
    ("2/4", "1/2", True), ("40*sqrt(3)", "40√3", True), ("10", "11", False)])
def test_check_answer(problem, answer, ok):
    assert maths.check_answer(problem, answer)["correct"] is ok


@pytest.mark.parametrize("bad", [
    "__import__('os').system('ls')", "x.__class__", "9^9^9^9", "(x+1)^10^10", "[1,2]", "lambda: 1", "", "1/0",
    "factorial(99999)", "'a'*9", "a+b+c+d", "1e999", "((((9^50)^50)^50)^50)"])
def test_rejects_unsafe_input(bad):
    with pytest.raises(maths.MathError):
        maths.parse(bad)


# --- RAG ---
def test_chunking():
    assert chunk_markdown("# T\n## A\none\n## B\ntwo") == [("T: A", "one"), ("T: B", "two")]
    pieces = chunk_words(" ".join(map(str, range(400))), size=180, overlap=40)
    assert pieces[1].split()[0] == "140" and pieces[-1].split()[-1] == "399"


def test_rrf_rewards_agreement():
    assert rrf([[1, 2, 3], [2, 4, 1]])[0] == 2


def test_search_and_save(index, tmp_path):
    q = "discriminant nature of roots"
    assert any("discriminant" in c.title for c in index.search(q, FakeLLM().embed_query(q), 3))
    index.save(tmp_path)
    assert len(Index.load(tmp_path, "fake", 64).chunks) == len(index.chunks)
    with pytest.raises(RuntimeError, match="ingest"):
        Index.load(tmp_path, "another-model", 64)


# --- agent ---
def test_agent_uses_tool_then_answers(index, db):
    llm = FakeLLM(("search_notes", {"query": "quadratic formula"}), "Use the formula [1].")
    r = run_agent(llm, Toolbox(index, llm, db, S, 4), [], "explain", 5)
    assert [s["tool"] for s in r.steps] == ["search_notes"]
    assert [s["n"] for s in r.sources] == [1]           # only the cited chunk
    sent = llm.seen[1][0][-1].parts[0].function_response
    assert sent.id == "c1" and len(sent.response["results"]) == 4


def test_agent_gets_errors_back_and_stops(index, db):
    llm = FakeLLM(("calculate", {"expression": "import os"}), ("nope", {}), "done")
    r = run_agent(llm, Toolbox(index, llm, db, S, 4), [], "hi", 3)
    assert all("error" in s["result"] for s in r.steps) and r.text == "done"
    assert [allow for _, allow in llm.seen] == [True, True, False]


def test_progress_is_recent_and_weakest_first(db):
    for ok in [False] * 5 + [True] * 10:
        db.add_attempt(S, "Fractions", "p", ok)
    db.add_attempt(S, "Statistics", "p", False)
    assert [(p["topic"], p["mastery"]) for p in db.progress(S)] == [("Statistics", 0), ("Fractions", 100)]


# --- API ---
def test_chat_api(index, db):
    llm = FakeLLM(("check_answer", {"problem": "2x=8", "student_answer": "4", "topic": "Linear Equations"}),
                  "Correct!", "You said 4.")
    main.app.dependency_overrides = {main.get_llm: lambda: llm, main.get_index: lambda: index, main.get_db: lambda: db}
    main._recent.clear()
    api = TestClient(main.app)
    body = {"student_id": S, "session_id": C, "message": "is it 4?"}
    assert api.post("/api/chat", json=body).json()["text"] == "Correct!"
    assert api.get(f"/api/progress/{S}").json() == [{"topic": "Linear Equations", "attempts": 1, "mastery": 100}]
    api.post("/api/chat", json=body)
    assert len(llm.seen[2][0]) == 3                     # history was sent back
    assert api.post("/api/chat", json={**body, "message": ""}).status_code == 422
    for _ in range(settings.requests_per_minute):
        llm.script.append("ok")
        last = api.post("/api/chat", json=body)
    assert last.status_code == 429
    main.app.dependency_overrides = {}


# --- eval data ---
def test_eval_sets_are_valid():
    folder = Path(__file__).parent.parent / "evals"
    titles = {c.title for c in load_chunks(settings.notes_dir, settings.pdf_dir)}
    assert {t for _, t in json.loads((folder / "retrieval_set.json").read_text())} <= titles
    assert {re.split(":", t)[0] for t in titles} >= set(TOPICS[:-1])
    for _, expected in json.loads((folder / "maths_set.json").read_text()):
        maths.solve_equation(expected) if "=" in expected else maths.calculate(expected)
