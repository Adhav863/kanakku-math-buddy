"""Run with: pytest

No API key needed: a scripted fake replaces Gemini. Tests that need PostgreSQL
are skipped unless TEST_DATABASE_URL is set. They only touch users that they
create, and delete them afterwards.
"""
import json
import os
import uuid
from contextlib import contextmanager
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from google.genai import errors, types

from app import auth, ingest, main, maths, vector_store
from app.agent import LAST_STEP, run_agent
from app.backup import AIUnavailable, FallbackLLM, GroqLLM
from app.chunking import Chunk, chunk_words, load_chunks, parse_note, topics_by_class
from app.config import settings
from app.db import Database
from app.retrieval import Index, tokenize
from app.tools import Toolbox
from app.worker import worker
from evals.run import rrf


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


class FakeDB:
    def __init__(self):
        self.attempts = []

    def add_attempt(self, *args):
        self.attempts.append(args)

    def progress(self, user_id):
        return []


def numpy_nearest(chunks, vectors):
    """Vector search the plain way: compare with everything, then sort. pgvector must agree with it."""
    first = np.array([c.first_class for c in chunks])
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def nearest(query_vector, class_level, n):
        scores = unit @ (query_vector / np.linalg.norm(query_vector))
        if class_level is not None:
            scores = np.where(first <= class_level, scores, -np.inf)
        return [int(i) for i in np.argsort(-scores, kind="stable")[:n] if scores[i] != -np.inf]

    return nearest


@pytest.fixture(scope="session")
def index():
    chunks = load_chunks(settings.notes_dir, settings.pdf_dir)
    return Index(chunks, numpy_nearest(chunks, FakeLLM().embed_documents([(c.source, c.text) for c in chunks])))


# --- maths engine ---
@pytest.mark.parametrize("text,expected", [
    ("15% * 240", "36"), ("2(3+4)", "14"), ("0.1+0.2", "3/10"), ("√16", "4"), ("1,00,000/4", "25000"),
    ("(x^2-9)/(x-3)", "x + 3"), ("sin(30*pi/180)", "1/2"), ("-2^2", "-4"), ("tan(45°)", "1"),
    ("log10(1000)", "3"), ("ln(e^3)", "3"), ("sin x + sin x", "2*sin(x)")])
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
    "factorial(99999)", "'a'*9", "a+b+c+d", "1e999", "((((9^50)^50)^50)^50)", "x^x"])
def test_rejects_unsafe_input(bad):
    with pytest.raises(maths.MathError):
        maths.parse(bad)


def test_calculus():
    assert maths.differentiate("x^3", "x") == {"derivative": "3*x^2"}
    assert maths.integrate("2x", "x") == {"antiderivative": "x^2 + C"}
    assert maths.integrate("x^2", "x", "0", "3")["value"] == "9"
    assert maths.limit("sin(x)/x", "x", "0") == {"limit": "1"}
    assert maths.limit("abs(x)/x", "x", "0")["limit"] == "does not exist"
    assert maths.limit("(3x^2+1)/(x^2-2)", "x", "infinity") == {"limit": "3"}
    with pytest.raises(maths.MathError, match="converge"):
        maths.integrate("1/x", "x", "0", "1")


@pytest.mark.parametrize("kind,problem,answer,ok", [
    ("derivative", "x^2", "2x", True), ("derivative", "x^2", "x", False),
    ("integral", "x^2", "x^3/3 + C", True), ("integral", "x^2", "x^3/3 + 7", True), ("integral", "x^2", "x^3", False)])
def test_check_calculus_answer(kind, problem, answer, ok):
    assert maths.check_answer(problem, answer, kind)["correct"] is ok


def test_matrix():
    assert maths.matrix("determinant", "1,2;3,4") == {"determinant": "-2"}
    assert maths.matrix("multiply", "1,2;3,4", "1;1") == {"result": [["3"], ["7"]]}
    assert maths.matrix("inverse", "1,2;2,4")["inverse"] == "does not exist"
    with pytest.raises(maths.MathError):
        maths.matrix("multiply", "1,2;3,4", "1,2,3")


def test_slow_maths_is_stopped():
    import time
    with pytest.raises(maths.MathError, match="too long"):
        worker.run(time.sleep, 30, timeout=0.5)
    assert worker.run(abs, -2, timeout=20) == 2  # and the next one still works


# --- RAG ---
def test_chunking():
    assert parse_note("# T\nClasses: 6-8\n\n## A\n\none\n\n## B\n\ntwo\n") == ("T", 6, 8, [("A", "one"), ("B", "two")])
    pieces = chunk_words(" ".join(map(str, range(400))), size=180, overlap=40)
    assert pieces[1].split()[0] == "140" and pieces[-1].split()[-1] == "399"


def test_notes_cover_every_class():
    assert all(len(topics) >= 4 for topics in topics_by_class(settings.notes_dir).values())


def test_keywords_are_only_the_backup():
    chunks = [Chunk(0, "T", "T: A", "apple", 1, 2), Chunk(1, "T", "T: B", "ball", 1, 2)]
    index = Index(chunks, nearest=lambda vector, level, n: [1, 0][:n])
    assert [c.id for c in index.search("apple", np.ones(3), 1)] == [1]   # meaning decides
    assert [c.id for c in index.search("apple", None, 1)] == [0]         # no embedding, so words decide


def test_rrf_rewards_agreement():
    assert rrf([[1, 2, 3], [2, 4, 1]])[0] == 2


def test_class_filter(index):
    q = "area under a curve"
    v = FakeLLM().embed_query(q)
    assert any(c.first_class == 12 for c in index.search(q, v, 10))
    found = index.search(q, v, 10, class_level=5)
    assert len(found) == 10 and all(c.first_class <= 5 for c in found)
    assert "Integrals" in index.topics(12) and "Integrals" not in index.topics(5)


def quota_error(quota="PerMinute", delay="41s"):
    return errors.APIError(429, {"error": {"message": "slow down", "details": [
        {"violations": [{"quotaId": quota}]}, {"retryDelay": delay}]}})


class SlowDown:
    """Allows two batches, says "wait", then allows the rest."""

    def __init__(self, error):
        self.error, self.calls = error, 0

    def embed_documents(self, items):
        self.calls += 1
        if self.calls == 3:
            raise self.error
        return np.array([[float(text)] for _, text in items])


def test_ingest_waits_and_carries_on():
    waits, items = [], [("t", str(i)) for i in range(134)]
    vectors = ingest.embed_all(SlowDown(quota_error()), items, waits.append)
    assert waits == [43] and vectors[:, 0].tolist() == list(range(134))   # nothing lost or repeated
    with pytest.raises(errors.APIError):
        ingest.embed_all(SlowDown(quota_error("PerDay")), items, waits.append)


# --- agent ---
def test_agent_uses_tool_then_answers(index):
    llm = FakeLLM(("search_notes", {"query": "quadratic formula"}), "Use the formula [1].")
    r = run_agent(llm, Toolbox(index, llm, FakeDB(), "u", 4, 10), [], "explain", 5)
    assert [s["tool"] for s in r.steps] == ["search_notes"]
    assert [s["n"] for s in r.sources] == [1]           # only the cited chunk
    sent = llm.seen[1][0][-1].parts[0].function_response
    assert sent.id == "c1" and len(sent.response["results"]) == 4


def test_agent_gets_errors_back_and_stops(index):
    llm = FakeLLM(("calculate", {"expression": "import os"}), ("nope", {}), "done")
    r = run_agent(llm, Toolbox(index, llm, FakeDB(), "u", 4), [], "hi", 3)
    assert all("error" in s["result"] for s in r.steps) and r.text == "done"
    assert [allow for _, allow in llm.seen] == [True, True, False]


def test_agent_is_told_to_answer_on_the_last_step(index):
    prompts = []

    class Recorder(FakeLLM):
        def generate(self, contents, system, tools=None, allow_tools=True):
            prompts.append(system)
            return super().generate(contents, system, tools, allow_tools)

    llm = Recorder(("calculate", {"expression": "2+3"}), ("calculate", {"expression": "5*2"}), "It is 10.")
    r = run_agent(llm, Toolbox(index, llm, FakeDB(), "u", 4), [], "hi", 3)
    assert r.text == "It is 10."
    assert [p.endswith(LAST_STEP) for p in prompts] == [False, False, True]


def test_every_declared_tool_has_a_handler(index):
    box = Toolbox(index, FakeLLM(), FakeDB(), "u", 4, 12)
    assert {d["name"] for d in box.declarations} == set(box.handlers)


def test_marks_come_from_the_maths_engine(index):
    db = FakeDB()
    box = Toolbox(index, FakeLLM(), db, "u", 4, 12)
    args = {"problem": "x^2", "student_answer": "2x", "topic": "Limits and Derivatives"}
    assert box.run("check_answer", {**args, "kind": "derivative"})["correct"] is True
    assert db.attempts == [("u", "Limits and Derivatives", "x^2", True)]


# --- backup AI ---
def groq(*replies):
    """A GroqLLM talking to a scripted fake server. Returns it with the list of requests it got."""
    replies, seen = list(replies), []

    def answer(request):
        seen.append(json.loads(request.content))
        status, message = replies.pop(0)
        if status != 200:
            return httpx.Response(status, json={"error": {}}, headers={"retry-after": "0"})
        return httpx.Response(200, json={"choices": [{"message": message}]})

    return GroqLLM("key", "openai/gpt-oss-120b", httpx.MockTransport(answer)), seen


class GeminiDown:
    def __init__(self, code=429):
        self.code, self.calls = code, 0

    def generate(self, *args, **kwargs):
        self.calls += 1
        raise errors.APIError(self.code, {"error": {"message": "no"}})

    embed_query = generate


@pytest.fixture(autouse=True)
def gemini_not_paused():
    FallbackLLM.paused_until = 0.0
    yield
    FallbackLLM.paused_until = 0.0


def test_groq_takes_over_a_whole_answer(index):
    call = {"id": "g1", "type": "function", "function": {"name": "search_notes", "arguments": '{"query": "discriminant"}'}}
    backup, seen = groq((200, {"content": None, "tool_calls": [call]}), (200, {"content": "D is b^2-4ac [1]."}))
    gemini = GeminiDown()
    llm = FallbackLLM(gemini, backup)
    r = run_agent(llm, Toolbox(index, llm, FakeDB(), "u", 4, 10), [{"role": "model", "text": "Hi"}], "explain", 5)
    assert r.text == "D is b^2-4ac [1]." and "discriminant" in r.sources[0]["source"].lower()
    assert gemini.calls == 2                            # one chat call, one embedding call
    assert [m["role"] for m in seen[1]["messages"]] == ["system", "assistant", "user", "assistant", "tool"]
    assert seen[1]["messages"][-1]["tool_call_id"] == "g1"
    assert {t["function"]["name"] for t in seen[0]["tools"]} >= {"search_notes", "check_answer"}
    assert FallbackLLM(gemini, backup).use_groq          # the next request skips Gemini for a while


def test_backup_is_only_for_quota_and_outages():
    backup, seen = groq()
    with pytest.raises(errors.APIError):
        FallbackLLM(GeminiDown(400), backup).generate([], "s")
    assert seen == []


def test_groq_retries_then_gives_up():
    backup, seen = groq((429, None), (200, {"content": "ok"}))
    assert backup.generate([], "s").parts[0].text == "ok"
    backup, seen = groq((429, None), (429, None))
    with pytest.raises(AIUnavailable) as e:
        backup.generate([], "s")
    assert e.value.code == 429 and len(seen) == 2


# --- API with a real database ---
@pytest.fixture(scope="session")
def database():
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL is not set")
    return Database(url)


@pytest.fixture
def api(database, index):
    """api(script...) logs in a new user and returns (client, llm)."""
    emails = []

    def start(*script):
        llm = FakeLLM(*script)
        main.app.dependency_overrides = {main.get_llm: lambda: llm, main.get_index: lambda: index,
                                         auth.get_db: lambda: database}
        auth.limiter.hits.clear()
        client = TestClient(main.app)
        emails.append(f"test-{uuid.uuid4().hex}@example.com")
        r = client.post("/api/auth/signup", json={"email": emails[-1], "password": "long enough"})
        assert r.status_code == 200
        return client, llm

    start.emails = emails
    yield start
    for email in emails:
        if user := database.find_user(email):
            database.delete_user(user["id"])
    main.app.dependency_overrides = {}


def test_login(api):
    client, _ = api()
    email = api.emails[0]
    assert client.get("/api/auth/me").json() == {"email": email, "guest": False, "messages_left": None}
    cookie = client.cookies["kanakku_session"]
    client.post("/api/auth/logout")
    client.cookies.set("kanakku_session", cookie)       # a logged-out token stays dead
    assert client.get("/api/auth/me").status_code == 401
    client.cookies.clear()
    assert client.post("/api/auth/login", json={"email": email, "password": "wrong"}).status_code == 401
    assert client.post("/api/auth/login", json={"email": email.upper(), "password": "long enough"}).status_code == 200
    again = {"email": email, "password": "long enough"}
    assert client.post("/api/auth/signup", json=again).status_code == 409
    assert client.post("/api/auth/signup", json={**again, "password": "short"}).status_code == 422


def test_password_and_token_are_hashed(api, database):
    client, _ = api()
    assert database.find_user(api.emails[0])["password_hash"].startswith("$argon2")
    assert database.session_user(client.cookies["kanakku_session"]) is None


def test_chat_is_saved_and_reopens(api):
    client, llm = api(("check_answer", {"kind": "solve", "problem": "2x=8", "student_answer": "4",
                                        "topic": "Linear Equations"}), "Correct!", "You said 4.")
    first = client.post("/api/chat", json={"message": "is it 4?", "class_level": 8}).json()
    chat = first["conversation"]
    assert first["text"] == "Correct!" and chat["title"] == "is it 4?" and chat["class_level"] == 8
    assert client.get("/api/progress").json() == [{"topic": "Linear Equations", "attempts": 1, "mastery": 100}]

    client.post("/api/chat", json={"message": "what did I say?", "conversation_id": chat["id"], "class_level": 8})
    assert len(llm.seen[2][0]) == 3                     # the earlier messages were sent back
    saved = client.get(f"/api/conversations/{chat['id']}").json()["messages"]
    assert [m["role"] for m in saved] == ["user", "model", "user", "model"]
    assert saved[1]["steps"][0]["tool"] == "check_answer"

    assert client.patch(f"/api/conversations/{chat['id']}", json={"title": "Algebra"}).status_code == 204
    assert client.get("/api/conversations").json()[0]["title"] == "Algebra"
    assert client.delete(f"/api/conversations/{chat['id']}").status_code == 204
    assert client.get("/api/conversations").json() == []


def test_users_cannot_reach_each_others_chats(api):
    owner, _ = api("hello")
    url = "/api/conversations/" + owner.post("/api/chat", json={"message": "hi"}).json()["conversation"]["id"]
    other, _ = api("sneaky")
    assert other.get(url).status_code == 404
    assert other.patch(url, json={"title": "x"}).status_code == 404
    assert other.delete(url).status_code == 404
    assert other.post("/api/chat", json={"message": "x", "conversation_id": url[-36:]}).status_code == 404
    assert other.get("/api/conversations").json() == []
    assert owner.get(url).status_code == 200


def test_mastery_uses_recent_attempts(api, database):
    api()
    user = database.find_user(api.emails[0])["id"]
    for ok in [False] * 5 + [True] * 10:
        database.add_attempt(user, "Fractions", "p", ok)
    database.add_attempt(user, "Statistics", "p", False)
    assert [(p["topic"], p["mastery"]) for p in database.progress(user)] == [("Statistics", 0), ("Fractions", 100)]


def test_delete_account_removes_everything(api, database):
    client, _ = api("hello")
    client.post("/api/chat", json={"message": "hi"})
    user = database.find_user(api.emails[0])["id"]
    assert client.post("/api/auth/delete-account", json={"password": "wrong"}).status_code == 403
    assert client.post("/api/auth/delete-account", json={"password": "long enough"}).status_code == 204
    assert database.find_user(api.emails[0]) is None and database.conversations(user) == []


@pytest.fixture
def conn(database):
    """A connection whose changes are always undone, so your real notes are never touched."""
    with database.pool.connection() as db, db.transaction(force_rollback=True):
        yield db


def test_pgvector_matches_numpy(conn):
    chunks = load_chunks(settings.notes_dir, settings.pdf_dir)
    rng = np.random.default_rng(1)
    vectors = rng.normal(size=(len(chunks), 768)).astype(np.float32)
    vector_store.replace_all(conn, chunks, vectors, "fake")
    assert vector_store.load_chunks(conn) == chunks
    saved = vector_store.load_vectors(conn)
    assert np.array_equal(np.array([saved[c.source, c.text] for c in chunks]), vectors)  # nothing lost
    expected = numpy_nearest(chunks, vectors)
    for level in (None, 1, 5, 12):
        q = rng.normal(size=768).astype(np.float32)
        assert vector_store.nearest(conn, q, level, 20) == expected(q, level, 20)


def test_index_can_change_size(conn):
    chunk = [Chunk(0, "T", "T: A", "apple", 1, 2)]
    vector_store.replace_all(conn, chunk, np.ones((1, 768)), "a")
    vector_store.replace_all(conn, chunk, np.ones((1, 64)), "b")
    info = vector_store.info(conn)
    assert (info["embed_model"], info["dims"]) == ("b", 64)
    assert vector_store.nearest(conn, np.ones(64), None, 5) == [0]


class OneConnection:
    """Looks like a Database, but does everything on the test's own connection."""

    def __init__(self, conn):
        self.conn, self.pool = conn, self

    @contextmanager
    def connection(self):
        yield self.conn

    def index_info(self):
        return vector_store.info(self.conn)


def test_ingest_only_embeds_what_changed(conn, tmp_path, monkeypatch):
    sent = []

    class Counting:
        def __init__(self, *args, **kwargs):
            pass

        def embed_documents(self, items):
            sent.extend(text for _, text in items)
            return np.array([[len(sent) + i] * 768 for i in range(len(items))], dtype=np.float32)

    monkeypatch.setattr(ingest, "GeminiLLM", Counting)
    for name in ("storage_dir", "notes_dir", "pdf_dir"):
        monkeypatch.setattr(settings, name, tmp_path)
    conn.execute("DELETE FROM index_info")
    note = tmp_path / "n.md"
    note.write_text("# T\nClasses: 1-2\n\n## A\n\napple\n\n## B\n\nball\n", encoding="utf-8")
    # The old index files already hold "apple", so only "ball" should be sent.
    (tmp_path / "chunks.json").write_text(json.dumps(
        {"embed_model": settings.embed_model, "chunks": [{"source": "T: A", "text": "apple"}]}), encoding="utf-8")
    np.save(tmp_path / "vectors.npy", np.ones((1, 768), dtype=np.float32))
    db = OneConnection(conn)
    ingest.main(db)
    note.write_text(note.read_text(encoding="utf-8").replace("ball", "bat"), encoding="utf-8")
    ingest.main(db)
    ingest.main(db, only_if_empty=True)
    assert sent == ["ball", "bat"]
    assert [c.text for c in vector_store.load_chunks(conn)] == ["apple", "bat"]


def test_index_reloads_only_after_ingest(monkeypatch):
    class Store:
        built, loads, model = 1, 0, settings.embed_model

        def index_info(self):
            return self.built and {"embed_model": self.model, "dims": settings.embed_dims, "built_at": self.built}

        def load_index(self):
            self.loads += 1
            return f"index {self.built}"

    store = Store()
    monkeypatch.setattr(main, "_index", None)
    assert [main.get_index(store), main.get_index(store)] == ["index 1"] * 2 and store.loads == 1
    store.built = 2
    assert main.get_index(store) == "index 2"
    monkeypatch.setattr(settings, "embed_model", "another")
    with pytest.raises(RuntimeError, match="settings changed"):
        main.get_index(store)
    store.built = None
    with pytest.raises(RuntimeError, match="ingest"):
        main.get_index(store)


def guest_client():
    client = TestClient(main.app)
    client.cookies.clear()
    r = client.post("/api/auth/guest")
    assert r.json() == {"email": None, "guest": True, "messages_left": settings.guest_messages}
    return client


@pytest.fixture
def no_ip_limit(monkeypatch):
    """The test database may hold real counts from today, so only test the per-guest limit."""
    monkeypatch.setattr(main, "guest_limits", lambda request, user: {auth.guest_key(user): 3})
    monkeypatch.setattr(settings, "guest_messages", 3)


def test_guest_can_chat_and_keep_it_by_signing_up(api, database, no_ip_limit):
    api("one", "two")
    guest = guest_client()
    first = guest.post("/api/chat", json={"message": "hi"}).json()
    assert first["messages_left"] == 2
    old_cookie = guest.cookies["kanakku_session"]
    api.emails.append(f"test-{uuid.uuid4().hex}@example.com")
    body = {"email": api.emails[-1], "password": "long enough"}
    assert guest.post("/api/auth/signup", json=body).json() == {"email": body["email"], "guest": False, "messages_left": None}
    assert guest.get("/api/conversations").json()[0]["id"] == first["conversation"]["id"]
    assert guest.cookies["kanakku_session"] != old_cookie
    assert database.session_user(auth._hash(old_cookie)) is None
    assert database.find_user(body["email"])["expires_at"] is None   # no longer deleted after a day


def test_guest_chats_move_on_login(api, database, no_ip_limit):
    account, _ = api("mine", "from the guest")
    account.post("/api/chat", json={"message": "account chat"})
    guest = guest_client()
    guest.post("/api/chat", json={"message": "guest chat"})
    guest_id = database.session_user(auth._hash(guest.cookies["kanakku_session"]))["id"]
    database.add_attempt(guest_id, "Fractions", "p", True)
    wrong = guest.post("/api/auth/login", json={"email": api.emails[0], "password": "wrong"})
    assert wrong.status_code == 401 and len(guest.get("/api/conversations").json()) == 1
    guest.post("/api/auth/login", json={"email": api.emails[0], "password": "long enough"})
    assert {c["title"] for c in guest.get("/api/conversations").json()} == {"account chat", "guest chat"}
    assert guest.get("/api/progress").json()[0]["topic"] == "Fractions"
    assert database._one("SELECT 1 AS x FROM users WHERE id = %s", guest_id) is None


def test_guest_signup_with_a_taken_email_keeps_the_guest(api, no_ip_limit):
    api("hello")
    guest = guest_client()
    guest.post("/api/chat", json={"message": "hi"})
    taken = {"email": api.emails[0], "password": "long enough"}
    assert guest.post("/api/auth/signup", json=taken).status_code == 409
    assert len(guest.get("/api/conversations").json()) == 1
    guest.post("/api/auth/logout")


def test_guest_limit_and_own_key(api, no_ip_limit):
    _, llm = api(*["ok"] * 5)
    guest = guest_client()
    codes = [guest.post("/api/chat", json={"message": "hi"}).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    key = {"X-Gemini-Key": "a" * 39}
    assert guest.post("/api/chat", json={"message": "hi"}, headers=key).status_code == 200
    assert guest.post("/api/chat", json={"message": "hi"}, headers={"X-Gemini-Key": "bad key!"}).status_code == 400
    guest.post("/api/auth/logout")


def test_failed_answer_does_not_use_up_a_message(api, no_ip_limit):
    api()
    main.app.dependency_overrides[main.get_llm] = GeminiDown
    guest = guest_client()
    r = guest.post("/api/chat", json={"message": "hi"})
    assert r.status_code == 429 and "own Gemini key" in r.json()["detail"]
    assert guest.get("/api/auth/me").json()["messages_left"] == 3
    assert guest.get("/api/conversations").json() == []
    guest.post("/api/auth/logout")


def test_expired_and_departed_guests_are_deleted(api, database):
    api()
    guest = guest_client()
    guest_id = database.session_user(auth._hash(guest.cookies["kanakku_session"]))["id"]
    database._run("UPDATE users SET expires_at = now() - interval '1 minute' WHERE id = %s", guest_id)
    assert guest.get("/api/auth/me").status_code == 401
    database.delete_expired()
    assert database._one("SELECT 1 AS x FROM users WHERE id = %s", guest_id) is None
    guest = guest_client()
    guest_id = database.session_user(auth._hash(guest.cookies["kanakku_session"]))["id"]
    guest.post("/api/auth/logout")
    assert database._one("SELECT 1 AS x FROM users WHERE id = %s", guest_id) is None


def test_every_guest_limit_counts_or_none_do(database):
    a, b = f"test-a-{uuid.uuid4()}", f"test-b-{uuid.uuid4()}"
    assert database.use_guest_message({a: 5, b: 1})
    assert not database.use_guest_message({a: 5, b: 1})
    assert database.guest_messages_used(a) == 1 and database.guest_messages_used(b) == 1
    database._run("DELETE FROM guest_usage WHERE key = ANY(%s)", [a, b])


def test_limits(api):
    client, _ = api(*["ok"] * settings.chats_per_minute)
    assert client.post("/api/chat", json={"message": ""}).status_code == 422
    codes = [client.post("/api/chat", json={"message": "hi"}).status_code for _ in range(settings.chats_per_minute + 1)]
    assert codes == [200] * settings.chats_per_minute + [429]
    codes = [client.post("/api/auth/login", json={"email": "a@example.com", "password": "x"}).status_code for _ in range(11)]
    assert codes[-1] == 429


def test_login_is_required():
    main.app.dependency_overrides = {auth.get_db: lambda: FakeDB(), main.get_llm: lambda: None, main.get_index: lambda: None}
    client = TestClient(main.app)
    for method, url in [("get", "/api/conversations"), ("get", "/api/progress"), ("get", "/api/auth/me")]:
        assert getattr(client, method)(url).status_code == 401
    assert client.post("/api/chat", json={"message": "hi"}).status_code == 401
    main.app.dependency_overrides = {}


# --- eval data ---
def test_eval_sets_are_valid(index):
    folder = Path(__file__).parent.parent / "evals"
    sources = {c.source: c for c in index.chunks}
    for _, source, level in json.loads((folder / "retrieval_set.json").read_text(encoding="utf-8")):
        assert sources[source].first_class <= level <= sources[source].last_class, source
    for _, expected, _ in json.loads((folder / "maths_set.json").read_text(encoding="utf-8")):
        maths.solve_equation(expected) if "=" in expected else maths.calculate(expected)
