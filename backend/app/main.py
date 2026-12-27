"""The web server. It checks requests and passes them to the agent.

    uvicorn app.main:app --reload      docs: http://localhost:8000/docs
"""
import hashlib
import hmac
import logging
import re
from functools import lru_cache
from uuid import UUID

import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from google.genai import errors
from pydantic import BaseModel, Field

from . import auth
from .agent import run_agent
from .auth import current_user, describe, get_db, guest_key, limiter
from .backup import AIUnavailable, FallbackLLM, GroqLLM
from .chunking import topics_by_class
from .config import settings
from .llm import GeminiLLM
from .retrieval import Index
from .tools import Toolbox

log = logging.getLogger("uvicorn.error")
app = FastAPI(title="Kanakku: agentic RAG maths tutor")
app.include_router(auth.router)


class ChatRequest(BaseModel):
    conversation_id: UUID | None = None  # None starts a new chat
    class_level: int | None = Field(None, ge=1, le=12)
    message: str = Field(min_length=1, max_length=2000)


class Rename(BaseModel):
    title: str = Field(min_length=1, max_length=80)


# Created once on first use, then shared. Tests replace these with fakes.
def _gemini(api_key: str, attempts: int) -> GeminiLLM:
    return GeminiLLM(api_key, settings.chat_model, settings.embed_model, settings.embed_dims, attempts)


@lru_cache
def _site_llms() -> tuple[GeminiLLM, GroqLLM | None]:
    if not settings.groq_api_key:
        return _gemini(settings.gemini_api_key, attempts=4), None
    # With a backup ready, there is no point in waiting long for Gemini.
    return _gemini(settings.gemini_api_key, attempts=1), GroqLLM(settings.groq_api_key, settings.groq_model)


def own_key(x_gemini_key: str | None = Header(None)) -> str | None:
    """A user's own Gemini key. It is used for this one request, and never saved or logged."""
    if x_gemini_key and not re.fullmatch(r"[\w.-]{20,200}", x_gemini_key):
        raise HTTPException(400, "That doesn't look like a Gemini key. Check it or remove it.")
    return x_gemini_key or None


def get_llm(key: str | None = Depends(own_key)):
    if key:
        return _gemini(key, attempts=2)
    gemini, groq = _site_llms()
    return FallbackLLM(gemini, groq) if groq else gemini


_index: tuple | None = None  # (when it was built, the index)


def get_index(db=Depends(get_db)) -> Index:
    """The notes are kept in memory, and read again only when ingest has changed them."""
    global _index
    info = db.index_info()
    if not info:
        raise RuntimeError("The notes aren't in the database yet. Run: python -m app.ingest")
    # Vectors from different models can't be compared, so refuse a mismatch.
    if (info["embed_model"], info["dims"]) != (settings.embed_model, settings.embed_dims):
        raise RuntimeError("Embedding settings changed. Run: python -m app.ingest")
    current = _index
    if current is None or current[0] != info["built_at"]:
        _index = current = (info["built_at"], db.load_index())
    return current[1]


@app.exception_handler(RuntimeError)
def setup_error(_: Request, e: RuntimeError):
    """Missing key, database address or index: tell the developer exactly what to do."""
    return JSONResponse({"detail": str(e)}, status_code=503)


@app.exception_handler(psycopg.OperationalError)
def database_error(_: Request, e: psycopg.OperationalError):
    log.error("Database problem: %s", e)
    return JSONResponse({"detail": "Can't reach the database. Check DATABASE_URL and the server log."}, status_code=503)


@app.exception_handler(psycopg.errors.ForeignKeyViolation)
def session_changed(_: Request, e: psycopg.errors.ForeignKeyViolation):
    """A guest logged in or left in another tab while an answer was being written."""
    return JSONResponse({"detail": "Your session changed. Refresh the page and try again."}, status_code=401)


def guest_limits(request: Request, user: dict) -> dict[str, int]:
    # The IP address is stored only as a keyed hash, and deleted the next day.
    ip = request.client.host if request.client else "?"
    ip_hash = hmac.new(settings.database_url.encode(), ip.encode(), hashlib.sha256).hexdigest()
    return {guest_key(user): settings.guest_messages, f"ip:{ip_hash}": settings.guest_messages_per_ip,
            "all": settings.guest_messages_total}


def ai_error(code: int | None, has_own_key: bool) -> HTTPException:
    if has_own_key and code in (400, 401, 403):
        return HTTPException(400, "Gemini didn't accept your key. Check it or remove it.")
    if code == 429:
        return HTTPException(429, "Your Gemini key has reached its limit. Try again later." if has_own_key else
                             "The free AI quota is used up for now. Try again later, or add your own Gemini key.")
    return HTTPException(502, "The AI service had a problem. Try again in a moment.")


NOT_FOUND = HTTPException(404, "That chat doesn't exist.")


# Plain `def`, not `async def`: Gemini and database calls block, and FastAPI runs
# plain functions in a thread pool so one slow chat doesn't freeze the others.
@app.post("/api/chat")
def chat(req: ChatRequest, request: Request, user=Depends(current_user), db=Depends(get_db),
         llm=Depends(get_llm), index=Depends(get_index), key=Depends(own_key)):
    limiter.check(f"chat:{user['id']}", settings.chats_per_minute)
    message = req.message.strip()
    if not message:
        raise HTTPException(422, "Type a question first.")
    history = []
    if req.conversation_id:
        if not db.conversation(user["id"], req.conversation_id):
            raise NOT_FOUND
        history = db.messages(req.conversation_id, settings.history_messages)

    # Someone using their own key doesn't touch the shared quota, so guest limits don't apply.
    limits = guest_limits(request, user) if user["email"] is None and not key else {}
    if limits and not db.use_guest_message(limits):
        raise HTTPException(429, "You've reached today's guest limit. Create a free account to keep going, "
                                 "or add your own Gemini key.")

    toolbox = Toolbox(index, llm, db, user["id"], settings.top_k, req.class_level)
    try:
        result = run_agent(llm, toolbox, history, message, settings.max_agent_steps)
    except (errors.APIError, AIUnavailable) as e:
        if limits:
            db.return_guest_message(list(limits))
        log.error("AI call failed: %s", e.code if key else e)
        raise ai_error(e.code, bool(key)) from None

    title = message if len(message) <= 60 else message[:59].rstrip() + "…"
    saved = db.save_turn(user["id"], req.conversation_id, title, req.class_level,
                         message, result.text, result.steps, result.sources)
    if not saved:
        raise NOT_FOUND
    return {"conversation": saved, "text": result.text, "steps": result.steps, "sources": result.sources,
            "messages_left": describe(user, db)["messages_left"]}


@app.get("/api/conversations")
def list_conversations(user=Depends(current_user), db=Depends(get_db)):
    return db.conversations(user["id"])


@app.get("/api/conversations/{conversation_id}")
def open_conversation(conversation_id: UUID, user=Depends(current_user), db=Depends(get_db)):
    found = db.conversation(user["id"], conversation_id)
    if not found:
        raise NOT_FOUND
    return {**found, "messages": db.messages(conversation_id)}


@app.patch("/api/conversations/{conversation_id}", status_code=204)
def rename_conversation(conversation_id: UUID, body: Rename, user=Depends(current_user), db=Depends(get_db)):
    if not db.rename_conversation(user["id"], conversation_id, body.title.strip() or "Untitled chat"):
        raise NOT_FOUND


@app.delete("/api/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: UUID, user=Depends(current_user), db=Depends(get_db)):
    if not db.delete_conversation(user["id"], conversation_id):
        raise NOT_FOUND


@app.get("/api/progress")
def progress(user=Depends(current_user), db=Depends(get_db)):
    return db.progress(user["id"])


@lru_cache
def _topics():
    return topics_by_class(settings.notes_dir)


@app.get("/api/topics")
def topics():
    """Public: the front page shows what each class covers."""
    return _topics()


@app.get("/api/health")
def health():
    return {"ok": True, "key_set": bool(settings.gemini_api_key), "backup_set": bool(settings.groq_api_key),
            "database_set": bool(settings.database_url)}


# In production FastAPI also serves the built React app, so one server is enough.
if settings.frontend_dist.exists():
    DIST = settings.frontend_dist.resolve()

    @app.get("/{path:path}", include_in_schema=False)
    def frontend(path: str):
        if path.startswith("api/"):
            raise HTTPException(404, "Not found")
        file = (DIST / path).resolve()
        if path and file.is_relative_to(DIST) and file.is_file():
            return FileResponse(file)
        return FileResponse(DIST / "index.html")  # React Router handles /learn and /login
