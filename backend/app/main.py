"""The web server. It checks requests and passes them to the agent.

    uvicorn app.main:app --reload      docs: http://localhost:8000/docs
"""
import logging
import time
from collections import defaultdict, deque
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from google.genai import errors
from pydantic import BaseModel, Field

from .agent import run_agent
from .config import settings
from .db import Database
from .llm import GeminiLLM
from .retrieval import Index
from .tools import Toolbox

log = logging.getLogger("kanakku")
app = FastAPI(title="Kanakku: agentic RAG maths tutor")
ID = r"^[A-Za-z0-9-]{8,64}$"


class ChatRequest(BaseModel):
    student_id: str = Field(pattern=ID)
    session_id: str = Field(pattern=ID)
    message: str = Field(min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    text: str
    steps: list[dict]
    sources: list[dict]


# Created once on first use, then shared. Tests replace these with fakes.
@lru_cache
def get_llm() -> GeminiLLM:
    return GeminiLLM(settings.gemini_api_key, settings.chat_model, settings.embed_model, settings.embed_dims)


@lru_cache
def get_index() -> Index:
    return Index.load(settings.storage_dir, settings.embed_model, settings.embed_dims)


@lru_cache
def get_db() -> Database:
    return Database(settings.storage_dir / "kanakku.db")


@app.exception_handler(RuntimeError)
def setup_error(_: Request, e: RuntimeError):
    """Missing key or index: tell the developer exactly what to do."""
    return JSONResponse({"detail": str(e)}, status_code=503)


_recent: dict[str, deque] = defaultdict(deque)


def rate_limit(request: Request) -> None:
    """Protects the API bill. In memory, so it works for one server process."""
    now, hits = time.monotonic(), _recent[request.client.host if request.client else "?"]
    while hits and now - hits[0] > 60:
        hits.popleft()
    if len(hits) >= settings.requests_per_minute:
        raise HTTPException(429, "Too many messages. Wait a minute and try again.")
    hits.append(now)


# Plain `def`, not `async def`: Gemini and SQLite calls block, and FastAPI runs
# plain functions in a thread pool so one slow chat doesn't freeze the others.
@app.post("/api/chat", response_model=ChatResponse, dependencies=[Depends(rate_limit)])
def chat(req: ChatRequest, llm=Depends(get_llm), index=Depends(get_index), db=Depends(get_db)):
    toolbox = Toolbox(index, llm, db, req.student_id, settings.top_k)
    history = db.history(req.student_id, req.session_id, settings.history_messages)
    try:
        result = run_agent(llm, toolbox, history, req.message, settings.max_agent_steps)
    except errors.APIError as e:
        log.exception("Gemini call failed")
        if e.code == 429:
            raise HTTPException(429, "The AI's free quota is used up for now. Try again later.") from e
        raise HTTPException(502, "The AI service had a problem. Check the server log.") from e
    db.add_message(req.student_id, req.session_id, "user", req.message)
    db.add_message(req.student_id, req.session_id, "model", result.text)
    return ChatResponse(text=result.text, steps=result.steps, sources=result.sources)


@app.get("/api/progress/{student_id}")
def progress(student_id: str, db=Depends(get_db)):
    return db.progress(student_id)


@app.get("/api/health")
def health():
    return {"ok": True, "key_set": bool(settings.gemini_api_key),
            "index_built": (settings.storage_dir / "chunks.json").exists()}


# In production FastAPI also serves the built React app, so one server is enough.
if settings.frontend_dist.exists():
    app.mount("/", StaticFiles(directory=settings.frontend_dist, html=True))
