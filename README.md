# Kanakku: an agentic RAG maths tutor

*Kanakku* is Tamil for maths. It is a tutor for classes 8 to 10 that looks up its own notes, does its maths with a real maths engine, and remembers which topics each student is weak in.

**Python · FastAPI · Gemini · hybrid RAG (embeddings + BM25) · SymPy · SQLite · React**

```
React  ──►  FastAPI  ──►  Agent loop  ◄──►  Gemini
                              │
              ┌───────────────┼────────────────┐
         search_notes    calculate /       get_progress
         (vector+BM25)   solve_equation /  (SQLite)
                         check_answer (SymPy)
```

## Why it is built this way

| Problem | What this project does |
|---|---|
| LLMs make calculation mistakes | SymPy does the maths. The LLM is told to explain and never calculate |
| LLMs state wrong facts confidently | Answers are based on retrieved notes and cite them as [1], [2] |
| Keyword search misses paraphrases | Embeddings search by meaning, and BM25 catches exact terms |
| A chatbot forgets the student | Marks are saved by code after each checked answer, and drive what to practise |
| An API key in the browser can be stolen | The key stays on the server |

## Run it

You need Python 3.11+, Node 20.19+ and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
cd backend
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
# paste your key into .env, then:
pytest                           # needs no key
python -m app.ingest             # builds the search index
uvicorn app.main:app --reload    # http://localhost:8000/docs
```

In a second terminal:

```bash
cd frontend
npm install
npm run dev                      # http://localhost:5173
```

To add a textbook, put the PDF in `backend/data/pdfs/`, run `python -m app.ingest` and restart the server. Answers then cite its page numbers. Scanned PDFs have no text to read and need OCR first.

## Results

Retrieval: 36 student-style questions, each with one correct section out of 38.

| Search | hit@1 | hit@4 | MRR |
|---|---|---|---|
| Keyword (BM25) | 72% | 86% | 0.80 |
| Vector | run it | run it | run it |
| Hybrid | run it | run it | run it |

Maths: 50 problems, bare LLM against the agent with tools: *run it*.

```bash
cd backend
python -m evals.run retrieval
python -m evals.run maths --limit 10
```

## Files

| File | Job |
|---|---|
| `backend/app/main.py` | API, input checks, rate limit |
| `backend/app/agent.py` | The agent loop and the system prompt |
| `backend/app/tools.py` | Tool declarations and handlers |
| `backend/app/chunking.py`, `ingest.py` | Documents → chunks → embeddings → index |
| `backend/app/retrieval.py` | Vector search, BM25, rank fusion |
| `backend/app/maths.py` | Safe parser and SymPy |
| `backend/app/db.py` | Progress and chat history |
| `backend/app/llm.py` | The only file that calls Gemini |
| `backend/evals/` | Test questions and scoring |

## Deploy

The `Dockerfile` builds everything into one container. On any Docker host, set `GEMINI_API_KEY` as a secret and deploy. On hosts without a persistent disk, progress is lost at each restart.

## Known limits

- There is no login. A random id in the browser stands in for one.
- The rate limiter and SQLite suit one server. PostgreSQL with pgvector, plus Redis, would be the next step.
- The maths engine covers arithmetic, basic functions and one-variable polynomial equations up to degree 4. It doesn't do proofs or geometry diagrams.
- The LLM turns a word problem into an equation. If it does that wrongly, SymPy solves the wrong equation correctly.
