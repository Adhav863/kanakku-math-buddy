# Kanakku: your math buddy

An agentic RAG tutor for Class 1 to 12 maths. It gives one hint at a time, checks every answer with a real maths engine, and shows which note an explanation came from. *Kanakku* is Tamil for maths.

It is built for parents, teachers and adults learning again (18+), because the Gemini API's terms don't allow apps for under-18s. Anyone can try it as a guest, without an account.

**Python · FastAPI · Gemini · RAG with vector search · SymPy · PostgreSQL + pgvector (Neon) · React · TypeScript**

```
React  ──►  FastAPI  ──►  Agent loop  ◄──►  Gemini (backup: Groq)
              │               │
          login and     ┌─────┼──────────────────┐
          saved chats   │     │                  │
              │    search_notes   maths tools   get_progress
              │    vector search, SymPy, in a      │
              │    class filter   timed process    │
              └──────────── PostgreSQL ────────────┘
```

## Why it is built this way

| Problem | What this project does |
|---|---|
| LLMs make calculation mistakes | SymPy does the arithmetic, algebra, calculus and matrices. The LLM explains |
| LLMs state wrong facts confidently | Explanations come from retrieved notes and cite them as [1], [2] |
| Keyword search misses paraphrases | Embeddings search by meaning |
| Many hosts wipe local files | Notes and vectors live in PostgreSQL with pgvector, next to users and chats |
| Class 12 notes confuse a Class 5 question | Every chunk is tagged with its classes and filtered before ranking |
| A hard integral can freeze a server | Maths runs in a separate process that is stopped after 10 seconds |
| Sign-up forms put people off | Guests can start at once. Their chats last 24 hours, and move to their account if they sign up or log in |
| Guests could use up the free AI quota | Daily limits per guest, per IP address and for all guests together, counted before the AI is called |
| The free AI quota can still run out | Groq takes over, and search falls back to keywords. Users can also bring their own Gemini key |
| Chats and progress must stay private | Argon2 passwords, hashed session tokens, and a user check in every query |

## Run it

You need Python 3.10+, Node 22.12+, a [Gemini API key](https://aistudio.google.com/apikey) and a free [Neon](https://neon.com) project.

```bash
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1       # Mac or Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env           # Mac or Linux: cp .env.example .env
```

Put `GEMINI_API_KEY` and `DATABASE_URL` in `backend/.env`. In Neon, the address is under **Connect > Connection string**. Then:

```bash
pytest                           # needs no key
python -m app.ingest             # puts the notes and their vectors in the database
uvicorn app.main:app --reload    # API docs at http://localhost:8000/docs
```

`GROQ_API_KEY` is optional. Without it there is no backup.

The tables are created or updated on the first visit. In a second terminal:

```bash
cd frontend
npm install
npm run dev                      # http://localhost:5173
```

## Add your own material

- **Notes:** add a `.md` file to `backend/data/notes/`. Start it with `# Topic` and `Classes: 8-10`, then use a `## Heading` for each idea.
- **PDFs:** put them in `backend/data/pdfs/`. Name one `class10-anything.pdf` to mark its class. Scanned PDFs need OCR first.

Then run `python -m app.ingest`. Only new or changed notes are embedded, and a running server picks them up by itself.

## Results

Retrieval: 77 questions written the way people ask them, each with one correct section out of 134.

| Search | hit@1 | hit@4 | MRR |
|---|---|---|---|
| Keyword, all classes | 65% | 86% | 0.74 |
| Vector, all classes | 97% | 100% | 0.99 |
| Hybrid, all classes | 84% | 92% | 0.89 |
| Keyword, class filter | 68% | 87% | 0.77 |
| Vector, class filter | **99%** | **100%** | **0.99** |
| Hybrid, class filter | 84% | 95% | 0.89 |

The app first used hybrid search. Vector search alone did better, so the app now uses that and keeps keywords as the backup. Rank fusion gives both searches an equal say, so weaker keyword matches push some right answers down. The notes and questions have the same author and the set is small, so expect lower scores on real questions.

Maths: 65 problems, the bare LLM against the agent with tools.

| | First run | After two fixes |
|---|---|---|
| Bare LLM | 63/65 (97%) | 64/65 (98%) |
| Agent with tools | 61/65 (94%) | 64/65 (98%) |

The agent lost the first run, so I read every miss. All four came from two bugs:

- **Step limit (3 misses):** the agent was still calling tools on its last step, so it never answered. It now has 8 steps instead of 5, and is told to answer on the last one.
- **Rounding (1 miss):** the calculator tool cut decimals to 6 digits, so 23304.672 became 23304.7. It now keeps 12.

The agent now gets all four right. Its one new miss was the coefficient of x^4 in (2x + 3)^7: it worked out the combination with a tool, then multiplied 35 × 16 × 27 itself and got it wrong. The prompt tells it never to do that, so a prompt alone isn't enough.

This is a tie, not a win. The bare LLM changed by one question between runs with nothing changed, so a gap of one or two means little. These problems are too easy to separate the two, and a harder set is the next step.

```bash
cd backend
python -m evals.run retrieval
python -m evals.run maths --limit 10
```

## Tests

`pytest` covers the maths engine, RAG and agent with a fake LLM. The login and chat tests need a database, and are skipped without one. To include them, set `TEST_DATABASE_URL`. They only touch users that they create, and delete them afterwards.

```powershell
$env:TEST_DATABASE_URL = "your Neon connection string"; pytest
```

## Files

| File | Job |
|---|---|
| `backend/app/main.py` | Chat routes, rate limit, serving the built site |
| `backend/app/auth.py` | Guests, sign up, log in, sessions |
| `backend/app/db.py` | Tables and SQL for users, chats and progress |
| `backend/app/vector_store.py` | Notes and vectors in pgvector |
| `backend/app/agent.py` | The agent loop and the system prompt |
| `backend/app/tools.py` | Tool declarations and handlers |
| `backend/app/chunking.py`, `ingest.py` | Documents → chunks → embeddings → database |
| `backend/app/retrieval.py` | Vector search, with BM25 keyword search as the backup |
| `backend/app/maths.py`, `worker.py` | Safe parser, SymPy, time limit |
| `backend/app/llm.py` | The only file that calls Gemini |
| `backend/app/backup.py` | Groq, and switching to it |
| `backend/evals/` | Test questions and scoring |
| `frontend/src/pages/` | Front page, login, chat |

## Deploy

The `Dockerfile` builds everything into one container. On any Docker host, set `GEMINI_API_KEY` and `DATABASE_URL` as secrets. The site must run on https, because the login cookie is only sent over https there.

An empty database is filled at the first start, which uses some Gemini quota. If you added PDFs, run ingest from your own computer against the live database instead, because PDFs aren't in the repository.

## Limits you can change

Set any of these in `backend/.env`: `GUEST_MESSAGES` (10 a day), `GUEST_MESSAGES_PER_IP` (30), `GUEST_MESSAGES_TOTAL` (200), `GUEST_HOURS` (24), `CHATS_PER_MINUTE` (20).

## Known limits

- There is no email verification or password reset yet.
- The 18+ rule is a notice on the start and sign-up pages. Nothing checks it.
- Behind some proxies the IP address can be faked, so the total for all guests is the limit that really protects the quota.
- Groq's free plan is small, so backup answers can be slow or run out.
- Per-minute limits are kept in memory, so they suit one server. Redis would be the next step.
- The notes are short and written for this project. They cover the main topics, not a full syllabus.
- The maths engine doesn't do proofs, geometry diagrams or trigonometric equations.
- The LLM turns a word problem into an equation. If it does that wrongly, SymPy solves the wrong equation correctly.
