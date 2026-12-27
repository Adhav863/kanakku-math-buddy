# Learn this project in 7 days

About 2 hours a day. Each day: read one part, run it, break it, then explain it aloud without looking.
You are ready to put it on your resume when you can do every "Explain it" from memory.

## The whole thing in 30 seconds

> "Kanakku is a tutor for Class 1 to 12 maths. A question goes to an LLM that can call nine tools. It can search maths notes filtered by class, which is the RAG part, and it can use SymPy for exact maths, because LLMs make calculation mistakes. It loops, picking tools and reading results, until it can answer. Every checked answer is saved, so it knows which topics to practise. I measured retrieval, and the tutor with and without tools."

## Follow one message

Someone types: *For x² − 5x + 6 = 0 I got 2 and 4.*

1. `auth.py` finds the user or guest from the session cookie. `main.py` checks the chat is theirs and loads its recent messages.
2. `agent.py` sends the prompt, history, message and tool list to Gemini.
3. Gemini doesn't answer. It replies: call `check_answer` with this problem and "2, 4".
4. `tools.py` runs it. `maths.py` solves the equation in a separate process, gets 2 and 3, and returns `correct: false`. The attempt is saved.
5. The result goes back to Gemini, which now writes a hint about the wrong root.
6. The reply has no tool call, so the loop ends. The question and answer are saved together, and React shows the text, the sources and the steps.

---

## Day 1: Run it, and LLM basics

**Read:** `llm.py`, `config.py`

- **LLM:** a model that predicts the next token, again and again. It produces likely text, which is not always true text.
- **Token:** a piece of a word. You pay per token, both in and out.
- **Context window:** the most tokens the model can read at once.
- **No memory:** each API call starts blank. The app resends old messages every time.
- **System prompt:** standing instructions sent with every call.
- **Hallucination:** a fluent, confident, wrong answer.

**Break it:** set `HISTORY_MESSAGES=0` in `.env`, restart, and refer back to your last message.

**Explain it:** Why does a chatbot seem to remember, when the model has no memory?

## Day 2: Embeddings and chunking

**Read:** `chunking.py`, `ingest.py`

- **Embedding:** a list of numbers (768 here) that represents meaning. Similar meanings give vectors pointing in similar directions.
- **Cosine similarity:** how closely two vectors point the same way. 1 means the same direction. pgvector's `<=>` gives the cosine *distance*, which is 1 minus this, so smaller is better.
- **Chunking:** cutting documents into pieces. Too big, and the useful line is buried. Too small, and it loses its context.
- **Overlap:** neighbouring PDF chunks share 40 words, so a sentence cut at one edge is whole in the other.

**Try it:** in a Python shell, embed "20% increase", "bigger by a fifth" and "area of a circle". Divide each vector by its length, then compare the dot products.

- **Metadata:** facts stored with a chunk, here its topic and classes. Search can filter on them.

**Explain it:** Why cut notes at headings but PDFs by word count?

## Day 3: Retrieval, the heart of RAG

**Read:** `vector_store.py`, then `retrieval.py`, slowly. These are the most asked-about files.

- **RAG:** Retrieval-Augmented Generation. Find relevant text, give it to the LLM, and have it answer from that text.
- **pgvector:** a PostgreSQL extension that stores vectors and finds the closest ones with `ORDER BY embedding <=> question`.
- **Exact or approximate:** we compare every note, which is exact and takes about 2 ms for 134 notes. An HNSW index is much faster for millions, but can miss the best match.
- **BM25:** keyword scoring. Rare words count more, repeats count less and less, and long chunks get no unfair advantage.
- **Hybrid search:** both searches together. It is common advice, because they often fail on different questions. We tried it and dropped it, because vector search alone scored higher.
- **Pre-filtering:** chunks above the chosen class are dropped *before* ranking. If you ranked first and filtered after, all the top results might be thrown away.
- **RRF:** how hybrid search merges two rankings, giving each chunk 1/(60 + rank) points per list. It uses ranks because the two raw scores are on different scales. The code is in `evals/run.py`.

**Run:** `python -m evals.run retrieval --keyword-only` and look at the misses. One is *"distance around a round wheel"*. The notes say "circumference", so no useful word matches. That is why embeddings exist. Now ask the app *"how much space is inside a round shape"*. Keyword search never finds the Circles note, and ranks "Rounding and estimating" second because of the word "round".

**Break it:** set `TOP_K=1`, restart and ask broad questions. Then try 10. Next, ask about integrals with the level set to Class 5, then Class 12, and compare the sources.

**Explain it:** Draw the RAG pipeline on paper, from PDF to cited answer.

## Day 4: Tools and the agent loop

**Read:** `agent.py`, `tools.py`

- **Tool calling:** we describe functions to the LLM. It replies with a name and arguments. **Our code** runs the function. The LLM never runs anything.
- **Agent:** an LLM in a loop that chooses its next step from the last result.
- **Chatbot or agent?** If your code fixes the steps, it is a pipeline. If the model picks them, it is an agent.
- **Errors as data:** a failed tool returns its error to the LLM, which can fix the input and retry.
- **Stopping:** the loop has a maximum of 5 steps, and the last one has tools switched off.

- **Fallback:** `backup.py` switches to Groq when Gemini is out of quota. It translates messages between the two formats, so the agent loop didn't change at all.
- **Graceful degradation:** if embeddings fail, search still works with keywords only. A weaker answer is better than none.

**Break it:** remove `calculate` from `DECLARATIONS`, restart and ask for 3478 × 926.

**Build it yourself:** add a tenth tool, such as `mean_median_mode`. You need one function in `maths.py`, one declaration, and its name in the `Toolbox` list. It is the best proof that you understand it.

**Explain it:** What exactly does the LLM return when it "uses" a tool?

## Day 5: Login, PostgreSQL and safety

**Read:** `auth.py`, `db.py`, then `parse` in `maths.py`, and `worker.py`

| You know (Node) | Here (Python) |
|---|---|
| Express route | `@app.post(...)` |
| Zod schema | Pydantic `BaseModel` |
| Auth middleware | `Depends(current_user)` |
| `pg` pool | `psycopg_pool.ConnectionPool` |
| `npm install` | `pip install` inside a venv |
| Jest | pytest |

- **Password hashing:** Argon2 is slow on purpose, so guessing millions of passwords is expensive.
- **Sessions:** the browser holds a random token and the database holds only its hash. Logging out deletes the row, so the token stops working at once.
- **Guests:** a guest is a row in `users` with no email and an expiry time. Signing up fills in the email on the same row, so nothing has to be copied. Logging in to an existing account moves the chats across in one transaction.
- **Count before you spend:** a guest message is counted before the AI is called, and given back if the AI fails. Counting afterwards would let someone send 50 messages at once.
- **Authorization:** login proves who you are. Every chat query also has `user_id` in it, which proves the chat is yours.
- **Transaction:** a question and its answer are saved together, or not at all.
- **Untrusted input:** SymPy's own parser uses `eval()`, so text could run code on the server. `maths.py` walks a syntax tree and allows only safe nodes.
- **Time limit:** Python can't stop a thread, but it can stop a process. That is why the maths runs in one.
- **Prompt injection:** text in a document that tries to give the LLM orders. The prompt says tool results aren't instructions. That lowers the risk but doesn't remove it. The stronger protection is that no tool here can do anything dangerous.

**Break it:** log in as two users in two browsers, and paste one user's chat address into the other. You should get "That chat doesn't exist."

**Explain it:** Why does it answer 404 and not 403?

## Day 6: Evaluation

**Read:** `evals/run.py`

- **hit@4:** how often the right chunk is in the top 4.
- **MRR:** the average of 1/rank of the right chunk. Rank 1 scores 1, rank 2 scores 0.5.
- **Baseline:** what you compare against. A score alone means little.

**Run:** the full `retrieval` eval, then `maths --limit 10`, then all 65. Put your real numbers in the README.

Read every NO by hand. If tools don't help much, say so. An honest small gain with a reason sounds better in an interview than a big number you can't defend.

Our results with the class filter: keyword 87% hit@4, hybrid 95%, vector 100%. Hybrid lost because it gives both searches an equal vote, so wrong keyword matches push right notes down.

The class filter only moves keyword hit@4 from 86% to 87%. Be ready to say why: most wrong matches come from the same class, not a higher one. The filter still matters for the wording and level of the answer.

**Explain it:** The same author wrote both the notes and the test questions. Why is that a weakness, and how would you fix it?

## Day 7: Ship and rehearse

1. Push to GitHub. First run `git status` and check that `.env` is not listed.
2. Add a screenshot and your numbers to the README.
3. Deploy with the Dockerfile.
4. Record yourself giving the 30-second pitch, then answer the questions below aloud.

---

## Interview questions

**Why RAG and not fine-tuning?**
RAG adds knowledge you can update by changing a file, and it can cite sources. Fine-tuning suits changing style or behaviour. It is slower to update and can't show where a fact came from.

**Why not put all the notes in the prompt?**
With 134 small chunks, you almost could. It stops working with several textbooks: every message costs more, takes longer, and the useful part is harder to find. Say this openly, because it shows judgement.

**Which vector database did you use, and why?**
PostgreSQL with pgvector. I started with NumPy files because the data was small. Before deploying I moved, because many hosts wipe local files and I already used PostgreSQL. I checked that both gave the same rankings. A dedicated one such as Pinecone or Qdrant makes sense at a much larger scale.

**Why not hybrid search?**
I built it first, because it's the usual advice. On 77 questions, vector search alone reached 100% hit@4 and hybrid 95%, so I switched and kept keywords as the backup for when embeddings fail. My set is small and has few searches for exact names or codes, where keywords help most, so I'd test again with real questions.

**Why no HNSW index?**
With 134 notes, comparing them all is exact and fast. HNSW is approximate, and filters such as class can make it return too few results. I'd add it when searches became slow, and measure what it misses.

**Why no LangChain?**
The loop is about 30 lines. Writing it myself meant I could see and debug every step.

**How do you reduce hallucination?**
Retrieval for facts, SymPy for calculations, citations so students can check, and evals to measure it. It is reduced and not eliminated.

**Where can it still be wrong?**
The LLM can turn a word problem into the wrong equation. SymPy then solves the wrong equation perfectly.

**How is mastery calculated?**
The percentage correct over the last 10 attempts per topic, so old mistakes fade. It is simple. It ignores difficulty and how long ago you practised.

**Why PostgreSQL and not MongoDB?**
Users, chats and progress are relational, and foreign keys keep them consistent. The flexible parts, tool steps and sources, are JSONB columns.

**Why a session cookie and not a JWT in localStorage?**
Page scripts can't read an HttpOnly cookie, and a session can be ended at once by deleting its row. A JWT normally stays valid until it expires.

**Why is it only for adults?**
The Gemini API's terms don't allow apps aimed at under-18s. I read the terms and changed the audience to parents, teachers and adult learners.

**What if Gemini goes down?**
Groq takes over for that whole answer. I don't switch back halfway, because Gemini rejects tool calls that it didn't write. Embeddings have no backup, since another model's vectors can't be compared with mine, so search uses keywords only.

**How do you handle a user's own API key?**
It stays in their browser tab and comes with each request. The server uses it once and never saves or logs it. The site needs https, because the key passes through my server.

**How do you stop guests from abusing it?**
Three daily limits: per guest, per IP and for all guests. Someone can clear cookies to get past the first, and may change IP to get past the second. The total is the one that protects my quota.

**How would you scale it?**
Add an HNSW index once there are many notes, use Redis for rate limits, stream the replies, and cache embeddings for repeated questions.

**What did you find hard?**
Answer from your own week. Keep a note of what confused you each day.

**Did you use AI to build it?**
Say yes. Then explain the design, what you changed and what you measured. Many teams work this way, and they are checking whether you understand it.

---

## For your resume

Fill in the blanks with your own results. Delete any line you can't explain.

**Kanakku: Agentic RAG Maths Tutor** | Python, FastAPI, Gemini, PostgreSQL, pgvector, SymPy, React, TypeScript

- Built an LLM agent with 9 tools that retrieves maths notes, solves algebra and calculus exactly, and adapts practice to each user's weak topics
- Built and measured three retrieval methods on 77 test questions, and chose pgvector search over hybrid (100% vs 95% hit@4, against an 87% keyword baseline)
- Used SymPy for calculation in place of the LLM, moving accuracy from __% to __% on a 65-problem benchmark
- Added guest access that upgrades to an account without losing chats, and automatic fallback to a second AI provider when quota runs out
- Built login with Argon2 and server-side sessions, per-user chat history in PostgreSQL, and time-limited maths in separate processes
