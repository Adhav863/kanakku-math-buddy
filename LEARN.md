# Learn this project in 7 days

About 2 hours a day. Each day: read one part, run it, break it, then explain it aloud without looking.
You are ready to put it on your resume when you can do every "Explain it" from memory.

## The whole thing in 30 seconds

> "Kanakku is a maths tutor. A student's question goes to an LLM that can call five tools. It can search maths notes, which is the RAG part, and it can use SymPy for exact maths, because LLMs make calculation mistakes. It loops, picking tools and reading results, until it can answer. Every checked answer is saved, so it knows which topics to practise. I measured retrieval, and the tutor with and without tools."

## Follow one message

A student types: *For x² − 5x + 6 = 0 I got 2 and 4.*

1. `main.py` checks the request and loads the recent chat history.
2. `agent.py` sends the prompt, history, message and tool list to Gemini.
3. Gemini doesn't answer. It replies: call `check_answer` with this problem and "2, 4".
4. `tools.py` runs it. `maths.py` solves the equation, gets 2 and 3, and returns `correct: false`. The attempt is saved.
5. The result goes back to Gemini, which now writes a hint about the wrong root.
6. The reply has no tool call, so the loop ends. React shows the text, the sources and the steps.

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
- **Cosine similarity:** how closely two vectors point the same way. 1 means the same direction. For unit-length vectors it is just the dot product.
- **Chunking:** cutting documents into pieces. Too big, and the useful line is buried. Too small, and it loses its context.
- **Overlap:** neighbouring PDF chunks share 40 words, so a sentence cut at one edge is whole in the other.

**Try it:** in a Python shell, embed "20% increase", "bigger by a fifth" and "area of a circle". Compare the dot products after `normalize`.

**Explain it:** Why cut notes at headings but PDFs by word count?

## Day 3: Retrieval, the heart of RAG

**Read:** `retrieval.py`, slowly. This is the most asked-about file.

- **RAG:** Retrieval-Augmented Generation. Find relevant text, give it to the LLM, and have it answer from that text.
- **BM25:** keyword scoring. Rare words count more, repeats count less and less, and long chunks get no unfair advantage.
- **Hybrid search:** both searches together, since they fail on different questions.
- **RRF:** merges two rankings by giving each chunk 1/(60 + rank) points per list. It uses ranks because the two raw scores are on different scales.

**Run:** `python -m evals.run retrieval --keyword-only` and look at the misses. One is *"distance around a round wheel"*. The notes say "circumference", so no useful word matches. That is why embeddings exist.

**Break it:** set `TOP_K=1`, restart and ask broad questions. Then try 10.

**Explain it:** Draw the RAG pipeline on paper, from PDF to cited answer.

## Day 4: Tools and the agent loop

**Read:** `agent.py`, `tools.py`

- **Tool calling:** we describe functions to the LLM. It replies with a name and arguments. **Our code** runs the function. The LLM never runs anything.
- **Agent:** an LLM in a loop that chooses its next step from the last result.
- **Chatbot or agent?** If your code fixes the steps, it is a pipeline. If the model picks them, it is an agent.
- **Errors as data:** a failed tool returns its error to the LLM, which can fix the input and retry.
- **Stopping:** the loop has a maximum of 5 steps, and the last one has tools switched off.

**Break it:** remove `calculate` from `DECLARATIONS`, restart and ask for 3478 × 926.

**Build it yourself:** add a sixth tool, such as `simplify_fraction`. You need one declaration and one method. It is the best proof that you understand it.

**Explain it:** What exactly does the LLM return when it "uses" a tool?

## Day 5: Python, FastAPI and safety

**Read:** `main.py`, `db.py`, `maths.py`

| You know (Node) | Here (Python) |
|---|---|
| Express route | `@app.post(...)` |
| Zod schema | Pydantic `BaseModel` |
| Middleware or injected service | `Depends(...)` |
| `npm install` | `pip install` inside a venv |
| Jest | pytest |

- **`def` or `async def`:** these calls block. FastAPI runs plain `def` routes in a thread pool, so one slow chat doesn't freeze the rest.
- **Untrusted input:** SymPy's own parser uses `eval()`, so text could run code on the server. `maths.py` walks a syntax tree and allows only safe nodes.
- **Prompt injection:** text in a document that tries to give the LLM orders. The prompt says tool results aren't instructions. That lowers the risk but doesn't remove it. The stronger protection is that no tool here can do anything dangerous.

**Break it:** call `maths.calculate("__import__('os').listdir()")` and `maths.calculate("9^9^9^9")`.

**Explain it:** Why is `eval()` on LLM output dangerous?

## Day 6: Evaluation

**Read:** `evals/run.py`

- **hit@4:** how often the right chunk is in the top 4.
- **MRR:** the average of 1/rank of the right chunk. Rank 1 scores 1, rank 2 scores 0.5.
- **Baseline:** what you compare against. A score alone means little.

**Run:** the full `retrieval` eval, then `maths --limit 10`, then all 50. Put your real numbers in the README.

Read every NO by hand. If tools don't help much, say so. An honest small gain with a reason sounds better in an interview than a big number you can't defend.

**Explain it:** I wrote both the notes and the test questions. Why is that a weakness, and how would you fix it?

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
With 38 small chunks, you could. It stops working with several textbooks: every message costs more, takes longer, and the useful part is harder to find. Say this openly, because it shows judgement.

**Why no vector database?**
NumPy compares a few thousand vectors almost instantly. At larger scale I'd use pgvector, which adds an approximate index such as HNSW: much faster, with a small chance of missing the best match.

**Why no LangChain?**
The loop is about 30 lines. Writing it myself meant I could see and debug every step.

**How do you reduce hallucination?**
Retrieval for facts, SymPy for calculations, citations so students can check, and evals to measure it. It is reduced and not eliminated.

**Where can it still be wrong?**
The LLM can turn a word problem into the wrong equation. SymPy then solves the wrong equation perfectly.

**How is mastery calculated?**
The percentage correct over the last 10 attempts per topic, so old mistakes fade. It is simple. It ignores difficulty and how long ago you practised.

**How would you scale it?**
PostgreSQL with pgvector in place of files and SQLite, Redis for rate limits, real login, streamed replies, and cached embeddings for repeated questions.

**What did you find hard?**
Answer from your own week. Keep a note of what confused you each day.

**Did you use AI to build it?**
Say yes. Then explain the design, what you changed and what you measured. Many teams work this way, and they are checking whether you understand it.

---

## For your resume

Fill in the blanks with your own results. Delete any line you can't explain.

**Kanakku: Agentic RAG Maths Tutor** | Python, FastAPI, Gemini, SymPy, React

- Built an LLM agent with 5 tools that retrieves maths notes, solves equations exactly and adapts practice to each student's weak topics
- Implemented hybrid retrieval (embeddings + BM25 with rank fusion), reaching __% hit@4 against an 86% keyword-only baseline on 36 test questions
- Used SymPy for calculation in place of the LLM, moving accuracy from __% to __% on a 50-problem benchmark
- Wrote an allow-listed expression parser so untrusted input never reaches `eval`, and wrote tests that run without calling the LLM
