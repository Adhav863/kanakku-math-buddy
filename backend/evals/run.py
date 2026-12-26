"""Measure the project instead of guessing.

    python -m evals.run retrieval --keyword-only   (no API key needed)
    python -m evals.run retrieval
    python -m evals.run maths --limit 10           (then drop --limit)

Free API keys have low rate limits, so --pause waits between questions.
"""
import argparse
import json
import re
import time
from pathlib import Path

from google.genai import types

from app import maths
from app.agent import run_agent
from app.chunking import load_chunks
from app.config import settings
from app.db import Database
from app.llm import GeminiLLM
from app.retrieval import BM25, Index, rrf
from app.tools import Toolbox

HERE = Path(__file__).parent
ASK = "\n\nSolve it fully. End with one line: ANSWER: <only the value, plain text such as 3/4, 2*sqrt(3), 36*pi or 2, 3>"


def get_llm():
    return GeminiLLM(settings.gemini_api_key, settings.chat_model, settings.embed_model, settings.embed_dims)


def score(name: str, rankings: list[list[int]], targets: list[int]) -> None:
    ranks = [r.index(t) + 1 if t in r else None for r, t in zip(rankings, targets)]
    n = len(ranks)
    hit = lambda k: sum(1 for r in ranks if r and r <= k) / n
    mrr = sum(1 / r for r in ranks if r) / n
    print(f"{name:<10} hit@1 {hit(1):.0%}   hit@4 {hit(4):.0%}   MRR {mrr:.2f}   ({n} questions)")


def retrieval(keyword_only: bool) -> None:
    questions = json.loads((HERE / "retrieval_set.json").read_text(encoding="utf-8"))
    if keyword_only:
        chunks = load_chunks(settings.notes_dir, settings.pdf_dir)
        bm25 = BM25([f"{c.title} {c.text}" for c in chunks])

        def keyword(q):
            s = bm25.scores(q)
            return [int(i) for i in (-s).argsort(kind="stable")[:20] if s[i] > 0]
    else:
        index = Index.load(settings.storage_dir, settings.embed_model, settings.embed_dims)
        chunks, keyword = index.chunks, index.rank_keyword
    ids = {c.title: c.id for c in chunks}
    targets = [ids[title] for _, title in questions]
    kw = [keyword(q) for q, _ in questions]
    score("keyword", kw, targets)
    if keyword_only:
        for (q, title), r, t in zip(questions, kw, targets):
            if t not in r[:4]:
                print(f"  missed: {q!r} -> {title}")
        return
    llm = get_llm()
    vec = [index.rank_vector(llm.embed_query(q)) for q, _ in questions]
    score("vector", vec, targets)
    score("hybrid", [rrf([v, k]) for v, k in zip(vec, kw)], targets)


def is_right(reply: str, expected: str) -> bool:
    lines = re.findall(r"ANSWER:\s*(.+)", reply)
    if not lines:
        return False
    answer = lines[-1].replace("$", "").strip(" *`.")
    # Models sometimes use LaTeX or units although asked not to. Don't mark that as wrong maths.
    answer = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", answer)
    answer = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", answer).replace("\\pi", "pi")
    answer = re.sub(r"\s*(%|\b(sq\.? )?(cm|m|litres?|years?|units?)\b).*$", "", answer)
    try:
        return maths.check_answer(expected, answer)["correct"]
    except maths.MathError:
        return False


def maths_eval(limit: int, pause: float) -> None:
    """The same questions to the bare LLM and to the full agent."""
    questions = json.loads((HERE / "maths_set.json").read_text(encoding="utf-8"))[:limit]
    llm = get_llm()
    index = Index.load(settings.storage_dir, settings.embed_model, settings.embed_dims)
    db = Database(settings.storage_dir / "eval.db")
    rows = []
    for i, (q, expected) in enumerate(questions, 1):
        prompt = q + ASK
        content = llm.generate([types.Content(role="user", parts=[types.Part.from_text(text=prompt)])],
                               "You are a maths tutor.")
        bare = "".join(p.text or "" for p in content.parts or [] if not p.thought)
        time.sleep(pause)
        agent = run_agent(llm, Toolbox(index, llm, db, "eval-student", settings.top_k), [], prompt,
                          settings.max_agent_steps)
        time.sleep(pause)
        row = {"question": q, "expected": expected, "bare_ok": is_right(bare, expected),
               "agent_ok": is_right(agent.text, expected), "tools": [s["tool"] for s in agent.steps],
               "bare": bare, "agent": agent.text}
        rows.append(row)
        print(f"{i:>2}. bare {'ok ' if row['bare_ok'] else 'NO '} agent {'ok ' if row['agent_ok'] else 'NO '} {q}")
    n = len(rows)
    for key, name in (("bare_ok", "Bare LLM"), ("agent_ok", "Agent with tools")):
        right = sum(r[key] for r in rows)
        print(f"{name}: {right}/{n} ({right / n:.0%})")
    out = HERE / "results.json"
    out.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Read every NO in {out}: some may be formatting problems, not wrong maths.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("which", choices=["retrieval", "maths"])
    p.add_argument("--keyword-only", action="store_true")
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--pause", type=float, default=5)
    a = p.parse_args()
    retrieval(a.keyword_only) if a.which == "retrieval" else maths_eval(a.limit, a.pause)
