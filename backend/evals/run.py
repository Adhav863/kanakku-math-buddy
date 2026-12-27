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
from collections import Counter
from pathlib import Path

from google.genai import types

from app import maths
from app.agent import run_agent
from app.chunking import load_chunks
from app.config import settings
from app.db import Database
from app.llm import GeminiLLM
from app.main import get_index
from app.retrieval import Index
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
    print(f"{name:<22} hit@1 {hit(1):.0%}   hit@4 {hit(4):.0%}   MRR {mrr:.2f}   ({n} questions)")


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion: each list gives a chunk 1/(k + rank) points.
    This is how hybrid search merges two rankings. The app doesn't use it, because
    it scored lower than vector search alone. It uses ranks because BM25 and cosine scores are on different scales."""
    points: Counter = Counter()
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            points[idx] += 1 / (k + rank)
    return [idx for idx, _ in points.most_common()]


def retrieval(keyword_only: bool) -> None:
    """Each search is scored with and without the class filter."""
    questions = json.loads((HERE / "retrieval_set.json").read_text(encoding="utf-8"))
    if keyword_only:
        chunks = load_chunks(settings.notes_dir, settings.pdf_dir)
        index = Index(chunks)
    else:
        index = get_index(Database(settings.database_url, settings.embed_dims))
        llm = get_llm()
        vectors = [llm.embed_query(q) for q, _, _ in questions]
    ids = {c.source: c.id for c in index.chunks}
    targets = [ids[source] for _, source, _ in questions]

    for label, use_class in (("all classes", False), ("class filter", True)):
        levels = [c if use_class else None for _, _, c in questions]
        kw = [index.rank_keyword(q, level) for (q, _, _), level in zip(questions, levels)]
        score(f"keyword, {label}", kw, targets)
        if not keyword_only:
            vec = [index.rank_vector(v, level) for v, level in zip(vectors, levels)]
            score(f"vector,  {label}", vec, targets)
            score(f"hybrid,  {label}", [rrf([v, k]) for v, k in zip(vec, kw)], targets)
    if keyword_only:
        print("Missed with the filter on. No shared words is the usual reason, and what embeddings fix:")
        for (q, source, _), r, t in zip(questions, kw, targets):
            if t not in r[:4]:
                print(f"  {q!r} -> {source}")


def is_right(reply: str, expected: str) -> bool:
    lines = re.findall(r"ANSWER:\s*(.+)", reply)
    if not lines:
        return False
    answer = lines[-1].replace("$", "").strip(" *`.")
    # Models sometimes use LaTeX or units although asked not to. Don't mark that as wrong maths.
    answer = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", answer)
    answer = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", answer).replace("\\pi", "pi")
    answer = re.sub(r"\s*(%|°|\b(sq\.? )?(cm|m|litres?|years?|units?|degrees?|ways)\b).*$", "", answer)
    try:
        return maths.check_answer(expected, answer)["correct"]
    except maths.MathError:
        return False


class NoDatabase:
    """The eval must not write to your real progress."""
    def add_attempt(self, *args): pass
    def progress(self, user_id): return []


def maths_eval(limit: int, pause: float) -> None:
    """The same questions to the bare LLM and to the full agent."""
    questions = json.loads((HERE / "maths_set.json").read_text(encoding="utf-8"))[:limit]
    llm = get_llm()
    index = get_index(Database(settings.database_url, settings.embed_dims))
    rows = []
    for i, (q, expected, class_level) in enumerate(questions, 1):
        prompt = q + ASK
        content = llm.generate([types.Content(role="user", parts=[types.Part.from_text(text=prompt)])],
                               "You are a maths tutor.")
        bare = "".join(p.text or "" for p in content.parts or [] if not p.thought)
        time.sleep(pause)
        agent = run_agent(llm, Toolbox(index, llm, NoDatabase(), "eval", settings.top_k, class_level), [], prompt,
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
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--pause", type=float, default=5)
    a = p.parse_args()
    retrieval(a.keyword_only) if a.which == "retrieval" else maths_eval(a.limit, a.pause)
