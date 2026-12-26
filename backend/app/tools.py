"""The tools the agent can use. Each has two halves:
  - a declaration: a name, description and JSON schema that the LLM reads
  - a method: the Python that actually runs
The LLM never runs code. It only asks, by name, and we decide.
"""
from . import maths
from .db import Database
from .retrieval import Index

TOPICS = ["Fractions", "Percentages", "Linear Equations", "Quadratic Equations", "Algebraic Identities",
          "Arithmetic Progressions", "Pythagoras Theorem", "Mensuration", "Trigonometry",
          "Probability", "Statistics", "Other"]


def _schema(**properties) -> dict:
    return {"type": "object", "properties": properties, "required": list(properties)}


def _text(description: str) -> dict:
    return {"type": "string", "description": description}


DECLARATIONS = [
    {"name": "search_notes",
     "description": "Search the maths notes for definitions, formulas, methods and worked examples. "
                    "Use before explaining any concept.",
     "parameters_json_schema": _schema(query=_text("What to look up, as a full phrase"))},
    {"name": "calculate",
     "description": "Evaluate or simplify an expression exactly. Use for all arithmetic. Angles are in "
                    "radians, so write 30 degrees as 30*pi/180.",
     "parameters_json_schema": _schema(expression=_text("For example 15/100*240 or (x^2-9)/(x-3)"))},
    {"name": "solve_equation",
     "description": "Solve a polynomial equation in one variable exactly.",
     "parameters_json_schema": _schema(equation=_text("For example x^2 - 5x + 6 = 0"))},
    {"name": "check_answer",
     "description": "Check the student's answer to a problem and record the result in their progress. "
                    "Use every time the student gives an answer.",
     "parameters_json_schema": _schema(
         problem=_text("The problem as an equation (2x+3=11) or an expression (15/100*240)"),
         student_answer=_text("Only the student's answer, for example 'x=2 or x=3'"),
         topic={"type": "string", "enum": TOPICS})},
    {"name": "get_progress",
     "description": "Get the student's mastery per topic, weakest first. Use when choosing what to practise.",
     "parameters_json_schema": {"type": "object", "properties": {}}},
]


class Toolbox:
    """The tools for one student during one request."""

    def __init__(self, index: Index, llm, db: Database, student_id: str, top_k: int):
        self.index, self.llm, self.db = index, llm, db
        self.student_id, self.top_k = student_id, top_k
        self.sources: list[dict] = []
        self.handlers = {"search_notes": self.search_notes, "calculate": maths.calculate,
                         "solve_equation": maths.solve_equation, "check_answer": self.check_answer,
                         "get_progress": self.get_progress}

    def run(self, name: str, args: dict) -> dict:
        """Errors go back to the LLM as data, so it can fix its input and retry."""
        if name not in self.handlers:
            return {"error": f"Unknown tool {name}"}
        try:
            return self.handlers[name](**args)
        except (maths.MathError, TypeError) as e:
            return {"error": str(e)}

    def search_notes(self, query: str) -> dict:
        results = []
        for c in self.index.search(query, self.llm.embed_query(query), self.top_k):
            # Numbers stay stable if a second search finds the same chunk.
            known = next((s for s in self.sources if s["id"] == c.id), None)
            if not known:
                known = {"id": c.id, "n": len(self.sources) + 1, "source": c.source, "text": c.text}
                self.sources.append(known)
            results.append({"n": known["n"], "source": c.source, "text": c.text})
        return {"results": results}

    def check_answer(self, problem: str, student_answer: str, topic: str) -> dict:
        result = maths.check_answer(problem, student_answer)
        # Recorded here in code, so a mark never depends on the LLM's opinion.
        self.db.add_attempt(self.student_id, topic if topic in TOPICS else "Other", problem, result["correct"])
        return result

    def get_progress(self) -> dict:
        return {"topics": self.db.progress(self.student_id), "available_topics": TOPICS[:-1]}
