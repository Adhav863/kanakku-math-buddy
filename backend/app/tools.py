"""The tools the agent can use. Each has two halves:
  - a declaration: a name, description and JSON schema that the LLM reads
  - a handler: the Python that actually runs
The LLM never runs code. It only asks, by name, and we decide.
"""
from . import maths
from .retrieval import Index
from .worker import worker


def _text(description: str) -> dict:
    return {"type": "string", "description": description}


def _tool(name: str, description: str, optional: tuple = (), **properties) -> dict:
    return {"name": name, "description": description, "parameters_json_schema": {
        "type": "object", "properties": properties, "required": [p for p in properties if p not in optional]}}


VARIABLE = _text("A single letter, usually x")


def declarations(topics: list[str]) -> list[dict]:
    return [
        _tool("search_notes",
              "Search the maths notes for definitions, formulas, methods and worked examples. "
              "Use before explaining any concept.",
              query=_text("What to look up, as a full phrase")),
        _tool("calculate",
              "Evaluate or simplify an expression exactly. Use for all arithmetic. Angles are in radians, so write "
              "30 degrees as 30*pi/180. ln(x) is the natural log and log10(x) is base 10.",
              expression=_text("For example 15/100*240, factorial(5)/factorial(3) or (x^2-9)/(x-3)")),
        _tool("solve_equation", "Solve a polynomial equation in one variable exactly.",
              equation=_text("For example x^2 - 5x + 6 = 0")),
        _tool("differentiate", "Find a derivative exactly.",
              expression=_text("For example x^2*sin(x)"), variable=VARIABLE),
        _tool("integrate", "Find an integral exactly. Leave out both limits for an indefinite integral.",
              optional=("lower", "upper"), expression=_text("For example x*e^x"), variable=VARIABLE,
              lower=_text("Lower limit"), upper=_text("Upper limit")),
        _tool("limit", "Find a limit exactly.", expression=_text("For example sin(x)/x"), variable=VARIABLE,
              approaches=_text("For example 0, infinity or -infinity")),
        _tool("matrix", "Matrix arithmetic up to 4 by 4.", optional=("b",),
              operation={"type": "string", "enum": ["add", "subtract", "multiply", "transpose", "determinant", "inverse"]},
              a=_text("Rows separated by ; and entries by , as in 1, 2; 3, 4"),
              b=_text("The second matrix, for add, subtract and multiply")),
        _tool("check_answer",
              "Check the learner's answer to a problem and record the result in their progress. "
              "Use every time the learner gives an answer.",
              optional=("variable",),
              kind={"type": "string", "enum": ["value", "solve", "derivative", "integral"],
                    "description": "value of an expression, solve an equation, or the derivative or "
                                   "indefinite integral of an expression"},
              problem=_text("The equation (2x+3=11) or the expression (15/100*240, or x^2 to differentiate)"),
              student_answer=_text("Only the learner's answer, for example 'x=2 or x=3'"),
              variable=VARIABLE,
              topic={"type": "string", "enum": [*topics, "Other"]}),
        _tool("get_progress",
              "Get the learner's mastery per topic, weakest first. Use when choosing what to practise."),
    ]


class Toolbox:
    """The tools for one learner during one request."""

    def __init__(self, index: Index, llm, db, user_id, top_k: int, class_level: int | None = None):
        self.index, self.llm, self.db = index, llm, db
        self.user_id, self.top_k, self.class_level = user_id, top_k, class_level
        self.topics = index.topics(class_level)
        self.declarations = declarations(self.topics)
        self.sources: list[dict] = []
        self.handlers = {"search_notes": self.search_notes, "check_answer": self.check_answer,
                         "get_progress": self.get_progress}
        for function in (maths.calculate, maths.solve_equation, maths.differentiate,
                         maths.integrate, maths.limit, maths.matrix):
            self.handlers[function.__name__] = lambda function=function, **args: worker.run(_call, function, args)

    def run(self, name: str, args: dict) -> dict:
        """Errors go back to the LLM as data, so it can fix its input and retry."""
        if name not in self.handlers:
            return {"error": f"Unknown tool {name}"}
        try:
            return self.handlers[name](**args)
        except (ValueError, TypeError, ArithmeticError, NotImplementedError, AttributeError) as e:
            return {"error": str(e) or "Could not work that out"}

    def search_notes(self, query: str) -> dict:
        results = []
        for c in self.index.search(query, self.llm.embed_query(query), self.top_k, self.class_level):
            # Numbers stay stable if a second search finds the same chunk.
            known = next((s for s in self.sources if s["id"] == c.id), None)
            if not known:
                known = {"id": c.id, "n": len(self.sources) + 1, "source": c.source, "text": c.text}
                self.sources.append(known)
            results.append({"n": known["n"], "source": c.source, "text": c.text})
        return {"results": results}

    def check_answer(self, topic: str, **args) -> dict:
        result = worker.run(_call, maths.check_answer, args)
        # Recorded here in code, so a mark never depends on the LLM's opinion.
        self.db.add_attempt(self.user_id, topic if topic in self.topics else "Other", args["problem"], result["correct"])
        return result

    def get_progress(self) -> dict:
        return {"topics": self.db.progress(self.user_id), "available_topics": self.topics}


def _call(function, args: dict) -> dict:
    """Runs inside the worker process."""
    return function(**args)
