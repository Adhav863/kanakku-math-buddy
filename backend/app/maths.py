"""The maths engine. SymPy does exact algebra; the LLM only explains.

Input text comes from an LLM or a student, so it is untrusted. SymPy's own
parser uses eval(), which could run any Python code. Instead we parse the text
to a syntax tree and convert only the node types we allow.
"""
import ast
import re

import sympy as sp

FUNCTIONS = {"sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "sec": sp.sec,
             "cosec": sp.csc, "cot": sp.cot, "asin": sp.asin, "acos": sp.acos, "atan": sp.atan,
             "exp": sp.exp, "ln": sp.log, "log": sp.log, "lg": lambda x: sp.log(x, 10),
             "abs": sp.Abs, "factorial": sp.factorial}
CONSTANTS = {"pi": sp.pi, "e": sp.E}


class MathError(ValueError):
    """The input isn't maths we support. The message goes back to the LLM."""


def parse(text: str) -> sp.Expr:
    s = text.strip()
    if not s or len(s) > 200:
        raise MathError("Expression is empty or too long")
    for old, new in {"^": "**", "×": "*", "÷": "/", "−": "-", "π": "pi", "√": "sqrt",
                     "²": "**2", "³": "**3", "₹": "", "°": "*pi/180"}.items():
        s = s.replace(old, new)
    s = s.replace("log10(", "lg(")                                  # the 10 isn't a number here
    s = re.sub(r"\b(sin|cos|tan|sec|cosec|cot|ln|log)\s+([a-z0-9]+)\b", r"\1(\2)", s)  # sin x -> sin(x)
    s = re.sub(r"sqrt\s*(\d+(?:\.\d+)?|[a-z]\b)", r"sqrt(\1)", s)  # sqrt2 -> sqrt(2)
    s = re.sub(r"(?<=\d),(?=\d{2,3}\b)", "", s)                     # 1,00,000 -> 100000
    s = re.sub(r"(\d(?:\.\d+)?)%", r"\1/100", s)
    s = re.sub(r"(\d)\s*(?=[a-zA-Z(])", r"\1*", s)                  # 2x -> 2*x
    s = re.sub(r"\)\s*(?=[a-zA-Z0-9(])", ")*", s)                   # (a)(b) -> (a)*(b)
    s = re.sub(r"\b([a-zA-Z])\s*\(", r"\1*(", s)                    # x(x+1) -> x*(x+1)
    try:
        tree = ast.parse(s, mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise MathError(f"Could not read '{text}' as maths") from None
    expr = _convert(tree)
    if len(expr.free_symbols) > 3:
        raise MathError("Use at most 3 variables")
    if expr.has(sp.zoo, sp.nan, sp.oo):
        raise MathError("That divides by zero, so it is undefined")
    return expr


def _convert(node: ast.AST) -> sp.Expr:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        # Rational("0.1") is exactly 1/10. A float would add rounding errors.
        try:
            return sp.Rational(str(node.value))
        except (TypeError, ValueError):
            raise MathError("Number is too large") from None
    if isinstance(node, ast.Name):
        if node.id in CONSTANTS:
            return CONSTANTS[node.id]
        if len(node.id) == 1:
            return sp.Symbol(node.id)
        raise MathError(f"Unknown name '{node.id}'. Use single letters for variables")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _convert(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        a, b = _convert(node.left), _convert(node.right)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            return a / b
        if isinstance(node.op, ast.Pow):
            return _power(a, b)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in FUNCTIONS and len(node.args) == 1 and not node.keywords):
        arg = _convert(node.args[0])
        if node.func.id == "factorial" and not (arg.is_Integer and 0 <= arg <= 100):
            raise MathError("factorial needs a whole number from 0 to 100")
        return FUNCTIONS[node.func.id](arg)
    raise MathError("Only numbers, variables, + - * / ^ and basic functions are allowed")


def _power(base: sp.Expr, exp: sp.Expr) -> sp.Expr:
    # 9^9^9 would freeze the server, so limit the size.
    if exp.is_number:
        if not exp.is_real or abs(sp.N(exp)) > 50:
            raise MathError("Exponent must be a number between -50 and 50")
    elif not base.is_number:
        raise MathError("A variable can't be raised to a variable power")
    if base.is_number and abs(sp.N(base)) > 10**12:
        raise MathError("Number is too large")
    result = base ** exp
    if result.is_Pow and result.base.free_symbols and result.exp.is_number and abs(sp.N(result.exp)) > 10:
        raise MathError("Powers of variables are limited to 10")
    return result


def pretty(value) -> str:
    return str(value).replace("**", "^")


def _variable(name: str) -> sp.Symbol:
    if not re.fullmatch(r"[a-zA-Z]", name) or name == "e":
        raise MathError("The variable must be a single letter other than e")
    return sp.Symbol(name)


def calculate(expression: str) -> dict:
    value = sp.simplify(parse(expression))
    out = {"result": pretty(value)}
    if value.is_number and not value.is_Integer:
        out["decimal"] = str(sp.N(value, 12))
    return out


def solve_equation(equation: str) -> dict:
    var, solutions = _solve(equation)
    if not solutions:
        return {"variable": var, "solutions": [], "note": "No solution"}
    out = {"variable": var, "solutions": [pretty(s) for s in solutions]}
    if any(s.is_real is False for s in solutions):
        out["note"] = "Some solutions are not real numbers"
    return out


def _solve(equation: str) -> tuple[str, list[sp.Expr]]:
    sides = equation.split("=")
    if len(sides) != 2:
        raise MathError("Write one equation with a single '=' sign")
    top, bottom = sp.together(parse(sides[0]) - parse(sides[1])).as_numer_denom()
    top = sp.expand(top)
    if top == 0:
        raise MathError("Both sides are identical, so every value is a solution")
    symbols = list(top.free_symbols)
    if not symbols:
        return "", []
    if len(symbols) != 1:
        raise MathError("The equation must have exactly one variable")
    x = symbols[0]
    if not top.is_polynomial(x) or sp.degree(top, x) > 4:
        raise MathError("Only polynomial equations up to degree 4 are supported")
    # Drop roots that make a denominator zero.
    roots = [r for r in sp.solve(top, x) if sp.simplify(bottom.subs(x, r)) != 0]
    return str(x), sorted(roots, key=sp.default_sort_key)


def differentiate(expression: str, variable: str) -> dict:
    return {"derivative": pretty(sp.simplify(sp.diff(parse(expression), _variable(variable))))}


def integrate(expression: str, variable: str, lower: str = "", upper: str = "") -> dict:
    """With limits, a definite integral. Without, an antiderivative."""
    f, x = parse(expression), _variable(variable)
    if bool(lower) != bool(upper):
        raise MathError("Give both limits, or neither")
    result = sp.integrate(f, (x, parse(lower), parse(upper)) if lower else x)
    if result.has(sp.Integral):
        raise MathError("This integral has no simple closed form")
    if result.has(sp.oo, sp.zoo, sp.nan):
        raise MathError("This integral does not converge")
    result = sp.simplify(result)
    if lower:
        return {"value": pretty(result), "decimal": str(sp.N(result, 12))}
    return {"antiderivative": pretty(result) + " + C"}


def limit(expression: str, variable: str, approaches: str) -> dict:
    f, x = parse(expression), _variable(variable)
    ends = {"oo": sp.oo, "infinity": sp.oo, "-oo": -sp.oo, "-infinity": -sp.oo}
    to = ends.get(approaches.strip().lower())
    if to is None:
        to = parse(approaches)
        left, right = sp.limit(f, x, to, "-"), sp.limit(f, x, to, "+")
        if sp.simplify(left - right) != 0 and left != right:
            return {"limit": "does not exist", "from_left": pretty(left), "from_right": pretty(right)}
        return {"limit": pretty(right)}
    return {"limit": pretty(sp.limit(f, x, to))}


def parse_matrix(text: str) -> sp.Matrix:
    """Rows separated by ; and entries by , as in "1, 2; 3, 4"."""
    rows = [[parse(cell) for cell in row.split(",")] for row in text.strip().strip("[]").split(";")]
    if len({len(r) for r in rows}) != 1 or len(rows) > 4 or len(rows[0]) > 4:
        raise MathError("Every row needs the same number of entries, up to 4 by 4")
    return sp.Matrix(rows)


def matrix(operation: str, a: str, b: str = "") -> dict:
    first = parse_matrix(a)
    if operation in ("add", "subtract", "multiply"):
        second = parse_matrix(b)
        if operation == "multiply" and first.cols != second.rows:
            raise MathError("Columns of the first matrix must equal rows of the second")
        if operation != "multiply" and first.shape != second.shape:
            raise MathError("Both matrices must be the same size")
        result = {"add": lambda: first + second, "subtract": lambda: first - second,
                  "multiply": lambda: first * second}[operation]()
    elif operation == "transpose":
        result = first.T
    elif operation in ("determinant", "inverse"):
        if first.rows != first.cols:
            raise MathError("Only a square matrix has a determinant or an inverse")
        det = sp.simplify(first.det())
        if operation == "determinant":
            return {"determinant": pretty(det)}
        if det == 0:
            return {"inverse": "does not exist", "determinant": "0"}
        result = first.inv()
    else:
        raise MathError("Unknown matrix operation")
    return {"result": [[pretty(sp.simplify(x)) for x in result.row(i)] for i in range(result.rows)]}


def check_answer(problem: str, student_answer: str, kind: str = "value", variable: str = "x") -> dict:
    """Compare a learner's answer with the engine's own answer.

    kind says what the problem asks for: "value" of an expression, "solve" an
    equation, "derivative" or "integral" of an expression.
    """
    if kind == "integral":
        # Many antiderivatives are right (+ C), so differentiate the answer instead.
        f, x = parse(problem), _variable(variable)
        correct = sp.simplify(sp.diff(parse(student_answer.split("=")[-1]), x) - f) == 0
        return {"correct": bool(correct), "correct_answer": integrate(problem, variable)["antiderivative"]}
    if kind == "derivative":
        expected = [sp.diff(parse(problem), _variable(variable))]
    elif "=" in problem:
        expected = _solve(problem)[1]
    else:
        expected = [parse(problem)]
    parts = [p.split("=")[-1] for p in re.split(r",\s+|;|\bor\b|\band\b|,(?!\d{2,3}\b)", student_answer) if p.strip()]
    if not parts or len(parts) > 6:
        raise MathError("Could not read the student's answer")
    given = [parse(p) for p in parts]
    rounded = "." in student_answer
    # Every expected value must be given, and every given value expected.
    correct = (all(any(_same(g, e, rounded) for g in given) for e in expected)
               and all(any(_same(g, e, rounded) for e in expected) for g in given))
    return {"correct": bool(correct),
            "correct_answer": ", ".join(pretty(sp.simplify(e)) for e in expected) or "no solution"}


def _same(a: sp.Expr, b: sp.Expr, allow_rounding: bool) -> bool:
    diff = sp.simplify(a - b)
    if diff == 0:
        return True
    # Accept 0.33 for 1/3, but only when the student wrote a decimal.
    return bool(allow_rounding and diff.is_number and diff.is_real and abs(sp.N(diff)) <= 0.005)
