"""Small safe arithmetic evaluator; never uses eval or executes arbitrary code."""
from __future__ import annotations
import ast
import operator
import re
import json

_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}

def evaluate_expression(expression: str) -> float:
    """Evaluate a numeric arithmetic expression with strict AST and size limits."""
    if not isinstance(expression, str) or not expression.strip() or len(expression) > 160:
        raise ValueError("Expression is empty or too long")
    if not re.fullmatch(r"[\d\s.+*/()%\-]+", expression):
        raise ValueError("Only numeric arithmetic operators are allowed")
    node = ast.parse(expression, mode="eval")
    def visit(n):
        if isinstance(n, ast.Expression): return visit(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            if abs(n.value) > 1e12: raise ValueError("Numeric input exceeds the supported range")
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in _BINOPS:
            left, right = visit(n.left), visit(n.right)
            if isinstance(n.op, ast.Pow) and abs(right) > 8: raise ValueError("Exponent is too large")
            value = _BINOPS[type(n.op)](left, right)
            if abs(value) > 1e15: raise ValueError("Result exceeds the supported range")
            return value
        if isinstance(n, ast.UnaryOp) and type(n.op) in _UNARY: return _UNARY[type(n.op)](visit(n.operand))
        raise ValueError("Unsupported arithmetic expression")
    try:
        result = visit(node)
    except ZeroDivisionError as exc:
        raise ValueError("Division by zero") from exc
    return result

# A four-digit year joined by a hyphen is a date or an identifier, not
# arithmetic: "2024-2025" means a year range, not -1. Expressions written with
# spaces (for example "2026 - 42") are still treated as subtraction.
_YEAR_OR_DATE = re.compile(r"^(?:19|20)\d{2}-(?:\d{1,2}(?:-\d{1,2})?|\d{4})$")


_DOC_DEP_CALC_RE = re.compile(
    r"\.[A-Za-z0-9]{2,5}\b"
    r"|\b(?:document|documents|doc|docs|file|files|report|reports|pdf|datasheet|contract|"
    r"policy|manual|page|pages|section|sections|table|tables|chart|figure|appendix|chapter|"
    r"clause|uploaded|source|sources|passage|passages|excerpt|text)\b"
    r"|\b(?:according\s+to|based\s+on|per\s+the|in\s+the|from\s+the|if\s+|when\s+|where\s+|"
    r"assuming|given\s+that|plus\s+the|minus\s+the|compare|versus|vs\.?)\b",
    re.I,
)
_ARITHMETIC_SCAFFOLDING = frozenset({
    "what", "is", "are", "was", "were", "calculate", "compute", "evaluate", "find",
    "solve", "determine", "get", "give", "tell", "me", "the", "a", "an", "value",
    "result", "answer", "total", "sum", "of", "please", "can", "could", "would",
    "you", "equal", "equals", "to", "how", "much", "many",
})
_PCT_EXPR_RE = re.compile(r"(?i)(-?\d+(?:\.\d+)?)\s*%\s+of\s+(-?\d+(?:\.\d+)?)")
_MATH_EXPR_RE = re.compile(r"(?<![\w.:/-])\d+(?:\.\d+)?(?:\s*[+*/%()-]\s*\d+(?:\.\d+)?)+(?![\w.:/-])")


def is_independent_arithmetic(question: str, matched_span: tuple[int, int] | None = None) -> bool:
    """True when question is self-contained arithmetic without document refs or trailing domain operands."""
    q = (question or "").strip()
    if not q or _DOC_DEP_CALC_RE.search(q):
        return False
    if matched_span is None:
        m = _PCT_EXPR_RE.search(q) or _MATH_EXPR_RE.search(q)
        if not m:
            return False
        matched_span = m.span()
    before = [t.lower() for t in re.findall(r"[A-Za-z0-9_]+", q[:matched_span[0]])]
    after = [t.lower() for t in re.findall(r"[A-Za-z0-9_]+", q[matched_span[1]:])]
    # Any trailing non-scaffolding token (e.g. "units", "fee", "surcharge") signals document/unit context.
    if any(t not in _ARITHMETIC_SCAFFOLDING for t in after):
        return False
    # Leading tokens may be any short imperative/question phrasing (even unseen verbs like "simplify"),
    # provided there are no long multi-word non-scaffolding topic nouns.
    non_scaffold_before = [t for t in before if t not in _ARITHMETIC_SCAFFOLDING]
    return len(non_scaffold_before) <= 2


def direct_calculation(question: str) -> dict | None:
    """Calculate only independent explicit expressions or simple 'X percent of Y' questions."""
    q = (question or "").strip()
    pct = _PCT_EXPR_RE.search(q)
    if pct:
        if not is_independent_arithmetic(q, pct.span()):
            return None
        rate, base = map(float, pct.groups())
        return {"expression": f"({rate} / 100) * {base}", "result": (rate / 100) * base, "kind": "percentage"}
    # Do not start or end a match inside an identifier, date, path, or version.
    # The earlier lookbehind only excluded word characters, so "INV-2026-42"
    # could be read as "2026-42".
    match = _MATH_EXPR_RE.search(q)
    if not match or not is_independent_arithmetic(q, match.span()):
        return None
    expr = match.group(0)
    if _YEAR_OR_DATE.match(expr.strip()):
        return None
    # For hyphen subtraction without spaces (e.g. "2024-2025"), require an explicit calculation cue;
    # explicit operators (+, *, /, %, **) or spaced subtraction work with any phrasing.
    if "-" in expr and not re.search(r"[+*/%()]|\s-\s", expr) and not re.search(r"(?i)\b(calculate|compute|what is|evaluate|simplify|solve|subtract)\b", q):
        return None
    try:
        result = evaluate_expression(expr)
    except (ValueError, SyntaxError):
        return None
    return {"expression": expr, "result": result, "kind": "arithmetic"}


def apply_evidence_calculation_plan(plan_text: str, evidence, question: str, source_count: int) -> dict | None:
    """Evaluate a formula only when every operand occurs in its cited passages.

    ``evidence`` must be the ordered hit list used to render [1], [2], ... .
    A flattened evidence string is rejected because it cannot prove which
    cited passage contains each operand.
    """
    if not isinstance(plan_text, str) or not isinstance(evidence, list):
        return None
    raw = plan_text.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I)
    plan = None
    try:
        plan = json.loads(raw)
    except (ValueError, TypeError):
        match = re.search(r"\{[^{}]*\}", raw, re.S)
        if match:
            try:
                plan = json.loads(match.group(0))
            except (ValueError, TypeError):
                plan = None
    if not isinstance(plan, dict) or not isinstance(plan.get("expression"), str):
        return None
    expression = re.sub(r"(?<=\d),(?=\d)", "", plan["expression"].strip())
    refs = plan.get("source_refs", [])
    if (not isinstance(refs, list) or not refs
            or any(type(x) is not int or x < 1 or x > min(source_count, len(evidence)) for x in refs)):
        return None
    refs = sorted(set(refs))
    cited_passages = [str(evidence[index - 1].get("context_text") or evidence[index - 1].get("text") or "") for index in refs]
    number_pattern = r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?"
    expression_numbers = [float(x.replace(",", "")) for x in re.findall(number_pattern, expression)]
    question_numbers = {float(value.replace(",", "")) for value in re.findall(number_pattern, question or "")}
    allow_100 = bool(re.search(r"%|\bpercent(?:age)?\b", question or "", re.I))
    if not expression_numbers:
        return None
    for number in set(expression_numbers):
        if number in question_numbers:
            continue
        if not any(number in {float(value.replace(",", "")) for value in re.findall(number_pattern, passage)}
                   for passage in cited_passages):
            if not (allow_100 and number == 100.0):
                return None
    try:
        value = evaluate_expression(expression)
    except (ValueError, SyntaxError, OverflowError):
        return None
    return {"expression": expression, "result": value, "source_refs": refs,
            "kind": "document_evidence", "unit": str(plan.get("unit", "")).strip()[:40]}
