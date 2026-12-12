"""Decide whether the parts of a multi-part question can be answered separately.

Independent parts ("What is the warranty period? Who is the vendor?") are
answered one by one and listed. Dependent parts must be answered *together*
from one pooled evidence set, because the final answer relates them:

* comparison   - "Which is longer, A or B?", "How does A differ from B?"
* aggregation  - "What is the total of A and B?", "How many in all?"
* conditional  - "If A applies, what happens to B?", "Is A allowed unless B?"
* causal       - "Why did A happen and what did it lead to?"
* multi-hop    - a later part refers back to an earlier one ("...and when
                 did *it* start?", "...and what does *that* person do?")
* ranking      - "Which of A, B, C is the highest?"

The signals are English function words and comparison morphology only, so
the decision is the same for any document domain.
"""
from __future__ import annotations

import re

_COMPARISON = re.compile(
    r"\b(?:compare[sd]?|comparing|comparison|contrast(?:s|ed|ing)?|differ(?:s|ed|ent|ence|ences)?|"
    r"versus|vs\.?|similar(?:ity|ities)?|same\s+as|both|either|neither|whereas|"
    r"(?:more|less|fewer|greater|higher|lower|larger|smaller|longer|shorter|older|newer|earlier|later|"
    r"bigger|better|worse|faster|slower|cheaper)\s+than|[a-z]{3,}er\s+than|relative\s+to)\b",
    re.I,
)
# "Which is higher, A or B?" carries no "than"; a comparative word plus an
# explicit alternative ("or") is the same relation.
_COMPARATIVE_WORD = re.compile(
    r"\b(?:more|less|fewer|greater|higher|lower|larger|smaller|longer|shorter|older|newer|"
    r"earlier|later|bigger|better|worse|faster|slower|cheaper|heavier|lighter|stronger|weaker)\b",
    re.I,
)
_ALTERNATIVE = re.compile(r"\bor\b", re.I)
_AGGREGATION = re.compile(
    r"\b(?:total|sum|combined|altogether|in\s+all|overall|together|average|mean|"
    r"aggregate|add(?:ed)?\s+up|net\s+of|difference\s+between)\b",
    re.I,
)
_CONDITIONAL = re.compile(
    r"(?:^|[\s,;(])(?:if|unless|whether|provided\s+that|assuming|suppose|supposing|given\s+that|"
    r"in\s+case|only\s+when|as\s+long\s+as|otherwise|then)\b",
    re.I,
)
_CAUSAL = re.compile(
    r"\b(?:why|because|cause[sd]?|caused\s+by|result(?:s|ed)?\s+in|lead(?:s)?\s+to|led\s+to|"
    r"due\s+to|therefore|consequence|impact\s+of|effect\s+of|affect(?:s|ed)?)\b",
    re.I,
)
_RANKING = re.compile(
    r"\b(?:which\s+(?:one|of)|highest|lowest|most|least|largest|smallest|maximum|minimum|"
    r"best|worst|rank(?:ed|ing)?|top\s+\d+)\b",
    re.I,
)
# A later part that opens with (or is mostly) a back-reference depends on the
# answer to an earlier part.
_BACK_REFERENCE = re.compile(
    r"^(?:and\s+|also\s+|then\s+|so\s+)?(?:(?:what|when|where|who|why|how|which)\s+(?:\w+\s+){0,3}?)?"
    r"(?:it|its|it's|they|them|their|this|that|these|those|he|she|his|her|him|the\s+same|"
    r"such|the\s+former|the\s+latter|the\s+above|the\s+one)\b",
    re.I,
)
def joint_reasoning_signals(question: str, parts: list[str] | None = None) -> list[str]:
    """Return the reasons the question's parts must be answered together."""
    text = question or ""
    parts = [p for p in (parts or []) if p and p.strip()]
    signals: list[str] = []
    if _COMPARISON.search(text) or (_COMPARATIVE_WORD.search(text) and _ALTERNATIVE.search(text)):
        signals.append("comparison")
    if _AGGREGATION.search(text):
        signals.append("aggregation")
    if _CONDITIONAL.search(text):
        signals.append("conditional")
    if _CAUSAL.search(text) and len(parts) > 1:
        signals.append("causal")
    if _RANKING.search(text) and len(parts) > 1:
        signals.append("ranking")
    for part in parts[1:]:
        if _BACK_REFERENCE.match(part.strip()):
            signals.append("multi_hop")
            break
    return signals


def requires_joint_reasoning(question: str, parts: list[str] | None = None) -> tuple[bool, list[str]]:
    """Return ``(joint, signals)``.

    A question with a single part is never "joint" here: it is answered in one
    pass anyway. Parts that share no topic words and carry no relational
    signal stay independent so each one keeps its own focused retrieval.
    """
    parts = [p for p in (parts or []) if p and p.strip()]
    if len(parts) < 2:
        return False, []
    signals = joint_reasoning_signals(question, parts)
    return bool(signals), signals


__all__ = ["joint_reasoning_signals", "requires_joint_reasoning"]
