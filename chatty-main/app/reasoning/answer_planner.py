"""Plan completion requirements and structural question elements for queries."""
from __future__ import annotations

import re

_FILENAME_RE = re.compile(
    r"\b[A-Za-z0-9_.-]+(?:\s+[A-Za-z0-9_.()-]+)*\.(?:pdf|docx?|txt|csv|xlsx?|pptx?|md|html?|rtf)\b",
    re.I,
)
_GENERIC_CAP_STOP = frozenset({
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "is", "are", "was", "were", "do", "does", "did", "can", "could", "would",
    "will", "should", "may", "might", "the", "a", "an", "and", "or", "but",
    "if", "unless", "when", "between", "compare", "according", "in", "on", "for",
    "from", "to", "of", "by", "with", "page", "section", "table", "figure",
    "document", "documents", "file", "files", "report", "datasheet",
})
_ATTR_STOP = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "can", "could", "will", "would", "should", "has",
    "have", "had", "in", "on", "at", "to", "for", "of", "from", "by", "with",
    "and", "or", "that", "this", "these", "those", "it", "its", "they", "their",
    "say", "state", "states", "mention", "mentions", "describe", "list",
})


def _clean_phrase(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip(" \t\r\n.,;:?!\"'")


def extract_question_requirements(question: str) -> dict:
    """Derive required entities, attributes, and relationships purely from question syntax."""
    raw = _clean_phrase(question)
    scrubbed = _FILENAME_RE.sub(" ", raw)
    scrubbed = re.sub(r"\bpage\s+\d+(?:\s*[-\u2013]\s*\d+)?\b", " ", scrubbed, flags=re.I)
    scrubbed = re.sub(r"\s+", " ", scrubbed).strip()

    entities: list[str] = []
    attributes: list[str] = []
    relationships: list[dict] = []
    seen_ent: set[str] = set()
    seen_attr: set[str] = set()

    def _add_entity(val: str) -> str | None:
        cand = _clean_phrase(val)
        if not cand or cand.lower() in _GENERIC_CAP_STOP or len(cand) < 2:
            return None
        key = cand.casefold()
        if key not in seen_ent:
            seen_ent.add(key)
            entities.append(cand)
        return cand

    def _add_attr(val: str) -> str | None:
        tokens = [
            t for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", val or "")
            if t.casefold() not in _ATTR_STOP
        ]
        if not tokens:
            return None
        cand = " ".join(tokens[:4])
        key = cand.casefold()
        if key not in seen_attr:
            seen_attr.add(key)
            attributes.append(cand)
        return cand

    # 1. Possessive attribute_of: "<Entity>'s <attribute>"
    for m in re.finditer(
        r"\b([A-Z][A-Za-z0-9&\-]+(?:\s+[A-Z][A-Za-z0-9&\-]+){0,3})(?:'s|\u2019s)\s+([a-z][a-z0-9\- ]{1,40}?)(?=\s+(?:in|on|at|for|of|from|under|when|if|is|are|was|were|does|do)\b|[?.!,;]|$)",
        scrubbed,
    ):
        ent = _add_entity(m.group(1))
        attr = _add_attr(m.group(2))
        if ent and attr:
            relationships.append({"type": "attribute_of", "entity": ent, "attribute": attr})

    # 2. Prepositional attribute_of: "the <attribute> of/for <Entity>"
    for m in re.finditer(
        r"\b(?:the|what(?:\s+is|\s+are)?)\s+([a-z][a-z0-9\- ]{2,40}?)\s+(?:of|for)\s+(?:the\s+)?([A-Z][A-Za-z0-9&\-]+(?:\s+[A-Z][A-Za-z0-9&\-]+){0,3})\b",
        scrubbed,
    ):
        attr = _add_attr(m.group(1))
        ent = _add_entity(m.group(2))
        if ent and attr:
            relationships.append({"type": "attribute_of", "entity": ent, "attribute": attr})

    # 3. Role relationship: "who is/was the <role> of <Entity>"
    for m in re.finditer(
        r"\bwho\s+(?:is|was|serves\s+as|served\s+as)\s+(?:the|an?)\s+([a-zA-Z][a-zA-Z \-]{2,40}?)\s+(?:of|for|at)\s+(?:the\s+)?([A-Z][A-Za-z0-9&\-]+(?:\s+[A-Z][A-Za-z0-9&\-]+){0,3})\b",
        scrubbed,
        flags=re.I,
    ):
        role = _add_attr(m.group(1))
        ent = _add_entity(m.group(2))
        if ent and role:
            relationships.append({"type": "role_of", "role": role, "entity": ent})

    # 4. Comparison relationship: "compare X and/with/vs Y" or "between X and Y"
    comp_m = re.search(
        r"\b(?:compare|comparison\s+of|differences?\s+between|between)\s+(.+?)\s+(?:and|with|vs\.?|versus)\s+([^?.!;]+)",
        scrubbed,
        flags=re.I,
    )
    if comp_m:
        left = _clean_phrase(comp_m.group(1))
        right = _clean_phrase(re.split(r"\s+(?:on|in|for|regarding|about)\s+", comp_m.group(2), maxsplit=1, flags=re.I)[0])
        if left and right:
            relationships.append({"type": "comparison", "entities": [left, right]})
            for side in (left, right):
                if side[0:1].isupper():
                    _add_entity(side)

    # 5. Conditional relationship: "if/when/unless <trigger>"
    cond_m = re.search(r"\b(if|when|whenever|unless|provided\s+that)\s+([^?.!;]{4,80})", scrubbed, flags=re.I)
    if cond_m:
        relationships.append({"type": "condition", "connector": cond_m.group(1).lower(), "trigger": _clean_phrase(cond_m.group(2))})

    # 6. Action relationship: "how does/do/can <Entity> <predicate>"
    act_m = re.search(
        r"\bhow\s+(?:does|do|did|can|will)\s+([A-Z][A-Za-z0-9&\-]+(?:\s+[A-Z][A-Za-z0-9&\-]+){0,2})\s+([a-z][a-z0-9\- ]{2,50})",
        scrubbed,
    )
    if act_m:
        ent = _add_entity(act_m.group(1))
        pred = _add_attr(act_m.group(2))
        if ent and pred:
            relationships.append({"type": "action_relation", "subject": ent, "predicate": pred})

    # 7. Remaining mid-sentence capitalized entities and uppercase acronyms
    for m in re.finditer(r"\b([A-Z][A-Za-z0-9&\-]+(?:\s+[A-Z][A-Za-z0-9&\-]+){0,3})\b", scrubbed):
        prefix = scrubbed[:m.start()]
        at_start = not prefix.strip() or bool(re.search(r"(?:[.!?]\s+|\n\s*)$", prefix))
        span = m.group(1)
        if at_start and len(span.split()) == 1 and not span.isupper():
            continue
        _add_entity(span)

    return {
        "entities": entities,
        "attributes": attributes,
        "relationships": relationships,
    }


def build_answer_plan(subquestions: list[str]) -> dict:
    requirements = []
    for i, q in enumerate(subquestions):
        req = extract_question_requirements(q)
        requirements.append({
            "id": i + 1,
            "question": q,
            "required": True,
            "entities": req["entities"],
            "attributes": req["attributes"],
            "relationships": req["relationships"],
        })
    return {"requirements": requirements, "total_requirements": len(requirements),
            "completion_rule": "Do not mark a requirement answered unless evidence was retrieved and its answer is supported."}


def coverage_summary(results: list[dict]) -> dict:
    total = len(results)
    answered = sum(1 for item in results if item.get("status") == "success" and not item.get("abstained", False))
    return {"total_requirements": total, "answered_requirements": answered,
            "unanswered_requirements": total - answered,
            "coverage_ratio": round(answered / total, 4) if total else 1.0,
            "per_requirement": [{"question": r.get("question"), "status": r.get("status"),
                                 "evidence_chunks": len(r.get("sources", [])),
                                 "answered": r.get("status") == "success" and not r.get("abstained", False)} for r in results]}
