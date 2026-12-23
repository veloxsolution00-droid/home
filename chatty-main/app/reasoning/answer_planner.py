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


def _clamp_output_budget(value: int, min_tokens: int, max_tokens: int) -> int:
    v = int(value)
    if v <= 0:
        # Unlimited (-1): stop naturally when answer completes
        return -1
    return max(int(min_tokens), min(v, int(max_tokens)))


def _detect_requested_detail(question: str) -> tuple[str, bool]:
    """Return (requested_detail, has_contradictory_detail_modifiers)."""
    q = (question or "").strip()
    has_step = bool(re.search(r"\b(?:step[\s\-]by[\s\-]step|walk\s+through|sequence\s+of\s+steps|procedure)\b", q, re.I))
    has_brief = bool(re.search(
        r"\b(?:brief(?:ly)?|concise(?:ly)?|short(?:ly)?|in\s+(?:a\s+few\s+words|one\s+(?:sentence|line)|short)|tl;?dr|succinct(?:ly)?|quick(?:ly)?)\b",
        q,
        re.I,
    ))
    has_detailed = bool(re.search(
        r"\b(?:in\s+detail|in[\s\-]depth|detailed|comprehensive(?:ly)?|thorough(?:ly)?|elaborate|deep\s+dive|walk[\s\-]?through|breakdown|exhaustively|extensively|across\s+.+\band\b|trade[\s\-]?offs?)\b",
        q,
        re.I,
    ))
    if has_brief and has_detailed:
        return "contradictory", True
    if has_step:
        return "step_by_step", False
    if has_brief:
        return "brief", False
    if has_detailed:
        return "detailed", False
    return "normal", False


def _detect_expected_format(question: str) -> str:
    q = (question or "").strip()
    if re.search(r"\b(?:table|matrix|side[\s\-]by[\s\-]side|grid)\b", q, re.I):
        return "table"
    if re.search(r"\b(?:list|bullet|enumerate|items)\b", q, re.I):
        return "list"
    if re.search(r"\b(?:step[\s\-]by[\s\-]step|steps|procedure|sequence)\b", q, re.I):
        return "step_by_step"
    return "prose"


def _count_subtopics(question: str, req: dict | None = None) -> int:
    q = (question or "").strip()
    if not q:
        return 1
    # Count explicit comma/and-separated items after "explain/compare/across/list/between"
    tail_m = re.search(
        r"\b(?:explain|compare|contrast|list|describe|cover|across|between)\s+([^?.!]+)",
        q,
        re.I,
    )
    count = 1
    if tail_m:
        tail = re.sub(r"\s+(?:in\s+detail|briefly|concisely|shortly)\s*$", "", tail_m.group(1), flags=re.I)
        parts = [
            p.strip(" :;-")
            for p in re.split(r",\s*(?:and\s+|or\s+)?|\s+(?:and|vs\.?|versus)\s+", tail, flags=re.I)
            if p.strip(" :;-")
        ]
        # Ignore trivial trailing verb fragments
        meaningful = [p for p in parts if len(p) >= 2]
        if len(meaningful) >= 2:
            count = max(count, len(meaningful))
    # Also incorporate entities + attributes extracted by existing planner
    if req:
        ent_count = len(req.get("entities") or [])
        attr_count = len(req.get("attributes") or [])
        if ent_count >= 3:
            count = max(count, ent_count)
        if attr_count >= 3:
            count = max(count, attr_count)
    return count


def analyze_output_budget(
    question: str,
    *,
    task_type: str | None = None,
    subquestion_count: int = 1,
    distinct_doc_count: int = 1,
    has_multiple_clauses: bool = False,
    scope_mode: str = "collection",
    config: object | None = None,
) -> dict:
    """Estimate expected answer complexity and output token budget without LLM calls.

    Reuses ``app.rag.planner.classify_question`` and ``extract_question_requirements``
    from this module so there is only one authoritative query-understanding path.
    """
    from app.core.config import settings as _default_settings
    from app.rag.planner import classify_question

    cfg = _default_settings if config is None else config
    q = (question or "").strip()
    min_tok = max(32, int(getattr(cfg, "min_output_tokens", 128) or 128))
    max_tok = max(min_tok, int(getattr(cfg, "max_output_tokens", 512) or 512))
    default_tok = _clamp_output_budget(int(getattr(cfg, "default_output_tokens", 352) or 352), min_tok, max_tok)

    def _cfg_int(attr: str, fallback: int) -> int:
        val = getattr(cfg, attr, None)
        return fallback if val is None else int(val)

    budget_map = {
        "simple_factual": _cfg_int("budget_simple_factual_tokens", 128),
        "definition": _cfg_int("budget_definition_tokens", 128),
        "short_explanation": _cfg_int("budget_short_explanation_tokens", -1),
        "normal_explanation": _cfg_int("budget_normal_explanation_tokens", -1),
        "analytical": _cfg_int("budget_analytical_tokens", -1),
        "multi_part": _cfg_int("budget_multi_part_tokens", -1),
        "comparison": _cfg_int("budget_comparison_tokens", -1),
        "detailed_comparison": _cfg_int("budget_detailed_comparison_tokens", -1),
    }

    base_intent = (task_type or classify_question(q) or "factual").strip().lower()
    req = extract_question_requirements(q) if q else {"entities": [], "attributes": [], "relationships": []}
    detail, detail_contradiction = _detect_requested_detail(q)
    expected_format = _detect_expected_format(q)
    q_markers = len(re.findall(r"\?", q))
    question_count = max(1, int(subquestion_count or 1), q_markers)
    subtopic_count = _count_subtopics(q, req)
    doc_count = max(1, int(distinct_doc_count or 1))
    estimated_claims = max(
        1,
        subtopic_count
        + max(0, question_count - 1)
        + (1 if doc_count >= 2 else 0),
    )

    if detail_contradiction:
        # Section 16.B: contradictory detail instructions -> safe fallback to configured default
        return {
            "intent": base_intent or "factual",
            "secondary_intents": [],
            "complexity": "unknown",
            "complexity_score": None,
            "expected_answer_type": "fallback_default",
            "expected_format": expected_format,
            "estimated_length": "medium",
            "estimated_claims": estimated_claims,
            "requested_detail": detail,
            "question_count": question_count,
            "subtopic_count": subtopic_count,
            "output_token_budget": default_tok,
            "budget_key": "fallback_contradictory_detail",
            "budget_selection_reason": "Contradictory brief and detailed modifiers; falling back safely.",
            "fallback_used": True,
            "fallback_reason": "contradictory_detail_modifiers",
            "signals": ["contradictory_detail"],
        }

    is_definition = bool(
        re.match(r"^\s*(?:define|meaning\s+of|what\s+does\s+.+\s+(?:stand\s+for|mean))\b", q, re.I)
        or re.search(r"\bdefinition\s+of\b", q, re.I)
    )
    is_comparison = (
        base_intent == "comparison"
        or scope_mode == "compare"
        or bool(
            re.search(
                r"\b(?:compare|comparison|contrast|differences?|differ(?:s|ence)?|versus|vs\.?|better\s+than|similarit(?:y|ies))\b",
                q,
                re.I,
            )
        )
        or any((r or {}).get("type") == "comparison" for r in (req.get("relationships") or []))
    )
    is_analytical = bool(
        re.match(r"^\s*(?:why|how\s+come)\b", q, re.I)
        or re.search(
            r"\b(?:why\s+(?:is|are|does|do|did|should|would|must|cannot|can't)|reason(?:s)?\s+(?:for|why)|impact\s+of|trade[\s\-]?offs?|pros?\s+and\s+cons?|implications?|evaluate|assess|analyze|analyse)\b",
            q,
            re.I,
        )
    )
    is_explanation = (
        base_intent in ("explanation", "scenario")
        or bool(
            re.search(
                r"\b(?:explain|describe|elaborate|walk[\s\-]?through|breakdown|how\s+(?:does|do|did|can|is|are|to|[A-Za-z0-9\-]+\s+[a-z]{3,}))\b",
                q,
                re.I,
            )
        )
    )
    is_summary_or_list = (
        base_intent == "summary"
        or bool(
            re.search(
                r"\b(?:summarize|summarise|summary|overview|list\s+(?:all|the)?|extract\s+all|table|specifications|key\s+points)\b",
                q,
                re.I,
            )
        )
    )
    is_multi_part = (
        question_count >= 2
        or bool(has_multiple_clauses)
        or (subtopic_count >= 3 and not is_comparison)
        or bool(
            re.search(
                r"\b(?:and\s+(?:also|how|what|why|when|where|who|which|explain|compare|list)|as\s+well\s+as)\b",
                q,
                re.I,
            )
        )
        or bool(
            re.search(
                r"\b(?:what|which)\s+[a-z\- ]{3,40}\s+and\s+[a-z\- ]{3,40}\s+(?:are|is|do|does|appear|exist|were)\b",
                q,
                re.I,
            )
        )
    )

    # Collect all detected intents (overlapping intents preserved instead of first-match collapse)
    signals: list[str] = []
    if is_comparison:
        signals.append("comparison")
    if is_multi_part:
        signals.append("multi_part")
    if is_analytical:
        signals.append("analytical")
    if is_explanation:
        signals.append("explanation")
    if is_definition:
        signals.append("definition")
    if is_summary_or_list:
        signals.append("summary_or_list")
    if doc_count >= 2:
        signals.append("multi_document")
    if detail != "normal":
        signals.append(f"detail:{detail}")

    # Weighted complexity score (deterministic, explainable, no NLP dependencies)
    score = 0
    if is_comparison:
        score += 3
    if is_multi_part:
        score += 2
    if is_analytical:
        score += 2
    if is_explanation:
        score += 1
    if is_summary_or_list:
        score += 1
    if question_count >= 2:
        score += min(2, question_count - 1)
    if subtopic_count >= 3:
        score += min(2, subtopic_count - 2)
    if doc_count >= 2:
        score += 1
    if detail == "detailed":
        score += 2
    elif detail == "step_by_step":
        score += 1
    elif detail == "brief":
        score -= 2

    # Priority resolution for overlapping intents
    if is_comparison and (detail == "detailed" or subtopic_count >= 4 or (is_multi_part and score >= 6) or (doc_count >= 2 and detail == "detailed")):
        budget_key = "detailed_comparison"
        intent = "comparison"
        expected_answer_type = "structured_comparison"
    elif is_comparison and detail == "brief":
        budget_key = "normal_explanation"
        intent = "comparison"
        expected_answer_type = "brief_comparison"
    elif is_comparison:
        budget_key = "comparison"
        intent = "comparison"
        expected_answer_type = "comparison"
    elif is_multi_part and detail == "brief":
        budget_key = "analytical"
        intent = "multi_part"
        expected_answer_type = "concise_multi_part"
    elif is_multi_part:
        budget_key = "multi_part"
        intent = "multi_part"
        expected_answer_type = "multi_part"
    elif detail == "brief" and (is_explanation or is_analytical or is_summary_or_list or is_definition):
        budget_key = "short_explanation"
        intent = "explanation" if is_explanation else ("definition" if is_definition else base_intent)
        expected_answer_type = "short_explanation"
    elif is_analytical and detail == "detailed":
        budget_key = "multi_part"
        intent = "analytical"
        expected_answer_type = "detailed_analysis"
    elif is_analytical:
        budget_key = "analytical"
        intent = "analytical"
        expected_answer_type = "analytical_explanation"
    elif is_explanation and (detail in ("detailed", "step_by_step") or doc_count >= 2):
        budget_key = "analytical"
        intent = "explanation"
        expected_answer_type = "detailed_explanation"
    elif is_explanation:
        budget_key = "normal_explanation"
        intent = "explanation"
        expected_answer_type = "explanation"
    elif is_summary_or_list:
        budget_key = "normal_explanation" if detail != "detailed" else "multi_part"
        intent = "summary"
        expected_answer_type = "summary"
    elif is_definition:
        budget_key = "definition"
        intent = "definition"
        expected_answer_type = "definition"
    elif base_intent in ("factual", "followup", "calculation") and q:
        budget_key = "simple_factual"
        intent = "factual" if base_intent == "factual" else base_intent
        expected_answer_type = "factual_answer"
    else:
        budget_key = "default"
        intent = base_intent or "factual"
        expected_answer_type = "general_answer"

    if score >= 5 or budget_key in ("detailed_comparison", "multi_part", "comparison"):
        complexity = "high"
    elif score >= 2 or budget_key in ("analytical", "normal_explanation"):
        complexity = "medium"
    else:
        complexity = "low"

    # Keep expected answer length distinct from question complexity
    if detail == "brief" and estimated_claims <= 2:
        estimated_length = "short"
    elif expected_format in ("table", "list", "step_by_step") or estimated_claims >= 4 or doc_count >= 2:
        estimated_length = "long"
    elif budget_key in ("simple_factual", "definition", "short_explanation"):
        estimated_length = "short"
    elif budget_key in ("detailed_comparison", "multi_part", "comparison"):
        estimated_length = "long"
    else:
        estimated_length = "medium"

    raw_budget = default_tok if budget_key == "default" else budget_map.get(budget_key, default_tok)
    output_token_budget = _clamp_output_budget(raw_budget, min_tok, max_tok)
    secondary_intents = [s for s in signals if s not in (intent, f"detail:{detail}")]
    selection_reason = (
        f"intent={intent}, complexity={complexity}, length={estimated_length}, "
        f"format={expected_format}, claims={estimated_claims}, docs={doc_count}, budget_key={budget_key}"
    )

    return {
        "intent": intent,
        "secondary_intents": secondary_intents,
        "complexity": complexity,
        "complexity_score": score,
        "expected_answer_type": expected_answer_type,
        "expected_format": expected_format,
        "estimated_length": estimated_length,
        "estimated_claims": estimated_claims,
        "requested_detail": detail,
        "question_count": question_count,
        "subtopic_count": subtopic_count,
        "output_token_budget": output_token_budget,
        "budget_key": budget_key,
        "budget_selection_reason": selection_reason,
        "fallback_used": budget_key == "default",
        "fallback_reason": "unclassified_question" if budget_key == "default" else None,
        "signals": signals,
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
    combined_q = " ".join(q for q in subquestions if q)
    output_budget = analyze_output_budget(
        combined_q,
        subquestion_count=max(1, len(subquestions)),
        has_multiple_clauses=len(subquestions) > 1,
    )
    return {"requirements": requirements, "total_requirements": len(requirements),
            "output_budget": output_budget,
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
