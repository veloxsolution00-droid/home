"""Centralized prompt instructions for grounded multi-part answers."""
from app.rag.planner import task_guidance


def answer_instructions(intent: str) -> str:
    """Return non-redundant intent-specific instructions preserving all safeguards."""
    if intent == "scenario":
        return (
            "Use structured scenario analysis: separate (1) explicit document facts with citations, "
            "(2) assumptions supplied by the user, (3) conditional conclusions applying only rules that cover the scenario, "
            "and (4) missing conditions, exceptions, or rules. Never infer permission from silence; "
            "if the documents do not cover this scenario, state that clearly."
        )
    if intent == "comparison":
        return (
            "Compare each requested item using the same criteria. When <EVIDENCE> describes items in separate "
            "passages or documents, synthesize a side-by-side comparison directly from what each passage states "
            "rather than expecting a pre-written comparison. List concrete differences, release statuses, and specifics "
            "from EACH named document; if documents disagree, contrast what each states clearly. Answer every requested "
            "item separately, cite evidence for each side, and bind each claim only to the entity its passage supports; "
            "never transfer a relation from one person or document to another. Only mark a specific criterion as "
            "'not found in the supplied documents' if <EVIDENCE> omits that detail for that item, and do not treat "
            "missing information as proof that a feature or rule does not exist."
        )
    if intent == "summary":
        return (
            "Synthesize only the retrieved evidence, grouped by theme; preserve exceptions, dates, "
            "thresholds, and qualifications, and cite each factual claim. If a requested section is "
            "not supported by the evidence, state that explicitly."
        )
    if intent == "factual":
        return (
            "Answer directly, concisely (1-3 sentences when straightforward), and completely, preserving negations "
            "and original meaning; when the evidence gives a timeline, duration, or requirement in closely equivalent wording, "
            "report that fact directly instead of claiming it is missing; correct any false premise from QUESTION explicitly, and never use outside knowledge."
        )
    return task_guidance(intent)
