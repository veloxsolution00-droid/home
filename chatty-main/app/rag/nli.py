"""Offline claim-support verification with a local ONNX NLI cross-encoder.

Each cited answer sentence (the hypothesis) is scored against the passages it
cites (the premise) by a natural-language-inference model. The model reads
meaning rather than word overlap, so it catches the failure the lexical checks
cannot: a sentence that reuses the passage's words while stating something
different ("the fee is 40" when the passage says 50, "is allowed" when it says
"is not allowed").

Policy (deliberately conservative for a small model):

* ``supported``     entailment >= threshold for at least one cited passage.
* ``contradicted``  every cited passage window contradicts the sentence with
                    high confidence -> the sentence is removed from the answer.
                    Sentences that carry numbers are exempt: small NLI models
                    do not compare values reliably, so numbers are validated
                    by the deterministic numeric and table checks instead.
* ``unverified``    neither -> kept, but reported in the claim metadata.
                    Small NLI models score paraphrase, arithmetic and
                    multi-passage synthesis as "neutral", so neutral is not
                    treated as a hallucination.

The model is optional: when it is not staged the verifier reports
``available: False`` and the answer passes through unchanged.
"""
from __future__ import annotations

import json
import logging
import math
import re
import threading
from pathlib import Path

from app.core.config import settings

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_state: dict = {"session": None, "tokenizer": None, "labels": None, "path": None, "failed": None}

_CITATION_RE = re.compile(r"\[(\d+(?:\s*[,–-]\s*\d+)*)\]")
_HEADER_RE = re.compile(r"^\[Document:[^\]\n]*\]\n?")
# A sentence ends at . ! or ? plus any citation written after the stop
# ("...value. [2]"), so the citation stays with the sentence it supports.
_SENTENCE_END = re.compile(r"([.!?](?:\s*\[[\d,\s–-]+\])?)(?:\s+|$)(?=[A-Z0-9\"'(*•-]|$)|\n+")
# Sentences that report an absence are not factual claims about the passage.
_ABSENCE_RE = re.compile(
    r"\b(?:not\s+(?:stated|mentioned|specified|provided|covered|given|found|available|included)|"
    r"does\s+not\s+(?:state|mention|specify|say|include|provide|cover)|"
    r"no\s+(?:information|mention|details?)|cannot\s+be\s+determined|unclear\s+from)\b",
    re.I,
)


def _model_dir() -> Path | None:
    raw = str(getattr(settings, "nli_model_path", "") or "").strip()
    return Path(raw) if raw else None


def _load():
    """Load the ONNX session, tokenizer and label order once per process."""
    model_dir = _model_dir()
    if model_dir is None:
        return None
    key = str(model_dir.resolve())
    with _lock:
        if _state["session"] is not None and _state["path"] == key:
            return _state
        if _state["failed"] == key:
            return None
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer

            onnx_file = next((p for p in (model_dir / "model_quantized.onnx", model_dir / "onnx" / "model_quantized.onnx",
                                          model_dir / "model.onnx") if p.exists()), None)
            tok_file = model_dir / "tokenizer.json"
            if onnx_file is None or not tok_file.exists():
                raise FileNotFoundError(f"NLI model files not found under {model_dir}")
            labels = {0: "contradiction", 1: "entailment", 2: "neutral"}
            cfg_file = model_dir / "config.json"
            if cfg_file.exists():
                cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                id2label = cfg.get("id2label") or {}
                if id2label:
                    labels = {int(k): str(v).lower() for k, v in id2label.items()}
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.intra_op_num_threads = max(1, int(getattr(settings, "onnx_threads", 3) or 3))
            opts.inter_op_num_threads = 1
            session = ort.InferenceSession(str(onnx_file), sess_options=opts, providers=["CPUExecutionProvider"])
            tokenizer = Tokenizer.from_file(str(tok_file))
            tokenizer.enable_truncation(max_length=int(getattr(settings, "nli_max_length", 512) or 512))
            _state.update(session=session, tokenizer=tokenizer, labels=labels, path=key, failed=None)
            return _state
        except Exception:
            logger.warning("NLI claim verifier unavailable; answers pass through without it", exc_info=True)
            _state["failed"] = key
            return None


def is_available() -> bool:
    return bool(getattr(settings, "nli_enabled", True)) and _load() is not None


def _softmax(row) -> list[float]:
    peak = max(row)
    exps = [math.exp(v - peak) for v in row]
    total = sum(exps) or 1.0
    return [v / total for v in exps]


def score_pairs(pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
    """Return ``{"entailment", "contradiction", "neutral"}`` probabilities per (premise, hypothesis)."""
    state = _load()
    if state is None or not pairs:
        return []
    import numpy as np

    tokenizer, session, labels = state["tokenizer"], state["session"], state["labels"]
    encodings = tokenizer.encode_batch([(premise, hypothesis) for premise, hypothesis in pairs])
    width = max(len(e.ids) for e in encodings)
    pad_id = tokenizer.token_to_id("[PAD]") or 0
    ids = np.full((len(encodings), width), pad_id, dtype=np.int64)
    mask = np.zeros((len(encodings), width), dtype=np.int64)
    types = np.zeros((len(encodings), width), dtype=np.int64)
    for row, enc in enumerate(encodings):
        n = len(enc.ids)
        ids[row, :n] = enc.ids
        mask[row, :n] = enc.attention_mask
        types[row, :n] = enc.type_ids
    feeds = {"input_ids": ids, "attention_mask": mask}
    input_names = {i.name for i in session.get_inputs()}
    if "token_type_ids" in input_names:
        feeds["token_type_ids"] = types
    logits = session.run(None, {k: v for k, v in feeds.items() if k in input_names})[0]
    out = []
    for row in logits.tolist():
        probs = _softmax(row)
        scored = {"entailment": 0.0, "contradiction": 0.0, "neutral": 0.0}
        for index, prob in enumerate(probs):
            name = labels.get(index, "")
            if name in scored:
                scored[name] = prob
        out.append(scored)
    return out


def split_sentences(text: str) -> list[str]:
    out, start = [], 0
    for match in _SENTENCE_END.finditer(text or ""):
        end = match.end(1) if match.group(1) else match.start()
        piece = text[start:end].strip()
        if piece:
            out.append(piece)
        start = match.end()
    tail = (text or "")[start:].strip()
    if tail:
        out.append(tail)
    return out


def _citation_numbers(sentence: str) -> list[int]:
    numbers: list[int] = []
    for group in _CITATION_RE.findall(sentence):
        for piece in re.split(r"\s*,\s*", group):
            if re.fullmatch(r"\d+\s*[–-]\s*\d+", piece):
                lo, hi = (int(x) for x in re.split(r"\s*[–-]\s*", piece))
                numbers.extend(range(lo, min(hi, lo + 10) + 1))
            elif piece.strip().isdigit():
                numbers.append(int(piece))
    return numbers


def _premise_window(passage: str, hypothesis: str, max_chars: int) -> str:
    """The part of a long passage most relevant to the claim (the tokenizer truncates at 512)."""
    text = _HEADER_RE.sub("", passage or "").strip()
    if len(text) <= max_chars:
        return text
    claim_words = {w for w in re.findall(r"[a-z0-9]{3,}", hypothesis.lower())}
    sentences = re.split(r"(?<=[.!?;])\s+|\n+", text)
    best_i, best = 0, -1
    for i, sent in enumerate(sentences):
        score = len(claim_words & set(re.findall(r"[a-z0-9]{3,}", sent.lower())))
        if score > best:
            best_i, best = i, score
    window, lo, hi = sentences[best_i], best_i, best_i
    while len(window) < max_chars and (lo > 0 or hi < len(sentences) - 1):
        if hi < len(sentences) - 1:
            hi += 1
        if lo > 0:
            lo -= 1
        window = " ".join(sentences[lo:hi + 1])
    return window[:max_chars]


_THOUSANDS_RE = re.compile(r"(?<=\d)[,\u00a0\u202f\s](?=\d{3}(?!\d))")


def _normalize_numbers(text: str) -> str:
    """'2,900' and '2900' (or '1 450') are the same value; the model must not see a mismatch."""
    return _THOUSANDS_RE.sub("", text or "")


def _premise_windows(passage: str, hypothesis: str, max_chars: int, focused: int = 2) -> list[str]:
    """Premises to score a claim against: the claim-centred passage window plus
    the best-matching individual sentences (each with its neighbours).

    A small NLI model gets confused by long passages full of other values
    (a rent, a fee and a date next to the deposit), so the claim is also
    judged against short focused windows and the most favourable score wins.
    """
    windows = [_premise_window(passage, hypothesis, max_chars)]
    text = _HEADER_RE.sub("", passage or "").strip()
    sentences = [s for s in re.split(r"(?<=[.!?;])\s+|\n+", text) if s.strip()]
    claim_words = set(re.findall(r"[a-z0-9]{3,}", _normalize_numbers(hypothesis).lower()))
    scored = sorted(
        range(len(sentences)),
        key=lambda i: len(claim_words & set(re.findall(r"[a-z0-9]{3,}", _normalize_numbers(sentences[i]).lower()))),
        reverse=True,
    )
    for i in scored[:focused]:
        window = " ".join(sentences[max(0, i - 1): i + 2]).strip()
        if window and window not in windows:
            windows.append(window[:max_chars])
    return [w for w in windows if w]


def verify_answer_claims(answer: str, hits: list[dict]) -> dict:
    """Score every cited sentence against its cited passages.

    Returns ``{"available", "answer", "removed", "claims"}``. ``answer`` has the
    contradicted sentences removed; when nothing is contradicted it is the
    input unchanged.
    """
    result = {"available": False, "answer": answer, "removed": [], "claims": []}
    if not answer or not hits or not getattr(settings, "nli_enabled", True) or _load() is None:
        return result
    result["available"] = True
    max_sentences = int(getattr(settings, "nli_max_sentences", 16) or 16)
    entail_t = float(getattr(settings, "nli_entailment_threshold", 0.5))
    contra_t = float(getattr(settings, "nli_contradiction_threshold", 0.8))
    window = int(getattr(settings, "nli_premise_chars", 1200) or 1200)

    sentences = split_sentences(answer)
    jobs: list[tuple[int, int, str, str]] = []  # (sentence index, cited rank, premise, hypothesis)
    for idx, sentence in enumerate(sentences[:max_sentences]):
        cited = [n for n in _citation_numbers(sentence) if 1 <= n <= len(hits)]
        hypothesis = re.sub(r"\s+", " ", _CITATION_RE.sub("", sentence))
        hypothesis = re.sub(r"\s+([.,;:!?])", r"\1", hypothesis).strip(" -*•\t")
        if not cited or len(hypothesis.split()) < 3 or _ABSENCE_RE.search(hypothesis):
            continue
        hypothesis_norm = _normalize_numbers(hypothesis)
        for n in dict.fromkeys(cited):
            passage = str(hits[n - 1].get("context_text") or hits[n - 1].get("text") or "")
            for premise in _premise_windows(passage, hypothesis, window):
                jobs.append((idx, n, _normalize_numbers(premise), hypothesis_norm))
    if not jobs:
        return result
    try:
        scores = score_pairs([(premise, hypothesis) for _, _, premise, hypothesis in jobs])
    except Exception:
        logger.warning("NLI scoring failed; answer passes through unchanged", exc_info=True)
        result["available"] = False
        return result

    by_sentence: dict[int, list[tuple[int, dict]]] = {}
    for (idx, rank, _premise, _hyp), score in zip(jobs, scores):
        by_sentence.setdefault(idx, []).append((rank, score))
    removed_idx = set()
    for idx, scored in by_sentence.items():
        best_entail = max(s["entailment"] for _, s in scored)
        min_contra = min(s["contradiction"] for _, s in scored)
        # The small NLI model does not compare numbers reliably ("3,500" vs
        # "2,900" scores neutral, "2900" vs "2,900" can score contradiction).
        # Values are checked deterministically elsewhere, so a sentence that
        # carries a number is never removed here, only reported.
        numeric = bool(re.search(r"\d", _CITATION_RE.sub("", sentences[idx])))
        if best_entail >= entail_t:
            verdict = "supported"
        elif min_contra >= contra_t and not numeric:
            verdict = "contradicted"
            removed_idx.add(idx)
        else:
            verdict = "unverified"
        result["claims"].append({
            "sentence": sentences[idx].strip(),
            "cited": sorted({rank for rank, _ in scored}),
            "verdict": verdict,
            "entailment": round(best_entail, 4),
            "contradiction": round(min_contra, 4),
            "numeric": numeric,
        })
    if removed_idx:
        result["removed"] = [sentences[i].strip() for i in sorted(removed_idx)]
        text = answer
        for i in sorted(removed_idx):
            # A sentence that fills a whole line (a list item) takes its line with it.
            whole_line = re.compile(r"(?m)^[ \t]*" + re.escape(sentences[i]) + r"[ \t]*(?:\r?\n|$)")
            text, hits_n = whole_line.subn("", text, count=1)
            if not hits_n:
                text = text.replace(sentences[i], "", 1)
        # Tidy what the removal leaves behind: empty bullets, doubled spaces, blank runs.
        text = re.sub(r"(?m)^\s*(?:[-*•]|\d+[.)])\s*$\n?", "", text)
        text = re.sub(r"[ \t]{2,}", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        result["answer"] = text.strip()
    return result


_PRESUPPOSITION_RE = re.compile(
    r"^\s*(?:why|how\s+come)\s+(?:did|does|do)\s+(?P<rest>.+?)\s*\??\s*$", re.I)


def question_presupposition(question: str) -> str | None:
    """The assumption a "Why did/does X ...?" question takes for granted.

    "Why did the nap group perform worse?" assumes "the nap group perform(ed)
    worse". Only the do-support form is converted: it needs no guess about
    where the subject ends, so the statement is exact for any wording.
    """
    match = _PRESUPPOSITION_RE.match(question or "")
    if not match:
        return None
    rest = match.group("rest").strip()
    if len(rest.split()) < 3 or re.search(r"\d", rest):
        return None
    return rest[0].upper() + rest[1:] + "."


def check_question_premise(question: str, hits: list[dict], max_passages: int = 4) -> dict:
    """Score the question's presupposition against the top passages.

    Returns ``{"checked", "statement", "contradicted", "passage", "score"}``.
    A premise counts as contradicted only when one passage window rejects it
    with high confidence and no window supports it.
    """
    out = {"checked": False, "statement": None, "contradicted": False, "passage": None, "score": 0.0}
    statement = question_presupposition(question)
    if not statement or not hits or not getattr(settings, "nli_enabled", True) or _load() is None:
        return out
    out.update(checked=True, statement=statement)
    threshold = float(getattr(settings, "nli_premise_threshold", 0.9))
    window = int(getattr(settings, "nli_premise_chars", 1200) or 1200)
    jobs = []
    for rank, hit in enumerate(hits[:max_passages], 1):
        passage = str(hit.get("context_text") or hit.get("text") or "")
        for premise in _premise_windows(passage, statement, window):
            jobs.append((rank, _normalize_numbers(premise)))
    if not jobs:
        return out
    try:
        scores = score_pairs([(premise, statement) for _, premise in jobs])
    except Exception:
        logger.warning("NLI premise check failed", exc_info=True)
        return out
    if any(s["entailment"] >= float(getattr(settings, "nli_entailment_threshold", 0.5)) for s in scores):
        return out
    best_rank, best = max(((rank, s) for (rank, _), s in zip(jobs, scores)), key=lambda item: item[1]["contradiction"])
    if best["contradiction"] >= threshold:
        out.update(contradicted=True, passage=best_rank, score=round(best["contradiction"], 4))
    return out


__all__ = ["check_question_premise", "is_available", "question_presupposition", "score_pairs",
           "split_sentences", "verify_answer_claims"]
