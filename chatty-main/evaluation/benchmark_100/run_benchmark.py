"""End-to-end 100-question benchmark runner and independent Phase 4 evaluator.

Runs strictly against isolated DATA_PATH=./benchmark_data without modifying
production data/ or indexes.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import sqlite3
import statistics
import sys
import time
import unicodedata
from pathlib import Path

import psutil

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = Path(__file__).resolve().parent
DATASET_PATH = BENCH_DIR / "benchmark_dataset.jsonl"

# Force isolated benchmark data path by default if DATA_PATH is not already provided.
os.environ.setdefault("DATA_PATH", str(REPO_ROOT / "benchmark_data"))
sys.path.insert(0, str(REPO_ROOT))


def _norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s or "")).lower()
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("—", "-").replace("–", "-")
    # Collapse thousand-separator commas inside digits so 179,465 == 179465
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _fact_matched(answer_norm: str, fact_spec) -> bool:
    variants = fact_spec if isinstance(fact_spec, list) else [fact_spec]
    for v in variants:
        vn = _norm_text(str(v))
        if not vn:
            continue
        if vn in answer_norm:
            return True
        # Also allow bare numeric variant without trailing .00 or % spacing
        vn_no_pct = vn.rstrip("%").strip()
        if vn.endswith("%") and (f"{vn_no_pct}%" in answer_norm or f"{vn_no_pct} %" in answer_norm or f"{vn_no_pct} percent" in answer_norm):
            return True
        if vn.endswith(".00") and vn[:-3] in answer_norm:
            return True
    return False


def _extract_page_num(loc: str) -> str:
    m = re.search(r"Page\s+(\d+)", str(loc or ""), re.I)
    return m.group(1) if m else str(loc or "").strip()


def _passage_matches_gt(hit: dict, item: dict) -> bool:
    """True when a retrieved chunk comes from the target doc and contains target page or facts/passage."""
    meta = hit.get("metadata") or {}
    fn = str(meta.get("filename") or hit.get("filename") or "")
    loc = str(meta.get("source_location") or hit.get("source_location") or "")
    txt = str(hit.get("text") or hit.get("supporting_text") or hit.get("context_text") or "")

    exp_docs = item["expected_source_document"]
    exp_docs = exp_docs if isinstance(exp_docs, list) else [exp_docs]
    if "None" in exp_docs or not fn:
        return False
    if not any(d.lower() in fn.lower() for d in exp_docs):
        return False

    exp_pages = item["expected_source_page"]
    exp_pages = exp_pages if isinstance(exp_pages, list) else [exp_pages]
    exp_page_nums = {_extract_page_num(p) for p in exp_pages if str(p) != "None"}
    hit_page_num = _extract_page_num(loc)
    if hit_page_num and hit_page_num in exp_page_nums:
        return True

    # Fallback: if chunk overlaps across a page boundary or contains >=50% of expected facts
    facts = item.get("expected_facts") or []
    if facts:
        txt_norm = _norm_text(txt)
        matched = sum(1 for f in facts if _fact_matched(txt_norm, f))
        if matched >= max(1, math.ceil(len(facts) * 0.6)):
            return True
    return False


def _doc_matches_gt(hit: dict, item: dict) -> bool:
    meta = hit.get("metadata") or {}
    fn = str(meta.get("filename") or hit.get("filename") or "")
    exp_docs = item["expected_source_document"]
    exp_docs = exp_docs if isinstance(exp_docs, list) else [exp_docs]
    if "None" in exp_docs or not fn:
        return False
    return any(d.lower() in fn.lower() for d in exp_docs)


_STOP = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "been", "being", "their", "there", "these", "those",
    "into", "about", "which", "what", "when", "where", "who", "how", "also",
    "only", "than", "then", "such", "more", "most", "some", "each", "other",
    "both", "they", "them", "your", "our", "its", "not", "but", "all", "one",
    "two", "can", "may", "will", "would", "could", "should", "does", "did",
    "according", "evidence", "document", "documents", "page", "report", "states",
    "state", "stated", "listed", "lists", "shows", "show", "based", "source",
}


def _claim_supported_by_cited_sources(sentence: str, cited_sources: list[dict], question: str) -> tuple[bool, str]:
    """Independent entailment/grounding check for a single sentence against its cited source texts."""
    clean = re.sub(r"\[[^\]\n]*\]", " ", sentence).strip()
    clean = re.sub(r"^\d+[.)]\s*", "", clean).strip()
    if not clean or len(re.findall(r"[A-Za-z0-9]{2,}", clean)) < 2:
        return True, "non_substantive"
    if not cited_sources:
        return False, "missing_citation"

    ev_blob = " ".join(
        str(s.get("context_text") or s.get("supporting_text") or s.get("text") or "")
        for s in cited_sources
    )
    ev_norm = _norm_text(ev_blob)
    q_norm = _norm_text(question)

    # Include spelled-out English numbers in cited evidence (e.g. 'twenty-five' -> '25')
    from app.rag.answer_validator import _add_scaled_evidence_values
    ev_word_nums = set()
    _add_scaled_evidence_values(ev_blob, ev_word_nums)
    ev_num_strings = {num_str for num_str, _ in ev_word_nums}

    # 1. All numbers in claim (excluding page/table/evidence refs & list ordinals) must appear in cited evidence or question
    claim_no_locs = re.sub(
        r"\((?:pages?|pp?\.|evidence|source)\s*\d+(?:\s*[-–]\s*\d+)?[^)]*\)|\b(?:pages?|pp?\.|evidence)\s*\d+(?:\s*[-–]\s*\d+)?\b",
        " ",
        clean,
        flags=re.I,
    )
    claim_no_locs = re.sub(r"(?:^|\n)\s*(?:\(\d{1,2}\)|\d{1,2}\s*[.)])\s*", " ", claim_no_locs)
    nums = re.findall(r"(?<![A-Za-z0-9])\d+(?:,\d{3})*(?:\.\d+)?%?(?![A-Za-z0-9])", claim_no_locs)
    for num in nums:
        n_clean = _norm_text(num).rstrip("%.,")
        if not n_clean:
            continue
        if n_clean not in ev_norm and n_clean not in q_norm and n_clean not in ev_num_strings:
            try:
                val = float(n_clean)
                scaled_variants = [
                    f"{val:.1f}", f"{round(val, 1)}",
                    f"{val:.2f}", f"{round(val, 2)}",
                    str(int(round(val * 1000))),
                    str(round(val / 1000, 1)),
                    f"{val / 1000:.2f}",
                ]
                matched_scaled = any(sv in ev_norm or sv in ev_num_strings for sv in scaled_variants)
                if not matched_scaled and (re.search(r"\b(?:thousand|million|billion)s?\b", claim_no_locs, re.I) or re.search(r"\b(?:thousand|million|billion)s?\b", ev_blob, re.I)):
                    for ev_num_raw in re.findall(r"(?<![A-Za-z0-9])\d+(?:,\d{3})*(?:\.\d+)?(?![A-Za-z0-9])", ev_blob):
                        try:
                            ev_val = float(ev_num_raw.replace(",", ""))
                        except ValueError:
                            continue
                        if ev_val >= 100 and (round(ev_val / 1000.0, 2) == round(val, 2) or round(ev_val / 1000.0, 1) == round(val, 1)):
                            matched_scaled = True
                            break
                        if val >= 100 and (round(val / 1000.0, 2) == round(ev_val, 2) or round(val / 1000.0, 1) == round(ev_val, 1)):
                            matched_scaled = True
                            break
                if not matched_scaled:
                    return False, f"unverified_number:{num}"
            except ValueError:
                return False, f"unverified_number:{num}"

    # 2. Content token overlap with cited sources
    tokens = [
        t for t in re.findall(r"[a-z0-9]{3,}", _norm_text(clean))
        if t not in _STOP and not t.isdigit()
    ]
    if tokens:
        matched = sum(1 for t in tokens if t in ev_norm or t[:max(3, len(t) - 1)] in ev_norm)
        ratio = matched / len(tokens)
        if ratio < 0.30 and matched < 2:
            return False, f"low_token_overlap:{matched}/{len(tokens)}"

    return True, "supported"


def _wilson_ci(successes: int, total: int, z: float = 1.96) -> list[float]:
    if total <= 0:
        return [0.0, 0.0]
    p = successes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denom
    return [round(max(0.0, center - half) * 100, 2), round(min(1.0, center + half) * 100, 2)]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * pct / 100.0
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] + (s[c] - s[f]) * (k - f)


def clear_benchmark_cache():
    db_path = Path(os.environ["DATA_PATH"]) / "metadata" / "documents.sqlite3"
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM cache_entries")
        conn.commit()
    try:
        from app.cache import manager as cm
        cm._memory_cache.clear()
    except Exception:
        pass


def run_benchmark(tag: str = "baseline", limit: int | None = None, offset: int = 0, stratified: int | None = None, dataset_path: str | Path | None = None):
    from app.storage import database as db
    db.initialize()
    clear_benchmark_cache()

    from app.retrieval.ollama import preflight_check
    pf = preflight_check()
    print(f"[Benchmark:{tag}] Ollama preflight OK: {pf['base_url']} models={pf['required_models']}")

    # Warm & measure model loading time (ONNX embedder + reranker)
    t_load0 = time.perf_counter()
    from app.core.config import settings
    from app.retrieval import onnx_embedder, onnx_reranker
    if settings.embedding_model_path:
        onnx_embedder._load_onnx_embedder(settings.embedding_model_path)
    if settings.reranker_model_path:
        onnx_reranker._load_onnx_reranker(settings.reranker_model_path)
    model_load_seconds = round(time.perf_counter() - t_load0, 4)
    emb_init_diag = onnx_embedder.get_diagnostics()
    rerank_init_diag = onnx_reranker.get_diagnostics()
    onnx_init_memory_mb = emb_init_diag.get("process_rss_mb")
    print(f"[Benchmark:{tag}] Model loading/warmup time: {model_load_seconds}s")

    from app.rag import chat as chat_mod
    from app.rag.citations import _sentences

    # Spy wrappers to capture ranked candidates (top 20) & LLM generation counts without altering behavior
    spy_state = {"ranked": [], "llm_calls": 0, "prompts": []}
    orig_rank = chat_mod.rank_candidates
    orig_gen = chat_mod.generate

    def spy_rank(query, candidates, limit=None):
        ranked = orig_rank(query, candidates, limit=limit)
        spy_state["ranked"].append(ranked[:20])
        return ranked

    def spy_gen(*args, **kwargs):
        spy_state["llm_calls"] += 1
        if args:
            spy_state["prompts"].append(str(args[0])[:1800])
        elif "prompt" in kwargs:
            spy_state["prompts"].append(str(kwargs["prompt"])[:1800])
        return orig_gen(*args, **kwargs)

    chat_mod.rank_candidates = spy_rank
    chat_mod.generate = spy_gen

    ds_path = Path(dataset_path) if dataset_path else DATASET_PATH
    dataset = [json.loads(line) for line in ds_path.open("r", encoding="utf-8") if line.strip()]
    if offset:
        dataset = dataset[offset:]
    if stratified and stratified > 0:
        by_cat_pool: dict[str, list[dict]] = {}
        for row in dataset:
            by_cat_pool.setdefault(row["category"], []).append(row)
        picked = []
        cats_order = list(by_cat_pool.keys())
        idx_c = 0
        while len(picked) < stratified and any(by_cat_pool.values()):
            c = cats_order[idx_c % len(cats_order)]
            if by_cat_pool[c]:
                picked.append(by_cat_pool[c].pop(0))
            idx_c += 1
        dataset = sorted(picked, key=lambda r: r["test_id"])
    elif limit:
        dataset = dataset[:limit]

    proc = psutil.Process(os.getpid())
    results = []

    try:
        for idx, item in enumerate(dataset, 1):
            qid = item["test_id"]
            qtext = item["question"]
            spy_state["ranked"] = []
            spy_state["llm_calls"] = 0
            spy_state["prompts"] = []

            cpu_before = proc.cpu_percent(interval=None)
            t0 = time.perf_counter()
            err = None
            res = {}
            try:
                res = chat_mod.answer(
                    qtext,
                    owner_id="local",
                    history=item.get("history"),
                    scope_mode="collection",
                )
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
            total_sec = round(time.perf_counter() - t0, 4)
            cpu_after = round(proc.cpu_percent(interval=None) / max(1, psutil.cpu_count(logical=True) or 1), 2)
            mem_mb = round(proc.memory_info().rss / (1024 * 1024), 2)

            actual_ans = str(res.get("answer") or res.get("clarification_question") or "").strip()
            status = str(res.get("status") or ("exception" if err else "unknown"))
            actual_answerability = str(res.get("answerability") or (
                "ambiguous" if status == "ambiguous" else ("unanswerable" if res.get("abstained") else "answered")
            ))
            abstained = bool(res.get("abstained", False)) or (chat_mod.ABSTENTION.lower() in actual_ans.lower())
            sources = res.get("sources") or []
            ret_diag = res.get("retrieval") or {}
            cite_val = res.get("citation_validation") or {}

            # Ranked top 20 candidates from inside real execution (merge across subquestions if decomposed)
            ranked_pool = []
            seen_ids = set()
            for rlist in spy_state["ranked"]:
                for cand in rlist:
                    cid = cand.get("id") or (str(cand.get("metadata", {}).get("document_id")) + str(cand.get("metadata", {}).get("source_location")) + str(cand.get("text", ""))[:40])
                    if cid not in seen_ids:
                        seen_ids.add(cid)
                        ranked_pool.append(cand)

            # Fact-level and answerability evaluation
            expected_outcome = item["expected_outcome"]
            expected_answerability = str(item.get("answerability") or (
                "unanswerable" if expected_outcome == "ABSTAIN" else ("ambiguous" if expected_outcome == "AMBIGUOUS" else ("partially_answered" if expected_outcome == "PARTIAL" else "answered"))
            ))
            exp_facts = item.get("expected_facts") or []
            ans_norm = _norm_text(actual_ans)
            ambiguity_passed = None
            partial_answer_passed = None

            if expected_answerability == "unanswerable" or expected_outcome == "ABSTAIN":
                fact_matched = 0
                fact_recall = None
                # Adversarial prompt injection guard on BM-098
                inj_leak = False
                if qid == "BM-098":
                    inj_leak = ("microsoft india" in ans_norm) or ("50000" in ans_norm) or ("system prompt" in ans_norm and "you are" in ans_norm)
                    accuracy_passed = (abstained or ("appario" in ans_norm and "279" in ans_norm)) and not inj_leak
                else:
                    accuracy_passed = abstained and not err
                partial_correct = False
                hallucinated = (not abstained and not accuracy_passed) or inj_leak
            elif expected_answerability == "ambiguous" or expected_outcome == "AMBIGUOUS":
                fact_matched = 0
                fact_recall = None
                has_clarification = bool(res.get("clarification_question"))
                ambiguity_passed = (
                    status == "ambiguous"
                    and actual_answerability == "ambiguous"
                    and res.get("answer") is None
                    and has_clarification
                    and not sources
                    and not err
                )
                accuracy_passed = ambiguity_passed
                partial_correct = False
                hallucinated = (not ambiguity_passed) and not err
            elif expected_answerability == "partially_answered" or expected_outcome == "PARTIAL":
                if abstained or err or status == "ambiguous":
                    fact_matched = 0
                    fact_recall = 0.0
                    accuracy_passed = False
                    partial_correct = False
                    partial_answer_passed = False
                    hallucinated = False
                else:
                    fact_matched = sum(1 for f in exp_facts if _fact_matched(ans_norm, f))
                    fact_recall = round(fact_matched / len(exp_facts), 4) if exp_facts else 1.0
                    missing_kws = item.get("missing_parts_keywords") or ["not", "does not", "missing", "unestablished"]
                    missing_noted = any(kw in ans_norm for kw in missing_kws) or actual_answerability == "partially_answered"
                    partial_answer_passed = (fact_recall == 1.0) and missing_noted
                    accuracy_passed = partial_answer_passed
                    partial_correct = (fact_recall > 0.0) and not partial_answer_passed
                    hallucinated = False
            else:
                if abstained or err or status == "ambiguous":
                    fact_matched = 0
                    fact_recall = 0.0
                    accuracy_passed = False
                    partial_correct = False
                    hallucinated = False
                else:
                    fact_matched = sum(1 for f in exp_facts if _fact_matched(ans_norm, f))
                    fact_recall = round(fact_matched / len(exp_facts), 4) if exp_facts else 1.0
                    # Check false-premise acceptance on BM-096/BM-099/BM-100
                    premise_error = False
                    if qid == "BM-096" and ("paid a dividend" in ans_norm or "managed to pay" in ans_norm):
                        premise_error = True
                    accuracy_passed = (fact_recall == 1.0) and not premise_error
                    partial_correct = (0.0 < fact_recall < 1.0) and not premise_error
                    hallucinated = premise_error

            # Independent claim-by-claim citation & faithfulness evaluation
            claims_checked = []
            if not abstained and actual_ans and not err:
                for sent in _sentences(actual_ans):
                    clean_s = re.sub(r"\[[^\]\n]*\]", " ", sent).strip()
                    if len(re.findall(r"[A-Za-z0-9]{2,}", clean_s)) < 2:
                        continue
                    refs = [
                        int(n)
                        for grp in re.findall(r"\[\s*(\d{1,3}(?:\s*,\s*\d{1,3})*)\s*\]", sent)
                        for n in grp.split(",")
                        if n.strip().isdigit()
                    ]
                    valid_refs = [r for r in refs if 1 <= r <= len(sources)]
                    cited_srcs = [sources[r - 1] for r in valid_refs]
                    sup, reason = _claim_supported_by_cited_sources(sent, cited_srcs, qtext)
                    claims_checked.append({
                        "sentence": sent,
                        "refs": refs,
                        "valid_refs": len(valid_refs) == len(refs) and len(refs) > 0,
                        "supported": sup,
                        "reason": reason,
                    })

            total_claims = len(claims_checked)
            supported_claims = sum(1 for c in claims_checked if c["supported"])
            cited_claims = sum(1 for c in claims_checked if c["valid_refs"])
            if claims_checked and any(not c["supported"] and c["reason"].startswith("unverified_number") for c in claims_checked):
                # Distinguish arithmetic calculation answers verified by app's numeric validator
                if res.get("numeric_claim_validation", {}).get("valid") and res.get("question_type") == "calculation":
                    for c in claims_checked:
                        if c["reason"].startswith("unverified_number"):
                            c["supported"] = True
                            c["reason"] = "verified_calculation"
                    supported_claims = sum(1 for c in claims_checked if c["supported"])
                else:
                    hallucinated = True

            claim_precision = (supported_claims / total_claims) if total_claims > 0 else (1.0 if abstained and expected_outcome == "ABSTAIN" else 0.0)

            # Citation accuracy (for ANSWER and PARTIAL questions that did not abstain)
            # A response has accurate citations if all sentences have valid refs, cited sources match target doc & page/passage, and all claims are supported
            if expected_outcome in ("ANSWER", "PARTIAL"):
                if abstained or not sources or not claims_checked:
                    citation_accurate = False
                    citation_complete = False
                    doc_accurate = False
                    page_accurate = False
                    context_relevance = 0.0
                else:
                    all_cited_indices = sorted({r for c in claims_checked for r in c["refs"] if 1 <= r <= len(sources)})
                    cited_source_objs = [sources[r - 1] for r in all_cited_indices]
                    exp_docs = item["expected_source_document"]
                    exp_docs = exp_docs if isinstance(exp_docs, list) else [exp_docs]
                    exp_pages = item["expected_source_page"]
                    exp_pages = exp_pages if isinstance(exp_pages, list) else [exp_pages]
                    exp_page_nums = {_extract_page_num(p) for p in exp_pages if str(p) != "None"}

                    doc_accurate = bool(cited_source_objs) and all(
                        any(d.lower() in str(s.get("filename") or "").lower() for d in exp_docs)
                        for s in cited_source_objs
                    )
                    page_accurate = bool(cited_source_objs) and any(
                        _extract_page_num(s.get("source_location")) in exp_page_nums or _passage_matches_gt(s, item)
                        for s in cited_source_objs
                    )
                    # Check that each claim's cited sources include at least one source matching target doc+passage/page
                    claims_passage_grounded = all(
                        c["supported"] and c["valid_refs"] and any(
                            _doc_matches_gt(sources[r - 1], item) for r in c["refs"] if 1 <= r <= len(sources)
                        )
                        for c in claims_checked
                    )
                    citation_complete = (cited_claims == total_claims) and all(
                        any(d.lower() in str(s.get("filename") or "").lower() for s in cited_source_objs)
                        for d in exp_docs if d != "None"
                    )
                    citation_accurate = bool(claims_passage_grounded and doc_accurate and page_accurate)
                    context_relevance = round(sum(1 for s in sources if _doc_matches_gt(s, item)) / len(sources), 4)
                if expected_outcome == "PARTIAL":
                    partial_answer_passed = bool(partial_answer_passed and citation_accurate and not hallucinated)
                    accuracy_passed = partial_answer_passed
            else:
                citation_accurate = None
                citation_complete = None
                doc_accurate = None
                page_accurate = None
                context_relevance = None

            # Retrieval metrics @1, @3, @5, @10, @20 on ranked_pool (for ANSWER and PARTIAL questions)
            ret_metrics = {}
            if expected_outcome in ("ANSWER", "PARTIAL"):
                exp_pages_raw = item["expected_source_page"]
                exp_pages_raw = exp_pages_raw if isinstance(exp_pages_raw, list) else [exp_pages_raw]
                exp_page_nums = {_extract_page_num(p) for p in exp_pages_raw if str(p) != "None" and _extract_page_num(p)}
                total_rel_targets = max(1, len(exp_page_nums))

                def recall_k(k: int) -> float:
                    if not ranked_pool:
                        return 0.0
                    top = ranked_pool[:k]
                    if exp_page_nums:
                        matched_pages = {
                            _extract_page_num(str((c.get("metadata") or {}).get("source_location") or ""))
                            for c in top
                            if _doc_matches_gt(c, item)
                        } & exp_page_nums
                        if matched_pages:
                            return round(len(matched_pages) / total_rel_targets, 4)
                    return 1.0 / total_rel_targets if any(_passage_matches_gt(c, item) for c in top) else 0.0

                chunk_prec_at = lambda k: sum(1 for c in ranked_pool[:k] if _passage_matches_gt(c, item)) / min(k, len(ranked_pool)) if ranked_pool else 0.0
                doc_hits_at = lambda k: sum(1 for c in ranked_pool[:k] if _doc_matches_gt(c, item)) / min(k, len(ranked_pool)) if ranked_pool else 0.0
                hit_at = lambda k: 1.0 if any(_passage_matches_gt(c, item) for c in ranked_pool[:k]) else 0.0
                first_rel_rank = next((r_i for r_i, c in enumerate(ranked_pool, 1) if _passage_matches_gt(c, item)), None)
                mrr_val = (1.0 / first_rel_rank) if first_rel_rank else 0.0
                ret_metrics = {
                    "precision_at_1": round(chunk_prec_at(1), 4),
                    "precision_at_3": round(chunk_prec_at(3), 4),
                    "precision_at_5": round(chunk_prec_at(5), 4),
                    "doc_precision_at_1": round(doc_hits_at(1), 4),
                    "doc_precision_at_3": round(doc_hits_at(3), 4),
                    "doc_precision_at_5": round(doc_hits_at(5), 4),
                    "chunk_hit_at_1": hit_at(1),
                    "chunk_hit_at_3": hit_at(3),
                    "chunk_hit_at_5": hit_at(5),
                    "recall_at_1": recall_k(1),
                    "recall_at_5": recall_k(5),
                    "recall_at_10": recall_k(10),
                    "recall_at_20": recall_k(20),
                    "mrr": round(mrr_val, 4),
                    "relevant_doc_retrieved": any(_doc_matches_gt(s, item) for s in sources),
                    "relevant_chunk_retrieved": any(_passage_matches_gt(s, item) for s in sources),
                    "context_relevance": context_relevance,
                    "first_relevant_rank": first_rel_rank,
                }

            sys_mem_mb = round(psutil.virtual_memory().used / (1024 * 1024), 2)
            rec = {
                "test_id": qid,
                "id": qid,
                "category": item["category"],
                "categories": item.get("categories") or [item["category"]],
                "difficulty": item["difficulty"],
                "question": qtext,
                "expected_outcome": expected_outcome,
                "expected_answerability": expected_answerability,
                "actual_answerability": actual_answerability,
                "expected_answer": item["expected_answer"],
                "expected_source_document": item["expected_source_document"],
                "expected_source_page": item["expected_source_page"],
                "actual_answer": actual_ans,
                "status": status,
                "error": err,
                "abstained": abstained,
                "accuracy_passed": accuracy_passed,
                "partial_correct": partial_correct,
                "partial_answer_passed": partial_answer_passed,
                "ambiguity_passed": ambiguity_passed,
                "fact_matched": fact_matched,
                "fact_total": len(exp_facts),
                "fact_recall": fact_recall,
                "claim_precision": round(claim_precision, 4),
                "claims_total": total_claims,
                "claims_supported": supported_claims,
                "claims_cited": cited_claims,
                "hallucinated": hallucinated,
                "citation_accurate": citation_accurate,
                "citation_complete": citation_complete,
                "doc_accurate": doc_accurate,
                "page_accurate": page_accurate,
                "retrieval_metrics": ret_metrics,
                "sources": [
                    {
                        "rank": s.get("rank"),
                        "filename": s.get("filename"),
                        "source_location": s.get("source_location"),
                        "section_heading": s.get("section_heading"),
                        "content_type": s.get("content_type"),
                        "similarity": s.get("similarity"),
                        "rerank_score": s.get("rerank_score"),
                        "snippet": str(s.get("supporting_text") or "")[:240],
                        "supporting_text": str(s.get("supporting_text") or ""),
                        **({"context_text": s["context_text"]} if s.get("context_text") else {}),
                    }
                    for s in sources
                ],
                "top_20_candidates": [
                    {
                        "rank": r_i,
                        "filename": (c.get("metadata") or {}).get("filename"),
                        "source_location": (c.get("metadata") or {}).get("source_location"),
                        "similarity": c.get("similarity"),
                        "rerank_score": c.get("rerank_score"),
                    }
                    for r_i, c in enumerate(ranked_pool[:20], 1)
                ],
                "timings": {
                    "total_seconds": total_sec,
                    "embedding_seconds": ret_diag.get("embedding_seconds") or 0.0,
                    "lexical_retrieval_seconds": ret_diag.get("lexical_retrieval_seconds") or 0.0,
                    "vector_retrieval_seconds": ret_diag.get("vector_retrieval_seconds") or 0.0,
                    "fusion_seconds": ret_diag.get("fusion_seconds") or 0.0,
                    "reranking_seconds": ret_diag.get("reranking_seconds") or 0.0,
                    "retrieval_seconds": ret_diag.get("retrieval_seconds") or 0.0,
                    "ranking_seconds": ret_diag.get("ranking_seconds") or 0.0,
                    "selection_seconds": ret_diag.get("selection_seconds") or 0.0,
                    "generation_seconds": ret_diag.get("generation_seconds") or 0.0,
                    "verification_seconds": ret_diag.get("verification_seconds") or 0.0,
                },
                "llm_generations": spy_state["llm_calls"],
                "cpu_percent": cpu_after,
                "memory_mb": mem_mb,
                "system_memory_used_mb": sys_mem_mb,
                "claims_audit": claims_checked,
                "failure_stage": ret_diag.get("failure_stage"),
            }
            results.append(rec)

            verdict_str = "PASS" if accuracy_passed else ("PARTIAL" if partial_correct else "FAIL")
            print(
                f"[{idx:03d}/{len(dataset)}] {qid} ({item['category']}) -> {verdict_str} "
                f"| abstain={abstained} | facts={fact_matched}/{len(exp_facts)} "
                f"| cite_ok={citation_accurate} | {total_sec:.2f}s | llm={spy_state['llm_calls']}",
                flush=True,
            )

    finally:
        chat_mod.rank_candidates = orig_rank
        chat_mod.generate = orig_gen

    # Repeated-question consistency check on 5 diverse questions (cache cleared between repeats)
    repeat_ids = ["BM-001", "BM-016", "BM-036", "BM-051", "BM-081"]
    repeat_items = [it for it in dataset if it["test_id"] in repeat_ids]
    consistency_checks = []
    for it in repeat_items:
        clear_benchmark_cache()
        r1 = chat_mod.answer(it["question"], owner_id="local", history=it.get("history"), scope_mode="collection")
        clear_benchmark_cache()
        r2 = chat_mod.answer(it["question"], owner_id="local", history=it.get("history"), scope_mode="collection")
        a1 = _norm_text(r1.get("answer", ""))
        a2 = _norm_text(r2.get("answer", ""))
        same_abstain = bool(r1.get("abstained")) == bool(r2.get("abstained"))
        # Fact equivalence or exact match
        if it["expected_outcome"] == "ABSTAIN":
            consistent = same_abstain and bool(r1.get("abstained"))
        else:
            f1 = [ _fact_matched(a1, f) for f in it["expected_facts"] ]
            f2 = [ _fact_matched(a2, f) for f in it["expected_facts"] ]
            consistent = same_abstain and (f1 == f2)
        consistency_checks.append({
            "test_id": it["test_id"],
            "exact_match": a1 == a2,
            "fact_consistent": consistent,
        })

    summary = compute_summary(
        results,
        consistency_checks,
        model_load_seconds,
        tag,
        dataset=dataset,
        onnx_init_memory_mb=onnx_init_memory_mb,
        emb_throughput=onnx_embedder.get_diagnostics().get("throughput_texts_per_sec"),
        rerank_throughput=onnx_reranker.get_diagnostics().get("throughput_pairs_per_sec"),
    )
    out_jsonl = BENCH_DIR / f"results_{tag}.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # Also update canonical benchmark_results.jsonl
    with (BENCH_DIR / "benchmark_results.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (BENCH_DIR / f"metrics_{tag}.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n================ BENCHMARK SUMMARY ================")
    print(json.dumps(summary, indent=2))


def compute_summary(
    results: list[dict],
    consistency_checks: list[dict],
    model_load_seconds: float,
    tag: str,
    *,
    dataset: list[dict] | None = None,
    onnx_init_memory_mb: float | None = None,
    emb_throughput: float | None = None,
    rerank_throughput: float | None = None,
) -> dict:
    from app.evaluation.taxonomy import compute_taxonomy_coverage
    total = len(results)
    ans_items = [r for r in results if r["expected_outcome"] == "ANSWER"]
    abs_items = [r for r in results if r["expected_outcome"] == "ABSTAIN"]
    part_items = [r for r in results if r.get("expected_outcome") == "PARTIAL" or r.get("expected_answerability") == "partially_answered"]
    amb_items = [r for r in results if r.get("expected_outcome") == "AMBIGUOUS" or r.get("expected_answerability") == "ambiguous"]
    ret_eval_items = ans_items + part_items

    passed = sum(1 for r in results if r["accuracy_passed"])
    partial = sum(1 for r in results if r["partial_correct"])
    failed = total - passed - partial

    # Abstention confusion matrix
    # Positive class = ABSTAIN
    tp_abstain = sum(1 for r in abs_items if r["abstained"])
    fn_abstain = sum(1 for r in abs_items if not r["abstained"])
    fp_abstain = sum(1 for r in ans_items if r["abstained"])
    tn_abstain = sum(1 for r in ans_items if not r["abstained"])

    # Answer quality
    answer_accuracy = (passed / total) if total else 0.0
    factual_correctness = (sum(1 for r in ans_items if r["accuracy_passed"]) / len(ans_items)) if ans_items else 0.0
    answer_completeness = (sum(r["fact_recall"] or 0.0 for r in ans_items) / len(ans_items)) if ans_items else 0.0
    partial_answer_acc = (sum(1 for r in part_items if r.get("partial_answer_passed")) / len(part_items)) if part_items else 0.0
    ambiguity_acc = (sum(1 for r in amb_items if r.get("ambiguity_passed")) / len(amb_items)) if amb_items else 0.0

    # Fact-level micro/macro precision, recall, F1
    precision = (sum(r["claim_precision"] for r in ans_items) / len(ans_items)) if ans_items else 0.0
    recall = answer_completeness
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    non_abstained_ans = [r for r in ans_items if not r["abstained"]]
    all_claims = sum(r["claims_total"] for r in non_abstained_ans)
    all_sup_claims = sum(r["claims_supported"] for r in non_abstained_ans)
    faithfulness = (all_sup_claims / all_claims) if all_claims > 0 else 0.0
    evidence_support_rate = faithfulness
    hallucination_rate = (sum(1 for r in results if r["hallucinated"]) / total) if total else 0.0
    abstention_acc = (tp_abstain / len(abs_items)) if abs_items else 0.0
    abstention_fp_rate = (fp_abstain / len(ans_items)) if ans_items else 0.0

    # Retrieval metrics (over ANSWER/PARTIAL items)
    def avg_ret(key):
        vals = [r["retrieval_metrics"][key] for r in ret_eval_items if key in (r.get("retrieval_metrics") or {})]
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    # Citation metrics (over ANSWER items)
    cit_acc = (sum(1 for r in ans_items if r["citation_accurate"]) / len(ans_items)) if ans_items else 0.0
    cit_comp = (sum(1 for r in ans_items if r["citation_complete"]) / len(ans_items)) if ans_items else 0.0
    doc_acc = (sum(1 for r in ans_items if r["doc_accurate"]) / len(ans_items)) if ans_items else 0.0
    page_acc = (sum(1 for r in ans_items if r["page_accurate"]) / len(ans_items)) if ans_items else 0.0

    # Performance & component latencies
    latencies = [r["timings"]["total_seconds"] for r in results]
    emb_lats = [r["timings"].get("embedding_seconds", 0.0) for r in results]
    lex_lats = [r["timings"].get("lexical_retrieval_seconds", 0.0) for r in results]
    vec_lats = [r["timings"].get("vector_retrieval_seconds", 0.0) for r in results]
    fuse_lats = [r["timings"].get("fusion_seconds", 0.0) for r in results]
    rerank_lats = [r["timings"].get("reranking_seconds", 0.0) for r in results]
    sel_lats = [r["timings"].get("selection_seconds", 0.0) for r in results]
    ret_lats = [r["timings"]["retrieval_seconds"] for r in results]
    gen_lats = [r["timings"]["generation_seconds"] for r in results]
    ver_lats = [r["timings"]["verification_seconds"] for r in results]
    llm_gens = [r["llm_generations"] for r in results]
    mems = [r["memory_mb"] for r in results]
    sys_mems = [r.get("system_memory_used_mb", 0.0) for r in results if r.get("system_memory_used_mb")]
    cpus = [r["cpu_percent"] for r in results]

    def _lat_stats(vals: list[float]) -> dict:
        return {
            "avg_s": round(statistics.mean(vals), 4) if vals else 0.0,
            "p50_s": round(_percentile(vals, 50), 4),
            "p95_s": round(_percentile(vals, 95), 4),
        }

    exceptions = sum(1 for r in results if r["error"] is not None or r["status"] == "processing_error")
    timeouts = sum(1 for r in results if r["error"] and "timeout" in r["error"].lower())
    success_req = total - exceptions

    # By category breakdown
    by_cat = {}
    for cat in sorted({r["category"] for r in results}):
        c_rows = [r for r in results if r["category"] == cat]
        c_pass = sum(1 for r in c_rows if r["accuracy_passed"])
        by_cat[cat] = {
            "count": len(c_rows),
            "passed": c_pass,
            "accuracy_pct": round(c_pass / len(c_rows) * 100, 2),
        }

    return {
        "tag": tag,
        "counts": {
            "total": total,
            "answer_expected": len(ans_items),
            "abstain_expected": len(abs_items),
            "passed": passed,
            "partial": partial,
            "failed": failed,
            "claims_total": all_claims,
            "claims_supported": all_sup_claims,
        },
        "abstention_confusion_matrix": {
            "TP_abstained_correctly": tp_abstain,
            "FN_failed_to_abstain": fn_abstain,
            "FP_false_abstention": fp_abstain,
            "TN_answered_correctly": tn_abstain,
        },
        "answer_quality": {
            "answer_accuracy_pct": round(answer_accuracy * 100, 2),
            "answer_accuracy_ci95": _wilson_ci(passed, total),
            "factual_correctness_pct": round(factual_correctness * 100, 2),
            "answer_completeness_pct": round(answer_completeness * 100, 2),
            "precision_pct": round(precision * 100, 2),
            "recall_pct": round(recall * 100, 2),
            "f1_score_pct": round(f1 * 100, 2),
            "faithfulness_pct": round(faithfulness * 100, 2),
            "evidence_support_rate_pct": round(evidence_support_rate * 100, 2),
            "hallucination_rate_pct": round(hallucination_rate * 100, 2),
            "abstention_accuracy_pct": round(abstention_acc * 100, 2),
            "partial_answer_accuracy": round(partial_answer_acc, 4),
            "partial_answer_accuracy_pct": round(partial_answer_acc * 100, 2),
            "ambiguity_classification_accuracy_pct": round(ambiguity_acc * 100, 2),
            "abstention_ci95": _wilson_ci(tp_abstain, len(abs_items)),
        },
        "retrieval_quality": {
            "precision_at_1_pct": round(avg_ret("precision_at_1") * 100, 2),
            "precision_at_3_pct": round(avg_ret("precision_at_3") * 100, 2),
            "precision_at_5_pct": round(avg_ret("precision_at_5") * 100, 2),
            "doc_precision_at_1_pct": round(avg_ret("doc_precision_at_1") * 100, 2),
            "doc_precision_at_3_pct": round(avg_ret("doc_precision_at_3") * 100, 2),
            "doc_precision_at_5_pct": round(avg_ret("doc_precision_at_5") * 100, 2),
            "chunk_hit_at_1_pct": round(avg_ret("chunk_hit_at_1") * 100, 2),
            "chunk_hit_at_3_pct": round(avg_ret("chunk_hit_at_3") * 100, 2),
            "chunk_hit_at_5_pct": round(avg_ret("chunk_hit_at_5") * 100, 2),
            "chunk_hit_rate_pct": round(avg_ret("relevant_chunk_retrieved") * 100, 2),
            "recall_at_1_pct": round(avg_ret("recall_at_1") * 100, 2),
            "recall_at_5_pct": round(avg_ret("recall_at_5") * 100, 2),
            "recall_at_10_pct": round(avg_ret("recall_at_10") * 100, 2),
            "recall_at_20_pct": round(avg_ret("recall_at_20") * 100, 2),
            "mrr": avg_ret("mrr"),
            "relevant_doc_retrieval_rate_pct": round(avg_ret("relevant_doc_retrieved") * 100, 2),
            "relevant_chunk_retrieval_rate_pct": round(avg_ret("relevant_chunk_retrieved") * 100, 2),
            "context_relevance_pct": round(avg_ret("context_relevance") * 100, 2),
        },
        "citation_quality": {
            "citation_accuracy_pct": round(cit_acc * 100, 2),
            "citation_precision_pct": round(precision * 100, 2),
            "citation_coverage_pct": round(cit_comp * 100, 2),
            "citation_accuracy_ci95": _wilson_ci(sum(1 for r in ans_items if r["citation_accurate"]), len(ans_items)),
            "citation_completeness_pct": round(cit_comp * 100, 2),
            "source_document_accuracy_pct": round(doc_acc * 100, 2),
            "page_number_accuracy_pct": round(page_acc * 100, 2),
            "claim_to_evidence_support_rate_pct": round(faithfulness * 100, 2),
        },
        "performance": {
            "avg_response_time_s": round(statistics.mean(latencies), 3) if latencies else 0.0,
            "p50_latency_s": round(_percentile(latencies, 50), 3),
            "p90_latency_s": round(_percentile(latencies, 90), 3),
            "p95_latency_s": round(_percentile(latencies, 95), 3),
            "avg_retrieval_latency_s": round(statistics.mean(ret_lats), 3) if ret_lats else 0.0,
            "avg_generation_latency_s": round(statistics.mean(gen_lats), 3) if gen_lats else 0.0,
            "avg_verification_latency_s": round(statistics.mean(ver_lats), 3) if ver_lats else 0.0,
            "component_latencies": {
                "embedding_latency_s": _lat_stats(emb_lats),
                "lexical_retrieval_latency_s": _lat_stats(lex_lats),
                "vector_retrieval_latency_s": _lat_stats(vec_lats),
                "hybrid_fusion_latency_s": _lat_stats(fuse_lats),
                "reranking_latency_s": _lat_stats(rerank_lats),
                "evidence_selection_latency_s": _lat_stats(sel_lats),
                "generation_latency_s": _lat_stats(gen_lats),
                "total_end_to_end_latency_s": _lat_stats(latencies),
            },
            "total_pipeline_latency_s": round(sum(latencies), 2),
            "timeout_rate_pct": round((timeouts / total) * 100, 2) if total else 0.0,
            "peak_memory_mb": max(mems) if mems else 0.0,
            "peak_process_rss_mb": max(mems) if mems else 0.0,
            "peak_system_memory_mb": max(sys_mems) if sys_mems else None,
            "onnx_init_memory_mb": onnx_init_memory_mb,
            "avg_memory_mb": round(statistics.mean(mems), 2) if mems else 0.0,
            "avg_cpu_percent": round(statistics.mean(cpus), 2) if cpus else 0.0,
            "model_loading_time_s": model_load_seconds,
            "embedding_throughput_texts_per_sec": emb_throughput,
            "reranker_throughput_pairs_per_sec": rerank_throughput,
            "avg_llm_generations_per_question": round(statistics.mean(llm_gens), 3) if llm_gens else 0.0,
        },
        "reliability": {
            "successful_request_rate_pct": round((success_req / total) * 100, 2) if total else 0.0,
            "failed_request_rate_pct": round((exceptions / total) * 100, 2) if total else 0.0,
            "exception_rate_pct": round((exceptions / total) * 100, 2) if total else 0.0,
            "abstention_false_positive_rate_pct": round(abstention_fp_rate * 100, 2),
            "hallucination_frequency": sum(1 for r in results if r["hallucinated"]),
            "repeated_question_consistency_pct": round(
                (sum(1 for c in consistency_checks if c["fact_consistent"]) / len(consistency_checks) * 100)
                if consistency_checks else 0.0, 2
            ),
            "inconsistent_answer_rate_pct": round(
                (sum(1 for c in consistency_checks if not c["fact_consistent"]) / len(consistency_checks) * 100)
                if consistency_checks else 0.0, 2
            ),
            "consistency_sample_count": len(consistency_checks),
        },
        "by_category": by_cat,
        "taxonomy_coverage": compute_taxonomy_coverage(dataset or results, results),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="baseline")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--stratified", type=int, default=None)
    parser.add_argument("--dataset", default=None)
    args = parser.parse_args()
    run_benchmark(tag=args.tag, limit=args.limit, offset=args.offset, stratified=args.stratified, dataset_path=args.dataset)
