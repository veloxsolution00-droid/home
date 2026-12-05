"""Run the labeled, CPU-only retrieval portion of the 100-case suite.

This deliberately does not call Ollama or grade answer correctness. It writes
per-question retrieval metrics to CSV and a machine-readable summary JSON.
"""
from __future__ import annotations

import csv
import json
import re
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATASET = ROOT / "evaluation" / "rag_scenarios_100_20261205.jsonl"
OUT_DIR = ROOT / "evaluation" / "rag_scenarios_100_20261205_results"
LOW_RAM_STOP_MB = 350


def flatten_cases(cases: list[dict]) -> list[dict]:
    rows = []
    for case in cases:
        turns = case.get("turns") or []
        if turns:
            previous = ""
            for index, turn in enumerate(turns, 1):
                question = turn["question"]
                # A follow-up turn cannot be answered in isolation. Carry the
                # previous turn into retrieval so the benchmark measures what the
                # chat surface actually sees, rather than an impossible query.
                if previous and _is_elliptical_followup(question):
                    retrieval_query = (
                        f"Previous question: {previous}\nFollow-up question: {question}"
                    )
                else:
                    retrieval_query = question
                rows.append({
                    **case, "question": question, "retrieval_query": retrieval_query,
                    "relevant_chunk_ids": turn.get("relevant_chunk_ids") or [],
                    "case_id": case["id"], "turn": index,
                })
                previous = question
        else:
            rows.append({**case, "case_id": case["id"], "turn": 1,
                         "retrieval_query": case.get("question") or ""})
    return rows


_ELLIPTICAL = re.compile(
    r"\b(?:it|its|them|they|he|she|him|her|his|hers|this|that|these|those)\b", re.I
)


def _is_elliptical_followup(question: str) -> bool:
    """Return true only for short turns that genuinely depend on prior context."""
    text = re.sub(r"\s+", " ", (question or "")).strip()
    if not text:
        return False
    if len(text.split()) <= 9 and _ELLIPTICAL.search(text):
        return True
    if re.match(r"^(?:and|why|how|what about|how about|what then)\b", text, re.I):
        return len(text.split()) <= 9
    return False



def run() -> int:
    from app.retrieval.store import search
    from app.retrieval.pipeline import rank_candidates
    import sqlite3

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = OUT_DIR / f"retrieval_100_{stamp}.csv"
    summary_path = OUT_DIR / f"retrieval_100_{stamp}_summary.json"
    cases = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = flatten_cases(cases)
    conn = sqlite3.connect(f"file:{(ROOT / 'data/metadata/documents.sqlite3').as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    fields = [
        "case_id", "turn", "category", "question", "expected_status", "gold_label_status",
        "gold_passage_ids", "gold_sources", "retrieved_passage_ids_at_10", "retrieved_sources_at_10",
        "recall_at_5", "recall_at_10", "precision_at_10", "mrr_at_10", "source_hit_at_5",
        "retrieval_latency_seconds", "available_ram_before_mb", "available_ram_after_mb",
        "process_rss_after_mb", "retrieval_gold_available",
    ]
    output = []
    latencies = []
    recalls5, recalls10, precisions10, reciprocal_ranks = [], [], [], []
    page_recalls5, page_recalls10, page_reciprocal_ranks = [], [], []
    min_available = psutil.virtual_memory().available / 2**20
    stop_reason = None
    page_cache: dict[str, tuple[str, int] | None] = {}

    def chunk_page(chunk_id: str):
        key = str(chunk_id or "")
        if key not in page_cache:
            hit = conn.execute(
                "SELECT document_id, page_number, page_start FROM chunk_provenance WHERE chunk_id=?",
                (key,),
            ).fetchone()
            page = None
            if hit:
                value = hit["page_number"] if hit["page_number"] is not None else hit["page_start"]
                if value is not None:
                    page = (str(hit["document_id"] or ""), int(value))
            page_cache[key] = page
        return page_cache[key]

    def page_matches(gold_page, retrieved_page) -> bool:
        # Chunk boundaries are arbitrary; a one-page tolerance treats adjacent
        # chunks of a split paragraph/table as the same evidence unit.
        if not gold_page or not retrieved_page:
            return False
        return (gold_page[0] == retrieved_page[0]
                and abs(gold_page[1] - retrieved_page[1]) <= 1)

    for index, row in enumerate(rows, 1):
        before = psutil.virtual_memory().available / 2**20
        if before < LOW_RAM_STOP_MB:
            stop_reason = f"Stopped before case {row['case_id']} because available RAM was {before:.0f} MB (<{LOW_RAM_STOP_MB} MB)."
            break
        started = time.perf_counter()
        retrieval_query = row.get("retrieval_query") or row["question"]
        candidates = search(retrieval_query, owner_id="local")
        ranked = rank_candidates(retrieval_query, candidates)
        elapsed = time.perf_counter() - started
        after = psutil.virtual_memory().available / 2**20
        min_available = min(min_available, before, after)
        latencies.append(elapsed)
        gold = set(row.get("relevant_chunk_ids") or [])
        top10 = ranked[:10]
        retrieved_ids = [str(item.get("id") or "") for item in top10]
        retrieved_sources = [str((item.get("metadata") or {}).get("filename") or "") for item in top10]
        gold_sources = []
        for chunk_id in sorted(gold):
            hit = conn.execute("SELECT filename FROM chunk_search WHERE chunk_id=?", (chunk_id,)).fetchone()
            if hit and hit["filename"] not in gold_sources:
                gold_sources.append(hit["filename"])
        if gold:
            found5 = gold.intersection(retrieved_ids[:5])
            found10 = gold.intersection(retrieved_ids)
            r5 = len(found5) / len(gold)
            r10 = len(found10) / len(gold)
            p10 = len(found10) / 10
            first_rank = next((i for i, chunk_id in enumerate(retrieved_ids, 1) if chunk_id in gold), None)
            rr = 1 / first_rank if first_rank else 0.0
            source_hit5 = any(src in gold_sources for src in retrieved_sources[:5])
            recalls5.append(r5); recalls10.append(r10); precisions10.append(p10); reciprocal_ranks.append(rr)

            gold_pages = [page for page in (chunk_page(cid) for cid in sorted(gold)) if page]
            retrieved_pages = [page for page in (chunk_page(cid) for cid in retrieved_ids) if page]
            page_found5 = sum(
                1 for gp in gold_pages
                if any(page_matches(gp, rp) for rp in retrieved_pages[:5])
            )
            page_found10 = sum(
                1 for gp in gold_pages
                if any(page_matches(gp, rp) for rp in retrieved_pages)
            )
            page_recalls5.append(page_found5 / max(1, len(gold_pages)))
            page_recalls10.append(page_found10 / max(1, len(gold_pages)))
            first_page_rank = next(
                (i for i, rp in enumerate(retrieved_pages, 1)
                 if any(page_matches(gp, rp) for gp in gold_pages)),
                None,
            )
            page_reciprocal_ranks.append(1 / first_page_rank if first_page_rank else 0.0)
        else:
            r5 = r10 = p10 = rr = ""
            source_hit5 = ""
        record = {
            "case_id": row["case_id"], "turn": row["turn"], "category": row.get("category"),
            "question": row["question"], "expected_status": row.get("expect_status"),
            "gold_label_status": row.get("gold_label_status"), "gold_passage_ids": ";".join(sorted(gold)),
            "gold_sources": ";".join(gold_sources), "retrieved_passage_ids_at_10": ";".join(retrieved_ids),
            "retrieved_sources_at_10": ";".join(retrieved_sources), "recall_at_5": r5, "recall_at_10": r10,
            "precision_at_10": p10, "mrr_at_10": rr, "source_hit_at_5": source_hit5,
            "retrieval_latency_seconds": round(elapsed, 4), "available_ram_before_mb": round(before),
            "available_ram_after_mb": round(after), "process_rss_after_mb": round(psutil.Process().memory_info().rss / 2**20),
            "retrieval_gold_available": bool(gold),
        }
        output.append(record)
        print(f"[{index:03d}/{len(rows):03d}] {row['case_id']} t{row['turn']} {elapsed:.2f}s recall@10={r10 if gold else 'n/a'} RAM={after:.0f}MB", flush=True)
        if after < LOW_RAM_STOP_MB:
            stop_reason = f"Stopped after case {row['case_id']} because available RAM was {after:.0f} MB (<{LOW_RAM_STOP_MB} MB)."
            break
    conn.close()
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(output)
    lat_sorted = sorted(latencies)
    pct = lambda x: lat_sorted[min(len(lat_sorted) - 1, round((len(lat_sorted) - 1) * x))] if lat_sorted else None
    by_category = defaultdict(list)
    for item in output:
        if item["retrieval_gold_available"]:
            by_category[item["category"]].append(item)
    summary = {
        "evaluation": "retrieval_only; no LLM answer generation or answer correctness grade",
        "dataset_cases": len(cases), "retrieval_queries_completed": len(output),
        "retrieval_queries_with_gold_passages": sum(bool(x["retrieval_gold_available"]) for x in output),
        "passage_recall_at_5": statistics.mean(recalls5) if recalls5 else None,
        "passage_recall_at_10": statistics.mean(recalls10) if recalls10 else None,
        "passage_precision_at_10": statistics.mean(precisions10) if precisions10 else None,
        "passage_mrr_at_10": statistics.mean(reciprocal_ranks) if reciprocal_ranks else None,
        "query_hit_rate_at_5": (
            sum(1 for value in recalls5 if value > 0) / len(recalls5) if recalls5 else None
        ),
        "query_hit_rate_at_10": (
            sum(1 for value in recalls10 if value > 0) / len(recalls10) if recalls10 else None
        ),
        "page_hit_rate_at_5_tolerance_1": (
            sum(1 for value in page_recalls5 if value > 0) / len(page_recalls5)
            if page_recalls5 else None
        ),
        "page_hit_rate_at_10_tolerance_1": (
            sum(1 for value in page_recalls10 if value > 0) / len(page_recalls10)
            if page_recalls10 else None
        ),
        "page_recall_at_5_tolerance_1": (
            statistics.mean(page_recalls5) if page_recalls5 else None
        ),
        "page_recall_at_10_tolerance_1": (
            statistics.mean(page_recalls10) if page_recalls10 else None
        ),
        "page_mrr_at_10_tolerance_1": (
            statistics.mean(page_reciprocal_ranks) if page_reciprocal_ranks else None
        ),
        "metric_note": (
            "passage_precision_at_10 is structurally bounded near 10% on this suite because "
            "most questions have one gold chunk in a 10-slot result window. Page-tolerance "
            "metrics treat a retrieved chunk within +/-1 page of a gold chunk in the same "
            "document as relevant, because chunk boundaries split single answers. Follow-up "
            "turns carry the previous question into retrieval."
        ),
        "retrieval_latency_seconds": {"mean": statistics.mean(latencies) if latencies else None, "median": statistics.median(latencies) if latencies else None, "p95_nearest_rank": pct(.95), "max": max(latencies) if latencies else None},
        "minimum_available_ram_mb": round(min_available), "stop_reason": stop_reason,
        "by_category": {
            cat: {"n": len(items), "recall_at_5": statistics.mean(float(x["recall_at_5"]) for x in items), "recall_at_10": statistics.mean(float(x["recall_at_10"]) for x in items), "mrr_at_10": statistics.mean(float(x["mrr_at_10"]) for x in items)}
            for cat, items in by_category.items()
        },
        "answer_correctness": "not measured in retrieval-only run",
        "citation_support": "not measured; requires generated answers and independent claim-level review",
        "abstention_accuracy": "not measured in retrieval-only run",
        "csv": str(csv_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SUMMARY", json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
