"""Recompute retrieval metrics after correcting passage labels, without rerunning search."""
from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "evaluation" / "rag_scenarios_100_20261205.jsonl"
RESULTS = ROOT / "evaluation" / "rag_scenarios_100_20261205_results"


def main() -> None:
    import sqlite3

    source_csv = max(RESULTS.glob("retrieval_100_*.csv"), key=lambda p: p.stat().st_mtime)
    cases = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines() if line.strip()]
    labels = {}
    for case in cases:
        if case.get("turns"):
            for index, turn in enumerate(case["turns"], 1):
                labels[(case["id"], index)] = set(turn.get("relevant_chunk_ids") or [])
        else:
            labels[(case["id"], 1)] = set(case.get("relevant_chunk_ids") or [])
    conn = sqlite3.connect(f"file:{(ROOT / 'data/metadata/documents.sqlite3').as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    with source_csv.open(encoding="utf-8-sig", newline="") as handle:
        old_rows = list(csv.DictReader(handle))
        fields = list(old_rows[0]) + ["source_hit_at_10", "query_hit_at_10"]
    rows = []
    for row in old_rows:
        gold = labels.get((row["case_id"], int(row["turn"])), set())
        retrieved = (row.get("retrieved_passage_ids_at_10") or "").split(";")
        retrieved = [value for value in retrieved if value]
        sources = (row.get("retrieved_sources_at_10") or "").split(";")
        sources = [value for value in sources if value]
        gold_sources = []
        for chunk_id in sorted(gold):
            item = conn.execute("SELECT filename FROM chunk_search WHERE chunk_id=?", (chunk_id,)).fetchone()
            if item and item["filename"] not in gold_sources:
                gold_sources.append(item["filename"])
        if gold:
            hit5 = len(gold.intersection(retrieved[:5]))
            hit10 = len(gold.intersection(retrieved[:10]))
            row["recall_at_5"] = hit5 / len(gold)
            row["recall_at_10"] = hit10 / len(gold)
            row["precision_at_10"] = hit10 / 10
            rank = next((i for i, cid in enumerate(retrieved[:10], 1) if cid in gold), None)
            row["mrr_at_10"] = 1 / rank if rank else 0.0
            row["source_hit_at_5"] = any(x in gold_sources for x in sources[:5])
            row["source_hit_at_10"] = any(x in gold_sources for x in sources[:10])
            row["query_hit_at_10"] = hit10 > 0
        else:
            row["recall_at_5"] = row["recall_at_10"] = row["precision_at_10"] = row["mrr_at_10"] = ""
            row["source_hit_at_5"] = row["source_hit_at_10"] = row["query_hit_at_10"] = ""
        row["gold_passage_ids"] = ";".join(sorted(gold))
        row["gold_sources"] = ";".join(gold_sources)
        row["retrieval_gold_available"] = bool(gold)
        rows.append(row)
    conn.close()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = RESULTS / f"retrieval_100_{stamp}_regraded.csv"
    summary_path = RESULTS / f"retrieval_100_{stamp}_regraded_summary.json"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    scored = [r for r in rows if r["retrieval_gold_available"]]
    by_category = defaultdict(list)
    for row in scored:
        by_category[row["category"]].append(row)
    summary = {
        "evaluation": "single-query hybrid retrieval + RRF + BGE reranking; no LLM generation",
        "result_basis": "retrieval outputs from the completed run, metrics recalculated against reviewed passage labels",
        "dataset_cases": len(cases), "retrieval_queries_completed": len(rows),
        "queries_with_passage_gold": len(scored),
        "query_hit_rate_at_5": statistics.mean(float(r["recall_at_5"]) > 0 for r in scored) if scored else None,
        "query_hit_rate_at_10": statistics.mean(bool(r["query_hit_at_10"]) for r in scored) if scored else None,
        "passage_recall_at_5": statistics.mean(float(r["recall_at_5"]) for r in scored) if scored else None,
        "passage_recall_at_10": statistics.mean(float(r["recall_at_10"]) for r in scored) if scored else None,
        "passage_precision_at_10": statistics.mean(float(r["precision_at_10"]) for r in scored) if scored else None,
        "passage_mrr_at_10": statistics.mean(float(r["mrr_at_10"]) for r in scored) if scored else None,
        "source_hit_rate_at_5": statistics.mean(bool(r["source_hit_at_5"]) for r in scored) if scored else None,
        "retrieval_latency_seconds": {
            "mean": statistics.mean(float(r["retrieval_latency_seconds"]) for r in rows) if rows else None,
            "median": statistics.median(float(r["retrieval_latency_seconds"]) for r in rows) if rows else None,
            "p95_nearest_rank": sorted(float(r["retrieval_latency_seconds"]) for r in rows)[min(len(rows)-1, round(.95*(len(rows)-1)))] if rows else None,
        },
        "minimum_available_ram_mb": min(int(r["available_ram_after_mb"]) for r in rows) if rows else None,
        "by_category": {
            name: {"n": len(items), "query_hit_rate_at_10": statistics.mean(bool(x["query_hit_at_10"]) for x in items),
                  "passage_recall_at_10": statistics.mean(float(x["recall_at_10"]) for x in items),
                  "mrr_at_10": statistics.mean(float(x["mrr_at_10"]) for x in items)}
            for name, items in by_category.items()
        },
        "answer_correctness": "not measured; no model answer generation in this run",
        "citation_support": "not measured; requires generated answers and independent claim-level review",
        "abstention_accuracy": "not measured; retrieval metrics do not determine answerability",
        "source_csv": str(source_csv), "regraded_csv": str(csv_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
