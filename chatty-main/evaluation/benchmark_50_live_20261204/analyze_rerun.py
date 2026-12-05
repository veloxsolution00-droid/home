"""Build a transparent, partial CSV/summary from the latest live benchmark JSONL."""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATASET = BASE / "benchmark_50.jsonl"
RAW = max((BASE / "results_final").glob("*.jsonl"), key=lambda p: p.stat().st_mtime)
CSV_OUT = BASE / "benchmark_50_live_20261204_partial.csv"
SUMMARY_OUT = BASE / "benchmark_50_live_20261204_partial_summary.json"


def main() -> None:
    cases = {c["id"]: c for c in map(json.loads, DATASET.read_text(encoding="utf-8").splitlines()) if c}
    rows = [json.loads(line) for line in RAW.read_text(encoding="utf-8").splitlines() if line.strip()]

    from app.core.config import settings
    from app.retrieval.onnx_embedder import embed_texts

    vectors = embed_texts(
        [text for r in rows for text in (r.get("actual_question") or r["question"], r.get("answer_text") or "")],
        model_dir=settings.embedding_model_path,
        batch_size=16,
    )

    fields = [
        "run_status", "case_id", "turn", "category", "scope_mode", "question", "answer",
        "wall_latency_seconds", "answer_relevance_bge_cosine", "answer_relevance_definition",
        "expected_answer_group_coverage", "expected_answer_groups_covered", "expected_answer_groups_total",
        "status_correct", "gold_answer_terms_ok", "expected_source", "retrieved_sources",
        "source_hit_at_1", "source_hit_at_3", "source_hit_at_5", "source_mrr",
        "citation_validation_format_ok", "claim_count", "claims_deterministically_supported",
        "claims_deterministically_unsupported", "deterministic_claim_support_rate",
        "independent_claim_support", "independent_citation_precision", "independent_citation_recall",
        "routing_correct", "benchmark_heuristic_pass", "abstained", "verification_mode",
        "verification_trigger", "verification_called", "llm_calls",
        "query_understanding_seconds", "query_expansion_seconds", "embedding_seconds",
        "dense_retrieval_seconds", "keyword_retrieval_seconds", "rrf_fusion_seconds",
        "reranking_seconds", "evidence_selection_seconds", "context_construction_seconds",
        "generation_seconds", "verification_seconds", "citation_validation_seconds",
        "retrieval_total_seconds", "request_total_seconds", "app_rss_before_mb", "app_rss_after_mb",
        "system_available_before_mb", "system_available_after_mb", "app_reported_ollama_rss_after_mb",
        "llama_server_rss_peak_observed_run_mb", "system_available_min_observed_run_mb",
    ]
    output = []
    for idx, row in enumerate(rows):
        qv, av = vectors[2 * idx], vectors[2 * idx + 1]
        relevance = sum(a * b for a, b in zip(qv, av))
        case = cases[row["id"]]
        groups = case.get("must_include_any") or []
        answer_low = (row.get("answer_text") or "").casefold()
        covered = sum(any(str(term).casefold() in answer_low for term in group) for group in groups)
        retrieved = row.get("retrieved_sources") or []
        expected_source = row.get("expected_source")
        ranks = [i + 1 for i, src in enumerate(retrieved) if expected_source and expected_source.casefold() in src.casefold()]
        diag = row.get("request_diagnostics") or {}
        stages = diag.get("stages_seconds") or {}
        mem0, mem1 = diag.get("memory_before") or {}, diag.get("memory_after") or {}
        claims = row.get("claims") or []
        supported = sum(c.get("status") == "supported" for c in claims)
        unsupported = sum(c.get("status") == "unsupported" for c in claims)
        output.append({
            "run_status": "partial_not_a_50_case_result", "case_id": row["id"], "turn": row["turn"],
            "category": row["category"], "scope_mode": row.get("scope_mode"),
            "question": row.get("actual_question") or row.get("question"), "answer": row.get("answer_text"),
            "wall_latency_seconds": row.get("wall_seconds"), "answer_relevance_bge_cosine": round(relevance, 6),
            "answer_relevance_definition": "BGE cosine(question, full answer); topical similarity proxy, not correctness",
            "expected_answer_group_coverage": round(covered / len(groups), 4) if groups else "",
            "expected_answer_groups_covered": covered if groups else "", "expected_answer_groups_total": len(groups),
            "status_correct": row.get("status_ok"), "gold_answer_terms_ok": row.get("terms_ok"),
            "expected_source": expected_source, "retrieved_sources": "; ".join(retrieved),
            "source_hit_at_1": bool(ranks and min(ranks) <= 1) if expected_source else "",
            "source_hit_at_3": bool(ranks and min(ranks) <= 3) if expected_source else "",
            "source_hit_at_5": bool(ranks and min(ranks) <= 5) if expected_source else "",
            "source_mrr": round(1 / min(ranks), 4) if ranks else (0.0 if expected_source else ""),
            "citation_validation_format_ok": (row.get("citation_validation") or {}).get("valid"),
            "claim_count": len(claims), "claims_deterministically_supported": supported,
            "claims_deterministically_unsupported": unsupported,
            "deterministic_claim_support_rate": round(supported / len(claims), 4) if claims else "",
            "independent_claim_support": "not independently judged", "independent_citation_precision": "not independently judged",
            "independent_citation_recall": "not independently judged", "routing_correct": row.get("routing_ok"),
            "benchmark_heuristic_pass": row.get("passed"), "abstained": row.get("abstained"),
            "verification_mode": (row.get("verification") or {}).get("mode"),
            "verification_trigger": (row.get("verification") or {}).get("trigger"),
            "verification_called": (row.get("verification") or {}).get("checked"), "llm_calls": diag.get("llm_calls"),
            **{f"{name}_seconds": stages.get(name, "") for name in (
                "query_understanding", "query_expansion", "embedding", "dense_retrieval", "keyword_retrieval",
                "rrf_fusion", "reranking", "evidence_selection", "context_construction", "generation",
                "verification", "citation_validation", "retrieval_total")},
            "request_total_seconds": diag.get("total_seconds", ""),
            "app_rss_before_mb": mem0.get("app_rss_mb", ""), "app_rss_after_mb": mem1.get("app_rss_mb", ""),
            "system_available_before_mb": mem0.get("system_available_mb", ""),
            "system_available_after_mb": mem1.get("system_available_mb", ""),
            "app_reported_ollama_rss_after_mb": mem1.get("ollama_process_rss_mb", ""),
            "llama_server_rss_peak_observed_run_mb": 3324,
            "system_available_min_observed_run_mb": 260,
        })

    with CSV_OUT.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)

    lat = [float(r["wall_seconds"]) for r in rows]
    case_pass = {r["id"]: all(x["passed"] for x in rows if x["id"] == r["id"]) for r in rows}
    bge = [float(r["answer_relevance_bge_cosine"]) for r in output]
    groups_total = sum(len(cases[r["id"]].get("must_include_any") or []) for r in rows)
    groups_covered = sum(int(r["expected_answer_groups_covered"] or 0) for r in output)
    llm_calls = [int((r.get("request_diagnostics") or {}).get("llm_calls") or 0) for r in rows]
    sorted_lat = sorted(lat)
    p95 = sorted_lat[min(len(sorted_lat)-1, round(.95 * (len(sorted_lat)-1)))]
    summary = {
        "run_status": "partial_stopped_for_low_available_ram", "completed_cases": len(case_pass),
        "total_cases": len(cases), "completed_turns": len(rows), "passed_cases": sum(case_pass.values()),
        "failed_completed_cases": len(case_pass) - sum(case_pass.values()),
        "pass_rate_completed_cases": round(sum(case_pass.values()) / max(1, len(case_pass)), 4),
        "benchmark_pass_is_heuristic": True,
        "heuristic_definition": "status + must-include answer terms + expected source + citation-format validation + routing",
        "latency_seconds": {"mean": round(statistics.mean(lat), 3), "median": round(statistics.median(lat), 3), "p95_nearest_rank": p95, "max": max(lat)},
        "answer_relevancy_bge_cosine_mean": round(statistics.mean(bge), 6),
        "answer_relevancy_is_correctness": False,
        "expected_answer_group_coverage": round(groups_covered / max(1, groups_total), 4),
        "expected_answer_groups_covered": groups_covered, "expected_answer_groups_total": groups_total,
        "mean_llm_calls_per_turn": round(statistics.mean(llm_calls), 3), "total_llm_calls": sum(llm_calls),
        "citation_format_validation_rate": round(sum(bool(r.get("citation_validation", {}).get("valid")) for r in rows) / max(1, len(rows)), 4),
        "document_source_retrieval_mrr_mean": round(statistics.mean([float(r["source_mrr"]) for r in output if r["source_mrr"] != ""]), 4),
        "independent_claim_support_and_citation_precision_recall": "not measured; require independent human/judge labels",
        "memory": {"minimum_available_ram_observed_mb": 260, "peak_llama_server_rss_observed_mb": 3324,
                    "measurement_note": "terminal spot checks during run, not continuous sampling; request diagnostic fields are also in CSV"},
        "stop_reason": "Stopped after Q009 at 260 MB available RAM to avoid paging pressure on the 8 GB host.",
        "results_jsonl": str(RAW), "results_csv": str(CSV_OUT),
        "limitations": ["Only 9 of 50 cases completed; partial pass rate is not full-suite accuracy.",
                        "BGE cosine and required-term coverage are proxies, not semantic answer correctness.",
                        "The API's deterministic claim labels can be wrong; independent citation entailment was not assessed.",
                        "Several completed answers were served from cache; inspect per-row latency and cache_hit in raw JSONL."],
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
