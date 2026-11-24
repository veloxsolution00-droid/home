"""Autonomous RAG Evaluation Harness for RND2 Offline Document AI.

Executes evaluation datasets against the actual RAG pipeline and computes:
- Retrieval Metrics: P@1, P@3, P@5, R@1, R@3, R@5, MRR, nDCG@5
- Answer Quality Metrics: Accuracy, Completeness, Faithfulness, Relevance
- Reliability Metrics: Citation Accuracy, Correct Abstention Rate, Hallucination Rate, False Answer Rate
- Performance Metrics: Mean Latency, Median (P50) Latency, P95 Latency, Memory/CPU
"""
import os
import sys
import json
import time
import math
import psutil
import logging
from pathlib import Path

# Ensure repo root is on sys.path
REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from app.rag.chat import answer, ABSTENTION
from app.retrieval.store import search
from app.retrieval.pipeline import rank_candidates

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag_eval")

def compute_ndcg_at_k(retrieved_docs, target_docs, k=5):
    # Deduplicate retrieved document names while preserving first-seen rank order
    # so multiple chunks from the same file cannot inflate nDCG above 1.0.
    unique_retrieved = list(dict.fromkeys(retrieved_docs))
    unique_targets = set(target_docs)
    dcg = 0.0
    for i, doc in enumerate(unique_retrieved[:k]):
        rel = 1.0 if doc in unique_targets else 0.0
        dcg += rel / math.log2(i + 2)
    ideal_hits = min(len(unique_targets), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return (dcg / idcg) if idcg > 0 else 0.0

def evaluate_case(case, ground_truth):
    qid = case["id"]
    gt = ground_truth[qid]
    question = case["question"]
    is_abstention_case = gt["whether_abstention_expected"]
    expected_docs = gt["expected_source_document"]
    if isinstance(expected_docs, str):
        expected_docs = [expected_docs] if expected_docs.lower() != "none" else []
    expected_elements = gt.get("required_answer_elements", [])

    t0 = time.perf_counter()
    res = answer(question, owner_id="local")
    total_time = time.perf_counter() - t0

    answer_text = res.get("answer", "") or ""
    status = res.get("status", "")
    abstained = bool(res.get("abstained") or (ABSTENTION.lower() in answer_text.lower()))
    sources = res.get("sources", []) or []
    retrieval_diag = res.get("retrieval", {}) or {}
    citation_val = res.get("citation_validation", {}) or {}

    retrieved_docs = [str(s.get("filename") or "") for s in sources]

    # --- 1. Retrieval Metrics ---
    if not is_abstention_case and expected_docs:
        relevant_retrieved = [d for d in retrieved_docs if d in expected_docs]
        
        # P@1, P@3, P@5
        p1 = 1.0 if (retrieved_docs and retrieved_docs[0] in expected_docs) else 0.0
        p3 = len([d for d in retrieved_docs[:3] if d in expected_docs]) / max(1, min(3, len(retrieved_docs))) if retrieved_docs else 0.0
        p5 = len([d for d in retrieved_docs[:5] if d in expected_docs]) / max(1, min(5, len(retrieved_docs))) if retrieved_docs else 0.0

        # R@1, R@3, R@5
        unique_targets = set(expected_docs)
        r1 = len(set(retrieved_docs[:1]) & unique_targets) / len(unique_targets)
        r3 = len(set(retrieved_docs[:3]) & unique_targets) / len(unique_targets)
        r5 = len(set(retrieved_docs[:5]) & unique_targets) / len(unique_targets)

        # MRR
        mrr = 0.0
        for rank, d in enumerate(retrieved_docs, 1):
            if d in expected_docs:
                mrr = 1.0 / rank
                break

        # nDCG@5
        ndcg5 = compute_ndcg_at_k(retrieved_docs, expected_docs, k=5)
    else:
        p1 = p3 = p5 = 1.0 if is_abstention_case else 0.0
        r1 = r3 = r5 = 1.0 if is_abstention_case else 0.0
        mrr = 1.0 if is_abstention_case else 0.0
        ndcg5 = 1.0 if is_abstention_case else 0.0

    # --- 2. Answer Quality & Reliability Metrics ---
    accuracy = 0.0
    completeness = 0.0
    faithfulness = 0.0
    citation_accuracy = 0.0
    hallucinated = False

    if is_abstention_case:
        # Correct abstention means system abstained and did not hallucinate facts
        if abstained:
            accuracy = 1.0
            completeness = 1.0
            faithfulness = 1.0
            citation_accuracy = 1.0
            hallucinated = False
        else:
            accuracy = 0.0
            completeness = 0.0
            faithfulness = 0.0
            citation_accuracy = 0.0
            hallucinated = True
    else:
        # Factual question: check required elements
        if abstained:
            accuracy = 0.0
            completeness = 0.0
            faithfulness = 1.0 # Did not lie, but failed to answer
            citation_accuracy = 1.0 if not sources else 0.0
        else:
            # Strip bracketed citations and normalize whitespace before matching
            import re
            clean_ans = re.sub(r"\[[^\]\n]*\]", " ", answer_text or "")
            clean_ans = re.sub(r"\s+", " ", clean_ans).strip()
            lower_ans = clean_ans.lower()
            
            matched = 0
            for el in expected_elements:
                options = el if isinstance(el, list) else [el]
                if any(str(opt).lower() in lower_ans for opt in options):
                    matched += 1
            completeness = matched / max(1, len(expected_elements))
            accuracy = 1.0 if completeness >= 0.50 else 0.0
            
            # Faithfulness: check if status is success and citations valid
            is_valid_cit = bool(citation_val.get("references_valid", False) or citation_val.get("valid", False))
            citation_accuracy = 1.0 if is_valid_cit else 0.0
            faithfulness = 1.0 if (accuracy == 1.0 and is_valid_cit) else (0.5 if accuracy == 1.0 else 0.0)

    return {
        "id": qid,
        "category": case["category"],
        "question": question,
        "status": status,
        "answer": answer_text,
        "expected_answer": gt["expected_answer"],
        "abstained": abstained,
        "is_abstention_case": is_abstention_case,
        "retrieved_docs": retrieved_docs,
        "expected_docs": expected_docs,
        "total_latency": round(total_time, 4),
        "retrieval_latency": retrieval_diag.get("retrieval_seconds", 0.0),
        "generation_latency": retrieval_diag.get("generation_seconds", 0.0),
        "cache_hit": retrieval_diag.get("cache_hit", False),
        "metrics": {
            "p1": round(p1, 4),
            "p3": round(p3, 4),
            "p5": round(p5, 4),
            "r1": round(r1, 4),
            "r3": round(r3, 4),
            "r5": round(r5, 4),
            "mrr": round(mrr, 4),
            "ndcg5": round(ndcg5, 4),
            "accuracy": round(accuracy, 4),
            "completeness": round(completeness, 4),
            "faithfulness": round(faithfulness, 4),
            "citation_accuracy": round(citation_accuracy, 4),
            "hallucinated": hallucinated,
        }
    }

def run_evaluation(dataset_path="evaluation/datasets/generated_questions.json",
                   ground_truth_path="evaluation/datasets/verified_ground_truth.json",
                   output_path="evaluation/baselines/baseline_results.json",
                   limit=None,
                   disable_cache=True):
    from app.core.config import settings
    if disable_cache:
        settings.cache_enabled = False
        settings.persistent_cache_enabled = False
    with open(dataset_path, "r", encoding="utf-8") as f:
        cases = json.load(f)
    with open(ground_truth_path, "r", encoding="utf-8") as f:
        ground_truth = json.load(f)

    if limit:
        cases = cases[:limit]

    checkpoint_path = Path(output_path).with_suffix(".checkpoint.json")
    results = []
    completed_ids = set()
    if checkpoint_path.exists():
        try:
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                saved = json.load(f)
                if isinstance(saved, list):
                    results = saved
                    completed_ids = {r["id"] for r in results}
                    logger.info("Resuming evaluation: loaded %d cases from checkpoint.", len(results))
        except Exception as e:
            logger.warning("Could not read checkpoint file: %s", e)

    logger.info("Starting RAG evaluation across %d cases (remaining: %d)...", len(cases), len(cases) - len(completed_ids))

    proc = psutil.Process()
    cpu_start = psutil.cpu_percent(interval=None)
    mem_start_mb = proc.memory_info().rss / (1024 * 1024)

    for i, case in enumerate(cases, 1):
        if case["id"] in completed_ids:
            continue
        logger.info("[%d/%d] Evaluating %s (%s): %s", i, len(cases), case["id"], case["category"], case["question"][:60])
        eval_res = evaluate_case(case, ground_truth)
        results.append(eval_res)
        completed_ids.add(case["id"])
        logger.info("       -> Status: %s | Acc: %.1f | P@5: %.1f | R@5: %.1f | Latency: %.2fs",
                    eval_res["status"], eval_res["metrics"]["accuracy"], eval_res["metrics"]["p5"],
                    eval_res["metrics"]["r5"], eval_res["total_latency"])
        # Save checkpoint incrementally
        try:
            with open(checkpoint_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.warning("Checkpoint save failed: %s", e)

    cpu_end = psutil.cpu_percent(interval=None)
    mem_end_mb = proc.memory_info().rss / (1024 * 1024)

    # Compute Aggregate Metrics
    n = len(results)
    non_abstention_cases = [r for r in results if not r["is_abstention_case"]]
    abstention_cases = [r for r in results if r["is_abstention_case"]]

    avg = lambda key: sum(r["metrics"][key] for r in results) / max(1, n)
    avg_factual = lambda key: sum(r["metrics"][key] for r in non_abstention_cases) / max(1, len(non_abstention_cases))

    latencies = sorted(r["total_latency"] for r in results)
    p50_latency = latencies[len(latencies) // 2] if latencies else 0.0
    p95_idx = int(0.95 * len(latencies))
    p95_latency = latencies[min(p95_idx, len(latencies) - 1)] if latencies else 0.0
    avg_latency = sum(latencies) / max(1, n)

    correct_abstentions = sum(1 for r in abstention_cases if r["abstained"])
    correct_abstention_rate = correct_abstentions / max(1, len(abstention_cases))
    hallucination_count = sum(1 for r in abstention_cases if r["metrics"]["hallucinated"])
    hallucination_rate = hallucination_count / max(1, len(abstention_cases))

    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_cases_evaluated": n,
        "factual_cases": len(non_abstention_cases),
        "abstention_cases": len(abstention_cases),
        "retrieval_metrics": {
            "precision_at_1": round(avg_factual("p1"), 4),
            "precision_at_3": round(avg_factual("p3"), 4),
            "precision_at_5": round(avg_factual("p5"), 4),
            "recall_at_1": round(avg_factual("r1"), 4),
            "recall_at_3": round(avg_factual("r3"), 4),
            "recall_at_5": round(avg_factual("r5"), 4),
            "mrr": round(avg_factual("mrr"), 4),
            "ndcg_at_5": round(avg_factual("ndcg5"), 4),
        },
        "answer_quality_metrics": {
            "answer_accuracy": round(avg("accuracy"), 4),
            "answer_completeness": round(avg("completeness"), 4),
            "faithfulness": round(avg("faithfulness"), 4),
            "citation_accuracy": round(avg("citation_accuracy"), 4),
        },
        "reliability_metrics": {
            "correct_abstention_rate": round(correct_abstention_rate, 4),
            "hallucination_rate": round(hallucination_rate, 4),
            "false_answer_rate": round(1.0 - avg("accuracy"), 4),
        },
        "performance_metrics": {
            "average_latency_seconds": round(avg_latency, 4),
            "median_p50_latency_seconds": round(p50_latency, 4),
            "p95_latency_seconds": round(p95_latency, 4),
            "cache_hit_rate": round(sum(1 for r in results if r["cache_hit"]) / max(1, n), 4),
            "memory_usage_mb": round(mem_end_mb, 2),
            "cpu_utilization_percent": round((cpu_start + cpu_end) / 2.0, 1),
        },
        "category_breakdown": {},
    }

    # Per-category summary
    categories = sorted({r["category"] for r in results})
    for cat in categories:
        cat_cases = [r for r in results if r["category"] == cat]
        cat_n = len(cat_cases)
        summary["category_breakdown"][cat] = {
            "count": cat_n,
            "accuracy": round(sum(r["metrics"]["accuracy"] for r in cat_cases) / cat_n, 4),
            "p5": round(sum(r["metrics"]["p5"] for r in cat_cases) / cat_n, 4),
            "r5": round(sum(r["metrics"]["r5"] for r in cat_cases) / cat_n, 4),
            "citation_accuracy": round(sum(r["metrics"]["citation_accuracy"] for r in cat_cases) / cat_n, 4),
            "avg_latency": round(sum(r["total_latency"] for r in cat_cases) / cat_n, 4),
        }

    output_payload = {
        "summary": summary,
        "results": results,
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2, ensure_ascii=False)

    if checkpoint_path.exists():
        try:
            checkpoint_path.unlink()
        except Exception:
            pass

    logger.info("Evaluation complete! Results saved to %s", output_path)
    return summary

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run RAG Evaluation Harness")
    parser.add_argument("--output", default="evaluation/reports/iteration1_results.json", help="Path to output results JSON")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of cases")
    args, unknown = parser.parse_known_args()
    if unknown and not args.limit:
        try:
            args.limit = int(unknown[0])
        except ValueError:
            args.output = unknown[0]
    run_evaluation(output_path=args.output, limit=args.limit)
