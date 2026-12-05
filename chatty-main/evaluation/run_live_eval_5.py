"""Run five bounded live answer checks with continuous RAM sampling."""
from __future__ import annotations

import csv
import json
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATASET = ROOT / "evaluation" / "rag_scenarios_100_20261205.jsonl"
OUT_DIR = ROOT / "evaluation" / "live_eval_5_20261205"
CASE_IDS = ["Q001", "Q002", "Q050", "Q040", "Q021"]
MIN_RAM_TO_START_MB = 450
MIN_RAM_TO_CONTINUE_MB = 300


def _process_rss_by_name() -> dict[str, int]:
    totals = {"ollama_mb": 0, "llama_server_mb": 0, "api_mb": 0}
    for proc in psutil.process_iter(["pid", "name", "memory_info", "cmdline"]):
        try:
            name = str(proc.info.get("name") or "").lower()
            cmd = " ".join(proc.info.get("cmdline") or []).lower()
            rss = int(proc.info["memory_info"].rss / 2**20)
            if "llama-server" in name or "runner" in name and "ollama" in cmd:
                totals["llama_server_mb"] += rss
            elif "ollama" in name:
                totals["ollama_mb"] += rss
            elif "uvicorn" in cmd and "app.main" in cmd:
                totals["api_mb"] += rss
        except (psutil.Error, TypeError, KeyError):
            continue
    return totals


def _memory_sampler(stop: threading.Event, samples: list[dict]) -> None:
    while not stop.is_set():
        vm = psutil.virtual_memory()
        samples.append({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "system_available_mb": round(vm.available / 2**20, 1),
            "system_used_mb": round(vm.used / 2**20, 1),
            **_process_rss_by_name(),
        })
        stop.wait(2.0)


def main() -> int:
    from app.retrieval.ollama import preflight_check
    from evaluation.benchmark_50_live_20261204.run_benchmark_50_live import _run_case

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    raw_path = OUT_DIR / f"live_eval_5_{stamp}.jsonl"
    csv_path = OUT_DIR / f"live_eval_5_{stamp}.csv"
    summary_path = OUT_DIR / f"live_eval_5_{stamp}_summary.json"
    memory_path = OUT_DIR / f"live_eval_5_{stamp}_memory.csv"
    all_cases = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_id = {case["id"]: case for case in all_cases}
    cases = [by_id[case_id] for case_id in CASE_IDS]
    if len(cases) != 5:
        raise RuntimeError("The live 5-question dataset could not be assembled.")

    health = requests.get("http://127.0.0.1:8000/health", timeout=5)
    health.raise_for_status()
    preflight = preflight_check()
    print(f"API healthy; Ollama preflight passed for {', '.join(preflight['required_models'])}.", flush=True)

    initial_ram = psutil.virtual_memory().available / 2**20
    if initial_ram < MIN_RAM_TO_START_MB:
        raise RuntimeError(f"Only {initial_ram:.0f} MB RAM is available; refusing to start generation under the {MIN_RAM_TO_START_MB} MB safety floor.")

    memory_samples: list[dict] = []
    stop_sampler = threading.Event()
    sampler = threading.Thread(target=_memory_sampler, args=(stop_sampler, memory_samples), daemon=True)
    sampler.start()
    sess = requests.Session()
    sess.trust_env = False
    records = []
    stop_reason = None
    try:
        for index, case in enumerate(cases, 1):
            available = psutil.virtual_memory().available / 2**20
            if available < (MIN_RAM_TO_START_MB if index == 1 else MIN_RAM_TO_CONTINUE_MB):
                stop_reason = f"Stopped before {case['id']}: available RAM was {available:.0f} MB."
                break
            print(f"[{index}/5] Starting {case['id']} ({case['category']}); available RAM {available:.0f} MB.", flush=True)
            case_records = _run_case(case, sess, "http://127.0.0.1:8000/chat", timeout=600)
            after = psutil.virtual_memory().available / 2**20
            for rec in case_records:
                rec["case_passed"] = all(item["passed"] for item in case_records)
                rec["system_available_before_case_mb"] = round(available, 1)
                rec["system_available_after_case_mb"] = round(after, 1)
                records.append(rec)
            with raw_path.open("a", encoding="utf-8") as stream:
                for rec in case_records:
                    stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[{index}/5] Finished {case['id']}; status={case_records[-1]['actual_status']}; latency={sum(r['wall_seconds'] for r in case_records):.1f}s; available RAM {after:.0f} MB.", flush=True)
            if after < MIN_RAM_TO_CONTINUE_MB:
                stop_reason = f"Stopped after {case['id']}: available RAM fell to {after:.0f} MB."
                break
    finally:
        stop_sampler.set()
        sampler.join(timeout=5)
        sess.close()

    memory_samples.extend([])
    with memory_path.open("w", newline="", encoding="utf-8-sig") as handle:
        columns = ["timestamp_utc", "system_available_mb", "system_used_mb", "ollama_mb", "llama_server_mb", "api_mb"]
        writer = csv.DictWriter(handle, fieldnames=columns); writer.writeheader(); writer.writerows(memory_samples)

    fields = [
        "id", "category", "question", "answer", "expected_status", "actual_status", "abstained",
        "expected_fact_group_coverage_proxy", "status_correct", "expected_source", "source_hit",
        "citation_format_valid", "pipeline_claim_support_rate", "llm_calls", "wall_latency_seconds",
        "retrieval_seconds", "generation_seconds", "verification_seconds", "citation_validation_seconds",
        "system_available_before_mb", "system_available_after_mb", "answer_accuracy_manual",
        "claim_support_manual", "citation_support_manual", "answer_relevance_manual_1_to_5", "review_notes",
        "cache_hit", "claim_evidence_ids", "claim_source_locations", "retrieved_sources",
    ]
    csv_rows = []
    for rec in records:
        case = by_id[rec["id"]]
        groups = case.get("must_include_any") or []
        text = str(rec.get("answer_text") or "").casefold()
        covered = sum(any(str(term).casefold() in text for term in group) for group in groups)
        claims = rec.get("claims") or []
        supported = sum(claim.get("status") == "supported" for claim in claims)
        citation = rec.get("citation_validation") or {}
        stages = (rec.get("request_diagnostics") or {}).get("stages_seconds") or {}
        csv_rows.append({
            "id": rec["id"], "category": rec["category"], "question": rec.get("actual_question") or rec.get("question"),
            "answer": rec.get("answer_text"), "expected_status": rec.get("expect_status"), "actual_status": rec.get("actual_status"),
            "abstained": rec.get("abstained"), "expected_fact_group_coverage_proxy": covered / len(groups) if groups else "",
            "status_correct": rec.get("status_ok"), "expected_source": rec.get("expected_source"), "source_hit": rec.get("source_ok"),
            "citation_format_valid": citation.get("valid"), "pipeline_claim_support_rate": supported / len(claims) if claims else "",
            "llm_calls": (rec.get("request_diagnostics") or {}).get("llm_calls"), "wall_latency_seconds": rec.get("wall_seconds"),
            "retrieval_seconds": stages.get("retrieval_total", stages.get("retrieval", "")),
            "generation_seconds": stages.get("generation", ""), "verification_seconds": stages.get("verification", ""),
            "citation_validation_seconds": stages.get("citation_validation", ""),
            "system_available_before_mb": rec.get("system_available_before_case_mb"),
            "system_available_after_mb": rec.get("system_available_after_case_mb"),
            "answer_accuracy_manual": "pending manual review", "claim_support_manual": "pending manual review",
            "citation_support_manual": "pending manual review", "answer_relevance_manual_1_to_5": "pending manual review",
            "review_notes": "", "cache_hit": (rec.get("retrieval") or {}).get("cache_hit"),
            "claim_evidence_ids": ";".join(str(v) for claim in claims for v in (claim.get("evidence_ids") or [])),
            "claim_source_locations": ";".join(str(v) for claim in claims for v in (claim.get("source_locators") or [])),
            "retrieved_sources": ";".join(rec.get("retrieved_sources") or []),
        })
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(csv_rows)
    latencies = [float(r["wall_seconds"]) for r in records]
    calls = [int((r.get("request_diagnostics") or {}).get("llm_calls") or 0) for r in records]
    summary = {
        "requested_questions": 5, "completed_questions": len({r["id"] for r in records}), "completed_turns": len(records),
        "stop_reason": stop_reason, "status_accuracy": sum(bool(r["status_ok"]) for r in records) / max(1, len(records)),
        "heuristic_pass_rate": sum(bool(r["passed"]) for r in records) / max(1, len(records)),
        "heuristic_definition": "status + expected answer term groups + source filename + citation-format validity; not semantic accuracy",
        "mean_llm_calls_per_question": sum(calls) / max(1, len(calls)), "total_llm_calls": sum(calls),
        "latency_seconds": {"mean": sum(latencies)/len(latencies) if latencies else None,
                            "median": sorted(latencies)[len(latencies)//2] if latencies else None,
                            "max": max(latencies) if latencies else None},
        "minimum_available_ram_mb": min((s["system_available_mb"] for s in memory_samples), default=None),
        "answer_accuracy_and_claim_citation_support": "pending independent manual review in CSV",
        "csv": str(csv_path), "raw_jsonl": str(raw_path), "memory_samples_csv": str(memory_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SUMMARY", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0 if records else 2


if __name__ == "__main__":
    raise SystemExit(main())
