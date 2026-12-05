"""Run the 50-question local-CPU benchmark against POST /chat.

Supports single-turn cases plus multi-turn "followup" cases (a "turns" list,
each turn carrying its own must_include_any). Ground-truth answers are checked
against the live API response; nothing is synthesized.

Usage (backend must be live, local Ollama up):
  python evaluation/benchmark_50_local/run_benchmark_50.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_DATASET = Path(__file__).resolve().parent / "benchmark_50.jsonl"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "results"


def _grade(case: dict, payload: dict, term_groups: list, elapsed: float, turn: int) -> dict:
    """Grade one (sub)turn against a live /chat response."""
    expect_status = case.get("expect_status")
    actual_status = payload.get("status")
    abstained = bool(payload.get("abstained"))
    answer_text = str(payload.get("answer") or "")
    low_answer = answer_text.casefold()

    if expect_status == "abstain":
        status_ok = abstained or actual_status == "insufficient_evidence"
    else:
        status_ok = actual_status == expect_status and not abstained

    term_checks = [
        any(str(v).casefold() in low_answer for v in group) for group in (term_groups or [])
    ]
    terms_ok = all(term_checks) if term_checks else True

    expected_src = case.get("expected_source")
    sources = payload.get("sources") or []
    source_names = [str(s.get("filename") or "") for s in sources]
    if expected_src:
        source_ok = any(expected_src.casefold() in fn.casefold() for fn in source_names)
    else:
        source_ok = True

    cit_val = payload.get("citation_validation") or {}
    category = case["category"]
    if expect_status == "success" and category not in ("calculation", "universal_general", "followup"):
        citation_ok = bool(cit_val.get("valid")) and bool(sources)
    else:
        citation_ok = True

    if category == "universal_general":
        routing_ok = payload.get("source_mode") == "general_knowledge"
    elif expect_status == "abstain":
        routing_ok = abstained
    else:
        routing_ok = True

    return {
        "id": case["id"],
        "category": category,
        "turn": turn,
        "scope_mode": case.get("scope_mode"),
        "question": case["question"] if turn == 1 else None,
        "actual_question": payload.get("_question"),
        "expect_status": expect_status,
        "actual_status": actual_status,
        "abstained": abstained,
        "source_mode": payload.get("source_mode"),
        "expected_source": expected_src,
        "retrieved_sources": source_names[:5],
        "status_ok": status_ok,
        "terms_ok": terms_ok,
        "source_ok": source_ok,
        "citation_ok": citation_ok,
        "routing_ok": routing_ok,
        "passed": bool(status_ok and terms_ok and source_ok and citation_ok and routing_ok),
        "wall_seconds": round(elapsed, 3),
        "answer_snippet": answer_text[:280],
        "answer_text": answer_text,
        "request_diagnostics": payload.get("request_diagnostics") or {},
        "retrieval": payload.get("retrieval") or {},
        "claims": payload.get("claims") or [],
        "citation_validation": cit_val,
        "verification": payload.get("verification") or {},
    }


def _post(sess, url, question, history, scope_mode, timeout):
    t0 = time.perf_counter()
    try:
        r = sess.post(
            url,
            json={"question": question, "history": history or [], "scope_mode": scope_mode or "collection"},
            timeout=timeout,
        )
        r.raise_for_status()
        payload = r.json()
    except Exception as exc:
        payload = {"status": "http_error", "abstained": True, "answer": str(exc), "sources": []}
    payload["_question"] = question
    return payload, time.perf_counter() - t0


def _run_case(case: dict, sess, url, timeout) -> list[dict]:
    turns = case.get("turns")
    if not turns:
        payload, elapsed = _post(sess, url, case["question"], [], case.get("scope_mode"), timeout)
        return [_grade(case, payload, case.get("must_include_any") or [], elapsed, 1)]

    history: list[dict] = []
    records: list[dict] = []
    for i, turn in enumerate(turns, 1):
        question = turn["question"]
        payload, elapsed = _post(sess, url, question, history, case.get("scope_mode"), timeout)
        rec = _grade({**case, "question": question}, payload, turn.get("must_include_any") or [], elapsed, i)
        rec["question"] = question
        records.append(rec)
        history.append({"role": "user", "content": question[:2000]})
        history.append({"role": "assistant", "content": str(payload.get("answer") or "")[:2000]})
    return records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()

    from app.retrieval.ollama import preflight_check
    pf = preflight_check()
    print(f"[benchmark_50] Ollama preflight OK: {pf['base_url']} ({', '.join(pf['required_models'])})")

    cases = [
        json.loads(line)
        for line in Path(args.dataset).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    jsonl_path = out_dir / f"benchmark_50_results_{stamp}.jsonl"
    summary_path = out_dir / f"benchmark_50_summary_{stamp}.json"

    sess = requests.Session()
    sess.trust_env = False
    url = args.api.rstrip("/") + "/chat"

    records: list[dict] = []
    with jsonl_path.open("w", encoding="utf-8") as log_f:
        for idx, case in enumerate(cases, 1):
            case_records = _run_case(case, sess, url, args.timeout)
            case_passed = all(r["passed"] for r in case_records)
            for rec in case_records:
                rec["case_passed"] = case_passed
                records.append(rec)
                log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log_f.flush()
            mark = "PASS" if case_passed else "FAIL"
            parts = " | ".join(
                f"t{r['turn']}:{r['actual_status']}" + ("" if r["passed"] else "(!)")
                for r in case_records
            )
            secs = sum(r["wall_seconds"] for r in case_records)
            print(f"[{idx:02d}/{len(cases)}] {case['id']} {mark} ({case['category']}) {parts} {secs:.2f}s", flush=True)

    # Case-level pass = all turns passed
    case_ids = [c["id"] for c in cases]
    case_passed_map: dict[str, bool] = {}
    for rec in records:
        case_passed_map[rec["id"]] = case_passed_map.get(rec["id"], True) and rec["passed"]

    by_category: dict[str, dict] = {}
    for c in cases:
        cat = by_category.setdefault(c["category"], {"total": 0, "passed": 0})
        cat["total"] += 1
        cat["passed"] += int(case_passed_map.get(c["id"], False))
    for stats in by_category.values():
        stats["pass_rate"] = round(stats["passed"] / max(1, stats["total"]), 4)

    latencies = sorted(r["wall_seconds"] for r in records)

    def pct(p):
        if not latencies:
            return None
        return latencies[min(len(latencies) - 1, round((len(latencies) - 1) * p))]

    passed_cases = sum(1 for cid in case_ids if case_passed_map.get(cid))
    all_records = records
    summary = {
        "timestamp": stamp,
        "total_cases": len(cases),
        "passed": passed_cases,
        "failed": len(cases) - passed_cases,
        "pass_rate": round(passed_cases / max(1, len(cases)), 4),
        "total_turns": len(all_records),
        "status_accuracy": round(sum(r["status_ok"] for r in all_records) / max(1, len(all_records)), 4),
        "term_accuracy": round(sum(r["terms_ok"] for r in all_records) / max(1, len(all_records)), 4),
        "source_accuracy": round(sum(r["source_ok"] for r in all_records) / max(1, len(all_records)), 4),
        "citation_accuracy": round(sum(r["citation_ok"] for r in all_records) / max(1, len(all_records)), 4),
        "routing_accuracy": round(sum(r["routing_ok"] for r in all_records) / max(1, len(all_records)), 4),
        "latency_seconds": {
            "mean": round(sum(latencies) / max(1, len(latencies)), 3),
            "p50": pct(0.50),
            "p95": pct(0.95),
            "max": max(latencies) if latencies else None,
        },
        "by_category": by_category,
        "failed_ids": [cid for cid in case_ids if not case_passed_map.get(cid)],
        "results_jsonl": str(jsonl_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== BENCHMARK 50 SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("Saved summary:", summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
