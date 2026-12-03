"""Run the 100-question universal + document-specific live benchmark against POST /chat."""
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

DEFAULT_DATASET = Path(__file__).resolve().parent / "benchmark_100.jsonl"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "results"


def _evaluate_case(case: dict, resp: dict, elapsed: float) -> dict:
    expect_status = case.get("expect_status")
    actual_status = resp.get("status")
    abstained = bool(resp.get("abstained"))
    answer_text = str(resp.get("answer") or "")
    low_answer = answer_text.casefold()

    if expect_status == "abstain":
        status_ok = abstained or actual_status == "insufficient_evidence"
    else:
        status_ok = actual_status == expect_status and not abstained

    term_groups = case.get("must_include_any") or []
    term_checks = [
        any(str(variant).casefold() in low_answer for variant in group)
        for group in term_groups
    ]
    terms_ok = all(term_checks) if term_groups else True

    expected_src = case.get("expected_source")
    sources = resp.get("sources") or []
    source_names = [str(s.get("filename") or "") for s in sources]
    if expected_src:
        source_ok = any(expected_src.casefold() in fn.casefold() for fn in source_names)
    else:
        source_ok = True

    cit_val = resp.get("citation_validation") or {}
    if expect_status == "success" and case["category"] not in ("calculation", "universal_general"):
        citation_ok = bool(cit_val.get("valid")) and bool(sources)
    else:
        citation_ok = True

    if case["category"] == "universal_general":
        routing_ok = resp.get("source_mode") == "general_knowledge"
    elif expect_status == "abstain":
        routing_ok = abstained
    else:
        routing_ok = True

    passed = bool(status_ok and terms_ok and source_ok and citation_ok and routing_ok)
    return {
        "id": case["id"],
        "category": case["category"],
        "scope_mode": case.get("scope_mode"),
        "question": case["question"],
        "expect_status": expect_status,
        "actual_status": actual_status,
        "abstained": abstained,
        "source_mode": resp.get("source_mode"),
        "expected_source": expected_src,
        "retrieved_sources": source_names[:5],
        "status_ok": status_ok,
        "terms_ok": terms_ok,
        "source_ok": source_ok,
        "citation_ok": citation_ok,
        "routing_ok": routing_ok,
        "passed": passed,
        "wall_seconds": round(elapsed, 3),
        "answer_snippet": answer_text[:280],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--resume", default="", help="Optional existing results JSONL file to resume")
    args = parser.parse_args()

    from app.retrieval.ollama import preflight_check
    pf = preflight_check()
    print(f"[benchmark_100] Remote Ollama preflight OK: {pf['base_url']} ({', '.join(pf['required_models'])})")

    cases = [
        json.loads(line)
        for line in Path(args.dataset).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    records: list[dict] = []
    done_ids: set[str] = set()
    if args.resume:
        jsonl_path = Path(args.resume)
        if jsonl_path.exists():
            records = [
                json.loads(line)
                for line in jsonl_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            done_ids = {r["id"] for r in records}
            print(f"[benchmark_100] Resuming {jsonl_path.name}: {len(done_ids)} cases already completed.")
    else:
        jsonl_path = out_dir / f"benchmark_100_results_{stamp}.jsonl"
    summary_path = out_dir / f"benchmark_100_summary_{stamp}.json"

    sess = requests.Session()
    sess.trust_env = False
    url = args.api.rstrip("/") + "/chat"

    mode = "a" if args.resume and jsonl_path.exists() else "w"
    with jsonl_path.open(mode, encoding="utf-8") as log_f:
        for idx, case in enumerate(cases, 1):
            if case["id"] in done_ids:
                continue
            t0 = time.perf_counter()
            try:
                r = sess.post(
                    url,
                    json={"question": case["question"], "scope_mode": case.get("scope_mode", "collection")},
                    timeout=args.timeout,
                )
                r.raise_for_status()
                payload = r.json()
            except Exception as exc:
                payload = {"status": "http_error", "abstained": True, "answer": str(exc), "sources": []}
            elapsed = time.perf_counter() - t0
            rec = _evaluate_case(case, payload, elapsed)
            records.append(rec)
            log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log_f.flush()
            mark = "PASS" if rec["passed"] else "FAIL"
            print(
                f"[{idx:03d}/{len(cases)}] {rec['id']} {mark} ({rec['category']}) "
                f"status={rec['actual_status']} mode={rec['source_mode']} {rec['wall_seconds']:.2f}s",
                flush=True,
            )

    by_category: dict[str, dict] = {}
    for rec in records:
        cat = by_category.setdefault(rec["category"], {"total": 0, "passed": 0})
        cat["total"] += 1
        cat["passed"] += int(rec["passed"])
    for cat_stats in by_category.values():
        cat_stats["pass_rate"] = round(cat_stats["passed"] / max(1, cat_stats["total"]), 4)

    latencies = sorted(r["wall_seconds"] for r in records)
    def pct(p: float) -> float | None:
        if not latencies:
            return None
        return latencies[min(len(latencies) - 1, round((len(latencies) - 1) * p))]

    summary = {
        "timestamp": stamp,
        "total_cases": len(records),
        "passed": sum(1 for r in records if r["passed"]),
        "failed": sum(1 for r in records if not r["passed"]),
        "pass_rate": round(sum(1 for r in records if r["passed"]) / max(1, len(records)), 4),
        "status_accuracy": round(sum(1 for r in records if r["status_ok"]) / max(1, len(records)), 4),
        "term_accuracy": round(sum(1 for r in records if r["terms_ok"]) / max(1, len(records)), 4),
        "source_accuracy": round(sum(1 for r in records if r["source_ok"]) / max(1, len(records)), 4),
        "citation_accuracy": round(sum(1 for r in records if r["citation_ok"]) / max(1, len(records)), 4),
        "routing_accuracy": round(sum(1 for r in records if r["routing_ok"]) / max(1, len(records)), 4),
        "latency_seconds": {
            "mean": round(sum(latencies) / max(1, len(latencies)), 3),
            "p50": pct(0.50),
            "p95": pct(0.95),
            "max": max(latencies) if latencies else None,
        },
        "by_category": by_category,
        "failed_ids": [r["id"] for r in records if not r["passed"]],
        "results_jsonl": str(jsonl_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== BENCHMARK 100 SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("Saved summary:", summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
