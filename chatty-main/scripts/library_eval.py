"""Evaluate the chatbot on the documents already in your library.

Copies ``data/`` to an isolated folder (so the real library and chat history are
never touched), starts a second server on it, asks every question in a question
file and scores the answers with the same rules as ``universal_eval.py``.
Results are appended after every question, so a stopped run can be resumed.

Usage:
    python scripts/library_eval.py                                  # all questions
    python scripts/library_eval.py --only fact --limit 10           # quick check
    python scripts/library_eval.py --resume evaluation/library/results/run_X.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from universal_eval import _get, _post_json, ensure_corpus_indexed, score, wait_for_health  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "evaluation" / "library"
RUNTIME_DIR = EVAL_DIR / "runtime"
RESULTS_DIR = EVAL_DIR / "results"


def _copy_library(source: Path) -> None:
    if RUNTIME_DIR.exists():
        shutil.rmtree(RUNTIME_DIR)  # created by this script only
    shutil.copytree(source, RUNTIME_DIR, ignore=shutil.ignore_patterns("logs"))
    (RUNTIME_DIR / "logs").mkdir(exist_ok=True)


def _stage_originals(source: Path) -> list[Path]:
    """Copy the library's original uploads, under their real names, for re-ingestion."""
    import sqlite3
    staged = EVAL_DIR / "originals"
    if staged.exists():
        shutil.rmtree(staged)
    staged.mkdir(parents=True)
    db_files = list((source / "metadata").glob("*.db")) + list((source / "metadata").glob("*.sqlite*"))
    if not db_files:
        raise RuntimeError(f"No metadata database under {source / 'metadata'}")
    con = sqlite3.connect(f"file:{db_files[0]}?mode=ro", uri=True)
    rows = con.execute("SELECT document_id, filename FROM documents").fetchall()
    con.close()
    paths = []
    for document_id, filename in rows:
        matches = list((source / "uploads").glob(f"{document_id}.*"))
        if matches:
            target = staged / filename
            shutil.copy2(matches[0], target)
            paths.append(target)
    return paths


def summarize(rows: list[dict]) -> dict:
    by_cat: dict[str, dict] = {}
    for r in rows:
        c = by_cat.setdefault(r["category"], {"passed": 0, "total": 0, "seconds": 0.0})
        c["passed"] += int(r["passed"])
        c["total"] += 1
        c["seconds"] += r["seconds"]
    for c in by_cat.values():
        c["mean_seconds"] = round(c.pop("seconds") / max(c["total"], 1), 1)
    passed = sum(int(r["passed"]) for r in rows)
    return {"passed": passed, "total": len(rows), "by_category": by_cat,
            "mean_seconds": round(sum(r["seconds"] for r in rows) / max(len(rows), 1), 1)}


def write_report(rows: list[dict], path: Path) -> None:
    s = summarize(rows)
    lines = ["# Library evaluation", "",
             f"Passed **{s['passed']} / {s['total']}** ({100 * s['passed'] / max(s['total'], 1):.1f}%), "
             f"mean {s['mean_seconds']} s per question.", "",
             "| Scenario | Passed | Rate | Mean time |", "|---|---|---|---|"]
    for cat, c in s["by_category"].items():
        lines.append(f"| {cat} | {c['passed']}/{c['total']} | {100 * c['passed'] / c['total']:.0f}% | {c['mean_seconds']} s |")
    lines += ["", "## Failures", ""]
    for r in rows:
        if not r["passed"]:
            answer = " ".join(str(r.get("answer") or "").split())[:400]
            lines.append(f"- **{r['id']}** — {r['question']}\n  - problems: {', '.join(r['problems'])}\n  - answer: {answer}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default=str(EVAL_DIR / "questions.json"))
    parser.add_argument("--api", default="http://127.0.0.1:8766")
    parser.add_argument("--data", default=str(ROOT / "data"), help="library to copy")
    parser.add_argument("--no-serve", action="store_true", help="use an already running server at --api")
    parser.add_argument("--keep-data", action="store_true", help="reuse the previous isolated copy")
    parser.add_argument("--reingest", action="store_true",
                        help="rebuild the copy by uploading the original files again (picks up extraction changes)")
    parser.add_argument("--only", help="comma-separated categories")
    parser.add_argument("--limit", type=int, help="at most this many questions per category")
    parser.add_argument("--resume", help="results .jsonl file to continue")
    args = parser.parse_args()

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    if args.only:
        wanted = set(args.only.split(","))
        questions = [q for q in questions if q["category"] in wanted]
    if args.limit:
        seen: dict[str, int] = {}
        kept = []
        for q in questions:
            seen[q["category"]] = seen.get(q["category"], 0) + 1
            if seen[q["category"]] <= args.limit:
                kept.append(q)
        questions = kept

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.resume:
        out_path = Path(args.resume)
        done = {json.loads(line)["id"] for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    else:
        out_path = RESULTS_DIR / f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.jsonl"
        done = set()

    server = None
    if not args.no_serve:
        originals: list[Path] = []
        if args.reingest:
            originals = _stage_originals(Path(args.data))
            if RUNTIME_DIR.exists():
                shutil.rmtree(RUNTIME_DIR)
            RUNTIME_DIR.mkdir(parents=True)
        elif not (args.keep_data or args.resume) or not RUNTIME_DIR.exists():
            _copy_library(Path(args.data))
        port = args.api.rsplit(":", 1)[-1].strip("/")
        env = dict(os.environ, DATA_PATH=str(RUNTIME_DIR), PYTHONIOENCODING="utf-8")
        log = open(RUNTIME_DIR / "server.log", "ab")
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", port],
            cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        wait_for_health(args.api)
        if not args.no_serve and args.reingest:
            ensure_corpus_indexed(args.api, originals, timeout=3600)
        docs = _get(args.api, "/documents")
        docs = docs.get("documents", docs) if isinstance(docs, dict) else docs
        print(f"{len(docs)} documents in the library; {len(questions)} questions; results -> {out_path}", flush=True)
        todo = [q for q in questions if q["id"] not in done]
        with out_path.open("a", encoding="utf-8") as fh:
            for n, case in enumerate(todo, 1):
                body = {"question": case["question"], "scope_mode": "collection"}
                if case.get("history"):
                    body["history"] = case["history"]
                started = time.time()
                try:
                    result = _post_json(args.api, "/chat", body, timeout=900)
                except Exception as exc:  # record and continue
                    result = {"status": "request_error", "answer": f"{type(exc).__name__}: {exc}", "sources": []}
                verdict = score(case, result)
                row = {k: v for k, v in case.items() if k != "history"}
                row.update(verdict, seconds=round(time.time() - started, 1), status=result.get("status"),
                           answer=result.get("answer"), reasoning_mode=result.get("reasoning_mode"))
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                mark = "PASS" if verdict["passed"] else "FAIL"
                print(f"[{n}/{len(todo)}] [{mark}] {case['id']:<12} {row['seconds']:>6.1f}s  {case['question'][:80]}", flush=True)
                if not verdict["passed"]:
                    print(f"      {verdict['problems']} :: {str(result.get('answer'))[:200]!r}", flush=True)

        rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        s = summarize(rows)
        print(f"\nPASSED {s['passed']}/{s['total']}  (mean {s['mean_seconds']} s)")
        for cat, c in s["by_category"].items():
            print(f"  {cat:<14} {c['passed']:>3}/{c['total']:<3}  {c['mean_seconds']:>5} s")
        report = out_path.with_suffix(".md")
        write_report(rows, report)
        out_path.with_suffix(".summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
        print(f"Report: {report}")
        return 0
    finally:
        if server is not None:
            server.terminate()


if __name__ == "__main__":
    sys.exit(main())
