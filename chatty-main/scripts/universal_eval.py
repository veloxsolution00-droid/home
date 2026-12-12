"""End-to-end evaluation on a small multi-domain corpus (any document, any question).

Builds five made-up documents in different fields and formats, starts an
isolated server (its own DATA_PATH, so the real library is untouched), uploads
them, asks every question in ``scripts/universal_eval_questions.json`` and scores
the answers:

* answerable: every ``must`` alternative group appears in the answer, every
  ``[n]`` citation is valid, and at least one cites the ``doc`` expected;
* ``must_not``: none of these strings may appear (false premises, wrong values);
* unanswerable: the system must abstain or say the fact is not stated.

Usage:
    python scripts/universal_eval.py                # build, serve, upload, run
    python scripts/universal_eval.py --api http://127.0.0.1:8000 --no-serve
    python scripts/universal_eval.py --only joint   # one category
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "evaluation" / "universal"
CORPUS_DIR = EVAL_DIR / "corpus"
RUNTIME_DIR = EVAL_DIR / "runtime"
RESULTS_DIR = EVAL_DIR / "results"

ABSTAIN_RE = re.compile(
    r"\b(?:not\s+(?:stated|mentioned|specified|provided|found|included|available|covered)|"
    r"does\s+not\s+(?:state|mention|specify|say|include|provide|contain)|"
    r"no\s+(?:information|mention|details?)|could\s+not\s+find|cannot\s+find|"
    r"insufficient|unable\s+to\s+(?:find|answer|determine)|don't\s+have|do\s+not\s+have)\b",
    re.I,
)


# --------------------------------------------------------------------------
# Corpus
# --------------------------------------------------------------------------

MANUAL_PAGES = [
    """AQUILA X-SERIES PUMP SERVICE MANUAL

1. Specifications

Model    Flow rate (L/min)    Power (W)    Max head (m)    Weight (kg)
P-100    40                   370          18              7.5
P-200    55                   550          24              9.8
P-300    72                   750          31              12.4

All models run on a 230 V single-phase supply. The P-300 requires a 16 A circuit breaker; the P-100 and P-200 run on a 10 A breaker.

2. Safety before servicing

Before opening the motor housing, isolate the pump from the mains supply and wait at least""",
    """ten minutes for the internal capacitors to discharge. Never run the pump dry for more than 30 seconds, because the shaft seal overheats and fails.

3. Maintenance schedule

Clean the inlet strainer every 3 months. Replace the shaft seal every 2 years or after 4,000 operating hours, whichever comes first. Inspect the impeller annually for wear.

The recommended lubricant for the motor bearings is a lithium-based grease (NLGI grade 2). Do not use graphite grease.""",
    """4. Troubleshooting

If the pump runs but delivers no water, first check that the inlet strainer is not blocked, then check that the suction line is fully primed. If the pump hums but does not start, the start capacitor has probably failed and must be replaced by a qualified technician.

5. Warranty

The pump is covered by a 24-month warranty from the date of purchase. The warranty covers the motor and the housing. Shaft seals and the inlet strainer are wear parts and are excluded from the warranty. The warranty is void if the pump has been run dry.""",
]

TENANCY = [
    ("h", "HARBOURVIEW RESIDENTIAL TENANCY AGREEMENT"),
    ("p", "This agreement is made between Corwin Property Holdings (the Landlord) and Mara Ellison (the Tenant) for the apartment at 14 Quayside Lane, Unit 3B."),
    ("h", "1. Term and Rent"),
    ("p", "The tenancy begins on 1 March 2026 and runs for a fixed term of 12 months. The monthly rent is 1,450 and is payable in advance on the first day of each month. A late payment fee of 35 applies when rent is more than 5 days overdue."),
    ("h", "2. Deposit"),
    ("p", "The Tenant pays a security deposit of 2,900, equal to two months' rent. The deposit is held in a government-approved deposit protection scheme and is returned within 14 days after the tenancy ends, less any deductions for damage beyond normal wear and tear."),
    ("h", "3. Ending the Tenancy"),
    ("p", "The Tenant may end the tenancy by giving 60 days' written notice. The Landlord must give 90 days' written notice. If the Tenant ends the tenancy before the fixed term expires, the Tenant must pay an early termination fee equal to one month's rent, in addition to giving the required notice."),
    ("h", "4. Pets and Alterations"),
    ("p", "Pets are allowed only with the Landlord's prior written consent. The Tenant must not paint, drill or make any alteration to the apartment without written permission."),
]

CLINIC_ROWS = [
    ("Month", "Department", "Appointments", "No-shows"),
    ("July", "Cardiology", 412, 31),
    ("July", "Dermatology", 268, 22),
    ("August", "Cardiology", 438, 27),
    ("August", "Dermatology", 251, 30),
    ("September", "Cardiology", 455, 24),
    ("September", "Dermatology", 290, 19),
]

STORY = """The Lantern Keeper

For thirty-one years, Edwin Marlowe kept the lantern on Gull Rock burning. He lived alone in the stone cottage below the tower with a grey cat named Ash, and every evening at dusk he climbed the hundred and twelve steps to light the lamp.

In the autumn of the great storm, a fishing boat called the Swift Heron lost its rudder off the northern reef. Edwin saw its distress flare at midnight. Because the lifeboat crew on the mainland could not launch in such high seas, he rowed out alone in his small dinghy and brought the three fishermen back to the rock.

The rescue cost him dearly. He broke his left arm against the rocks, and the harbour board decided that a keeper of sixty-eight could no longer climb the tower safely. That winter the lantern was automated, and Edwin left Gull Rock for good. He moved to his sister Clara's house in the village of Port Ellery, where he spent his remaining years carving model ships.

The youngest of the three fishermen, Tom Pryce, later became the coxswain of the Port Ellery lifeboat.
"""

ABSTRACT = """Effects of a Short Afternoon Nap on Word-List Recall: A Randomised Trial

Background. Sleep is thought to support memory consolidation, but evidence for brief daytime naps is mixed.

Methods. Forty-eight healthy adults aged 19 to 34 were randomly assigned to either a 20-minute nap group (n = 24) or a quiet-rest group (n = 24) after learning a list of 60 words. Recall was tested 3 hours later.

Results. The nap group recalled on average 23% more words than the quiet-rest group (mean 38.2 versus 31.1 words; p = 0.004). No difference was found in reaction-time tasks.

Limitations. The sample was small and limited to young adults, and sleep stages were not measured with polysomnography, so the mechanism cannot be confirmed.

Conclusion. A 20-minute afternoon nap improved short-term word-list recall in young adults.
"""


def build_corpus() -> list[Path]:
    try:
        import pymupdf as fitz
    except ImportError:  # older PyMuPDF
        import fitz
    import docx
    import openpyxl

    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    paths = []

    pdf_path = CORPUS_DIR / "aquila_pump_manual.pdf"
    pdf = fitz.open()
    for text in MANUAL_PAGES:
        page = pdf.new_page()
        page.insert_textbox(fitz.Rect(50, 50, 560, 800), text, fontsize=10, fontname="cour")
    pdf.save(pdf_path)
    pdf.close()
    paths.append(pdf_path)

    docx_path = CORPUS_DIR / "harbourview_tenancy_agreement.docx"
    document = docx.Document()
    for kind, text in TENANCY:
        (document.add_heading(text, level=1) if kind == "h" else document.add_paragraph(text))
    document.save(docx_path)
    paths.append(docx_path)

    xlsx_path = CORPUS_DIR / "clinic_q3_appointments.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Q3 2025"
    for row in CLINIC_ROWS:
        ws.append(list(row))
    wb.save(xlsx_path)
    paths.append(xlsx_path)

    for name, text in (("the_lantern_keeper.txt", STORY), ("nap_recall_trial_abstract.txt", ABSTRACT)):
        path = CORPUS_DIR / name
        path.write_text(text, encoding="utf-8")
        paths.append(path)
    return paths


# --------------------------------------------------------------------------
# HTTP helpers
# --------------------------------------------------------------------------

def _get(api: str, path: str, timeout: float = 30):
    with urllib.request.urlopen(api.rstrip("/") + path, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _post_json(api: str, path: str, body: dict, timeout: float = 1800):
    req = urllib.request.Request(api.rstrip("/") + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _upload(api: str, paths: list[Path]) -> dict:
    boundary = uuid.uuid4().hex
    chunks = []
    for path in paths:
        chunks.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"{path.name}\"\r\n"
                      f"Content-Type: application/octet-stream\r\n\r\n".encode())
        chunks.append(path.read_bytes())
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode())
    req = urllib.request.Request(api.rstrip("/") + "/documents/upload", data=b"".join(chunks),
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read().decode())


def wait_for_health(api: str, timeout: float = 240) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            _get(api, "/health", timeout=5)
            return
        except Exception:
            time.sleep(2)
    raise RuntimeError(f"Server at {api} did not become healthy")


def ensure_corpus_indexed(api: str, paths: list[Path], timeout: float = 1800) -> None:
    indexed = {d.get("filename") for d in _get(api, "/documents").get("documents", [])
               if d.get("processing_status") == "indexed"}
    missing = [p for p in paths if p.name not in indexed]
    if missing:
        print(f"Uploading {len(missing)} documents...")
        _upload(api, missing)
    deadline = time.time() + timeout
    while time.time() < deadline:
        docs = _get(api, "/documents").get("documents", [])
        status = {d.get("filename"): d.get("processing_status") for d in docs}
        if all(status.get(p.name) == "indexed" for p in paths):
            print("All documents indexed.")
            return
        failed = [n for n, s in status.items() if s == "failed"]
        if failed:
            raise RuntimeError(f"Indexing failed for {failed}")
        time.sleep(3)
    raise RuntimeError("Timed out waiting for indexing")


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

def _citations(answer: str) -> list[int]:
    refs = []
    for group in re.findall(r"\[(\d{1,3}(?:\s*[,–-]\s*\d{1,3})*)\]", answer or ""):
        for piece in re.split(r"\s*,\s*", group):
            if re.fullmatch(r"\d+\s*[–-]\s*\d+", piece):
                lo, hi = (int(x) for x in re.split(r"\s*[–-]\s*", piece))
                refs.extend(range(lo, hi + 1))
            elif piece.strip().isdigit():
                refs.append(int(piece))
    return sorted(set(refs))


def score(case: dict, result: dict) -> dict:
    answer = str(result.get("answer") or "")
    low = answer.lower()
    sources = result.get("sources") or []
    refs = _citations(answer)
    invalid = [n for n in refs if n < 1 or n > len(sources)]
    cited_files = {str(sources[n - 1].get("filename") or "") for n in refs if 1 <= n <= len(sources)}
    problems = []
    abstained = bool(result.get("abstained")) or result.get("status") in (
        "insufficient_evidence", "answer_validation_failed") or bool(ABSTAIN_RE.search(answer))

    if case.get("expect") == "abstain":
        if not abstained:
            problems.append("answered an unanswerable question")
    else:
        for group in case.get("must", []):
            options = [o.strip().lower() for o in group.split("|")]
            if not any(o in low for o in options):
                problems.append(f"missing: {group}")
        if not refs:
            problems.append("no citations")
        if invalid:
            problems.append(f"invalid citations: {invalid}")
        expected_docs = case.get("doc")
        expected_docs = [expected_docs] if isinstance(expected_docs, str) else (expected_docs or [])
        for doc in expected_docs:
            if not any(doc in f for f in cited_files):
                problems.append(f"no citation to {doc}")
    for bad in case.get("must_not", []):
        if bad.lower() in low:
            problems.append(f"contains forbidden: {bad}")
    return {"passed": not problems, "problems": problems, "citations": refs,
            "cited_files": sorted(cited_files), "abstained": abstained}


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://127.0.0.1:8765")
    parser.add_argument("--no-serve", action="store_true", help="use an already running server")
    parser.add_argument("--only", help="run only this category")
    parser.add_argument("--keep-server", action="store_true")
    parser.add_argument("--keep-data", action="store_true", help="reuse the previous isolated index")
    args = parser.parse_args()

    questions = json.loads((Path(__file__).with_name("universal_eval_questions.json")).read_text(encoding="utf-8"))
    if args.only:
        questions = [q for q in questions if q["category"] == args.only]
    paths = build_corpus()

    server = None
    if not args.no_serve:
        port = args.api.rsplit(":", 1)[-1].strip("/")
        env = dict(os.environ, DATA_PATH=str(RUNTIME_DIR), PYTHONIOENCODING="utf-8")
        if not args.keep_data and RUNTIME_DIR.exists():
            import shutil
            shutil.rmtree(RUNTIME_DIR)  # generated by this script only
        RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
        log = open(RUNTIME_DIR / "server.log", "ab")
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", port],
            cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        wait_for_health(args.api)
        ensure_corpus_indexed(args.api, paths)
        rows = []
        for case in questions:
            started = time.time()
            try:
                result = _post_json(args.api, "/chat", {"question": case["question"], "scope_mode": "collection"})
            except Exception as exc:  # report and continue
                result = {"status": "request_error", "answer": f"{type(exc).__name__}: {exc}", "sources": []}
            verdict = score(case, result)
            row = {**case, **verdict, "seconds": round(time.time() - started, 1),
                   "status": result.get("status"), "answer": result.get("answer"),
                   "reasoning_mode": result.get("reasoning_mode"),
                   "claim_support": (result.get("retrieval") or {}).get("claim_support")}
            rows.append(row)
            mark = "PASS" if verdict["passed"] else "FAIL"
            print(f"[{mark}] {case['id']:<14} {row['seconds']:>6.1f}s  {case['question'][:70]}")
            if not verdict["passed"]:
                print(f"         {verdict['problems']}\n         answer: {str(result.get('answer'))[:300]!r}")
        passed = sum(r["passed"] for r in rows)
        by_cat: dict[str, list[int]] = {}
        for r in rows:
            by_cat.setdefault(r["category"], [0, 0])
            by_cat[r["category"]][0] += int(r["passed"])
            by_cat[r["category"]][1] += 1
        print(f"\nPASSED {passed}/{len(rows)}")
        for cat, (ok, total) in sorted(by_cat.items()):
            print(f"  {cat:<14} {ok}/{total}")
        if rows:
            print(f"  mean latency  {sum(r['seconds'] for r in rows) / len(rows):.1f}s")
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = RESULTS_DIR / f"universal_eval_{stamp}.json"
        out.write_text(json.dumps({"passed": passed, "total": len(rows), "by_category": by_cat, "rows": rows},
                                  indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Results: {out}")
        return 0 if passed == len(rows) else 1
    finally:
        if server is not None and not args.keep_server:
            server.terminate()


if __name__ == "__main__":
    sys.exit(main())
