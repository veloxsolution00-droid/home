"""Experimental 100-case retrieval harness.

Compares the current bare path (`search` + rerank) with a planner-style path that
mirrors the production chat retrieval rescues: query variants, named-document
scoping, front-matter/role rescue, table retrieval, and adjacent-page expansion.

This is an evaluation harness, not a replacement for the official runner.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATASET = ROOT / "evaluation" / "rag_scenarios_100_20261205.jsonl"
OUT_DIR = ROOT / "evaluation" / "rag_scenarios_100_20261205_results"
DB = ROOT / "data" / "metadata" / "documents.sqlite3"


def flatten_cases(cases: list[dict]) -> list[dict]:
    rows = []
    for case in cases:
        turns = case.get("turns") or []
        if turns:
            for index, turn in enumerate(turns, 1):
                rows.append({**case, **turn, "case_id": case["id"], "turn": index})
        else:
            rows.append({**case, "case_id": case["id"], "turn": 1})
    return rows


def merge(a: list[dict], b: list[dict]) -> list[dict]:
    by_id = {hit.get("id"): hit for hit in a if hit.get("id")}
    for hit in b:
        key = hit.get("id")
        if not key:
            continue
        if key not in by_id or float(hit.get("similarity") or 0) > float(by_id[key].get("similarity") or 0):
            by_id[key] = hit
    return list(by_id.values())


def _variants(question: str) -> list[str]:
    from app.rag.chat import _period_specific_query_variants
    from app.rag.planner import query_variants

    out: list[str] = []
    for value in list(query_variants(question))[1:] + _period_specific_query_variants(question):
        if value and value.lower() != question.lower() and value.lower() not in {v.lower() for v in out}:
            out.append(value)
    # Comparison clause split, mirroring the chat planner.
    if re.match(r"^\s*(?:compare|contrast|comparing)\b", question, re.I):
        parts = re.split(
            r"(?:,\s+and\s+|\s+and\s+(?=(?:what|when|where|why|how|who|which)\b)|"
            r"\s+(?:versus|vs\.?)\s+|;\s+)",
            re.sub(r"^\s*(?:compare|contrast|comparing)\s+", "", question, flags=re.I),
            flags=re.I,
        )
        for part in parts:
            part = part.strip(" ?.")
            if len(part.split()) >= 3 and part.lower() not in {v.lower() for v in out}:
                out.append(part)
    return out


def enhanced_candidates(question: str, documents: list[dict]) -> list[dict]:
    from app.rag.chat import (
        _fetch_front_matter_candidates,
        _named_documents_in_corpus,
    )
    from app.retrieval.store import get_adjacent_page_chunks, search

    candidates = list(search(question))
    variants = _variants(question)
    for variant in variants[:4]:
        candidates = merge(candidates, search(variant))

    named_docs = _named_documents_in_corpus(question, documents)
    role_cue = re.search(
        r"\b(?:who\s+(?:is|was|are|were)\s+(?:the\s+)?([a-z][a-z\s-]{2,28}?)(?:\s+(?:in|of|at|for)\b|\?|$)|"
        r"(chair(?:man|person)?|president|director|governor|deputy|ceo|cfo|cto|coo|chief\s+\w+|board\s+of\s+directors|author|editor|publisher))\b",
        question,
        re.I,
    )
    table_q = bool(re.search(
        r"\b(?:table|tabulate|fiscal|revenue|employees?|patents?|shares?|count|number|"
        r"growth|percent|rate|balance[- ]sheet|comparison|compare|change|difference)\b",
        question,
        re.I,
    ))

    for did in named_docs[:6]:
        candidates = merge(candidates, search(question, document_id=did))
        for variant in variants[:3]:
            candidates = merge(candidates, search(variant, document_id=did))
        if table_q:
            candidates = merge(candidates, search(question, document_id=did, content_type="table"))
        for fm_hit in _fetch_front_matter_candidates(did, max_block=12):
            text = fm_hit.get("text") or ""
            if role_cue:
                cue = (role_cue.group(1) or role_cue.group(2) or "").strip()
                if cue and re.search(rf"\b{re.escape(cue)}s?\b", text, re.I) and not re.search(r"\.{4,}", text):
                    fm_hit["similarity"] = max(float(fm_hit.get("similarity") or 0), 0.66)
                    fm_hit["lexical_similarity"] = max(float(fm_hit.get("lexical_similarity") or 0), 0.50)
                    fm_hit["_pin_boost"] = 0.25
                    candidates = merge(candidates, [fm_hit])
            elif re.search(r"\b(?:fiscal|annual report|highlights|at a glance|key figures)\b", question, re.I):
                # Financial-highlights pages often sit just past the cover.
                fm_hit["similarity"] = max(float(fm_hit.get("similarity") or 0), 0.54)
                candidates = merge(candidates, [fm_hit])

    if table_q:
        candidates = merge(candidates, search(question, content_type="table"))

    seeds = sorted(candidates, key=lambda h: float(h.get("similarity") or 0), reverse=True)[:5]
    for seed in seeds:
        meta = seed.get("metadata") or {}
        did = meta.get("document_id")
        block = meta.get("block_index")
        if did is None or block is None:
            continue
        for adjacent in (int(block) - 1, int(block) + 1):
            if adjacent < 0:
                continue
            candidates = merge(candidates, get_adjacent_page_chunks(str(did), adjacent, max_ordinals=2))
    return candidates


def page_map() -> dict[str, dict]:
    conn = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT chunk_id, document_id, page_number, page_start FROM chunk_provenance"
    ).fetchall()
    conn.close()
    out = {}
    for row in rows:
        page = row["page_number"] if row["page_number"] is not None else row["page_start"]
        out[row["chunk_id"]] = {
            "doc": str(row["document_id"] or ""),
            "page": int(page) if page is not None else None,
        }
    return out


def score(rows: list[dict], pages: dict[str, dict], key: str, tolerance: int) -> dict:
    def info(cid: str) -> dict:
        return pages.get(cid, {"doc": "", "page": None})

    def matched(gold_item: dict, got_item: dict) -> bool:
        if gold_item["doc"] != got_item["doc"] or gold_item["page"] is None or got_item["page"] is None:
            return False
        return abs(gold_item["page"] - got_item["page"]) <= tolerance

    hit5 = hit10 = 0
    recalls5, recalls10, rrs, precs = [], [], [], []
    considered = 0
    for row in rows:
        gold_ids = [x for x in (row.get("relevant_chunk_ids") or []) if x]
        if not gold_ids:
            continue
        considered += 1
        got_ids = [x for x in (row.get(f"{key}_ids") or [])][:10]
        gold = [info(c) for c in gold_ids]
        got = [info(c) for c in got_ids]
        m5 = sum(1 for g in gold if any(matched(g, h) for h in got[:5]))
        m10 = sum(1 for g in gold if any(matched(g, h) for h in got))
        hit5 += m5 > 0
        hit10 += m10 > 0
        recalls5.append(m5 / len(gold))
        recalls10.append(m10 / len(gold))
        first = next((i for i, h in enumerate(got, 1) if any(matched(g, h) for g in gold)), None)
        rrs.append(1 / first if first else 0.0)
        precs.append(m10 / max(1, len(got)))
    n = max(1, considered)
    return {
        "n": considered,
        "query_hit_at_5": round(hit5 / n, 4),
        "query_hit_at_10": round(hit10 / n, 4),
        "recall_at_5": round(statistics.mean(recalls5), 4) if recalls5 else 0.0,
        "recall_at_10": round(statistics.mean(recalls10), 4) if recalls10 else 0.0,
        "mrr_at_10": round(statistics.mean(rrs), 4) if rrs else 0.0,
        "precision_at_10": round(statistics.mean(precs), 4) if precs else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "enhanced", "both"], default="both")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--ids", default="", help="Comma-separated case ids")
    args = parser.parse_args()

    from app.retrieval.pipeline import rank_candidates_with_diagnostics
    from app.retrieval.store import search
    from app.services.documents import list_docs

    cases = [json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = flatten_cases(cases)
    if args.ids:
        wanted = {x.strip() for x in args.ids.split(",") if x.strip()}
        rows = [r for r in rows if r["case_id"] in wanted]
    if args.limit:
        rows = rows[: args.limit]
    documents = list_docs("local")
    pages = page_map()
    output = []
    started = time.perf_counter()
    for index, row in enumerate(rows, 1):
        question = row["question"]
        record = {
            "case_id": row["case_id"],
            "turn": row["turn"],
            "category": row.get("category"),
            "question": question,
            "relevant_chunk_ids": [x for x in (row.get("relevant_chunk_ids") or []) if x],
        }
        for mode in (["baseline", "enhanced"] if args.mode == "both" else [args.mode]):
            t0 = time.perf_counter()
            candidates = list(search(question)) if mode == "baseline" else enhanced_candidates(question, documents)
            ranked, _ = rank_candidates_with_diagnostics(question, candidates)
            record[f"{mode}_ids"] = [str(hit.get("id") or "") for hit in ranked[:10]]
            record[f"{mode}_seconds"] = round(time.perf_counter() - t0, 3)
        output.append(record)
        print(f"[{index:03d}/{len(rows):03d}] {row['case_id']} done", flush=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result_json = OUT_DIR / f"experiment_100_{stamp}.json"
    result_json.write_text(json.dumps(output, indent=2), encoding="utf-8")
    summary = {
        "cases": len(output),
        "elapsed_seconds": round(time.perf_counter() - started, 1),
        "exact_chunk": {
            mode: score(output, pages, mode, 0)
            for mode in (["baseline", "enhanced"] if args.mode == "both" else [args.mode])
        },
        "page_tolerance_1": {
            mode: score(output, pages, mode, 1)
            for mode in (["baseline", "enhanced"] if args.mode == "both" else [args.mode])
        },
        "result_json": str(result_json),
    }
    summary_path = OUT_DIR / f"experiment_100_{stamp}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
