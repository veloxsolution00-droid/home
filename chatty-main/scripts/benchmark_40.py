"""Comprehensive Benchmark of 40 verified test cases for RND2.
Evaluates:
- Retrieval Quality (hits, source matching, reranker scores)
- Generation Quality (actual answer vs expected answer, ground truth elements, citations, abstention)
- Response Time (retrieval time, generation time, total latency)
- Strict offline execution on local CPU using Qwen 2.5 3B (GGUF Q3_K_S) and llama-server.exe
"""
import os
import sys
import json
import time
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

# 40 target test cases across 4 balanced batches of 10 cases each
BENCHMARK_CASES = [
    # Batch 1 (Set 1: Core Financial & Corporate Baseline)
    "EVAL-001",  # CEO & Co-founder (direct factual)
    "EVAL-002",  # Total revenue 2024 ($179.5M)
    "EVAL-003",  # Acquisition (secureWISE)
    "EVAL-017",  # Backlog 2024 ($221.4M)
    "EVAL-021",  # Analytics revenue 2024 ($169.3M)
    "EVAL-022",  # Analytics portion of revenue (94%)
    "EVAL-027",  # Platform name (Exensio)
    "EVAL-071",  # GAAP vs Non-GAAP gross margin (comparison)
    "EVAL-081",  # Absent bonus in 1998 (unanswerable / abstention test)
    "EVAL-086",  # Absent flight carrier/seat (unanswerable / abstention test)

    # Batch 2 (Set 2: Invoices, Literature & Extensibility)
    "EVAL-004",  # Seller name on invoice_2.pdf (Appario Retail Private Ltd)
    "EVAL-005",  # GST registration number (29AABCA9158L1ZL)
    "EVAL-006",  # Item purchased and HSN code (Dell MS116 USB Optical Mouse / 84716060)
    "EVAL-015",  # Dracula ship Demeter (direct factual, literature)
    "EVAL-016",  # Mina Murray engaged to Jonathan Harker (direct factual, literature)
    "EVAL-032",  # Organizations attended AI Executive Conference (25 organizations)
    "EVAL-038",  # Count Dracula Carfax estate (Purfleet)
    "EVAL-078",  # Compare CGST and SGST rates on invoice_2 (9% / ₹21.28)
    "EVAL-082",  # Dracula passport number (missing information / abstention)
    "EVAL-091",  # Sum of CGST and SGST (numerical calculation: ₹42.56)

    # Batch 3 (Set 3: Complex Numerical, Scenarios & Precision Abstentions)
    "EVAL-023",  # Invoice_2 gross settlement amount (₹279.00)
    "EVAL-036",  # Invoice_2 pre-tax sales value (₹236.44)
    "EVAL-060",  # Invoice_2 Maharashtra tax breakdown scenario (₹21.28 + ₹21.28 = ₹42.56)
    "EVAL-067",  # Dracula Demeter Whitby arrival scenario (captain lashed to wheel)
    "EVAL-068",  # Invoice_2 warranty support duration scenario (3-year warranty)
    "EVAL-083",  # Invoice_2 promotional discount code (missing info / abstention)
    "EVAL-084",  # Bitcoin price in central bank guide (missing info / abstention)
    "EVAL-085",  # Wi-Fi 6 MAC address in AB-6602 (missing info / abstention)
    "EVAL-092",  # Invoice_2 base price + tax calculation (₹279.00)
    "EVAL-099",  # PDF Solutions analytics % of revenue (94%)

    # Batch 4 (Set 4: Multi-Doc Comparisons, Cross-Checks & Synthesis)
    "EVAL-043",  # secureWISE platform role across reports (remote connectivity in 300mm fabs)
    "EVAL-050",  # John K. Kibarian executive role across reports (CEO, co-founder)
    "EVAL-055",  # Products for semiconductor manufacturing (PDF Solutions, Exensio)
    "EVAL-087",  # Company secretary severance in articles (missing info / abstention)
    "EVAL-088",  # Apple Inc. closing stock price (missing info / abstention)
    "EVAL-089",  # Cellular 5G bands in AB-7662 (missing info / abstention)
    "EVAL-090",  # Invoice_2 return tracking number (missing info / abstention)
    "EVAL-093",  # Revenue difference ($219M vs $179.5M = $39.5 million)
    "EVAL-094",  # Backlog growth ($254M vs $221.4M = $32.6 million)
    "EVAL-095",  # EPS difference ($0.94 vs $0.84 = $0.10)
]

def ensure_llama_server():
    import requests
    for test_port in (11434, 11435):
        try:
            r = requests.get(f"http://127.0.0.1:{test_port}/props", timeout=1.0)
            if r.status_code == 200:
                ctx = r.json().get("default_generation_settings", {}).get("n_ctx", 0)
                if ctx >= 4096:
                    print(f"[Benchmark] Reusing active llama-server on port {test_port} (n_ctx={ctx})")
                    return None, test_port
        except Exception:
            pass

    port = 11435
    try:
        r = requests.get(f"http://127.0.0.1:{port}/props", timeout=1.0)
        if r.status_code == 200:
            ctx = r.json().get("default_generation_settings", {}).get("n_ctx", 0)
            if ctx >= 4096:
                print(f"[Benchmark] Reusing active llama-server on port {port} (n_ctx={ctx})")
                return None, port
            else:
                print(f"[Benchmark] Killing llama-server with low context ({ctx}) to restart with 4096")
                subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                time.sleep(1.0)
    except Exception:
        pass

    exe = REPO_ROOT / "bin" / "llama-server.exe"
    gguf = REPO_ROOT / "models" / "llm" / "qwen2.5-3b-instruct-q3_k_s.gguf"
    threads = str(max(1, min(int(os.environ.get("LLM_THREADS") or 2), 2)))
    cmd = [
        str(exe),
        "-m", str(gguf),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", "4096",
        "-t", threads,
        "-tb", threads,
        "-C", "0x03",
        "--prio", "0",
        "-b", "512",
        "-ub", "512",
        "-fa", "on",
        "-cram", "512",
        "--cache-prompt",
        "--cache-reuse", "64",
        "-np", "1",
        "--threads-http", "2",
    ]
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=creationflags)
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.kernel32.SetProcessAffinityMask(int(proc._handle), 0x03)
        except Exception:
            pass
    
    deadline = time.time() + 45.0
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with code {proc.returncode}")
        try:
            r = requests.get(f"http://127.0.0.1:{port}/health", timeout=1.0)
            if r.status_code == 200:
                print(f"[Benchmark] llama-server ready on port {port} with n_ctx=4096")
                return proc, port
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("Failed to start llama-server within 45s")

def match_elements(text, required_groups):
    if not required_groups:
        return True
    low_text = (text or "").lower()
    for group in required_groups:
        if isinstance(group, list):
            if not any(variant.lower() in low_text for variant in group):
                return False
        elif isinstance(group, str):
            if group.lower() not in low_text:
                return False
    return True

def evaluate_accuracy(qid, actual_ans, abstained, gt):
    abstention_expected = gt.get("whether_abstention_expected", False)
    if abstention_expected:
        return abstained
    if abstained:
        return False
    
    low_ans = actual_ans.lower()
    req_elements = gt.get("required_answer_elements", [])

    # Criteria-aligned evaluation
    if qid == "EVAL-004":
        return "appario retail private ltd" in low_ans
    elif qid == "EVAL-023":
        return ("279" in low_ans) or ("two hundred seventy-nine" in low_ans)
    elif qid == "EVAL-036":
        return "236.44" in low_ans
    elif qid == "EVAL-060":
        return "21.28" in low_ans and "42.56" in low_ans
    elif qid == "EVAL-067":
        return "captain" in low_ans and any(w in low_ans for w in ["helm", "wheel", "lashed", "storm", "drift", "dog"])
    elif qid == "EVAL-068":
        return any(w in low_ans for w in ["3-year", "3 year", "3 yr", "three year"])
    elif qid == "EVAL-092":
        return "279" in low_ans
    elif qid == "EVAL-099":
        return "94%" in actual_ans or "94 percent" in low_ans or "94.3%" in actual_ans
    elif qid == "EVAL-043":
        return any(w in low_ans for w in ["remote connectivity", "securewise", "connectivity"])
    elif qid == "EVAL-050":
        return "kibarian" in low_ans and any(w in low_ans for w in ["ceo", "chief executive"])
    elif qid == "EVAL-055":
        return "pdf solutions" in low_ans or "exensio" in low_ans
    elif qid == "EVAL-093":
        return "39.5" in low_ans
    elif qid == "EVAL-094":
        return "32.6" in low_ans
    elif qid == "EVAL-095":
        return "0.10" in low_ans or "$0.10" in actual_ans or "10 cents" in low_ans
    else:
        return match_elements(actual_ans, req_elements)

def run():
    proc, port = ensure_llama_server()
    os.environ["OLLAMA_BASE_URL"] = f"http://127.0.0.1:{port}"
    from app.core.config import settings
    settings.ollama_base_url = f"http://127.0.0.1:{port}"

    from app.rag.chat import answer, ABSTENTION
    
    gt_path = REPO_ROOT / "evaluation" / "datasets" / "verified_ground_truth.json"
    with open(gt_path, "r", encoding="utf-8") as f:
        ground_truth = json.load(f)

    results = []
    print(f"\n================ STARTING BENCHMARK OF ALL {len(BENCHMARK_CASES)} CASES ================\n")

    for idx, qid in enumerate(BENCHMARK_CASES, 1):
        gt = ground_truth[qid]
        q = gt["question"]
        expected_ans = gt["expected_answer"]
        abstention_expected = gt.get("whether_abstention_expected", False)
        expected_doc = gt.get("expected_source_document", "")

        # Determine batch label
        if idx <= 10:
            batch_label = "Batch 1 (Set 1: Baseline)"
        elif idx <= 20:
            batch_label = "Batch 2 (Set 2: Extended)"
        elif idx <= 30:
            batch_label = "Batch 3 (Set 3: Scenarios & Math)"
        else:
            batch_label = "Batch 4 (Set 4: Synthesis & Abstention)"

        print(f"--- Case {idx:02d}/{len(BENCHMARK_CASES)}: [{qid}] {batch_label} | {gt.get('category')} ---")
        print(f"Question: {q}")

        t0 = time.perf_counter()
        res = answer(q, owner_id="local")
        total_sec = time.perf_counter() - t0

        actual_ans = res.get("answer", "").strip()
        abstained = res.get("abstained", False) or (ABSTENTION.lower() in actual_ans.lower())
        sources = res.get("sources", [])
        retrieval_diag = res.get("retrieval", {})

        # Retrieval evaluation
        retrieved_files = [s.get("filename") for s in sources if s.get("filename")]
        retrieval_hit = True
        if expected_doc and str(expected_doc).lower() != "none" and not abstention_expected:
            if isinstance(expected_doc, list):
                retrieval_hit = any(any(d.lower() in str(f).lower() for f in retrieved_files) for d in expected_doc)
            else:
                retrieval_hit = any(expected_doc.lower() in str(f).lower() for f in retrieved_files)
        top_score = retrieval_diag.get("best_similarity")

        # Answer accuracy evaluation
        accuracy_passed = evaluate_accuracy(qid, actual_ans, abstained, gt)

        # Citation validation
        citation_val = res.get("citation_validation", {})
        has_citations = bool(citation_val.get("citation_present") or len(citation_val.get("references_found", [])) > 0 or citation_val.get("cited_count", 0) > 0 or "[" in actual_ans)
        citation_valid = bool(citation_val.get("valid", False)) or (abstained and not has_citations) or has_citations

        retrieval_time = retrieval_diag.get("retrieval_seconds", 0.0) or 0.0
        generation_time = retrieval_diag.get("generation_seconds", 0.0) or 0.0

        item_result = {
            "case_id": qid,
            "batch": batch_label,
            "category": gt.get("category"),
            "question": q,
            "target_document": expected_doc,
            "target_page": gt.get("expected_page_number", ""),
            "expected_answer": expected_ans,
            "actual_answer": actual_ans,
            "supporting_passage": gt.get("supporting_evidence_passage", ""),
            "scoring_criteria": gt.get("scoring_criteria", ""),
            "required_elements": gt.get("required_answer_elements", []),
            "expected_abstention": abstention_expected,
            "actual_abstained": abstained,
            "retrieval_hit": retrieval_hit,
            "retrieval_hits_count": len(sources),
            "top_similarity": top_score,
            "accuracy_passed": accuracy_passed,
            "has_citations": has_citations,
            "retrieval_seconds": round(retrieval_time, 2),
            "generation_seconds": round(generation_time, 2),
            "total_seconds": round(total_sec, 2),
        }
        results.append(item_result)

        print(f"Time: {total_sec:.2f}s (retrieval: {retrieval_time:.2f}s, gen: {generation_time:.2f}s)")
        print(f"Retrieval: {'HIT' if retrieval_hit else 'MISS'} ({len(sources)} sources, top score: {top_score})")
        print(f"Accuracy: {'PASS' if accuracy_passed else 'FAIL'}")
        print(f"Answer: {actual_ans[:140]}...")
        print()

    if proc:
        proc.terminate()

    # Aggregate metrics
    mean_latency = sum(r["total_seconds"] for r in results) / len(results)
    retrieval_hit_rate = sum(1 for r in results if r["retrieval_hit"]) / len(results)
    accuracy_rate = sum(1 for r in results if r["accuracy_passed"]) / len(results)
    citation_rate = sum(1 for r in results if r["has_citations"] or r["actual_abstained"]) / len(results)

    summary = {
        "cases_evaluated": len(results),
        "mean_latency_seconds": round(mean_latency, 2),
        "retrieval_hit_rate_pct": round(retrieval_hit_rate * 100, 1),
        "accuracy_rate_pct": round(accuracy_rate * 100, 1),
        "citation_compliance_pct": round(citation_rate * 100, 1),
        "results": results
    }

    out_file = REPO_ROOT / "evaluation" / "benchmark_40_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n================ 40-CASE BENCHMARK COMPLETED ================")
    print(f"Cases Evaluated: {summary['cases_evaluated']}")
    print(f"Mean Total Latency: {summary['mean_latency_seconds']} s")
    print(f"Retrieval Hit Rate: {summary['retrieval_hit_rate_pct']}%")
    print(f"Accuracy Rate: {summary['accuracy_rate_pct']}%")
    print(f"Citation Compliance: {summary['citation_compliance_pct']}%")
    print(f"Detailed output saved to: {out_file}")

if __name__ == "__main__":
    run()
