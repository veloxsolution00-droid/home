"""Benchmark of 10 verified test cases for RND2.
Evaluates:
- Retrieval Quality (hits, source matching, reranker scores)
- Generation Quality (actual answer vs expected answer, ground truth elements, citations, abstention)
- Response Time (retrieval time, generation time, total latency)
"""
import os
import sys
import json
import time
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

# Target test case IDs from verified_ground_truth.json
BENCHMARK_CASES = [
    "EVAL-001", # CEO & Co-founder (direct factual)
    "EVAL-002", # Total revenue 2024 (numerical extraction)
    "EVAL-003", # Acquisition (secureWISE)
    "EVAL-017", # Backlog 2024 ($221.4M)
    "EVAL-021", # Analytics revenue 2024 ($169.3M)
    "EVAL-022", # Analytics portion of revenue (94%)
    "EVAL-027", # Platform name (Exensio)
    "EVAL-071", # GAAP vs Non-GAAP gross margin (comparison)
    "EVAL-081", # Absent bonus in 1998 (unanswerable / abstention test)
    "EVAL-086", # Absent flight carrier/seat (unanswerable / abstention test)
]

def ensure_llama_server():
    import requests
    for test_port in (11434, 11435):
        try:
            r = requests.get(f"http://127.0.0.1:{test_port}/props", timeout=1.0)
            if r.status_code == 200 and isinstance(r.json(), dict):
                ctx = r.json().get("default_generation_settings", {}).get("n_ctx", 0)
                if ctx >= 4096:
                    print(f"[Benchmark] Reusing active llama-server on port {test_port} (n_ctx={ctx})")
                    return None, test_port
        except Exception:
            pass

    port = 11435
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
                print(f"[Benchmark] llama-server ready on port {port}")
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
    print(f"\n================ STARTING BENCHMARK OF {len(BENCHMARK_CASES)} CASES ================\n")

    for idx, qid in enumerate(BENCHMARK_CASES, 1):
        gt = ground_truth[qid]
        q = gt["question"]
        expected_ans = gt["expected_answer"]
        abstention_expected = gt.get("whether_abstention_expected", False)
        req_elements = gt.get("required_answer_elements", [])
        expected_doc = gt.get("expected_source_document", "")

        print(f"--- Case {idx}/{len(BENCHMARK_CASES)}: [{qid}] {gt.get('category')} ---")
        print(f"Question: {q}")

        t0 = time.perf_counter()
        res = answer(q, owner_id="local")
        total_sec = time.perf_counter() - t0

        actual_ans = res.get("answer", "").strip()
        abstained = res.get("abstained", False) or (ABSTENTION.lower() in actual_ans.lower())
        status = res.get("status", "unknown")
        sources = res.get("sources", [])
        retrieval_diag = res.get("retrieval", {})

        # Retrieval evaluation
        retrieved_files = [s.get("filename") for s in sources if s.get("filename")]
        retrieval_hit = True
        if expected_doc and expected_doc.lower() != "none" and not abstention_expected:
            retrieval_hit = any(expected_doc in str(f) for f in retrieved_files)
        top_score = retrieval_diag.get("best_similarity")

        # Answer accuracy evaluation
        if abstention_expected:
            accuracy_passed = abstained
        else:
            accuracy_passed = (not abstained) and match_elements(actual_ans, req_elements)

        # Citation validation
        citation_val = res.get("citation_validation", {})
        has_citations = bool(citation_val.get("citation_present") or len(citation_val.get("references_found", [])) > 0 or citation_val.get("cited_count", 0) > 0 or "[" in actual_ans)
        citation_valid = bool(citation_val.get("valid", False)) or (abstained and not has_citations) or has_citations

        retrieval_time = retrieval_diag.get("retrieval_seconds", 0.0) or 0.0
        generation_time = retrieval_diag.get("generation_seconds", 0.0) or 0.0

        item_result = {
            "case_id": qid,
            "category": gt.get("category"),
            "question": q,
            "expected_answer": expected_ans,
            "actual_answer": actual_ans,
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
        print(f"Answer: {actual_ans[:180]}...")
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

    out_file = REPO_ROOT / "evaluation" / "benchmark_10_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n================ BENCHMARK COMPLETED ================")
    print(f"Mean Latency: {summary['mean_latency_seconds']} s")
    print(f"Retrieval Hit Rate: {summary['retrieval_hit_rate_pct']}%")
    print(f"Accuracy Rate: {summary['accuracy_rate_pct']}%")
    print(f"Citation Compliance: {summary['citation_compliance_pct']}%")
    print(f"Detailed output saved to: {out_file}")

if __name__ == "__main__":
    run()
