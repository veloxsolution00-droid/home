# RND2 RAG Optimization Audit

> Historical report from before the December 2026 work. Its measurements are out of date; see `PROJECT_STATUS.md` for current results.

## Audit findings

- The project already has a custom Chroma/FTS5 hybrid pipeline, RRF, BGE ONNX embedding and reranking, document-aware chunking, sufficiency checks, numeric validation, bounded recovery, and retrieval/answer caches. The changes below keep that architecture and its existing data paths.
- Citation syntax and source existence were checked deterministically, and structured claims received a deterministic content support score. That score is lexical evidence, not an entailment proof; a claim can reuse the right words while reversing a relationship.
- LLM verification was controlled only by `VERIFY_ANSWERS`, defaulted off, and did not expose a risk based mode. Enabling it unconditionally adds inference latency on a four core CPU.
- Retrieval and ONNX modules already recorded part of their timings and some process RSS. Individual answers did not report a unified stage trace, LLM call count, or app/Ollama/system memory snapshots.
- The saved evaluation results use expected terms, status, routing, source, and citation checks. They do not independently establish semantic answer correctness or claim entailment.

## Changes

- `app/core/config.py`: added `VERIFICATION_MODE=off|selective|always`, defaulting to `selective`. The legacy `VERIFY_ANSWERS=true` maps to `always`; `false` maps to `off`; omit the old key to use the new default.
- `app/rag/chat.py`: selective mode skips exact passage extracts and checks risky drafts with the existing generation model. Triggers include conflicting evidence, comparison/calculation/scenario questions, numerical comparisons, uncertain sufficiency, low evidence coverage, or weak deterministic claim support. The existing one recovery attempt remains bounded. Each RAG answer now reports request latency, actual model call count, stage timings, citation validation time, and before/after app, child, Ollama, and system memory samples where `psutil` is available.
- `.env.example` and the ignored local `.env`: configured the local Ollama profile, selective verification, and `OLLAMA_KEEP_ALIVE=5m`. Existing local thread, context, concurrency, and data settings were preserved; no model weights, indexes, documents, or cache data were changed.
- `tests/test_chat_retrieval.py`, `tests/test_single_model_runtime.py`: cover selective defaults, legacy switch mapping, exact extract bypass, and conflict triggers.

## Measurements

| Artifact | Cases | Pass rate | Mean latency | P95 latency | Measurement meaning |
| --- | ---: | ---: | ---: | ---: | --- |
| `benchmark_20_local_results/benchmark_100_summary_20261203_054748.json` | 20 | 85% | 112.254 s | 199.862 s | Existing expected-term/status/source/citation/routing pass metric |
| `benchmark_20_local_optimized_results/benchmark_100_summary_20261203_070342.json` | 20 | 90% | 84.025 s | 154.078 s | Existing expected-term/status/source/citation/routing pass metric |
| `benchmark_20_local_results/benchmark_50_summary_20261204_071637.json` | 20 | 50% | 184.473 s | 292.916 s | Most recent saved run; includes 20 cases despite the `50` filename |

These are pre-existing snapshots with different timestamps/configuration and are not a controlled before/after comparison. Their pass rates are not independent semantic correctness scores. The 50 case artifact from 2026-12-03 reports 60% pass rate, 83.502 s mean, and 144.143 s P95.

The local Ollama API at `127.0.0.1:11434` did not respond during this audit. As a result, I could not run the same corpus against the final implementation, compare LLM thread counts 2/3/4, compare ONNX thread counts 1/2/3, measure keep-alive reload latency, or capture live inference/ingestion peak RAM. No before/after RAM reduction or answer-quality gain is claimed. The local deployment settings remain at 3 LLM threads, 3 ONNX threads, concurrency 1, context 5120, and 480 answer tokens; these are configuration values, not benchmark-validated optima.

## Tests

- Focused verification, retrieval, numeric, and recovery tests: 70 passed.
- First full suite: 419 passed, 1 skipped, 1 failed because the old test asserted the superseded `verify_answers=False` default. The test was updated to assert the selective default.
- Final full suite after the general-route diagnostics change: `420 passed, 1 skipped in 134.68s`.

## Limits and next benchmark

Selective LLM verification raises semantic scrutiny only when deterministic risk signals fire; it cannot prove entailment for every simple paraphrase without spending a second model call on ordinary answers. To quantify that tradeoff, run the same held-out, independently adjudicated question set with the same local documents and Qwen version after local Ollama is available. Record claim support and citation correctness separately from keyword metrics, and record process-tree/system RAM during startup, ingestion, and concurrent inference before changing thread or context settings.

The project ZIP omits `.env`, `.git`, Python/Node environments, generated caches, local documents/indexes under `data/`, and downloaded model weights under `models/`. These remain in the workspace and were not deleted.
