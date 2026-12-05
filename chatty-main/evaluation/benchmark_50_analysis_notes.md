# Benchmark 50 analysis

The 50-case figures below are a retrospective analysis of the saved local CPU benchmark dated 2026-12-03. A fresh run was later started on 2026-12-04 after enabling the local chat API and Ollama, but was stopped after three cases when available RAM fell to about 172 MB. See `benchmark_50_live_20261204/benchmark_50_live_partial.csv` and its summary for those live rows and sampled memory. The historical snapshot has 50 cases and 52 turns (two follow-up cases have multiple turns); its answers are saved only as snippets capped at 280 characters.

- Case pass: 30/50 (60%). Pass is the original runner's conjunction of status, expected answer terms, expected source, citation validation, and routing. It is not semantic answer correctness.
- Expected answer term-group pass: 63.46%; mean fraction of listed gold groups covered: 59.18%.
- Status 90.38%; source 90.38%; citation validation format/pass 96.15%; routing 94.23%. These are the saved runner's checks. Citation-format success does not prove claim support.
- Answer relevancy proxy: BGE-small cosine between question and saved answer snippet, mean 0.7862, median 0.8329. It measures topical similarity, not correctness. Example Q001 returned “Rohit Jain” instead of expected “Sanjay Malhotra” with cosine 0.884.
- Latency: mean 83.502 s, median 75.886 s, P95 147.012 s, maximum 210.664 s per turn.
- Categories: document factual 9/14; numerical 15/25; abstention 2/3; calculation 3/3; general knowledge 0/2; follow-up 1/2; multi-document comparison 0/1.

## Recommendation

This is not good enough for production: only 60% of cases pass and P95 latency is about 2.5 minutes. Prioritize wrong-entity/wrong-period and numeric retrieval failures, then universal-mode routing and latency profiling. Do not reduce context or retrieval candidate counts until a controlled same-question run shows no answer-quality regression. The universal sample is too small to establish universal behavior.

The exact expected source filenames belong in the benchmark dataset, not production logic. A source scan found no benchmark expected-source filename literals in production Python. Source display and document targeting use uploaded metadata/content.

Unavailable in this saved result: independent semantic correctness, claim entailment, citation precision/recall, LLM call counts, and RAM. The answer-relevancy metric uses 280-character snippets, so the full answer could not be checked.
