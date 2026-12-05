# RAG scenario evaluation — 2026-12-05

## Scope

- The JSONL suite contains 100 cases spanning factual, numerical, multi-part,
  comparison, follow-up, false-premise, table, and abstention/general scenarios
  across the current 20-document corpus.
- 92 cases have direct gold-passage labels. The two multi-turn cases expand the
  retrieval run to 102 queries; 94 queries have gold passages.
- The measured path is one query through dense and FTS retrieval, RRF, and the
  BGE reranker. It does not run the chat planner, query expansion, evidence
  selection, context construction, answer generation, or citation verification.
- The model was not loaded. The API was stopped for the run to preserve RAM.
  Retrieval used one CPU process and stopped automatically below 350 MB
  available system RAM; it completed all queries.

## Results

| Metric | Result |
|---|---:|
| Labeled retrieval queries | 94 |
| Any gold passage retrieved @5 | 71.3% |
| Any gold passage retrieved @10 | 73.4% |
| Passage Recall@5 | 68.1% |
| Passage Recall@10 | 70.2% |
| Passage MRR@10 | 0.588 |
| Passage Precision@10 | 7.6% |
| Expected source present @5 | 100% |
| Retrieval latency, mean / median / P95 | 5.42 / 5.46 / 6.26 seconds |
| Slowest retrieval query | 10.62 seconds |
| Minimum available RAM observed | 962 MB |

Source Hit@5 is not sufficient evidence of good retrieval here: every labeled
question found its expected file, while about 30% of the gold passage labels
were still absent from the top 10. Precision@10 is exact passage-ID precision;
it can undercount equivalent adjacent chunks and should be interpreted with the
gold-label caveat below.

## Not measured

This run does **not** report answer correctness, semantic answer relevance,
claim support, citation precision or recall, abstention accuracy, LLM calls, or
live answer latency. Those require generated answers and independent review.
The retrieved-passage metrics also measure the single-query retrieval path, not
the complete chat pipeline with its planner and query variants.

The 8 GB machine had only about 2.1 GB available before this retrieval-only
pass. Earlier Qwen runs observed 250–260 MB available and stopped early to
avoid paging pressure. A 100-question Qwen run was therefore not attempted.

## High-priority findings

1. **RBI Governor case:** Q001 found the RBI report at rank 1, but the top chunk
   was page 182 about Rohit Jain assuming office. It missed the page 7 passage
   that explicitly lists Sanjay Malhotra as Governor and Rohit Jain among the
   Deputy Governors. This reproduces the wrong-person retrieval path behind the
   earlier incorrect answer.
2. **Cross-document comparisons:** all five labeled comparison queries in the
   suite had zero gold-passage recall@10 in this run. The expected documents
   appeared in the candidate list, but the specific passages for both periods
   did not make the top 10.
3. **Exact numerical facts:** some annual-report questions retrieved many
   passages from the correct report while missing the page containing the
   requested patent, share-count, or period-specific fact.
4. **Follow-ups:** only half of the labeled follow-up turns retrieved a gold
   passage in the top 10, suggesting coreference and carryover need separate
   retrieval evaluation.

## Recommended next evaluation/fix cycle

1. Inspect the top-10 passages for the missed entity/role, period, and comparison
   cases. Keep the current query set unchanged as the baseline.
2. Test generic retrieval adjustments for entity-to-role links, exact numeric
   and date constraints, and separate evidence retrieval for each comparison
   side. Do not add document-specific rules to the chatbot.
3. Rerun this same retrieval suite and compare passage Recall@K, MRR, source hit,
   latency, and RAM.
4. Run answer generation and claim/citation review only after enough memory is
   available to run Qwen safely. Grade answer correctness and claim support
   independently; do not treat term coverage or the app's own validator as an
   independent judge.

The suite's exact chunk labels are checked against the current SQLite index, but
some questions can be supported by more than one adjacent or repeated passage.
Review those alternatives before treating every individual miss as a model
failure. The CSV retains the ranked chunk IDs to make that review possible.
