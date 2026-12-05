# RAG Failure Coverage and Prevention Plan

This is a practical coverage map for the current RND2 pipeline. It is a set of
known failure classes and regression targets, not a claim that every future
failure can be predicted or prevented. Research taxonomies explicitly report
that errors can co-occur and that a taxonomy is not exhaustive.

## Failure classes

| Stage | Failure that can occur | Current RND2 safeguard | Gap and regression target |
|---|---|---|---|
| Ingestion and chunking | Important sentence is split away from its subject (overchunking or context mismatch). | Structure-aware extraction, block/page metadata, and adjacent-chunk context in `app/retrieval/store.py` and `app/rag/chat.py`. | Evaluate questions whose answer requires a sentence split across chunks; check retrieval of the full evidence span, not only its document. |
| Ingestion and chunking | A chunk mixes unrelated table rows, paragraphs, or sections (underchunking). | Table metadata, section-aware selection, and evidence/context budgets. | Add noisy-context tests where a nearby row or section has a tempting but wrong value. |
| Ingestion and corpus | OCR, parsing, stale upload, or wrong version changes or loses the source fact. | Extraction status and document metadata are tracked. | Add source-integrity and version/date checks; compare extracted text to the original page for representative OCR/table files. |
| Retrieval | The needed passage is missed, even though another passage scores highly. | Dense + FTS5 retrieval, RRF, query expansion, metadata filters, evidence selection and sufficiency checks. | Label supporting chunk IDs in evaluations so Recall@K can identify misses. Source-file hit alone can hide a missed passage. |
| Retrieval | Similar wording from the wrong entity, document, section, or period is retrieved. | Scope/document filters, reranking, entity and period signals, conflict detection. | Add hard negatives with similar names, repeated annual periods, and two documents sharing the same terms. Measure exact entity/period correctness. |
| Retrieval | Keyword overlap is mistaken for intent (semantic drift), or the query is parsed incorrectly. | Query understanding, standalone query, intent planning, hybrid retrieval. | Query understanding can fall back to lexical expansion. Add tests for synonyms, acronym expansion, implicit follow-ups, ambiguous names, and date/role constraints. |
| Retrieval and planning | A multi-entity or multi-part question returns evidence for only one part. | Answer planning, subquestion coverage, comparison mode, and coverage diagnostics. | Make completion depend on supported evidence for every requested entity/subquestion; add missing-one-side comparison tests. |
| Reranking | A relevant candidate is retrieved but ranked out (low recall), or a distractor is promoted (low precision). | BGE cross-encoder reranking and a bounded selection pool. | Log candidate IDs before and after reranking in offline evals and measure supporting-chunk Recall@K, precision, and MRR. |
| Generation | Model answers despite missing evidence, or refuses when evidence is present. | Evidence sufficiency, ambiguity checks, selective verification, and abstention paths. | Evaluate answerable and unanswerable near-neighbors, including “not stated” versus “the event did not happen.” |
| Generation | Fabrication or reliance on model memory is presented as a document fact. | Grounded prompts, citation requirements, unsupported-claim checks, and selective verification. | A relevance score or a citation existing does not prove support. Add claim-level human/judge labels and ensure document-only answers never silently switch to outside knowledge. |
| Generation | Correct facts are misread, attached to the wrong person/metric, or answer a related question. | Numeric/date checks, question planning, claim checks, and the new generic role-to-name relationship check. | Expand relationship checks to entity/attribute, subject/object, unit/metric, and event/period links. Regression cases should include deputy vs principal roles, similarly named people, and values for different metrics. |
| Generation | A response is correct but omits requested entities or critical details. | Planner coverage and structured answer paths for comparisons and summaries. | Add set/list completeness tests, multi-hop tests, and both-sides-of-comparison tests; do not grade completeness only by one expected keyword. |
| Generation | A date is correct but placed in the wrong order, or an “as of” fact is confused with a later event. | Reporting-period validation and conflict diagnostics. | Add timeline comparison tests that require ordering dates, not just detecting that the dates appear in evidence. |
| Generation | A numerical claim uses the wrong value, unit, row, denominator, or calculation. | Numeric value/unit checks, citation realignment, and structured table metadata. | Add adversarial table tests with repeated values, similar metrics, scale notes, percentages, and calculations. Independent arithmetic checks should validate the requested operation, not merely find a plausible number in the passage. |
| Attribution | Citation syntax and source existence are valid, but the cited passage does not support the attached claim. | Claim extraction, passage-level numeric/date/page checks, and deterministic content support; the latest change checks direct role/name linkage. | Lexical overlap is not entailment. Evaluate citation precision and recall per factual claim, independently of answer correctness. |
| Attribution | One citation supports only part of a sentence, or a valid citation is assigned to the wrong clause. | Sentence-level claim extraction and citation coverage validation. | Add multi-claim sentence tests and require each factual clause to have its own supporting citation(s). |
| Corpus synthesis | Two documents conflict, one is newer, or the user asks for a comparison across sources. | Potential-conflict detection, comparison workflow, source metadata, and explicit source lists. | Add conflict/date/authority labels and tests requiring both sides to be cited. Do not resolve a conflict silently from rank alone. |
| Context construction | Good evidence is retrieved but truncated or overlooked in a long prompt. | Context budget is now enforced before inference; low-ranked whole chunks are removed and citation numbering is rebuilt. Comparisons retain at least one chunk per document or abstain. | Regression tests cover safety-token reservation, context trimming, citation alignment, comparison document coverage, and preflight rejection. Add live tests for evidence near the start, middle, and end of a prompt. |
| Security and robustness | Retrieved text contains instructions that try to redirect generation. | The optional verifier treats evidence as untrusted data. | Verify that the main generation prompt also clearly separates quoted document content from instructions; test malicious instructions embedded in PDFs and tables. |
| Evaluation | Keyword overlap or a topical similarity score is mistaken for correctness. | Benchmark records status, terms, source, citation-format, timing, calls, and retrieval diagnostics. | Keep proxies labelled as proxies. Add independent answer correctness, claim support, citation precision/recall, and error-stage labels. A benchmark pass rate is only as sound as its labels and grader. |

## Priorities

1. Keep the new relation check generic and fail closed when a direct role/attribute
   claim is not linked by its cited evidence.
2. Extend claim checks from role/name to subject, attribute, metric, unit, and
   time-period relations where deterministic evidence exists.
3. Expand the new 100-case scenario suite with reviewer-adjudicated missed
   retrieval, reranker loss, wrong entity/period, missing comparison side,
   unsupported inference, incomplete lists, conflicts, and correct abstention.
4. The current suite adds chunk-level labels for answerable cases. Continue
   reviewing equivalent or adjacent evidence chunks so passage Recall@K is not
   undercounted; do not use source-file hit as a proxy for passage recall.
5. Keep prompt token limits enforced before inference and retain per-stage
   timing/RAM measurements; test whether context position still affects recall.
6. Review each failure using the earliest stage where the needed evidence was
   lost: ingestion/chunking, retrieval, reranking, context construction,
   generation, or citation attribution. Fixing only the final answer can mask
   the original cause.

## Latest evaluation evidence (2026-12-05)

The new 100-case set was run through single-query dense + FTS retrieval, RRF,
and BGE reranking, without LLM generation. Across 94 queries with gold passages,
passage Recall@10 was 70.2% and MRR@10 was 0.588; the expected source file was
present in the top five for all labeled queries. This confirms that a correct
source-file hit can still hide a missed supporting passage. In Q001, the top
passage was the RBI report's page 182 mention of Rohit Jain taking office, while
the labeled Governor/deputy list on page 7 was absent from the top ten. The
four added cross-document comparisons also missed their complete labeled
passage sets in the top ten. Answer correctness, claim support, citation
accuracy, and abstention remain unmeasured in this retrieval-only run; see
`rag_scenarios_100_20261205_analysis.md` for full metrics and limits.

## Research basis

- Leung et al., [Classifying and Addressing the Diversity of Errors in Retrieval-Augmented Generation Systems](https://aclanthology.org/2026.eacl-long.147/), identifies 16 error types spanning chunking, retrieval, reranking, and generation, and notes that errors can co-occur and the taxonomy is not exhaustive.
- Wallat et al., [Correctness is not Faithfulness in RAG Attributions](https://arxiv.org/abs/2412.18004), distinguishes whether an answer is correct from whether its cited evidence actually supports it.
- Liu et al., [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172), finds that answer use can degrade when relevant evidence is placed in the middle of long contexts.
- Penzkofer and Baumann, [Evaluating and Fine-Tuning Retrieval-Augmented Language Models to Generate Text With Accurate Citations](https://aclanthology.org/2024.konvens-main.6/), focus evaluation on citation performance in addition to retrieval and factual correctness.

