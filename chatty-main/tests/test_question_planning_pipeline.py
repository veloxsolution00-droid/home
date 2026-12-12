def test_long_compound_question_is_decomposed_into_requirements():
    from app.question.query_planner import plan_question
    question = ("Explain the complete hiring and onboarding process described in the documents. "
                "Identify who approves a new position, what documents HR must collect, which background checks are required, "
                "how long each stage takes, and what happens if a candidate fails verification. "
                "Compare the process across departments and identify any contradictions between the documents. "
                "Finally, explain which steps are mandatory and which are optional, citing the source document and page for every conclusion.")
    plan = plan_question(question, max_parts=10)
    assert plan["is_long"] is True
    assert plan["decomposed"] is True
    assert 2 <= len(plan["subquestions"]) <= 10
    assert any("Compare" in q or "compare" in q for q in plan["subquestions"])


def test_simple_question_is_not_needlessly_decomposed():
    from app.question.query_planner import plan_question
    plan = plan_question("Who approved the policy?")
    assert plan["subquestions"] == ["Who approved the policy?"]
    assert not plan["decomposed"]


def test_how_many_document_facts_stay_on_retrieval_path():
    from app.rag.planner import classify_question

    assert classify_question("How many chapters make up the Enchiridion?") == "factual"
    assert classify_question("What is 10% of 250?") == "calculation"


def test_query_variants_expand_document_form_and_group_wording():
    from app.rag.planner import query_variants

    # Variants never inject topic-specific synonyms; they only reuse the question's words.
    for question in ("What kinds of records make up the narrative?",
                     "What club was founded to organize mutual aid?"):
        q_words = set(question.lower().replace("?", "").split())
        for value in query_variants(question)[1:]:
            extra = set(value.lower().split()) - q_words - {"definition", "meaning"}
            assert not extra, (question, value)


def test_each_question_about_multiple_named_people_uses_comparison_guidance():
    from app.rag.planner import classify_question, task_guidance

    query = ("According to the documents, what did Benjamin Franklin and Napoleon Hill "
             "each describe as a club or alliance for improvement?")
    assert classify_question(query) == "comparison"
    assert "never transfer a relation" in task_guidance("comparison")


def test_rank_candidates_combines_dense_and_keyword_signals():
    from app.retrieval.pipeline import rank_candidates
    candidates = [
        {"id": "dense", "text": "The policy explains approvals", "similarity": .8,
         "semantic_similarity": .9, "lexical_similarity": .1, "metadata": {}},
        {"id": "keyword", "text": "Approval deadline is 10 days", "similarity": .7,
         "semantic_similarity": .5, "lexical_similarity": .9, "metadata": {}},
    ]
    ranked = rank_candidates("approval deadline", candidates)
    assert {h["id"] for h in ranked} == {"dense", "keyword"}
    assert all("rerank_score" in h for h in ranked)


def test_evidence_selector_reports_coverage_and_missing_terms():
    from app.retrieval.evidence_selector import select_evidence
    selected = select_evidence("manager approves travel budget", [{"id": "1", "text": "The manager approves travel", "metadata": {}}])
    assert selected["evidence_found"]
    assert "budget" in selected["missing_terms"]


def test_answer_coverage_metric():
    from app.evaluation.answer_metrics import answer_coverage
    assert answer_coverage(4, 3) == .75
    assert answer_coverage(0, 0) == 1.0


def test_chat_runs_each_decomposed_requirement(monkeypatch):
    import sys, types
    monkeypatch.setitem(sys.modules, "chromadb", types.ModuleType("chromadb"))
    import app.rag.chat as chat
    # This test exercises decomposition capacity, so it must not depend on the
    # deployment's MAX_QUESTION_PARTS cap.
    monkeypatch.setattr(chat.settings, "max_question_parts", 10)
    monkeypatch.setattr(chat, "list_docs", lambda owner_id: [
        {"document_id": "d1", "processing_status": "indexed", "indexing_status": "complete"}
    ])
    seen = []
    def fake_answer_one(question, indexed, owner_id, doc_types=None):
        seen.append(question)
        return {"question": question, "status": "success", "answer": f"Evidence found for {question} [1].",
                "sources": [{"rank": 1, "filename": "policy.pdf", "source_location": "page 1", "supporting_text": question}],
                "abstained": False}
    monkeypatch.setattr(chat, "_answer_one", fake_answer_one)
    question = ("Explain the complete hiring and onboarding process described in the documents. "
                "Identify who approves a new position, what documents HR must collect, which background checks are required, "
                "how long each stage takes, and what happens if a candidate fails verification. "
                "Compare the process across departments and identify any contradictions between the documents. "
                "Finally, explain which steps are mandatory and which are optional, citing the source document and page for every conclusion.")
    result = chat.answer(question)
    assert len(seen) >= 8
    assert result["coverage"]["total_requirements"] == len(seen)
    assert result["coverage"]["coverage_ratio"] == 1.0
    assert result["question_plan"]["decomposed"]


def test_20_question_category_routing_variants_and_retrieval_params():
    from app.rag.planner import classify_question, query_variants
    from app.rag.chat import _get_retrieval_params, _analyze_question

    # Procedural, step-by-step, relationship, and section explanations
    assert classify_question("How do I install this software?") == "explanation"
    assert classify_question("Explain the configuration process step by step.") == "explanation"
    assert classify_question("How are the client, server, and database connected?") == "explanation"
    assert classify_question("Explain the installation section.") == "explanation"

    # Conditional and scenario troubleshooting
    assert classify_question("What happens if the required configuration is missing?") == "scenario"
    assert classify_question("If the server stops working, what troubleshooting steps should I follow?") == "scenario"

    # Comparison & summary
    assert classify_question("What is the difference between feature A and feature B?") == "comparison"
    assert classify_question("Summarize this document.") == "summary"

    # Definition query variant for "What does X mean?"
    edr_variants = query_variants("What does EDR mean?")
    assert any("EDR definition meaning" in v for v in edr_variants)

    # Expanded retrieval windows for table/list extraction and scenarios
    table_q = "Extract all specifications from the technical table."
    table_params = _get_retrieval_params("factual", _analyze_question(table_q, "factual", table_q)["analysis"], table_q)
    assert table_params["top_k"] >= 6
    scen_q = "What happens if the required configuration is missing?"
    scen_params = _get_retrieval_params("scenario", _analyze_question(scen_q, "scenario", scen_q)["analysis"], scen_q)
    assert scen_params["top_k"] >= 6

