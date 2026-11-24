"""Tests for RAG workflow execution tracing and pipeline stage observability."""

import pytest
from app.rag.workflow import WorkflowExecutionTrace, WorkflowStage


def test_workflow_trace_records_steps():
    trace = WorkflowExecutionTrace(question="What is the revenue for FY24?")
    step1 = trace.record_step(
        WorkflowStage.SCOPE_RESOLUTION,
        action="resolve_scope",
        status="completed",
        scope_mode="selected",
        in_scope_documents=2,
    )
    assert step1.stage == WorkflowStage.SCOPE_RESOLUTION
    assert step1.details["scope_mode"] == "selected"

    step2 = trace.record_step(
        WorkflowStage.QUESTION_PLANNING,
        action="decompose_question",
        status="completed",
        subquestion_count=1,
    )
    assert step2.stage == WorkflowStage.QUESTION_PLANNING

    trace.final_status = "success"
    data = trace.to_dict()
    assert data["total_stages"] == 2
    assert data["final_status"] == "success"
    assert len(data["steps"]) == 2
    assert data["steps"][0]["stage"] == "scope_resolution"


def test_chat_answer_includes_workflow_trace_on_abstention():
    import app.rag.chat as chat
    result = chat.answer(
        question="What is the revenue?",
        scope_mode="selected",
        document_ids=["nonexistent_id"],
    )
    assert "workflow_trace" in result
    trace_data = result["workflow_trace"]
    assert trace_data["final_status"] == "insufficient_evidence"
    assert any(s["stage"] == "scope_resolution" for s in trace_data["steps"])


def test_chat_answer_direct_calculation_has_workflow_trace():
    import app.rag.chat as chat
    result = chat.answer("What is 10% of 250?")
    assert "workflow_trace" in result
    trace_data = result["workflow_trace"]
    assert trace_data["final_status"] in ("direct_calculation", "success")
    assert any(s["stage"] == "scope_resolution" for s in trace_data["steps"])
