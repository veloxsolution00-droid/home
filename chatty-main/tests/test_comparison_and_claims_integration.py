"""Integration test verifying field observations, comparisons, and structured claims in answer() and /chat."""
import pytest
from app.rag.chat import answer
from app.storage import database as db
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_answer_direct_calculation_has_claims_and_observations():
    res = answer("What is 10% of 250?")
    assert res["status"] == "success"
    assert "claims" in res
    assert len(res["claims"]) >= 1
    assert res["claims"][0]["status"] == "supported"
    assert res["claims"][0]["claim_type"] == "numeric"
    assert "field_observations" in res
    assert "field_comparisons" in res


def test_answer_insufficient_evidence_has_empty_claims_and_comparisons():
    res = answer("Non-existent topic question?", scope_mode="selected", document_ids=["non_existent_doc_id"])
    assert res["status"] == "insufficient_evidence"
    assert res["claims"] == []
    assert res["field_observations"] == []
    assert res["field_comparisons"] == []


def test_chat_api_endpoint_returns_claims_and_comparison_fields():
    resp = client.post("/chat", json={
        "question": "What is 10% of 250?",
        "scope_mode": "collection",
        "document_ids": []
    })
    assert resp.status_code == 200
    data = resp.json()
    assert "claims" in data
    assert "field_observations" in data
    assert "field_comparisons" in data
    assert "workflow_trace" in data
