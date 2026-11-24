"""Tests for Document Scope Resolution, Cryptographic Fingerprinting, and Chat Session Persistence."""

import pytest
from fastapi.testclient import TestClient
from app.core.document_scope import (
    ScopeMode,
    DocumentScope,
    build_scope_fingerprint,
    resolve_scope,
)
from app.storage import database as db
from app.main import app


@pytest.fixture
def client():
    return TestClient(app)


def test_scope_fingerprint_determinism():
    """Fingerprint must be deterministic regardless of input list ordering."""
    fp1 = build_scope_fingerprint("selected", ["docA", "docB"], {"docA": "v1", "docB": "v2"})
    fp2 = build_scope_fingerprint("selected", ["docB", "docA"], {"docA": "v1", "docB": "v2"})
    assert fp1 == fp2


def test_scope_fingerprint_changes_on_mode_change():
    """Fingerprint must change when scope mode changes."""
    fp1 = build_scope_fingerprint("selected", ["docA"], {"docA": "v1"})
    fp2 = build_scope_fingerprint("compare", ["docA"], {"docA": "v1"})
    fp3 = build_scope_fingerprint("collection", ["docA"], {"docA": "v1"})
    assert fp1 != fp2
    assert fp2 != fp3
    assert fp1 != fp3


def test_scope_fingerprint_changes_on_version_update():
    """Fingerprint must change if any document content hash/version changes."""
    fp1 = build_scope_fingerprint("selected", ["docA"], {"docA": "v1"})
    fp2 = build_scope_fingerprint("selected", ["docA"], {"docA": "v2_updated"})
    assert fp1 != fp2


def test_scope_fingerprint_changes_on_doc_membership_change():
    """Fingerprint must change when document set changes."""
    fp1 = build_scope_fingerprint("selected", ["docA"], {"docA": "v1"})
    fp2 = build_scope_fingerprint("selected", ["docA", "docB"], {"docA": "v1", "docB": "v1"})
    assert fp1 != fp2


def test_resolve_scope_collection_mode():
    """Collection mode encompasses all indexed documents."""
    docs = [
        {"document_id": "d1", "processing_status": "indexed", "indexing_status": "complete", "content_hash": "h1"},
        {"document_id": "d2", "processing_status": "indexed", "indexing_status": "complete", "content_hash": "h2"},
        {"document_id": "d3", "processing_status": "queued", "indexing_status": "pending"},
    ]
    scope = resolve_scope("collection", all_documents=docs)
    assert scope.is_collection
    assert set(scope.document_ids) == {"d1", "d2"}
    assert scope.contains("d1")
    assert scope.contains("d2")
    # In collection mode, contains returns True for any doc
    assert scope.contains("d3")


def test_resolve_scope_selected_mode_filters_unindexed():
    """Selected mode includes only requested documents that are indexed."""
    docs = [
        {"document_id": "d1", "processing_status": "indexed", "indexing_status": "complete", "content_hash": "h1"},
        {"document_id": "d2", "processing_status": "failed", "indexing_status": "failed"},
    ]
    scope = resolve_scope("selected", document_ids=["d1", "d2", "d_nonexistent"], all_documents=docs)
    assert not scope.is_collection
    assert scope.document_ids == ("d1",)
    assert scope.contains("d1")
    assert not scope.contains("d2")
    assert not scope.contains("d_nonexistent")


def test_document_scope_hit_filtering():
    """DocumentScope.filter_hits must reject chunks outside scope."""
    scope = DocumentScope(
        mode=ScopeMode.SELECTED,
        document_ids=("allowed_doc",),
        document_versions={"allowed_doc": "v1"},
    )
    hits = [
        {"id": "c1", "text": "hit 1", "metadata": {"document_id": "allowed_doc"}},
        {"id": "c2", "text": "hit 2", "metadata": {"document_id": "other_doc"}},
    ]
    filtered = scope.filter_hits(hits)
    assert len(filtered) == 1
    assert filtered[0]["id"] == "c1"


def test_chat_session_storage_lifecycle():
    """Test full CRUD operations on chat_sessions."""
    db.initialize()
    session_id = "test_sess_crud_1"

    # Clean up if existed
    db.delete_chat_session(session_id)

    # 1. Save new session
    session = db.save_chat_session(
        session_id=session_id,
        owner_id="local",
        scope_mode="selected",
        scope_fingerprint="fp_abc123",
        document_ids=["doc1", "doc2"],
        last_message="Initial test question",
        messages=[{"role": "user", "content": "Initial test question"}],
    )
    assert session is not None
    assert session["session_id"] == session_id
    assert session["scope_fingerprint"] == "fp_abc123"
    assert session["last_message"] == "Initial test question"
    assert len(session["messages"]) == 1

    # 2. Retrieve session
    fetched = db.get_chat_session(session_id)
    assert fetched is not None
    assert fetched["document_ids"] == ["doc1", "doc2"]
    assert fetched["messages"][0]["content"] == "Initial test question"

    # 3. List sessions
    listed = db.list_chat_sessions(owner_id="local", scope_fingerprint="fp_abc123")
    assert any(s["session_id"] == session_id for s in listed)

    # List with non-matching fingerprint
    mismatch = db.list_chat_sessions(owner_id="local", scope_fingerprint="nonexistent_fp")
    assert not any(s["session_id"] == session_id for s in mismatch)

    # 4. Update session
    updated = db.save_chat_session(
        session_id=session_id,
        owner_id="local",
        scope_mode="selected",
        scope_fingerprint="fp_abc123",
        document_ids=["doc1", "doc2"],
        last_message="Second question",
        messages=[
            {"role": "user", "content": "Initial test question"},
            {"role": "assistant", "content": "First answer"},
            {"role": "user", "content": "Second question"},
        ],
    )
    assert updated["last_message"] == "Second question"
    assert len(updated["messages"]) == 3

    # 5. Delete session
    assert db.delete_chat_session(session_id) is True
    assert db.get_chat_session(session_id) is None


def test_api_chat_sessions_endpoints(client):
    """Test FastAPI /chat/sessions routes."""
    session_id = "api_test_sess_42"
    db.save_chat_session(
        session_id=session_id,
        owner_id="local",
        scope_mode="collection",
        scope_fingerprint="test_fp_api",
        document_ids=[],
        last_message="Hello from test",
        messages=[{"role": "user", "content": "Hello from test"}],
    )

    try:
        # GET /chat/sessions
        resp = client.get("/chat/sessions?scope_fingerprint=test_fp_api")
        assert resp.status_code == 200
        data = resp.json()
        assert "sessions" in data
        assert any(s["session_id"] == session_id for s in data["sessions"])

        # GET /chat/sessions/{session_id}
        resp = client.get(f"/chat/sessions/{session_id}")
        assert resp.status_code == 200
        sess_data = resp.json()
        assert sess_data["session_id"] == session_id
        assert sess_data["messages"][0]["content"] == "Hello from test"

        # DELETE /chat/sessions/{session_id}
        resp = client.delete(f"/chat/sessions/{session_id}")
        assert resp.status_code == 200
        assert resp.json()["status"] == "deleted"

        # Verify 404 after deletion
        resp = client.get(f"/chat/sessions/{session_id}")
        assert resp.status_code == 404
    finally:
        db.delete_chat_session(session_id)


def test_chat_scoped_no_indexed_documents():
    """When selected documents are not indexed, /chat must abstain with clear explanation."""
    from app.rag.chat import answer

    # Requesting specific unindexed doc
    result = answer(
        question="What are the details?",
        owner_id="local",
        scope_mode="selected",
        document_ids=["nonexistent_or_unindexed_id"],
    )
    assert result["status"] == "insufficient_evidence"
    assert result["abstained"] is True
    assert "None of the selected documents are ready for search yet" in result["answer"]
