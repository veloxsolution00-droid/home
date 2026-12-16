import hashlib
import json
from pathlib import Path
import pytest

def configure_test_storage(monkeypatch, tmp_path):
    from app.core import config
    from app.storage import database as db
    monkeypatch.setattr(config.settings, "data_path", tmp_path / "data")
    monkeypatch.setattr(config.settings, "uploads_path", tmp_path / "data" / "uploads")
    monkeypatch.setattr(config.settings, "extracted_path", tmp_path / "data" / "extracted")
    monkeypatch.setattr(config.settings, "chroma_path", tmp_path / "data" / "chroma_db")
    monkeypatch.setattr(config.settings, "metadata_path", tmp_path / "data" / "metadata")
    monkeypatch.setattr(config.settings, "logs_path", tmp_path / "data" / "logs")
    monkeypatch.setattr(config.settings, "sqlite_path", tmp_path / "data" / "metadata" / "documents.sqlite3")
    db.initialize()
    return db

def test_sqlite_registry_survives_reconnect(monkeypatch, tmp_path):
    db = configure_test_storage(monkeypatch, tmp_path)
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc).isoformat()
    path = tmp_path / "data" / "uploads" / "doc.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("permanent", encoding="utf-8")
    doc = {"document_id":"doc1","filename":"doc.txt","stored_filename":"doc.txt",
           "original_path":str(path),"content_hash":hashlib.sha256(b"permanent").hexdigest(),
           "file_format":".txt","uploaded_at":now,"updated_at":now,
           "processing_status":"pending","extraction_status":"pending","indexing_status":"pending",
           "chunk_count":0,"source_metadata":{},"extracted_path":None,"processing_error":None,
           "last_reconciled_at":None}
    db.save_document(doc)
    # A fresh SQLite connection sees the committed record, simulating a process restart.
    assert db.get_document("doc1")["filename"] == "doc.txt"
    assert Path(db.get_document("doc1")["original_path"]).read_text() == "permanent"

def test_initialization_does_not_clear_registry(monkeypatch, tmp_path):
    db = configure_test_storage(monkeypatch, tmp_path)
    db.log_recovery_event("info", "test", "persist")
    before = db.recovery_events()
    db.initialize()
    assert db.recovery_events()[0]["details"] == before[0]["details"]

def test_atomic_artifact_write_and_extract_persistence(monkeypatch, tmp_path):
    configure_test_storage(monkeypatch, tmp_path)
    from app.storage.files import atomic_write
    artifact = tmp_path / "data" / "extracted" / "doc.json"
    payload = json.dumps({"text":"saved extracted content"}).encode()
    atomic_write(artifact, payload)
    # Reading from disk, not session state, proves artifact persistence.
    assert json.loads(artifact.read_text(encoding="utf-8"))["text"] == "saved extracted content"
    assert not list(artifact.parent.glob("*.tmp"))

def test_duplicate_hash_lookup(monkeypatch, tmp_path):
    db = configure_test_storage(monkeypatch, tmp_path)
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc).isoformat()
    path = tmp_path / "data" / "uploads" / "x.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("same", encoding="utf-8")
    h = hashlib.sha256(b"same").hexdigest()
    doc = {"document_id":"x","filename":"x.txt","stored_filename":"x.txt",
           "original_path":str(path),"content_hash":h,"file_format":".txt",
           "uploaded_at":now,"updated_at":now,"processing_status":"indexed",
           "extraction_status":"complete","indexing_status":"complete","chunk_count":1,
           "source_metadata":{},"extracted_path":None,"processing_error":None,"last_reconciled_at":now}
    db.save_document(doc)
    assert db.get_by_hash(h)["document_id"] == "x"

def test_explicit_delete_operation_is_recoverable(monkeypatch, tmp_path):
    db = configure_test_storage(monkeypatch, tmp_path)
    db.create_deletion_operation("op1", "doc1")
    assert db.pending_deletions()[0]["operation_id"] == "op1"
    db.update_deletion_operation("op1", "failed", "simulated failure")
    assert db.pending_deletions()[0]["error"] == "simulated failure"


def test_registry_missing_original_is_preserved_and_flagged(monkeypatch, tmp_path):
    db = configure_test_storage(monkeypatch, tmp_path)
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc).isoformat()
    doc = {"document_id":"missing1","filename":"gone.txt","stored_filename":"missing1.txt",
           "original_path":str(tmp_path / "not-there.txt"),"content_hash":"abc",
           "file_format":".txt","uploaded_at":now,"updated_at":now,
           "processing_status":"indexed","extraction_status":"complete","indexing_status":"complete",
           "chunk_count":1,"source_metadata":{},"extracted_path":None,"processing_error":None,
           "last_reconciled_at":now}
    db.save_document(doc)
    # Stub vector-store imports: this branch must preserve a missing-file registry
    # entry even if the optional vector database dependency is unavailable.
    import sys, types
    fake_store = types.ModuleType("app.retrieval.store")
    fake_store.add = lambda records: None
    fake_store.delete = lambda document_id: None
    fake_store.document_chunk_count = lambda document_id: 0
    fake_store.list_chunk_document_ids = lambda: set()
    monkeypatch.setitem(sys.modules, "app.retrieval.store", fake_store)
    from app.services.documents import reconcile
    events = reconcile()
    assert db.get_document("missing1")["processing_status"] == "recovery_required"
    assert any("Original missing" in e for e in events)

def test_deletion_journal_survives_database_reinitialization(monkeypatch, tmp_path):
    db = configure_test_storage(monkeypatch, tmp_path)
    db.create_deletion_operation("delete-op", "doc-abc")
    db.initialize()
    assert db.pending_deletions()[0]["operation_id"] == "delete-op"

def test_recovery_events_are_durable(monkeypatch, tmp_path):
    db = configure_test_storage(monkeypatch, tmp_path)
    db.log_recovery_event("warning", "orphaned_chunks", "preserved", "doc-x")
    db.initialize()
    events = db.recovery_events()
    assert events[0]["event_type"] == "orphaned_chunks"
    assert events[0]["document_id"] == "doc-x"

def test_atomic_write_replaces_file_without_temp_remnants(monkeypatch, tmp_path):
    configure_test_storage(monkeypatch, tmp_path)
    from app.storage.files import atomic_write
    target = tmp_path / "data" / "uploads" / "original.bin"
    atomic_write(target, b"first")
    atomic_write(target, b"second")
    assert target.read_bytes() == b"second"
    assert list(target.parent.glob("*.tmp")) == []

def test_same_filename_different_hashes_are_distinct_registry_entries(monkeypatch, tmp_path):
    db = configure_test_storage(monkeypatch, tmp_path)
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc).isoformat()
    for did, payload in [("v1", b"old"), ("v2", b"new")]:
        path = tmp_path / "data" / "uploads" / f"{did}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        doc = {"document_id":did,"filename":"report.txt","stored_filename":path.name,
               "original_path":str(path),"content_hash":hashlib.sha256(payload).hexdigest(),
               "file_format":".txt","uploaded_at":now,"updated_at":now,
               "processing_status":"pending","extraction_status":"pending","indexing_status":"pending",
               "chunk_count":0,"source_metadata":{},"extracted_path":None,"processing_error":None,
               "last_reconciled_at":None}
        db.save_document(doc)
    assert len([d for d in db.list_documents() if d["filename"] == "report.txt"]) == 2

def test_storage_paths_are_separate(monkeypatch, tmp_path):
    configure_test_storage(monkeypatch, tmp_path)
    from app.core.config import settings
    assert settings.uploads_path != settings.extracted_path
    assert settings.extracted_path != settings.chroma_path
    assert settings.logs_path != settings.metadata_path

def test_fts_chunk_index_returns_exact_term_matches(monkeypatch, tmp_path):
    db = configure_test_storage(monkeypatch, tmp_path)
    record = {
        "id": "chunk-1", "text": "Invoice INV-2026-0042 is due on 15 March.",
        "metadata": {"document_id": "doc-1", "owner_id": "local", "filename": "invoice.txt", "source_location": "page 1"},
    }
    db.index_chunks([record])
    matches = db.search_indexed_chunks('"INV-2026-0042"', "local")
    assert matches[0]["chunk_id"] == "chunk-1"
    db.remove_indexed_chunks("doc-1")
    assert not db.search_indexed_chunks('"INV-2026-0042"', "local")

def test_chromadb_restart_persistence_integration():
    chromadb = pytest.importorskip("chromadb")
    import tempfile
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        path = str(Path(temp) / "chroma")
        client = chromadb.PersistentClient(path=path)
        collection = client.get_or_create_collection("persist_test")
        collection.upsert(ids=["id1"], documents=["persistent"], embeddings=[[0.1, 0.2, 0.3]])
        del collection
        del client
        client2 = chromadb.PersistentClient(path=path)
        collection2 = client2.get_or_create_collection("persist_test")
        assert collection2.get(ids=["id1"])["documents"] == ["persistent"]
        del collection2
        del client2


def test_fts_index_exposes_document_vocabulary_for_spelling_recovery(monkeypatch, tmp_path):
    db = configure_test_storage(monkeypatch, tmp_path)
    db.index_chunks([{"id": "vocab-1", "text": "Contractor authorization requires manager approval.",
                      "metadata": {"document_id": "doc-vocab", "owner_id": "local", "filename": "policy.txt", "source_location": "page 1"}}])
    vocabulary = db.indexed_vocabulary()
    assert "contractor" in vocabulary
    assert "authorization" in vocabulary


def test_ingestion_persists_original_extracts_and_indexes_without_live_ollama(monkeypatch, tmp_path):
    import sys, types
    from datetime import datetime, timezone
    from pathlib import Path
    from app.core.config import settings
    from app.storage import database as db

    monkeypatch.setattr(settings, "data_path", tmp_path / "data")
    monkeypatch.setattr(settings, "uploads_path", tmp_path / "data" / "uploads")
    monkeypatch.setattr(settings, "extracted_path", tmp_path / "data" / "extracted")
    monkeypatch.setattr(settings, "metadata_path", tmp_path / "data" / "metadata")
    monkeypatch.setattr(settings, "sqlite_path", tmp_path / "data" / "metadata" / "documents.sqlite3")
    monkeypatch.setattr(settings, "jobs_path", tmp_path / "data" / "jobs")
    monkeypatch.setattr(settings, "chunk_size", 100)
    monkeypatch.setattr(settings, "chunk_overlap", 10)
    db.initialize()

    saved = []
    fake_store = types.ModuleType("app.retrieval.store")
    fake_store.add = lambda records, progress_callback=None: saved.extend(records)
    monkeypatch.setitem(sys.modules, "app.retrieval.store", fake_store)

    job_id = "job-ingest-test"
    now = datetime.now(timezone.utc).isoformat()
    staged = tmp_path / "data" / "jobs" / "job.txt.upload"
    staged.parent.mkdir(parents=True, exist_ok=True)
    payload = b"This is a durable ingestion regression test. " * 20
    staged.write_bytes(payload)
    db.create_job({"job_id":job_id,"owner_id":"local","filename":"source.txt","staged_path":str(staged),
                   "size_bytes":len(payload),"status":"processing","created_at":now,"updated_at":now})

    from app.ingestion.extractor import ingest
    result = ingest(str(staged), payload, filename="source.txt", job_id=job_id)
    doc = db.get_document(result["document_id"])
    assert result["status"] == "indexed"
    assert doc["processing_status"] == "indexed"
    assert doc["indexing_status"] == "complete"
    assert doc["chunk_count"] == len(saved) > 0
    assert Path(doc["original_path"]).read_bytes() == payload
    assert Path(doc["extracted_path"]).is_file()
    assert db.get_job(job_id)["document_id"] == result["document_id"]


def test_cache_ttl_is_four_days_and_purges_expired_entries(monkeypatch, tmp_path):
    import time
    from datetime import datetime, timezone
    from app.core.config import settings

    db = configure_test_storage(monkeypatch, tmp_path)
    assert settings.cache_ttl_seconds == 4 * 24 * 3600

    # Insert an entry older than 4 days (even if stored with a legacy 7-day expires_at)
    five_days_ago = time.time() - (5 * 24 * 3600)
    five_days_iso = datetime.fromtimestamp(five_days_ago, tz=timezone.utc).isoformat()
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO cache_entries (
                cache_id, cache_type, cache_key, payload_json, owner_id,
                scope_fingerprint, hit_count, created_at, expires_at, last_accessed_at
            ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
            """,
            (
                "old-1",
                "general",
                "old-key",
                '{"answer":"stale"}',
                "local",
                "general",
                five_days_iso,
                five_days_ago + 604800,
                five_days_iso,
            ),
        )
    db.db_cache_put("general", "fresh-key", {"answer": "fresh"}, owner_id="local", scope_fingerprint="general")

    removed = db.db_cache_purge_expired(owner_id="local", max_age_seconds=settings.cache_ttl_seconds)
    assert removed == 1
    assert db.db_cache_get("general", "old-key", "local") is None
    assert db.db_cache_get("general", "fresh-key", "local") == {"answer": "fresh"}


def test_chat_purges_expired_cache_returns_memory_notice_and_stores_new_query(monkeypatch, tmp_path):
    import time
    from datetime import datetime, timezone
    from fastapi.testclient import TestClient
    from app.core.config import settings
    from app.cache import manager as cache_manager
    import app.rag.chat as chat_mod
    import app.main as main_mod

    db = configure_test_storage(monkeypatch, tmp_path)
    monkeypatch.setattr(settings, "cache_enabled", True)
    monkeypatch.setattr(settings, "persistent_cache_enabled", True)
    monkeypatch.setattr(settings, "cache_ttl_seconds", 4 * 24 * 3600)
    cache_manager.clear()


def test_reconcile_purges_orphan_uploads_and_extracted_artifacts(monkeypatch, tmp_path):
    import sys
    import types
    db = configure_test_storage(monkeypatch, tmp_path)
    from app.core.config import settings
    from app.services.documents import reconcile

    keep_up = Path(settings.uploads_path) / "keep-1.pdf"
    keep_ext = Path(settings.extracted_path) / "keep-1.jsonl"
    orphan_up = Path(settings.uploads_path) / "orphan-9.pdf"
    orphan_ext = Path(settings.extracted_path) / "orphan-9.jsonl"
    for p in (keep_up, keep_ext, orphan_up, orphan_ext):
        p.write_text("data", encoding="utf-8")

    now = "2026-01-01T00:00:00+00:00"
    db.save_document({
        "document_id": "keep-1", "owner_id": "local", "filename": "keep.pdf",
        "stored_filename": "keep-1.pdf", "original_path": str(keep_up),
        "content_hash": "h1", "file_format": "pdf", "uploaded_at": now, "updated_at": now,
        "processing_status": "indexed", "extraction_status": "complete",
        "indexing_status": "complete", "chunk_count": 0, "extracted_path": str(keep_ext),
    })

    fake_store = types.SimpleNamespace(
        collection_document_counts=lambda: {},
        delete=lambda _did: None,
    )
    monkeypatch.setitem(sys.modules, "app.retrieval.store", fake_store)

    events = reconcile(purge_orphans=True)
    assert any("extracted artifact" in e for e in events)
    assert any("upload file" in e for e in events)
    assert keep_up.exists() and keep_ext.exists()
    assert not orphan_up.exists() and not orphan_ext.exists()

    # Seed expired (> 4 days) cached memory in SQLite
    old_ts = time.time() - (4 * 24 * 3600 + 60)
    old_iso = datetime.fromtimestamp(old_ts, tz=timezone.utc).isoformat()
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO cache_entries (
                cache_id, cache_type, cache_key, payload_json, owner_id,
                scope_fingerprint, hit_count, created_at, expires_at, last_accessed_at
            ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
            """,
            ("expired-1", "general", "expired-key", '{"answer":"old"}', "local", "general", old_iso, old_ts, old_iso),
        )

    monkeypatch.setattr(chat_mod, "_safe_generate", lambda *a, **kw: "Photosynthesis turns light into chemical energy.")
    monkeypatch.setattr(main_mod, "startup_recovery", lambda: None)
    monkeypatch.setattr(main_mod, "shutdown_queue", lambda: None)

    with TestClient(main_mod.app) as client:
        resp1 = client.post("/chat", json={
            "question": "How does photosynthesis work?",
            "scope_mode": "auto",
            "session_id": "sess-4day",
        })
        assert resp1.status_code == 200
        body1 = resp1.json()
        assert body1["memory_cleared"] is True
        assert body1["memory_notice"] == "The previous memory has been cleared."
        assert "Photosynthesis turns light into chemical energy." in body1["answer"]

        # Verify old expired entry is gone and the new query is stored in cache_entries + chat_sessions
        with db.connect() as conn:
            keys = [r[0] for r in conn.execute("SELECT cache_key FROM cache_entries").fetchall()]
        assert "expired-key" not in keys
        assert len(keys) == 1

        sess = db.get_chat_session("sess-4day")
        assert sess is not None
        assert sess["messages"][-1]["memory_cleared"] is True
        assert sess["messages"][-1]["memory_notice"] == "The previous memory has been cleared."

        # Follow-up/second query within 4 days should NOT report memory cleared
        resp2 = client.post("/chat", json={
            "question": "Explain gravity briefly.",
            "scope_mode": "auto",
            "session_id": "sess-4day",
        })
        assert resp2.status_code == 200
        body2 = resp2.json()
        assert body2["memory_cleared"] is False
        assert body2["memory_notice"] is None

    cache_manager.clear()


def test_reconcile_purges_orphan_uploads_and_extracted_artifacts(monkeypatch, tmp_path):
    import sys
    import types
    db = configure_test_storage(monkeypatch, tmp_path)
    from app.core.config import settings
    from app.services.documents import reconcile

    keep_up = Path(settings.uploads_path) / "keep-1.pdf"
    keep_ext = Path(settings.extracted_path) / "keep-1.jsonl"
    orphan_up = Path(settings.uploads_path) / "orphan-9.pdf"
    orphan_ext = Path(settings.extracted_path) / "orphan-9.jsonl"
    for p in (keep_up, keep_ext, orphan_up, orphan_ext):
        p.write_text("data", encoding="utf-8")

    now = "2026-01-01T00:00:00+00:00"
    db.save_document({
        "document_id": "keep-1", "owner_id": "local", "filename": "keep.pdf",
        "stored_filename": "keep-1.pdf", "original_path": str(keep_up),
        "content_hash": "h1", "file_format": "pdf", "uploaded_at": now, "updated_at": now,
        "processing_status": "indexed", "extraction_status": "complete",
        "indexing_status": "complete", "chunk_count": 0, "extracted_path": str(keep_ext),
    })

    fake_store = types.SimpleNamespace(
        collection_document_counts=lambda: {},
        delete=lambda _did: None,
    )
    monkeypatch.setitem(sys.modules, "app.retrieval.store", fake_store)

    events = reconcile(purge_orphans=True)
    assert any("extracted artifact" in e for e in events)
    assert any("upload file" in e for e in events)
    assert keep_up.exists() and keep_ext.exists()
    assert not orphan_up.exists() and not orphan_ext.exists()
