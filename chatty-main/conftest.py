"""Repository-wide pytest configuration.

The ``backup_*`` directories hold point-in-time snapshots taken before refactors
(for example ``backup_20261105_evidence_aware/test_chat_retrieval.py``). They are
not part of the test suite and encode superseded contracts, so pytest must not
collect them; only the tests under ``tests/`` are the suite.
"""

collect_ignore_glob = ["backup_*/*", "scripts/*", "evaluation/*"]

import os
import tempfile
import atexit
from pathlib import Path
import pytest

# Redirect default data/logs path away from live workspace data during pytest collection
_PYTEST_SESSION_DIR = tempfile.TemporaryDirectory(prefix="rnd2_pytest_", ignore_cleanup_errors=True)
atexit.register(_PYTEST_SESSION_DIR.cleanup)
os.environ.setdefault("DATA_PATH", str(Path(_PYTEST_SESSION_DIR.name) / "data"))


@pytest.fixture(autouse=True)
def _isolate_test_environment(monkeypatch, tmp_path):
    """Isolate storage, vector store, and caches to tmp_path so tests never touch live data/."""
    from app.core import config
    import app.retrieval.store as store
    from app.cache import manager

    isolated = tmp_path / "isolated_data"
    uploads = isolated / "uploads"
    extracted = isolated / "extracted"
    chroma = isolated / "chroma_db"
    metadata = isolated / "metadata"
    logs = isolated / "logs"
    jobs = isolated / "jobs"
    sqlite_file = metadata / "documents.sqlite3"

    monkeypatch.setattr(config.settings, "data_path", isolated)
    monkeypatch.setattr(config.settings, "uploads_path", uploads)
    monkeypatch.setattr(config.settings, "extracted_path", extracted)
    monkeypatch.setattr(config.settings, "chroma_path", chroma)
    monkeypatch.setattr(config.settings, "metadata_path", metadata)
    monkeypatch.setattr(config.settings, "logs_path", logs)
    monkeypatch.setattr(config.settings, "jobs_path", jobs)
    monkeypatch.setattr(config.settings, "sqlite_path", sqlite_file)
    monkeypatch.setattr(config.settings, "ollama_host", "http://192.168.1.99:11434")
    monkeypatch.setattr(config.settings, "ollama_base_url", "http://192.168.1.99:11434")
    monkeypatch.setattr(config.settings, "require_remote_ollama", True)

    store._client = None
    store._collection = None

    try:
        from app.storage import database as db
        db.initialize()
    except Exception:
        pass
    try:
        manager.clear()
    except Exception:
        pass

    yield

    store._client = None
    store._collection = None
    try:
        manager.clear()
    except Exception:
        pass


