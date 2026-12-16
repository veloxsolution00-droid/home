import sqlite3
import time
from functools import lru_cache
from datetime import datetime, timezone
from contextlib import contextmanager
from pathlib import Path
from app.core.config import settings

class ClosingConnection(sqlite3.Connection):
    """SQLite connection whose context manager also closes the handle."""
    def __exit__(self, exc_type, exc, tb):
        try:
            return super().__exit__(exc_type, exc, tb)
        finally:
            self.close()


SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL DEFAULT 'local',
    filename TEXT NOT NULL,
    stored_filename TEXT NOT NULL,
    original_path TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    file_format TEXT NOT NULL,
    uploaded_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    processing_status TEXT NOT NULL,
    extraction_status TEXT NOT NULL,
    indexing_status TEXT NOT NULL,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    source_metadata_json TEXT NOT NULL DEFAULT '{}',
    extracted_path TEXT,
    processing_error TEXT,
    last_reconciled_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(processing_status);
CREATE TABLE IF NOT EXISTS chunk_provenance (
    chunk_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    document_name TEXT,
    evidence_id TEXT,
    parent_evidence_id TEXT,
    source_unit TEXT,
    extraction_method TEXT,
    block_index INTEGER,
    chunk_ordinal INTEGER,
    chunks_in_block INTEGER,
    text_sha256 TEXT,
    page_number INTEGER,
    page_start INTEGER,
    page_end INTEGER,
    section_heading TEXT,
    section_id TEXT,
    parent_section_id TEXT,
    content_type TEXT NOT NULL DEFAULT 'paragraph',
    table_id TEXT,
    table_metadata_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_chunk_provenance_document ON chunk_provenance(document_id);
CREATE TABLE IF NOT EXISTS chunk_tables (
    table_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    table_title TEXT,
    page_number INTEGER,
    page_start INTEGER,
    page_end INTEGER,
    columns_json TEXT NOT NULL DEFAULT '[]',
    rows_json TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_chunk_tables_document ON chunk_tables(document_id);
CREATE TABLE IF NOT EXISTS ingestion_jobs (
    job_id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    staged_path TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    document_id TEXT,
    error TEXT,
    stage TEXT NOT NULL DEFAULT 'Queued',
    progress INTEGER NOT NULL DEFAULT 0,
    document_created INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_jobs_owner_created ON ingestion_jobs(owner_id, created_at DESC);
CREATE TABLE IF NOT EXISTS deletion_operations (
    operation_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    error TEXT
);
CREATE TABLE IF NOT EXISTS recovery_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    severity TEXT NOT NULL,
    document_id TEXT,
    event_type TEXT NOT NULL,
    details TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chat_sessions (
    session_id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL DEFAULT 'local',
    scope_mode TEXT NOT NULL DEFAULT 'collection',
    scope_fingerprint TEXT NOT NULL,
    document_ids_json TEXT NOT NULL DEFAULT '[]',
    last_message TEXT NOT NULL DEFAULT '',
    messages_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chat_sessions_owner ON chat_sessions(owner_id, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_chat_sessions_fingerprint ON chat_sessions(scope_fingerprint);
CREATE TABLE IF NOT EXISTS cache_entries (
    cache_id TEXT PRIMARY KEY,
    cache_type TEXT NOT NULL,
    cache_key TEXT NOT NULL UNIQUE,
    payload_json TEXT NOT NULL,
    owner_id TEXT NOT NULL DEFAULT 'local',
    scope_fingerprint TEXT NOT NULL DEFAULT '',
    hit_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    expires_at REAL NOT NULL,
    last_accessed_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cache_entries_type_key ON cache_entries(cache_type, cache_key);
CREATE INDEX IF NOT EXISTS idx_cache_entries_scope ON cache_entries(scope_fingerprint);
"""

def ensure_directories():
    for path in (settings.data_path, settings.uploads_path, settings.extracted_path,
                 settings.chroma_path, settings.metadata_path, settings.logs_path, settings.jobs_path):
        Path(path).mkdir(parents=True, exist_ok=True)
    Path(settings.sqlite_path).parent.mkdir(parents=True, exist_ok=True)

def connect():
    ensure_directories()
    conn = sqlite3.connect(str(settings.sqlite_path), timeout=30, factory=ClosingConnection)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn

def initialize():
    with connect() as conn:
        conn.executescript(SCHEMA)
        # FTS5 is bundled with standard SQLite builds. Keep the application
        # usable on an unusual build without it; vector retrieval remains the
        # safe fallback in that case.
        try:
            conn.execute("""
                CREATE VIRTUAL TABLE IF NOT EXISTS chunk_search USING fts5(
                    chunk_id UNINDEXED, document_id UNINDEXED, owner_id UNINDEXED,
                    filename UNINDEXED, source_location UNINDEXED, text
                )
            """)
        except sqlite3.OperationalError as exc:
            if "fts5" not in str(exc).lower():
                raise
        # Safe, additive migration for databases created by earlier versions.
        columns = {r[1] for r in conn.execute("PRAGMA table_info(documents)").fetchall()}
        if "owner_id" not in columns:
            conn.execute("ALTER TABLE documents ADD COLUMN owner_id TEXT NOT NULL DEFAULT 'local'")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_documents_owner ON documents(owner_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_documents_hash_owner ON documents(owner_id, content_hash)")
        job_columns = {r[1] for r in conn.execute("PRAGMA table_info(ingestion_jobs)").fetchall()}
        if "stage" not in job_columns:
            conn.execute("ALTER TABLE ingestion_jobs ADD COLUMN stage TEXT NOT NULL DEFAULT 'Queued'")
        if "progress" not in job_columns:
            conn.execute("ALTER TABLE ingestion_jobs ADD COLUMN progress INTEGER NOT NULL DEFAULT 0")
        if "document_created" not in job_columns:
            conn.execute("ALTER TABLE ingestion_jobs ADD COLUMN document_created INTEGER NOT NULL DEFAULT 1")
        _ensure_provenance_and_tables_schema(conn)


def _ensure_provenance_and_tables_schema(conn) -> None:
    """Safely apply additive schema upgrades for legacy SQLite databases."""
    prov_columns = {r[1] for r in conn.execute("PRAGMA table_info(chunk_provenance)").fetchall()}
    prov_migrations = {
        "document_name": "ALTER TABLE chunk_provenance ADD COLUMN document_name TEXT",
        "page_number": "ALTER TABLE chunk_provenance ADD COLUMN page_number INTEGER",
        "page_start": "ALTER TABLE chunk_provenance ADD COLUMN page_start INTEGER",
        "page_end": "ALTER TABLE chunk_provenance ADD COLUMN page_end INTEGER",
        "section_heading": "ALTER TABLE chunk_provenance ADD COLUMN section_heading TEXT",
        "section_id": "ALTER TABLE chunk_provenance ADD COLUMN section_id TEXT",
        "parent_section_id": "ALTER TABLE chunk_provenance ADD COLUMN parent_section_id TEXT",
        "content_type": "ALTER TABLE chunk_provenance ADD COLUMN content_type TEXT NOT NULL DEFAULT 'paragraph'",
        "table_id": "ALTER TABLE chunk_provenance ADD COLUMN table_id TEXT",
        "table_metadata_json": "ALTER TABLE chunk_provenance ADD COLUMN table_metadata_json TEXT",
    }
    for col_name, ddl in prov_migrations.items():
        if col_name not in prov_columns:
            conn.execute(ddl)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chunk_tables (
            table_id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL,
            chunk_id TEXT NOT NULL,
            table_title TEXT,
            page_number INTEGER,
            page_start INTEGER,
            page_end INTEGER,
            columns_json TEXT NOT NULL DEFAULT '[]',
            rows_json TEXT NOT NULL DEFAULT '[]'
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunk_tables_document ON chunk_tables(document_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunk_prov_content_type ON chunk_provenance(document_id, content_type)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunk_prov_section ON chunk_provenance(document_id, section_heading)")

@contextmanager
def transaction():
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

def row_to_document(row):
    if row is None:
        return None
    d = dict(row)
    import json
    d["source_metadata"] = json.loads(d.pop("source_metadata_json") or "{}")
    return d

def get_document(document_id):
    with connect() as conn:
        return row_to_document(conn.execute(
            "SELECT * FROM documents WHERE document_id=?", (document_id,)
        ).fetchone())

def get_by_hash(content_hash, owner_id="local"):
    with connect() as conn:
        row = conn.execute(
            "SELECT * FROM documents WHERE content_hash=? AND owner_id=? ORDER BY uploaded_at LIMIT 1",
            (content_hash, owner_id)
        ).fetchone()
        return row_to_document(row)

def list_documents(owner_id=None):
    with connect() as conn:
        if owner_id is None:
            rows = conn.execute("SELECT * FROM documents ORDER BY uploaded_at DESC").fetchall()
        else:
            rows = conn.execute("SELECT * FROM documents WHERE owner_id=? ORDER BY uploaded_at DESC", (owner_id,)).fetchall()
        return [row_to_document(r) for r in rows]

def save_document(doc):
    import json
    with transaction() as conn:
        conn.execute("""
        INSERT INTO documents (
          document_id,owner_id,filename,stored_filename,original_path,content_hash,file_format,
          uploaded_at,updated_at,processing_status,extraction_status,indexing_status,
          chunk_count,source_metadata_json,extracted_path,processing_error,last_reconciled_at
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(document_id) DO UPDATE SET
          owner_id=excluded.owner_id, filename=excluded.filename, stored_filename=excluded.stored_filename,
          original_path=excluded.original_path, content_hash=excluded.content_hash,
          file_format=excluded.file_format, uploaded_at=excluded.uploaded_at,
          updated_at=excluded.updated_at, processing_status=excluded.processing_status,
          extraction_status=excluded.extraction_status, indexing_status=excluded.indexing_status,
          chunk_count=excluded.chunk_count, source_metadata_json=excluded.source_metadata_json,
          extracted_path=excluded.extracted_path, processing_error=excluded.processing_error,
          last_reconciled_at=excluded.last_reconciled_at
        """, (
            doc["document_id"], doc.get("owner_id", "local"), doc["filename"], doc["stored_filename"], doc["original_path"],
            doc["content_hash"], doc["file_format"], doc["uploaded_at"], doc["updated_at"],
            doc["processing_status"], doc["extraction_status"], doc["indexing_status"],
            doc.get("chunk_count", 0), json.dumps(doc.get("source_metadata", {})),
            doc.get("extracted_path"), doc.get("processing_error"), doc.get("last_reconciled_at")
        ))

def update_document(document_id, **fields):
    import json
    allowed = {"updated_at","processing_status","extraction_status","indexing_status",
               "chunk_count","source_metadata","extracted_path","processing_error","last_reconciled_at"}
    values = []
    assignments = []
    for key, value in fields.items():
        if key not in allowed:
            raise ValueError(f"Unsupported document field: {key}")
        column = "source_metadata_json" if key == "source_metadata" else key
        if key == "source_metadata":
            value = json.dumps(value)
        assignments.append(f"{column}=?")
        values.append(value)
    if not assignments:
        return
    values.append(document_id)
    with transaction() as conn:
        conn.execute(f"UPDATE documents SET {', '.join(assignments)} WHERE document_id=?", values)
    if fields.get("processing_status") in {"indexed", "deleted"} or fields.get("indexing_status") == "complete":
        clear_indexed_vocabulary_cache()

def remove_document_record(document_id):
    clear_indexed_vocabulary_cache()
    with transaction() as conn:
        conn.execute("DELETE FROM documents WHERE document_id=?", (document_id,))

def mark_documents_reconciled(document_ids, reconciled_at=None):
    """Batch-stamp last_reconciled_at for reconciled documents in one transaction."""
    ids = [str(did) for did in (document_ids or []) if did]
    if not ids:
        return
    stamp = reconciled_at or datetime.now(timezone.utc).isoformat()
    with transaction() as conn:
        conn.executemany(
            "UPDATE documents SET last_reconciled_at=? WHERE document_id=?",
            [(stamp, did) for did in ids],
        )

def log_recovery_event(severity, event_type, details, document_id=None):
    from datetime import datetime, timezone
    with transaction() as conn:
        conn.execute(
            "INSERT INTO recovery_events(created_at,severity,document_id,event_type,details) VALUES(?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(), severity, document_id, event_type, str(details))
        )

def create_deletion_operation(operation_id, document_id):
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc).isoformat()
    with transaction() as conn:
        conn.execute("INSERT INTO deletion_operations VALUES(?,?,?,?,?,?)",
                     (operation_id, document_id, "pending", now, now, None))

def update_deletion_operation(operation_id, status, error=None):
    from datetime import datetime, timezone
    with transaction() as conn:
        conn.execute("UPDATE deletion_operations SET status=?,updated_at=?,error=? WHERE operation_id=?",
                     (status, datetime.now(timezone.utc).isoformat(), error, operation_id))

def pending_deletions():
    with connect() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM deletion_operations WHERE status!='complete' ORDER BY created_at"
        ).fetchall()]

def recovery_events(limit=100):
    with connect() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM recovery_events ORDER BY event_id DESC LIMIT ?", (limit,)
        ).fetchall()]


def create_job(job, max_pending=None, max_pending_bytes=None):
    """Persist a job only when configured queue admission limits permit it."""
    with transaction() as conn:
        if max_pending is not None:
            row = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(size_bytes),0) FROM ingestion_jobs "
                "WHERE status IN ('queued','processing','cancel_requested')"
            ).fetchone()
            if int(row[0]) >= int(max_pending):
                raise RuntimeError("Ingestion queue is full; wait for pending jobs to finish.")
            if max_pending_bytes is not None and int(row[1]) + int(job["size_bytes"]) > int(max_pending_bytes):
                raise RuntimeError("Pending upload storage limit reached; wait for queued files to finish.")
        conn.execute("INSERT INTO ingestion_jobs(job_id,owner_id,filename,staged_path,size_bytes,status,created_at,updated_at,document_id,error,stage,progress,document_created) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                     (job["job_id"], job.get("owner_id", "local"), job["filename"], job["staged_path"], job["size_bytes"], job["status"], job["created_at"], job["updated_at"], job.get("document_id"), job.get("error"), job.get("stage", "Queued"), job.get("progress", 0), int(job.get("document_created", 1))))
    return True

def update_job(job_id, **fields):
    allowed = {"status", "updated_at", "document_id", "error", "stage", "progress", "document_created"}
    if not fields or not set(fields).issubset(allowed):
        raise ValueError("Unsupported job fields")
    with transaction() as conn:
        conn.execute("UPDATE ingestion_jobs SET " + ",".join(f"{k}=?" for k in fields) + " WHERE job_id=?", (*fields.values(), job_id))


def update_job_if_status(job_id, expected_status, **fields):
    allowed = {"status", "updated_at", "document_id", "error", "stage", "progress", "document_created"}
    if not fields or not set(fields).issubset(allowed):
        raise ValueError("Unsupported job fields")
    with transaction() as conn:
        cursor = conn.execute(
            "UPDATE ingestion_jobs SET " + ",".join(f"{k}=?" for k in fields) + " WHERE job_id=? AND status=?",
            (*fields.values(), job_id, expected_status),
        )
        return cursor.rowcount == 1

def get_job(job_id, owner_id=None):
    with connect() as conn:
        if owner_id is None:
            row = conn.execute("SELECT * FROM ingestion_jobs WHERE job_id=?", (job_id,)).fetchone()
        else:
            row = conn.execute("SELECT * FROM ingestion_jobs WHERE job_id=? AND owner_id=?", (job_id, owner_id)).fetchone()
        return dict(row) if row else None

def request_job_cancellation(job_id):
    """Atomically cancel queued work or request cooperative stop of a worker."""
    from datetime import datetime, timezone
    stamp = datetime.now(timezone.utc).isoformat()
    with transaction() as conn:
        row = conn.execute("SELECT status FROM ingestion_jobs WHERE job_id=?", (job_id,)).fetchone()
        if row is None:
            return None
        status = row["status"]
        if status == "queued":
            conn.execute("UPDATE ingestion_jobs SET status='cancelled',stage='Cancelled before start',updated_at=? WHERE job_id=? AND status='queued'", (stamp, job_id))
            return "cancelled"
        if status == "processing":
            conn.execute("UPDATE ingestion_jobs SET status='cancel_requested',stage='Waiting for worker to stop safely',updated_at=? WHERE job_id=? AND status='processing'", (stamp, job_id))
            return "cancel_requested"
        return status


def transition_job_to_deleting(job_id, resume=False):
    """Claim terminal job deletion; a worker can no longer claim this job."""
    from datetime import datetime, timezone
    stamp = datetime.now(timezone.utc).isoformat()
    allowed = ("queued", "cancelled", "failed", "complete", "delete_failed", "deleting")
    with transaction() as conn:
        row = conn.execute("SELECT status FROM ingestion_jobs WHERE job_id=?", (job_id,)).fetchone()
        if row is None:
            return None
        status = row["status"]
        if status in ("processing", "cancel_requested"):
            return status
        if status == "deleting":
            return "deleting" if resume else "already_deleting"
        if status not in allowed:
            return status
        cursor = conn.execute("UPDATE ingestion_jobs SET status='deleting',stage='Deleting document and ingestion data',updated_at=? WHERE job_id=? AND status=?", (stamp, job_id, status))
        return "deleting" if cursor.rowcount == 1 else (conn.execute("SELECT status FROM ingestion_jobs WHERE job_id=?", (job_id,)).fetchone() or {"status": "missing"})["status"]


def jobs_with_status(status):
    with connect() as conn:
        return [dict(row) for row in conn.execute("SELECT * FROM ingestion_jobs WHERE status=? ORDER BY created_at", (status,)).fetchall()]


def delete_job_record(job_id):
    with transaction() as conn:
        cursor = conn.execute("DELETE FROM ingestion_jobs WHERE job_id=? AND status='deleting'", (job_id,))
        return cursor.rowcount == 1





def rollback_queued_job(job_id):
    """Remove a newly staged queued job during an all-or-nothing batch rollback."""
    with transaction() as conn:
        cursor = conn.execute(
            "DELETE FROM ingestion_jobs WHERE job_id=? AND status='queued'", (job_id,)
        )
        return cursor.rowcount == 1


def delete_completed_job_record(job_id):
    """Remove only a successfully completed job-history row; preserve its document."""
    with transaction() as conn:
        cursor = conn.execute(
            "DELETE FROM ingestion_jobs WHERE job_id=? AND status='complete'",
            (job_id,),
        )
        return cursor.rowcount == 1


def completed_jobs():
    """Return completed jobs awaiting automatic history cleanup."""
    with connect() as conn:
        return [dict(row) for row in conn.execute(
            "SELECT * FROM ingestion_jobs WHERE status='complete' ORDER BY created_at"
        ).fetchall()]





def claim_document_deletion(document_id, exclude_job_id=None):
    """Atomically reserve a document for deletion when no worker owns it."""
    with transaction() as conn:
        row = conn.execute(
            "SELECT processing_status FROM documents WHERE document_id=?", (document_id,)
        ).fetchone()
        if row is None or row["processing_status"] in ("processing", "deleting"):
            return False
        sql = ("SELECT COUNT(*) FROM ingestion_jobs WHERE document_id=? "
               "AND status IN ('queued','processing','cancel_requested','deleting')")
        params = [document_id]
        if exclude_job_id:
            sql += " AND job_id!=?"
            params.append(exclude_job_id)
        active = int(conn.execute(sql, params).fetchone()[0])
        if active:
            return False
        cursor = conn.execute(
            "UPDATE documents SET processing_status='deleting',updated_at=? "
            "WHERE document_id=? AND processing_status!='processing'",
            (datetime.now(timezone.utc).isoformat(), document_id),
        )
        return cursor.rowcount == 1


def mark_document_deletion_failed(document_id, error):
    with transaction() as conn:
        conn.execute(
            "UPDATE documents SET processing_status='recovery_required',"
            "indexing_status='recovery_required',processing_error=?,updated_at=? "
            "WHERE document_id=?",
            (str(error), datetime.now(timezone.utc).isoformat(), document_id),
        )


def indexed_document_ids():
    try:
        with connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT document_id FROM chunk_search WHERE document_id IS NOT NULL"
            ).fetchall()
            return {str(row[0]) for row in rows}
    except sqlite3.OperationalError as exc:
        if "chunk_search" in str(exc) or "fts5" in str(exc).lower():
            return set()
        raise


def indexed_chunk_count_for_document(document_id):
    try:
        with connect() as conn:
            return int(conn.execute(
                "SELECT COUNT(*) FROM chunk_search WHERE document_id=?", (document_id,)
            ).fetchone()[0])
    except sqlite3.OperationalError as exc:
        if "chunk_search" in str(exc) or "fts5" in str(exc).lower():
            return 0
        raise


def list_jobs(owner_id="local"):
    with connect() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM ingestion_jobs WHERE owner_id=? ORDER BY created_at DESC LIMIT 200", (owner_id,)).fetchall()]

def migrate_to_local_owner():
    """Convert this local install to one owner and remove obsolete auth tables."""
    with transaction() as conn:
        conn.execute("UPDATE documents SET owner_id='local' WHERE owner_id IS NULL OR owner_id!='local'")
        conn.execute("UPDATE ingestion_jobs SET owner_id='local' WHERE owner_id IS NULL OR owner_id!='local'")
        # The FTS index stores owner_id in its own table, so it must be migrated
        # alongside the Chroma metadata. Otherwise upgraded installs keep a
        # keyword index scoped to an owner that no longer exists, and exact-term
        # retrieval silently returns nothing.
        try:
            conn.execute("UPDATE chunk_search SET owner_id='local' WHERE owner_id IS NULL OR owner_id!='local'")
        except sqlite3.OperationalError as exc:
            if "chunk_search" not in str(exc) and "fts5" not in str(exc).lower():
                raise
        # Login was explicitly removed from this local-only build. Drop its old
        # credential/session tables; document, job, extraction, and vector data remain.
        conn.execute("DROP TABLE IF EXISTS sessions")
        conn.execute("DROP TABLE IF EXISTS users")

def recoverable_jobs():
    with connect() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM ingestion_jobs WHERE status IN ('queued','processing') ORDER BY created_at").fetchall()]


def claim_job(job_id):
    """Atomically move one queued/failed job to processing.

    Returns True only for the caller that won the transition. This prevents two
    submissions of the same job (for example a double-clicked retry, or a
    startup recovery racing an upload) from extracting and indexing the same
    document concurrently.
    """
    with transaction() as conn:
        cursor = conn.execute(
            "UPDATE ingestion_jobs SET status='processing', stage='Starting' WHERE job_id=? AND status='queued'",
            (job_id,),
        )
        return cursor.rowcount == 1


def reset_processing_jobs():
    """Requeue jobs left in processing by a previous process.

    Called once when the worker pool is created. Without this, a crash during
    ingestion would leave a job stuck at 'processing' forever.
    """
    from datetime import datetime, timezone
    with transaction() as conn:
        stamp = datetime.now(timezone.utc).isoformat()
        conn.execute(
            "UPDATE ingestion_jobs SET status='queued', stage='Resuming after restart', updated_at=? "
            "WHERE status='processing'", (stamp,)
        )
        # A process restart proves the old worker no longer exists. Complete any
        # pending cancellation rather than leaving it permanently non-deletable.
        conn.execute(
            "UPDATE ingestion_jobs SET status='cancelled', stage='Cancelled after worker shutdown', updated_at=? "
            "WHERE status='cancel_requested'", (stamp,)
        )


def requeue_failed_job(job_id, max_pending=None, max_pending_bytes=None):
    """Atomically requeue a failed job while enforcing queue/storage admission."""
    from datetime import datetime, timezone
    with transaction() as conn:
        job = conn.execute(
            "SELECT size_bytes,document_id,status FROM ingestion_jobs WHERE job_id=?", (job_id,)
        ).fetchone()
        if job is None or job["status"] != "failed":
            return False
        if job["document_id"]:
            doc = conn.execute(
                "SELECT processing_status FROM documents WHERE document_id=?", (job["document_id"],)
            ).fetchone()
            if doc and doc["processing_status"] == "deleting":
                return False
        row = conn.execute(
            "SELECT COUNT(*),COALESCE(SUM(size_bytes),0) FROM ingestion_jobs "
            "WHERE status IN ('queued','processing','cancel_requested')"
        ).fetchone()
        if max_pending is not None and int(row[0]) >= int(max_pending):
            raise RuntimeError("Ingestion queue is full; wait for pending jobs to finish.")
        if max_pending_bytes is not None and int(row[1]) + int(job["size_bytes"]) > int(max_pending_bytes):
            raise RuntimeError("Pending upload storage limit reached; wait for queued files to finish.")
        cursor = conn.execute(
            "UPDATE ingestion_jobs SET status='queued', stage='Queued for retry', progress=0, "
            "updated_at=?, error=NULL WHERE job_id=? AND status='failed'",
            (datetime.now(timezone.utc).isoformat(), job_id),
        )
        return cursor.rowcount == 1


def index_chunks(records):
    """Mirror searchable chunk text and structured chunk/table metadata in SQLite."""
    if not records:
        return
    import json
    indexed_vocabulary.cache_clear()
    try:
        with transaction() as conn:
            for record in records:
                metadata = record.get("metadata", {})
                table_meta = metadata.get("table_metadata")
                if isinstance(table_meta, str):
                    try:
                        table_meta_obj = json.loads(table_meta)
                    except ValueError:
                        table_meta_obj = None
                    table_meta_json = table_meta
                elif isinstance(table_meta, dict):
                    table_meta_obj = table_meta
                    table_meta_json = json.dumps(table_meta, ensure_ascii=False)
                else:
                    table_meta_obj = None
                    table_meta_json = metadata.get("table_metadata_json")
                    if isinstance(table_meta_json, str):
                        try:
                            table_meta_obj = json.loads(table_meta_json)
                        except ValueError:
                            table_meta_obj = None
                table_id = metadata.get("table_id") or ((table_meta_obj or {}).get("table_id") if isinstance(table_meta_obj, dict) else None)
                conn.execute("DELETE FROM chunk_search WHERE chunk_id=?", (record["id"],))
                conn.execute(
                    "INSERT INTO chunk_search(chunk_id,document_id,owner_id,filename,source_location,text) VALUES(?,?,?,?,?,?)",
                    (record["id"], metadata.get("document_id"), metadata.get("owner_id", "local"),
                     metadata.get("filename"), metadata.get("source_location"), record["text"]),
                )
                conn.execute(
                    """INSERT INTO chunk_provenance(
                        chunk_id,document_id,document_name,evidence_id,parent_evidence_id,source_unit,
                        extraction_method,block_index,chunk_ordinal,chunks_in_block,text_sha256,
                        page_number,page_start,page_end,section_heading,section_id,parent_section_id,
                        content_type,table_id,table_metadata_json
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(chunk_id) DO UPDATE SET
                        document_id=excluded.document_id,document_name=excluded.document_name,
                        evidence_id=excluded.evidence_id,
                        parent_evidence_id=excluded.parent_evidence_id,source_unit=excluded.source_unit,
                        extraction_method=excluded.extraction_method,block_index=excluded.block_index,
                        chunk_ordinal=excluded.chunk_ordinal,chunks_in_block=excluded.chunks_in_block,
                        text_sha256=excluded.text_sha256,
                        page_number=excluded.page_number,page_start=excluded.page_start,page_end=excluded.page_end,
                        section_heading=excluded.section_heading,section_id=excluded.section_id,
                        parent_section_id=excluded.parent_section_id,
                        content_type=excluded.content_type,
                        table_id=excluded.table_id,table_metadata_json=excluded.table_metadata_json""",
                    (record["id"], metadata.get("document_id"),
                     metadata.get("document_name") or metadata.get("filename"),
                     metadata.get("evidence_id"),
                     metadata.get("parent_evidence_id"), metadata.get("source_unit"),
                     metadata.get("extraction_method"), metadata.get("block_index"),
                     metadata.get("chunk_ordinal"), metadata.get("chunks_in_block"),
                     metadata.get("text_sha256"),
                     metadata.get("page_number"), metadata.get("page_start") or metadata.get("page_number"),
                     metadata.get("page_end") or metadata.get("page_number"),
                     metadata.get("section_heading"), metadata.get("section_id"),
                     metadata.get("parent_section_id"),
                     metadata.get("content_type") or "paragraph",
                     table_id, table_meta_json),
                )
                if table_id and isinstance(table_meta_obj, dict):
                    conn.execute(
                        """INSERT INTO chunk_tables(
                            table_id,document_id,chunk_id,table_title,page_number,page_start,page_end,columns_json,rows_json
                        ) VALUES(?,?,?,?,?,?,?,?,?)
                        ON CONFLICT(table_id) DO UPDATE SET
                            document_id=excluded.document_id,chunk_id=excluded.chunk_id,
                            table_title=excluded.table_title,page_number=excluded.page_number,
                            page_start=excluded.page_start,page_end=excluded.page_end,
                            columns_json=excluded.columns_json,rows_json=excluded.rows_json""",
                        (table_id, metadata.get("document_id"), record["id"],
                         table_meta_obj.get("table_title"),
                         table_meta_obj.get("page_number"),
                         table_meta_obj.get("page_start") or table_meta_obj.get("page_number"),
                         table_meta_obj.get("page_end") or table_meta_obj.get("page_number"),
                         json.dumps(table_meta_obj.get("columns") or [], ensure_ascii=False),
                         json.dumps(table_meta_obj.get("rows") or [], ensure_ascii=False)),
                    )
    except sqlite3.OperationalError as exc:
        if "chunk_search" not in str(exc) and "fts5" not in str(exc).lower():
            raise


def remove_indexed_chunks(document_id):
    indexed_vocabulary.cache_clear()
    try:
        with transaction() as conn:
            conn.execute("DELETE FROM chunk_search WHERE document_id=?", (document_id,))
            conn.execute("DELETE FROM chunk_provenance WHERE document_id=?", (document_id,))
            conn.execute("DELETE FROM chunk_tables WHERE document_id=?", (document_id,))
    except sqlite3.OperationalError as exc:
        if "chunk_search" not in str(exc) and "fts5" not in str(exc).lower():
            raise


def search_indexed_chunks(query, owner_id="local", limit=20, document_id=None, document_ids=None):
    """Return exact keyword matches without loading all document text into RAM."""
    if not query:
        return []
    where = "chunk_search MATCH ? AND s.owner_id=?"
    params = [query, owner_id]
    doc_list = [str(d) for d in (document_ids or []) if d]
    if document_id:
        where += " AND s.document_id=?"
        params.append(str(document_id))
    elif len(doc_list) == 1:
        where += " AND s.document_id=?"
        params.append(doc_list[0])
    elif len(doc_list) > 1:
        placeholders = ",".join("?" for _ in doc_list)
        where += f" AND s.document_id IN ({placeholders})"
        params.extend(doc_list)
    params.append(limit)
    sql = (
        "SELECT s.chunk_id,s.document_id,s.filename,s.source_location,s.text,"
        "p.document_name,p.evidence_id,p.parent_evidence_id,p.source_unit,p.extraction_method,"
        "p.block_index,p.chunk_ordinal,p.chunks_in_block,p.text_sha256,"
        "p.page_number,p.page_start,p.page_end,p.section_heading,p.section_id,p.parent_section_id,p.content_type,"
        "p.table_id,p.table_metadata_json,"
        "bm25(chunk_search) AS rank "
        "FROM chunk_search AS s LEFT JOIN chunk_provenance AS p ON p.chunk_id=s.chunk_id "
        f"WHERE {where} ORDER BY rank LIMIT ?"
    )
    try:
        with connect() as conn:
            try:
                rows = conn.execute(sql, tuple(params)).fetchall()
            except sqlite3.OperationalError as exc:
                if "no such column" in str(exc).lower():
                    _ensure_provenance_and_tables_schema(conn)
                    conn.commit()
                    rows = conn.execute(sql, tuple(params)).fetchall()
                else:
                    raise
            return [dict(row) for row in rows]
    except sqlite3.OperationalError as exc:
        if "chunk_search" in str(exc) or "fts5" in str(exc).lower() or "syntax error" in str(exc).lower():
            return []
        raise


def indexed_chunk_count():
    try:
        with connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM chunk_search").fetchone()[0])
    except sqlite3.OperationalError as exc:
        if "chunk_search" in str(exc) or "fts5" in str(exc).lower():
            return 0
        raise


@lru_cache(maxsize=8)
def indexed_vocabulary(limit=60000):
    """Return a bounded vocabulary from the persistent FTS index for typo recovery."""
    try:
        with connect() as conn:
            conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS temp.chunk_vocab USING fts5vocab(main, chunk_search, 'row')")
            rows = conn.execute(
                "SELECT term FROM temp.chunk_vocab WHERE length(term) >= 3 ORDER BY doc DESC, term LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
            return [str(row[0]) for row in rows]
    except sqlite3.OperationalError as exc:
        if "chunk_search" in str(exc) or "fts5" in str(exc).lower():
            return []
        raise


def clear_indexed_vocabulary_cache():
    """Invalidate the cached FTS vocabulary when indexed documents change."""
    indexed_vocabulary.cache_clear()


def indexed_lexical_statistics(terms):
    """Return (indexed_chunk_count, {term: number-of-chunks-containing-it}).

    Both values come from one connection so a search does not pay two separate
    index round-trips. The vocabulary lookup is bounded to the supplied query
    terms, so it never scans the whole vocabulary. Used to weight rare query
    terms more heavily than ubiquitous ones. Returns (0, {}) when the FTS index
    or its vocabulary is unavailable, which lets the caller fall back to
    uniform weighting.
    """
    wanted = sorted({str(term) for term in terms if term})
    try:
        with connect() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM chunk_search").fetchone()[0])
            if not wanted:
                return total, {}
            conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS temp.chunk_vocab USING fts5vocab(main, chunk_search, 'row')")
            placeholders = ",".join("?" for _ in wanted)
            rows = conn.execute(
                f"SELECT term, doc FROM temp.chunk_vocab WHERE term IN ({placeholders})",
                tuple(wanted),
            ).fetchall()
            return total, {str(row[0]): int(row[1]) for row in rows}
    except sqlite3.OperationalError as exc:
        if "chunk_search" in str(exc) or "fts5" in str(exc).lower():
            return 0, {}
        raise


def save_chat_session(
    session_id: str,
    owner_id: str = "local",
    scope_mode: str = "collection",
    scope_fingerprint: str = "",
    document_ids: list[str] | None = None,
    last_message: str = "",
    messages: list[dict] | None = None,
) -> dict:
    """Create or update a persistent chat session."""
    import json
    now = datetime.now(timezone.utc).isoformat()
    doc_ids_json = json.dumps(list(document_ids or []))
    msgs_json = json.dumps(list(messages or []))

    with transaction() as conn:
        conn.execute(
            """
            INSERT INTO chat_sessions (
                session_id, owner_id, scope_mode, scope_fingerprint,
                document_ids_json, last_message, messages_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                owner_id=excluded.owner_id,
                scope_mode=excluded.scope_mode,
                scope_fingerprint=excluded.scope_fingerprint,
                document_ids_json=excluded.document_ids_json,
                last_message=excluded.last_message,
                messages_json=excluded.messages_json,
                updated_at=excluded.updated_at
            """,
            (
                session_id, owner_id, scope_mode, scope_fingerprint,
                doc_ids_json, last_message, msgs_json, now, now
            ),
        )
    return get_chat_session(session_id, owner_id=owner_id)


def append_chat_session_messages(
    session_id: str,
    new_messages: list[dict],
    seed_history: list[dict] | None = None,
    owner_id: str = "local",
    scope_mode: str = "collection",
    scope_fingerprint: str = "",
    document_ids: list[str] | None = None,
    last_message: str = "",
    max_messages: int = 100,
) -> dict:
    """Atomically append chat turn messages inside a single IMMEDIATE transaction."""
    import json
    now = datetime.now(timezone.utc).isoformat()
    doc_ids_json = json.dumps(list(document_ids or []))
    cap = max(2, int(max_messages))
    with transaction() as conn:
        row = conn.execute(
            "SELECT messages_json FROM chat_sessions WHERE session_id=? AND owner_id=?",
            (session_id, owner_id),
        ).fetchone()
        if row:
            existing = json.loads(row["messages_json"] or "[]")
        else:
            existing = list(seed_history or [])
        merged = (existing + list(new_messages or []))[-cap:]
        msgs_json = json.dumps(merged, default=str)
        conn.execute(
            """
            INSERT INTO chat_sessions (
                session_id, owner_id, scope_mode, scope_fingerprint,
                document_ids_json, last_message, messages_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                scope_mode=excluded.scope_mode,
                scope_fingerprint=excluded.scope_fingerprint,
                document_ids_json=excluded.document_ids_json,
                last_message=excluded.last_message,
                messages_json=excluded.messages_json,
                updated_at=excluded.updated_at
            WHERE chat_sessions.owner_id=excluded.owner_id
            """,
            (
                session_id, owner_id, scope_mode, scope_fingerprint,
                doc_ids_json, last_message, msgs_json, now, now
            ),
        )
    return get_chat_session(session_id, owner_id=owner_id)


def get_chat_session(session_id: str, owner_id: str = "local") -> dict | None:
    """Retrieve a single chat session with its full message history."""
    import json
    with connect() as conn:
        row = conn.execute(
            "SELECT * FROM chat_sessions WHERE session_id=? AND owner_id=?",
            (session_id, owner_id),
        ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["document_ids"] = json.loads(d.pop("document_ids_json") or "[]")
        d["messages"] = json.loads(d.pop("messages_json") or "[]")
        return d


def list_chat_sessions(owner_id: str = "local", scope_fingerprint: str | None = None, limit: int = 50) -> list[dict]:
    """List recent chat sessions for an owner, optionally filtered by scope_fingerprint."""
    import json
    with connect() as conn:
        if scope_fingerprint:
            rows = conn.execute(
                """
                SELECT session_id, owner_id, scope_mode, scope_fingerprint,
                       document_ids_json, last_message, created_at, updated_at
                FROM chat_sessions
                WHERE owner_id=? AND scope_fingerprint=?
                ORDER BY updated_at DESC LIMIT ?
                """,
                (owner_id, scope_fingerprint, max(1, int(limit))),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT session_id, owner_id, scope_mode, scope_fingerprint,
                       document_ids_json, last_message, created_at, updated_at
                FROM chat_sessions
                WHERE owner_id=?
                ORDER BY updated_at DESC LIMIT ?
                """,
                (owner_id, max(1, int(limit))),
            ).fetchall()

        results = []
        for r in rows:
            item = dict(r)
            item["document_ids"] = json.loads(item.pop("document_ids_json") or "[]")
            results.append(item)
        return results


def delete_chat_session(session_id: str, owner_id: str = "local") -> bool:
    """Delete a chat session."""
    with transaction() as conn:
        cursor = conn.execute(
            "DELETE FROM chat_sessions WHERE session_id=? AND owner_id=?",
            (session_id, owner_id),
        )
        return cursor.rowcount > 0


def _ensure_cache_table(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS cache_entries (
            cache_id TEXT PRIMARY KEY,
            cache_type TEXT NOT NULL,
            cache_key TEXT NOT NULL UNIQUE,
            payload_json TEXT NOT NULL,
            owner_id TEXT NOT NULL DEFAULT 'local',
            scope_fingerprint TEXT NOT NULL DEFAULT '',
            hit_count INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            expires_at REAL NOT NULL,
            last_accessed_at TEXT NOT NULL
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_cache_entries_type_key ON cache_entries(cache_type, cache_key)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_cache_entries_scope ON cache_entries(scope_fingerprint)")


def db_cache_get(cache_type: str, cache_key: str, owner_id: str = "local") -> dict | None:
    """Retrieve an unexpired cache entry from persistent SQLite storage."""
    import json
    now = time.time()
    try:
        with connect() as conn:
            try:
                row = conn.execute(
                    """
                    SELECT cache_id, payload_json, expires_at, hit_count
                    FROM cache_entries
                    WHERE cache_type=? AND cache_key=? AND owner_id=? AND expires_at > ?
                    """,
                    (cache_type, cache_key, owner_id, now),
                ).fetchone()
            except sqlite3.OperationalError as exc:
                if "no such table: cache_entries" in str(exc).lower():
                    _ensure_cache_table(conn)
                    return None
                raise
            if not row:
                return None
            cache_id, payload_json, expires_at, hit_count = row
            iso_now = datetime.now(timezone.utc).isoformat()
            try:
                conn.execute(
                    "UPDATE cache_entries SET hit_count=hit_count+1, last_accessed_at=? WHERE cache_id=?",
                    (iso_now, cache_id),
                )
            except Exception:
                pass
            return json.loads(payload_json)
    except Exception:
        return None


def db_cache_put(
    cache_type: str,
    cache_key: str,
    payload: dict,
    owner_id: str = "local",
    scope_fingerprint: str = "",
    ttl_seconds: int = 345600,
) -> None:
    """Store or update a cache entry in persistent SQLite storage."""
    import json, uuid
    now = time.time()
    expires_at = now + ttl_seconds
    iso_now = datetime.now(timezone.utc).isoformat()
    payload_json = json.dumps(payload, default=str)
    cache_id = uuid.uuid4().hex

    stmt = """
        INSERT INTO cache_entries (
            cache_id, cache_type, cache_key, payload_json, owner_id,
            scope_fingerprint, hit_count, created_at, expires_at, last_accessed_at
        ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
        ON CONFLICT(cache_key) DO UPDATE SET
            payload_json=excluded.payload_json,
            owner_id=excluded.owner_id,
            scope_fingerprint=excluded.scope_fingerprint,
            expires_at=excluded.expires_at,
            last_accessed_at=excluded.last_accessed_at
    """
    params = (
        cache_id, cache_type, cache_key, payload_json, owner_id,
        scope_fingerprint, iso_now, expires_at, iso_now
    )
    try:
        with transaction() as conn:
            try:
                conn.execute(stmt, params)
            except sqlite3.OperationalError as exc:
                if "no such table: cache_entries" in str(exc).lower():
                    _ensure_cache_table(conn)
                    conn.execute(stmt, params)
                else:
                    raise
    except Exception:
        pass


def db_cache_delete_for_document(document_id: str) -> int:
    """Invalidate all persistent cache entries containing evidence from a document."""
    target = f'"{document_id}"'
    try:
        with transaction() as conn:
            try:
                cursor = conn.execute(
                    "DELETE FROM cache_entries WHERE payload_json LIKE ?",
                    (f"%{target}%",),
                )
                return cursor.rowcount
            except sqlite3.OperationalError as exc:
                if "no such table: cache_entries" in str(exc).lower():
                    _ensure_cache_table(conn)
                    return 0
                raise
    except Exception:
        return 0


def db_cache_clear(cache_type: str | None = None) -> int:
    """Purge cache entries from persistent storage."""
    try:
        with transaction() as conn:
            try:
                if cache_type:
                    cursor = conn.execute("DELETE FROM cache_entries WHERE cache_type=?", (cache_type,))
                else:
                    cursor = conn.execute("DELETE FROM cache_entries")
                return cursor.rowcount
            except sqlite3.OperationalError as exc:
                if "no such table: cache_entries" in str(exc).lower():
                    _ensure_cache_table(conn)
                    return 0
                raise
    except Exception:
        return 0


def db_cache_purge_expired(
    owner_id: str | None = None,
    max_age_seconds: int | None = None,
) -> int:
    """Delete expired cache entries (or entries older than max_age_seconds) from SQLite."""
    now = time.time()
    conditions = ["expires_at <= ?"]
    params: list = [now]
    if max_age_seconds is not None and int(max_age_seconds) > 0:
        cutoff_iso = datetime.fromtimestamp(
            now - int(max_age_seconds), tz=timezone.utc
        ).isoformat()
        conditions.append("created_at <= ?")
        params.append(cutoff_iso)
    where_clause = f"({' OR '.join(conditions)})"
    if owner_id:
        where_clause = f"owner_id=? AND {where_clause}"
        params = [owner_id, *params]
    try:
        with transaction() as conn:
            try:
                cursor = conn.execute(
                    f"DELETE FROM cache_entries WHERE {where_clause}",
                    params,
                )
                return max(0, int(cursor.rowcount or 0))
            except sqlite3.OperationalError as exc:
                if "no such table: cache_entries" in str(exc).lower():
                    _ensure_cache_table(conn)
                    return 0
                raise
    except Exception:
        return 0


