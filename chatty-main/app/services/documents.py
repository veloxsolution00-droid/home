"""Document and ingestion-job service facade over the canonical SQLite/vector stores."""
from __future__ import annotations
import logging
from pathlib import Path
from datetime import datetime, timezone
from app.core.config import settings
from app.storage import database as db
from app.retrieval import store

logger = logging.getLogger(__name__)
LOCAL_OWNER_ID = "local"

def now(): return datetime.now(timezone.utc).isoformat()

def list_docs(owner_id="local"):
    docs = db.list_documents(owner_id)
    result=[]
    for doc in docs:
        item=dict(doc)
        item.update({"document_type":item.get("file_format"), "storage_path":item.get("original_path"),
                     "upload_date":item.get("uploaded_at"), "status":item.get("processing_status"),
                     "metadata":item.get("source_metadata") or {},
                     "source_metadata":item.get("source_metadata") or {}})
        result.append(item)
    return result

def save_document(document_id, filename, document_type, storage_path, file_size=None):
    """Compatibility API; ingestion uses database.save_document with full metadata."""
    import hashlib
    p=Path(storage_path); digest=hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""
    metadata = {"file_size": int(file_size)} if file_size is not None else {}
    db.save_document({"document_id":document_id,"owner_id":LOCAL_OWNER_ID,"filename":filename,
        "stored_filename":p.name,"original_path":str(p),"content_hash":digest,"file_format":document_type,
        "uploaded_at":now(),"updated_at":now(),"processing_status":"uploaded","extraction_status":"pending",
        "indexing_status":"pending","chunk_count":0,"source_metadata":metadata,"extracted_path":None,"processing_error":None})

def reconcile(purge_orphans: bool = False):
    """Reconcile metadata, vectors and FTS without promoting partial indexes.

    By default, orphaned vector/FTS entries are only reported so a transient
    path or registry mismatch cannot wipe stored embeddings on startup. Pass
    purge_orphans=True for explicit administrative cleanup.
    """
    events = []
    documents = db.list_documents()
    known_ids = {doc["document_id"] for doc in documents}
    reconciled_ids = []
    vector_ids = None
    try:
        vector_ids = store.list_chunk_document_ids()
    except Exception as exc:
        events.append(f"ChromaDB orphan scan unavailable: {exc}")
        db.log_recovery_event("warning", "orphan_vector_scan_unavailable", exc, None)
    fts_ids = db.indexed_document_ids()

    for doc in documents:
        document_id = doc["document_id"]
        if doc.get("processing_status") == "deleting":
            try:
                remove_document_record(document_id, resume=True)
                events.append(f"Completed interrupted deletion: {doc.get('filename')}")
            except Exception as exc:
                message = f"Interrupted deletion still needs recovery: {doc.get('filename')}: {exc}"
                events.append(message)
                db.log_recovery_event("error", "document_deletion_recovery_failed", message, document_id)
            continue
        if doc.get("processing_status") != "processing":
            reconciled_ids.append(document_id)
        original = Path(doc.get("original_path") or "")
        if not original.is_file():
            message = f"Original missing: {doc.get('filename')} ({document_id})"
            db.update_document(document_id, processing_status="recovery_required",
                               indexing_status="recovery_required", processing_error=message,
                               updated_at=now())
            events.append(message)
            db.log_recovery_event("error", "missing_original", message, document_id)
            continue

        actual = store.document_chunk_count(document_id)
        expected = int(doc.get("chunk_count") or 0)
        fts_actual = db.indexed_chunk_count_for_document(document_id)

        # A vector count is not proof of completion. Only a non-zero exact match
        # against the durable expected count can be promoted to indexed.
        if expected > 0 and actual == expected:
            if fts_actual != expected:
                db.remove_indexed_chunks(document_id)
                store.rebuild_fts_for_document(document_id)
                fts_actual = db.indexed_chunk_count_for_document(document_id)
            if fts_actual == expected and (
                doc.get("processing_status") != "indexed" or doc.get("indexing_status") != "complete"
            ):
                db.update_document(document_id, indexing_status="complete", processing_status="indexed",
                                   extraction_status="complete", updated_at=now(), processing_error=None)
                events.append(f"Restored verified indexed status: {doc['filename']}")
            elif fts_actual != expected:
                message = (f"FTS index mismatch: {doc['filename']} expected {expected}, "
                           f"found {fts_actual}")
                db.update_document(document_id, processing_status="recovery_required",
                                   indexing_status="recovery_required", processing_error=message,
                                   updated_at=now())
                events.append(message)
                db.log_recovery_event("error", "fts_index_mismatch", message, document_id)
        elif actual or expected or (
            doc.get("processing_status") == "indexed" and doc.get("indexing_status") == "complete"
        ):
            # Never wipe an already-indexed document's chunks/records automatically if Chroma
            # temporarily reports 0 vectors (e.g., transient mount/path/collection mismatch).
            if (
                actual == 0
                and expected > 0
                and doc.get("processing_status") == "indexed"
                and doc.get("indexing_status") == "complete"
            ):
                message = (f"Vector index missing for indexed document: {doc['filename']} "
                           f"expected {expected} chunks, found 0")
                db.update_document(document_id, processing_status="recovery_required",
                                   indexing_status="recovery_required", processing_error=message,
                                   updated_at=now())
                events.append(message)
                db.log_recovery_event("warning", "missing_vectors", message, document_id)
                continue

            # Remove partial vectors/FTS from incomplete/interrupted ingestion so incomplete
            # documents cannot appear searchable. Keep original + registry for retry.
            store.delete(document_id)
            message = (f"Incomplete index reset: {doc['filename']} expected {expected} "
                       f"chunks, found {actual}")
            db.update_document(document_id, processing_status="failed", indexing_status="failed",
                               chunk_count=0, processing_error=message, updated_at=now())
            events.append(message)
            db.log_recovery_event("warning", "partial_index", message, document_id)

    db.mark_documents_reconciled(reconciled_ids, reconciled_at=now())

    orphan_vectors = sorted(vector_ids - known_ids) if vector_ids is not None else []
    orphan_fts = sorted(fts_ids - known_ids)
    if orphan_vectors:
        message = f"Orphan ChromaDB document IDs detected: {len(orphan_vectors)}"
        events.append(message)
        db.log_recovery_event("warning", "orphaned_vectors", message, None)
    if orphan_fts:
        message = f"Orphan SQLite FTS document IDs detected: {len(orphan_fts)}"
        events.append(message)
        db.log_recovery_event("warning", "orphaned_fts", message, None)

    if purge_orphans:
        active_job_doc_ids = {
            job["document_id"]
            for status in ("queued", "processing", "cancel_requested", "deleting")
            for job in db.jobs_with_status(status)
            if job.get("document_id")
        }
        vector_purge_targets = [did for did in orphan_vectors if did not in active_job_doc_ids]
        fts_only_targets = [
            did for did in orphan_fts
            if did not in active_job_doc_ids and did not in set(vector_purge_targets)
        ]
        purged_vectors = 0
        for did in vector_purge_targets:
            try:
                store.delete(did)
                purged_vectors += 1
            except Exception as exc:
                err_msg = f"Failed to purge orphan vector chunks for {did}: {exc}"
                events.append(err_msg)
                db.log_recovery_event("error", "orphan_vector_purge_failed", err_msg, did)
        if purged_vectors:
            purge_msg = f"Purged orphan ChromaDB document IDs: {purged_vectors}"
            events.append(purge_msg)
            db.log_recovery_event("info", "orphaned_vectors_purged", purge_msg, None)

        purged_fts = 0
        for did in fts_only_targets:
            try:
                db.remove_indexed_chunks(did)
                purged_fts += 1
            except Exception as exc:
                err_msg = f"Failed to purge orphan FTS chunks for {did}: {exc}"
                events.append(err_msg)
                db.log_recovery_event("error", "orphan_fts_purge_failed", err_msg, did)
        if purged_fts:
            purge_msg = f"Purged orphan SQLite FTS document IDs: {purged_fts}"
            events.append(purge_msg)
            db.log_recovery_event("info", "orphaned_fts_purged", purge_msg, None)

        extracted_dir = Path(db.settings.extracted_path)
        if extracted_dir.is_dir():
            purged_extracted = 0
            for ext_file in extracted_dir.iterdir():
                if not ext_file.is_file():
                    continue
                doc_stem = ext_file.name.split(".", 1)[0]
                if doc_stem and doc_stem not in known_ids and doc_stem not in active_job_doc_ids:
                    try:
                        ext_file.unlink(missing_ok=True)
                        purged_extracted += 1
                    except Exception as exc:
                        err_msg = f"Failed to purge orphan extracted artifact {ext_file.name}: {exc}"
                        events.append(err_msg)
                        db.log_recovery_event("error", "orphan_extracted_purge_failed", err_msg, doc_stem)
            if purged_extracted:
                purge_msg = f"Purged orphan extracted artifact(s): {purged_extracted}"
                events.append(purge_msg)
                db.log_recovery_event("info", "orphaned_extracted_purged", purge_msg, None)

        uploads_dir = Path(db.settings.uploads_path)
        if uploads_dir.is_dir():
            known_upload_paths = {
                str(Path(d["original_path"]).resolve())
                for d in documents
                if d.get("original_path")
            }
            purged_uploads = 0
            for up_file in uploads_dir.iterdir():
                if not up_file.is_file():
                    continue
                doc_stem = up_file.stem
                if (
                    str(up_file.resolve()) not in known_upload_paths
                    and doc_stem not in known_ids
                    and doc_stem not in active_job_doc_ids
                ):
                    try:
                        up_file.unlink(missing_ok=True)
                        purged_uploads += 1
                    except Exception as exc:
                        err_msg = f"Failed to purge orphan upload artifact {up_file.name}: {exc}"
                        events.append(err_msg)
                        db.log_recovery_event("error", "orphan_upload_purge_failed", err_msg, doc_stem)
            if purged_uploads:
                purge_msg = f"Purged orphan upload file(s): {purged_uploads}"
                events.append(purge_msg)
                db.log_recovery_event("info", "orphaned_uploads_purged", purge_msg, None)
    return events

class JobNotFoundError(Exception):
    pass


class JobConflictError(Exception):
    pass


class JobDeletionError(Exception):
    pass


class DocumentBusyError(Exception):
    """Raised when an ingestion worker still owns a document."""


def remove_document_record(document_id, allow_active_job_id=None, resume=False):
    """Delete vectors, FTS rows and files before removing the durable registry row.

    The order is intentional: if cleanup fails, the metadata row remains so the
    operation can be retried instead of losing the paths needed for recovery.
    """
    doc = db.get_document(document_id)
    if not doc:
        return False
    if not resume and not db.claim_document_deletion(document_id, exclude_job_id=allow_active_job_id):
        raise DocumentBusyError(
            "Document is being ingested, retried, or deleted. Wait for that operation to finish first."
        )
    try:
        from app.cache.manager import invalidate_document
        invalidate_document(document_id)
        store.delete(document_id)
        for key in ("original_path", "extracted_path"):
            value = doc.get(key)
            if value:
                path = Path(value)
                try:
                    path.unlink(missing_ok=True)
                except OSError as exc:
                    raise JobDeletionError(f"Could not remove {key}: {path}: {exc}") from exc
        db.remove_document_record(document_id)
        return True
    except Exception as exc:
        db.mark_document_deletion_failed(document_id, exc)
        raise

def remove(document_id):
    # Let the API distinguish a missing document, an active worker conflict,
    # and a genuine storage cleanup failure.
    return remove_document_record(document_id)

def get_job(job_id): return db.get_job(job_id)
def list_jobs(owner_id="local"): return db.list_jobs(owner_id)

def cancel_job(job_id):
    """Cancel queued work or request a cooperative stop from an active worker."""
    job = db.get_job(job_id)
    result = db.request_job_cancellation(job_id)
    if result == "cancelled" and job and job.get("status") == "queued":
        staged = job.get("staged_path")
        if staged:
            try:
                Path(staged).unlink(missing_ok=True)
            except OSError:
                logger.exception("Could not remove staged upload for cancelled job %s", job_id)
    return result


def delete_ingestion_job(job_id, resume=False):
    """Delete only a terminal ingestion-history record.

    The indexed document is independent of its ingestion job. Its original file,
    extracted artifact, metadata, FTS rows, and vector chunks remain untouched;
    document deletion is handled exclusively by the documents endpoint.
    """
    job = db.get_job(job_id)
    if not job:
        raise JobNotFoundError(job_id)
    state = db.transition_job_to_deleting(job_id, resume=resume)
    if state is None:
        raise JobNotFoundError(job_id)
    if state in ("processing", "cancel_requested"):
        raise JobConflictError("The ingestion worker is still active. Wait until cancellation is confirmed.")
    if state == "already_deleting":
        raise JobConflictError("Deletion is already in progress for this job.")
    if state != "deleting":
        raise JobConflictError(f"Job cannot be deleted in state '{state}'.")

    # Re-read after acquiring the deleting state so we know the final document
    # reference, but never delete or mutate that document from this operation.
    job = db.get_job(job_id)
    if not job:
        raise JobNotFoundError(job_id)

    try:
        staged = Path(job["staged_path"])
        staged.unlink(missing_ok=True)
        if not db.delete_job_record(job_id):
            raise JobDeletionError("The job changed while deletion was being finalized.")
        return bool(job.get("document_id"))
    except Exception as exc:
        logger.exception("Ingestion-history deletion failed for job %s", job_id)
        try:
            db.update_job(job_id, status="delete_failed", stage="History deletion incomplete; retry is safe", error=str(exc), updated_at=now())
        except Exception:
            logger.exception("Could not persist deletion failure for job %s", job_id)
        if isinstance(exc, JobDeletionError):
            raise
        raise JobDeletionError(str(exc)) from exc


def recover_deleting_jobs():
    """Resume interrupted deletion transactions during application startup."""
    recovered = []
    for job in db.jobs_with_status("deleting"):
        try:
            delete_ingestion_job(job["job_id"], resume=True)
            recovered.append(job["job_id"])
        except Exception:
            logger.exception("Could not recover deletion for job %s", job["job_id"])
    return recovered

