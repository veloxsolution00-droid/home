import hmac, importlib.util, json, logging, os, queue, threading, time, uuid
from collections import defaultdict, deque
from typing import Any, Literal
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field
from app.core.config import settings, is_allowed_request_host
from app.storage import database as db
from app.retrieval.ollama import (
    status,
    OllamaUnavailableError,
    get_ollama_target_info,
    switch_ollama_target,
)
from app.retrieval.store import collection, backfill_owner_metadata, backfill_text_search
from app.services.documents import (list_docs, remove, reconcile,
    cancel_job, delete_ingestion_job, recover_deleting_jobs, JobNotFoundError, JobConflictError, JobDeletionError)
from app.ingestion.extractor import SUPPORTED
from app.core.security import sanitize_filename, validate_file_content
from app.ingestion.ocr_health import local_ocr_status
from app.services.job_queue import submit, start_queue, shutdown_queue
from app.rag.chat import answer
from app.cache.manager import stats as cache_stats

LOCAL_OWNER_ID = "local"
Path(settings.logs_path).mkdir(parents=True, exist_ok=True)
from logging.handlers import RotatingFileHandler
_handler = RotatingFileHandler(Path(settings.logs_path) / "application.log", maxBytes=5*1024*1024, backupCount=5, encoding="utf-8")
logging.basicConfig(level=logging.INFO, handlers=[_handler, logging.StreamHandler()], format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)

class ChatMessage(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1, max_length=2000)
    scope_fingerprint: str | None = None
    source_mode: str | None = None
    sources: list[dict[str, Any]] | None = None

class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=5000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=8)
    session_id: str | None = None
    scope_mode: Literal["collection", "selected", "compare", "general", "auto"] = "auto"
    document_ids: list[str] = Field(default_factory=list)
    response_mode: str = "normal"
    max_tokens: int | None = Field(default=None, ge=1, le=4096)

def _validate_startup_generation_config() -> str | None:
    """Enforce centralized remote Ollama configuration and runtime ONNX dependencies."""
    from app.core.config import validate_ollama_runtime_config
    emb_backend = str(getattr(settings, "embedding_backend", "onnx") or "onnx").strip().lower()
    rerank_backend = str(getattr(settings, "reranker_backend", "onnx") or "onnx").strip().lower()
    if emb_backend == "onnx" or rerank_backend == "onnx":
        missing_pkgs = [pkg for pkg in ("onnxruntime", "tokenizers") if importlib.util.find_spec(pkg) is None]
        if missing_pkgs:
            raise RuntimeError(
                f"Missing required runtime package(s) for configured ONNX backend: {', '.join(missing_pkgs)}. "
                "Install dependencies with: pip install -r requirements.txt"
            )
    try:
        return validate_ollama_runtime_config(settings)
    except ValueError as exc:
        logger.error("Startup configuration validation failed: %s", exc)
        raise RuntimeError(f"Invalid Ollama generation configuration: {exc}") from exc


def _warm_models():
    """Verify and warm configured Ollama and local ONNX embedding/reranker models."""
    from app.retrieval.ollama import preflight_check, generate, embed
    _validate_startup_generation_config()

    emb_backend = str(getattr(settings, "embedding_backend", "onnx") or "").strip().lower()
    if emb_backend == "onnx":
        emb_dir = str(getattr(settings, "embedding_model_path", "") or "").strip()
        if emb_dir and Path(emb_dir).exists():
            try:
                from app.retrieval.onnx_embedder import embed_texts
                embed_texts(["warmup"], model_dir=emb_dir, batch_size=1)
                logger.info("ONNX embedder pre-warmed offline: %s", emb_dir)
            except Exception:
                logger.warning("ONNX embedder warm-up skipped", exc_info=True)

    rerank_backend = str(getattr(settings, "reranker_backend", "onnx") or "").strip().lower()
    if rerank_backend == "onnx":
        rerank_dir = str(getattr(settings, "reranker_model_path", "") or "").strip()
        if rerank_dir and Path(rerank_dir).exists():
            try:
                from app.retrieval.onnx_reranker import score_pairs
                score_pairs("warmup", ["warmup passage"], model_dir=rerank_dir, batch_size=1)
                logger.info("ONNX BGE reranker pre-warmed offline: %s", rerank_dir)
            except Exception:
                logger.warning("ONNX BGE reranker warm-up skipped", exc_info=True)

    try:
        pf = preflight_check()
        generate("Reply with one word: ready", num_predict=4)
        if emb_backend == "ollama":
            embed(["warmup"])
        label = "Remote GPU Ollama" if bool(getattr(settings, "require_remote_ollama", True)) else "Local PC Ollama"
        logger.info(
            "%s model warmed: endpoint=%s model=%s gpu_status=%s",
            label,
            pf.get("base_url") or settings.ollama_host,
            settings.generation_model,
            pf.get("gpu_status", "unknown"),
        )
    except Exception:
        logger.warning("Ollama warm-up deferred (network unreachable, service stopped, or model busy)", exc_info=True)


def startup_recovery():
    _validate_startup_generation_config()
    try:
        from app.retrieval.onnx_embedder import verify_embedding_compatibility
        if str(getattr(settings, "embedding_backend", "onnx") or "").strip().lower() == "onnx" and Path(settings.embedding_model_path).exists():
            verify_embedding_compatibility(settings.embedding_model_path, settings.chroma_path, settings.collection_name)
    except ValueError as exc:
        logger.error("Startup embedding compatibility check failed: %s", exc)
        raise
    except Exception:
        logger.debug("Optional startup embedding dimension check deferred", exc_info=True)
    db.initialize()
    # This build is single-user and loopback-only. Preserve all existing records,
    # but normalize old authenticated installs to one local owner so old documents
    # remain visible and searchable after login is removed.
    db.migrate_to_local_owner()
    try:
        backfill_owner_metadata(db.list_documents())
        backfill_text_search()
    except Exception:
        logger.exception("Could not migrate legacy ChromaDB owner metadata; retrieval diagnostics will show if no chunks match.")
    if settings.recovery_on_startup:
        try:
            events = reconcile()
            logger.info("Startup reconciliation complete: %s event(s)", len(events))
            for event in events:
                logger.warning("Reconciliation: %s", event)
        except Exception:
            logger.exception("Startup reconciliation encountered an error; data was not cleared.")
    try:
        recovered_deletions = recover_deleting_jobs()
        if recovered_deletions:
            logger.info("Recovered %d interrupted ingestion deletion(s)", len(recovered_deletions))
    except Exception:
        logger.exception("Could not recover interrupted ingestion deletions")
    if bool(getattr(settings, "allow_lan_access", False)) and not str(getattr(settings, "api_access_token", "") or "").strip():
        logger.warning(
            "ALLOW_LAN_ACCESS=true without API_ACCESS_TOKEN; set API_ACCESS_TOKEN in .env for authenticated LAN sharing."
        )
    start_queue()
    # Warm in the background so startup stays responsive and the first question
    # does not also pay model load time.
    threading.Thread(target=_warm_models, daemon=True).start()

def shutdown():
    shutdown_queue()

@asynccontextmanager
async def lifespan(_app):
    startup_recovery()
    try:
        yield
    finally:
        shutdown()

app = FastAPI(title="Offline Document Intelligence Chatbot", version="0.5.0-local",
              lifespan=lifespan)

# Allow local loopback origins and same-LAN origins (when ALLOW_LAN_ACCESS=true) for React/Vite/Swagger clients.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:8000",
        "http://localhost:8000",
    ],
    allow_origin_regex=(
        r"^http://(localhost|127\.0\.0\.1|\[::1\]|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
        r"192\.168\.\d{1,3}\.\d{1,3}|172\.(1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|"
        r"169\.254\.\d{1,3}\.\d{1,3}|[a-zA-Z0-9-]+(?:\.local)?)(:\d+)?$"
    ) if getattr(settings, "allow_lan_access", False) else None,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Accept", "Authorization", "X-API-Key"],
)

_RATE_LOCK = threading.Lock()
_RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)


@app.middleware("http")
async def security_auth_and_rate_limit_middleware(request: Request, call_next):
    path = request.url.path
    norm_path = path[4:] if path.startswith("/api/") else path

    # Optional Bearer / X-API-Key protection for LAN or multi-user exposure
    configured_token = str(getattr(settings, "api_access_token", "") or "").strip()
    is_public_path = (
        norm_path in {"/", "/health", "/favicon.png", "/favicon.ico"}
        or norm_path.startswith("/assets/")
    )
    if configured_token and not is_public_path:
        auth_header = str(request.headers.get("authorization") or "")
        bearer = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else ""
        api_key = str(request.headers.get("x-api-key") or "").strip()
        provided = bearer or api_key
        if not provided or not hmac.compare_digest(provided, configured_token):
            return JSONResponse({"detail": "Authentication required"}, status_code=401)

    # Bounded sliding-window rate limiter on expensive chat/upload/admin endpoints
    limit_rpm = int(getattr(settings, "rate_limit_requests_per_minute", 120) or 0)
    if limit_rpm > 0 and (
        norm_path in ("/chat", "/chat/stream") or norm_path == "/documents/upload" or norm_path.startswith("/admin/")
    ):
        client_ip = (request.client.host if request.client else "") or "local"
        now_ts = time.monotonic()
        cutoff = now_ts - 60.0
        with _RATE_LOCK:
            if len(_RATE_BUCKETS) > 1024:
                stale_ips = [k for k, q in _RATE_BUCKETS.items() if not q or q[-1] < cutoff]
                for k in stale_ips:
                    del _RATE_BUCKETS[k]
            bucket = _RATE_BUCKETS[client_ip]
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= limit_rpm:
                return JSONResponse(
                    {"detail": "Rate limit exceeded; retry shortly."},
                    status_code=429,
                    headers={"Retry-After": "60"},
                )
            bucket.append(now_ts)

    return await call_next(request)


@app.middleware("http")
async def local_and_lan_host_middleware(request: Request, call_next):
    # Restrict Host headers to loopback + private LAN hosts (reject DNS-rebinding / public hosts).
    host_header = request.headers.get("host", "")
    if not is_allowed_request_host(host_header, allow_lan=bool(getattr(settings, "allow_lan_access", False))):
        return PlainTextResponse("Invalid host header", status_code=400)
    return await call_next(request)

@app.middleware("http")
async def api_prefix_middleware(request: Request, call_next):
    # Support both direct /health and prefixed /api/health from frontend requests
    path = request.scope.get("path", "")
    if path.startswith("/api/"):
        request.scope["path"] = path[4:]
    return await call_next(request)

_DIST_DIR = Path(__file__).resolve().parent / "frontend" / "dist"
if (_DIST_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(_DIST_DIR / "assets")), name="assets")

@app.get("/favicon.png")
@app.get("/favicon.ico")
def favicon():
    fav = _DIST_DIR / "favicon.png"
    if fav.exists():
        return FileResponse(str(fav), media_type="image/png")
    raise HTTPException(status_code=404, detail="Favicon not found")

@app.get("/")
def root(request: Request):
    if (_DIST_DIR / "index.html").exists():
        return FileResponse(str(_DIST_DIR / "index.html"), headers={"Cache-Control": "no-cache"})
    return {"app": app.title, "docs": "/docs", "health": "/health", "mode": "local-single-user"}

@app.get("/health")
def health():
    try:
        c = collection()
        db_health = {"available": True, "count": c.count(), "path": str(settings.chroma_path)}
    except Exception as e:
        db_health = {"available": False, "error": str(e)}
    try:
        document_count = len(list_docs())
        metadata_health = {"available": True}
    except Exception as e:
        # A locked or unreadable metadata database should report a degraded
        # service, not turn the whole health endpoint into a 500.
        document_count = None
        metadata_health = {"available": False, "error": str(e)}
    try:
        cache = cache_stats()
    except Exception as e:
        cache = {"enabled": None, "error": str(e)}
    o = status()
    emb_backend = str(getattr(settings, "embedding_backend", "onnx") or "onnx").strip().lower()
    emb_status = o.get("embedding")
    if isinstance(emb_status, dict):
        embedding_health = {
            "ready": bool(emb_status.get("ready", o.get("embedding_model_available"))),
            "active_backend": emb_backend,
            "model": settings.embedding_model,
            "model_path": str(getattr(settings, "embedding_model_path", "") or "") or None,
            "files_verified": emb_status.get("files_verified"),
            "initialized": emb_status.get("initialized"),
            "onnx_file": emb_status.get("onnx_file"),
            "tokenizer_file": emb_status.get("tokenizer_file"),
            "error": emb_status.get("error"),
        }
    else:
        embedding_health = {
            "ready": bool(o.get("embedding_model_available")),
            "active_backend": emb_backend,
            "model": settings.embedding_model,
            "model_path": str(getattr(settings, "embedding_model_path", "") or "") or None,
            "files_verified": None,
            "initialized": bool(o.get("embedding_model_available")),
            "error": o.get("error"),
        }
    models_ready = (bool(o.get("generation_model_available"))
                    and bool(embedding_health["ready"]))
    ocr = local_ocr_status()
    ocr_ready = not ocr["enabled"] or ocr["available"]
    reranker_model_path = str(getattr(settings, "reranker_model_path", "") or "").strip()
    reranker_backend = str(getattr(settings, "reranker_backend", "sentence_transformers") or "sentence_transformers").strip().lower()
    try:
        import importlib.util
        if reranker_backend == "onnx":
            st_installed = (
                importlib.util.find_spec("onnxruntime") is not None
                and importlib.util.find_spec("tokenizers") is not None
            )
        else:
            st_installed = importlib.util.find_spec("sentence_transformers") is not None
    except Exception:
        st_installed = False
    resolved_reranker_str = None
    reranker_init = {"ready": False, "files_verified": False, "initialized": False, "onnx_file": None, "tokenizer_file": None, "error": None}
    if reranker_model_path:
        resolved_reranker = Path(reranker_model_path)
        if not resolved_reranker.is_absolute():
            resolved_reranker = (Path(__file__).resolve().parents[2] / resolved_reranker).resolve()
        resolved_reranker_str = str(resolved_reranker)
        model_path_exists = resolved_reranker.exists()
    else:
        model_path_exists = True
    if reranker_backend == "onnx":
        if st_installed and reranker_model_path:
            from app.retrieval.onnx_reranker import verify_readiness as _verify_rerank_onnx
            reranker_init = _verify_rerank_onnx(resolved_reranker_str, initialize=True)
            reranker_ready = bool(reranker_init["ready"])
        else:
            reranker_ready = False
    else:
        reranker_ready = bool(st_installed and model_path_exists)
        reranker_init = {
            "ready": reranker_ready,
            "files_verified": model_path_exists,
            "initialized": reranker_ready,
            "onnx_file": None,
            "tokenizer_file": None,
            "error": None if reranker_ready else "Reranker backend dependencies or model path unavailable.",
        }
    reranker_health = {
        "ready": reranker_ready,
        "available": reranker_ready,
        "active_backend": reranker_backend,
        "onnx_installed": st_installed if reranker_backend == "onnx" else None,
        "sentence_transformers_installed": st_installed,
        "model": settings.reranker_model,
        "model_path": reranker_model_path or None,
        "model_path_exists": model_path_exists,
        "files_verified": reranker_init["files_verified"],
        "initialized": reranker_init["initialized"],
        "onnx_file": reranker_init["onnx_file"],
        "tokenizer_file": reranker_init["tokenizer_file"],
        "error": reranker_init["error"],
    }
    healthy = (bool(o.get("available")) and models_ready and db_health["available"]
               and metadata_health["available"] and ocr_ready and reranker_ready)
    return {"status": "ok" if healthy else "degraded",
            "ollama": o, "models_ready": models_ready, "ocr": ocr,
            "embedding": embedding_health, "reranking": reranker_health, "reranker": reranker_health,
            "chromadb": db_health, "metadata": metadata_health,
            "documents": document_count,
            "cache": cache,
            "sqlite_path": str(settings.sqlite_path), "data_path": str(settings.data_path), "uploads_path": str(settings.uploads_path),
            "extracted_path": str(settings.extracted_path), "jobs_path": str(settings.jobs_path),
            "logs_path": str(settings.logs_path), "limits": {"max_file_mb": settings.max_file_mb,
            "max_batch_mb": settings.max_batch_mb, "max_upload_files": settings.max_upload_files,
            "answer_max_tokens": settings.answer_max_tokens}}

def _directory_size_bytes(directory: Path) -> int:
    """Best-effort bounded-by-filesystem accounting for local storage quota."""
    total = 0
    if not directory.exists():
        return 0
    for current, _dirs, names in os.walk(directory):
        for name in names:
            try:
                total += (Path(current) / name).stat().st_size
            except OSError:
                continue
    return total


@app.post("/documents/upload", status_code=202)
async def upload(request: Request, files: list[UploadFile] = File(...)):
    max_file = settings.max_file_mb * 1024 * 1024
    max_batch = settings.max_batch_mb * 1024 * 1024
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > max_batch + 10 * 1024 * 1024:
                raise HTTPException(413, f"Batch exceeds {settings.max_batch_mb} MB total.")
        except ValueError:
            pass
    if not files:
        raise HTTPException(400, "Choose at least one file.")
    if len(files) > settings.max_upload_files:
        raise HTTPException(413, f"Too many files. Maximum is {settings.max_upload_files} per batch.")
    sizes, total, clean_filenames = [], 0, []
    for upload_file in files:
        filename = sanitize_filename(upload_file.filename or "upload")
        clean_filenames.append(filename)
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED:
            raise HTTPException(415, f"{filename}: unsupported file type. Supported extensions: {', '.join(sorted(SUPPORTED))}")
        try:
            upload_file.file.seek(0)
            header = upload_file.file.read(4096)
            upload_file.file.seek(0, 2)
            size = upload_file.file.tell()
            upload_file.file.seek(0)
        except Exception:
            size = -1
            header = b""

        is_valid, err_msg = validate_file_content(filename, header)
        if not is_valid:
            raise HTTPException(415, err_msg)

        if size < 0 or size > max_file:
            raise HTTPException(413, f"{filename}: individual file limit is {settings.max_file_mb} MB.")
        total += size
        sizes.append(size)
    if total > max_batch:
        raise HTTPException(413, f"Batch exceeds {settings.max_batch_mb} MB total.")
    current_storage = _directory_size_bytes(Path(settings.data_path))
    storage_limit = int(settings.max_data_storage_mb) * 1024 * 1024
    if current_storage + total > storage_limit:
        raise HTTPException(507, f"Local document storage limit ({settings.max_data_storage_mb} MB) would be exceeded.")

    batch_started = time.perf_counter()
    Path(settings.jobs_path).mkdir(parents=True, exist_ok=True)
    staged_items = []
    created_jobs = []
    try:
        # Stage every file before creating any job. A staging failure is therefore
        # all-or-nothing instead of leaving earlier files queued after HTTP 500.
        for upload_file, size, filename in zip(files, sizes, clean_filenames):
            job_id = str(uuid.uuid4())
            ext = Path(filename).suffix.lower()
            staged = Path(settings.jobs_path) / f"{job_id}{ext}.upload"
            staged_items.append({"job_id": job_id, "filename": filename,
                                 "staged_path": staged, "size_bytes": size})
            copied = 0
            with staged.open("wb") as out:
                while True:
                    block = await upload_file.read(1024 * 1024)
                    if not block:
                        break
                    copied += len(block)
                    if copied > max_file or copied > size:
                        raise HTTPException(413, f"{filename}: upload exceeded configured size limit.")
                    out.write(block)
                out.flush()
                os.fsync(out.fileno())
            if copied != size:
                raise HTTPException(400, f"{filename}: uploaded size did not match the staged file size.")
            staged_items[-1]["size_bytes"] = copied
        max_pending_bytes = settings.max_pending_upload_mb * 1024 * 1024
        for item in staged_items:
            now = datetime.now(timezone.utc).isoformat()
            db.create_job({
                "job_id": item["job_id"], "owner_id": LOCAL_OWNER_ID,
                "filename": item["filename"], "staged_path": str(item["staged_path"]),
                "size_bytes": item["size_bytes"], "status": "queued",
                "stage": "Queued for extraction", "progress": 0,
                "created_at": now, "updated_at": now, "document_id": None, "error": None,
            }, max_pending=settings.max_pending_jobs, max_pending_bytes=max_pending_bytes)
            created_jobs.append(item["job_id"])
    except HTTPException:
        for job_id in created_jobs:
            db.rollback_queued_job(job_id)
        for item in staged_items:
            item["staged_path"].unlink(missing_ok=True)
        raise
    except RuntimeError as exc:
        for job_id in created_jobs:
            db.rollback_queued_job(job_id)
        for item in staged_items:
            item["staged_path"].unlink(missing_ok=True)
        raise HTTPException(429, str(exc)) from exc
    except Exception:
        for job_id in created_jobs:
            db.rollback_queued_job(job_id)
        for item in staged_items:
            item["staged_path"].unlink(missing_ok=True)
        logger.exception("Batch upload staging failed")
        raise HTTPException(500, "Could not stage upload due to an internal storage error.")
    finally:
        for upload_file in files:
            await upload_file.close()

    results = []
    for item in staged_items:
        try:
            submit(item["job_id"])
            status_value = "queued"
            submit_error = None
        except Exception as exc:
            # The durable queued job is retained; startup recovery can dispatch it.
            logger.exception("Could not dispatch queued job %s", item["job_id"])
            status_value = "queued_pending_worker"
            submit_error = str(exc)
        results.append({"job_id": item["job_id"], "filename": item["filename"],
                        "status": status_value, "size_bytes": item["size_bytes"],
                        **({"dispatch_error": submit_error} if submit_error else {})})
    return {"status": "accepted", "files": len(results), "total_bytes": total,
            "staging_seconds": round(time.perf_counter() - batch_started, 3),
            "message": "All files were staged durably and persisted as jobs. Job status reports processing progress.",
            "results": results}

@app.get("/jobs")
def jobs():
    return {"jobs": db.list_jobs(LOCAL_OWNER_ID)}

@app.get("/jobs/{job_id}")
def job_status(job_id: str):
    job = db.get_job(job_id, LOCAL_OWNER_ID)
    if not job: raise HTTPException(404, "Job not found.")
    return job

@app.post("/jobs/{job_id}/retry")
def retry_job(job_id: str):
    job = db.get_job(job_id, LOCAL_OWNER_ID)
    if not job: raise HTTPException(404, "Job not found.")
    if job["status"] != "failed": raise HTTPException(409, "Only failed jobs can be retried.")
    if not Path(job["staged_path"]).exists(): raise HTTPException(410, "Staged file is missing; upload it again.")
    # Atomic transition: two simultaneous retry clicks must not both queue the job.
    try:
        queued = db.requeue_failed_job(
            job_id,
            max_pending=settings.max_pending_jobs,
            max_pending_bytes=settings.max_pending_upload_mb * 1024 * 1024,
        )
    except RuntimeError as exc:
        raise HTTPException(429, str(exc)) from exc
    if not queued:
        raise HTTPException(409, "Only failed jobs with a non-deleting document can be retried.")
    try:
        submit(job_id)
    except Exception:
        # The job is already durably queued, so a dispatch failure must not
        # surface as a 500 that hides the successful requeue. Startup recovery
        # will dispatch the retained queued job.
        logger.exception("Could not dispatch retried job %s", job_id)
        return {"job_id": job_id, "status": "queued_pending_worker",
                "message": "Job is queued; the worker will pick it up on the next dispatch."}
    return {"job_id": job_id, "status": "queued"}


@app.post("/jobs/{job_id}/cancel")
def cancel_ingestion_job(job_id: str):
    """Cancel queued work immediately or request a safe cooperative worker stop."""
    state = cancel_job(job_id)
    if state is None:
        raise HTTPException(404, "Ingestion job not found.")
    if state in ("complete", "failed", "cancelled", "deleting", "delete_failed"):
        raise HTTPException(409, f"Job cannot be stopped in state '{state}'.")
    return {"job_id": job_id, "status": state,
            "worker_stopped": state == "cancelled",
            "message": "Worker has stopped; deletion is safe." if state == "cancelled" else
                       "Cancellation requested. Wait for the worker to acknowledge before deleting."}


def _delete_ingestion_response(job_id: str):
    try:
        document_preserved = delete_ingestion_job(job_id)
    except JobNotFoundError:
        raise HTTPException(404, "Ingestion job not found.")
    except JobConflictError as exc:
        raise HTTPException(409, str(exc))
    except JobDeletionError:
        logger.exception("Ingestion history deletion failed for job %s", job_id)
        raise HTTPException(500, "Ingestion history deletion failed due to a local storage error.")
    return {"job_id": job_id, "status": "deleted", "document_preserved": bool(document_preserved)}


@app.post("/jobs/{job_id}/delete")
@app.delete("/jobs/{job_id}/delete")
@app.delete("/jobs/{job_id}")
def delete_ingestion_endpoint(job_id: str):
    """Delete only the ingestion history entry; preserve the indexed document and chunks."""
    return _delete_ingestion_response(job_id)

@app.get("/documents")
def documents():
    return {"documents": list_docs(LOCAL_OWNER_ID)}

@app.delete("/documents/{document_id}")
def delete_document(document_id: str):
    doc = db.get_document(document_id)
    if not doc or doc.get("owner_id", LOCAL_OWNER_ID) != LOCAL_OWNER_ID:
        raise HTTPException(404, "Document not found.")
    try:
        if not remove(document_id):
            raise HTTPException(404, "Document not found.")
        return {"status": "deleted", "document_id": document_id}
    except HTTPException:
        raise
    except Exception as e:
        from app.services.documents import DocumentBusyError
        if isinstance(e, DocumentBusyError):
            raise HTTPException(409, str(e)) from e
        logger.exception("Document deletion failed for %s", document_id)
        raise HTTPException(500, "Deletion incomplete and recorded for recovery. Check server logs.") from e

@app.post("/admin/reconcile")
def admin_reconcile(purge_orphans: bool = False):
    try: return {"events": reconcile(purge_orphans=purge_orphans)}
    except Exception:
        logger.exception("Manual reconciliation failed")
        raise HTTPException(500, "Reconciliation failed due to an internal error.")

@app.get("/admin/recovery-events")
def get_recovery_events():
    return {"events": db.recovery_events()}


class OllamaTargetRequest(BaseModel):
    target: Literal["local", "remote"]
    remote_host: str | None = None
    local_host: str | None = None
    persist: bool = True


@app.get("/admin/ollama-target")
def get_ollama_target():
    info = get_ollama_target_info()
    info["status"] = status()
    return info


@app.post("/admin/ollama-target")
def set_ollama_target(req: OllamaTargetRequest):
    try:
        return switch_ollama_target(
            req.target,
            remote_host=req.remote_host,
            local_host=req.local_host,
            persist_env=req.persist,
        )
    except (ValueError, OllamaUnavailableError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

@app.get("/chat/sessions")
def list_chat_sessions(scope_fingerprint: str | None = None):
    sessions = db.list_chat_sessions(owner_id=LOCAL_OWNER_ID, scope_fingerprint=scope_fingerprint)
    return {"sessions": sessions}

@app.get("/chat/sessions/{session_id}")
def get_chat_session(session_id: str):
    session = db.get_chat_session(session_id, owner_id=LOCAL_OWNER_ID)
    if not session:
        raise HTTPException(404, "Chat session not found")
    return session

@app.delete("/chat/sessions/{session_id}")
def delete_chat_session(session_id: str):
    deleted = db.delete_chat_session(session_id, owner_id=LOCAL_OWNER_ID)
    return {"status": "deleted" if deleted else "not_found", "session_id": session_id}

def _persist_chat_session(req: ChatRequest, result: dict) -> None:
    if not req.session_id:
        return
    try:
        from app.core.document_scope import build_scope_fingerprint
        fingerprint = ""
        if req.history:
            for h in reversed(req.history):
                if h.scope_fingerprint:
                    fingerprint = h.scope_fingerprint
                    break
        if not fingerprint:
            docs = db.list_documents(LOCAL_OWNER_ID)
            versions = {d["document_id"]: str(d.get("content_hash") or d.get("updated_at") or "") for d in docs}
            if req.scope_mode == "general":
                target_ids = []
            elif req.scope_mode in ("selected", "compare"):
                target_ids = req.document_ids
            else:
                target_ids = [d["document_id"] for d in docs]
            fingerprint = build_scope_fingerprint(req.scope_mode, target_ids, versions)

        seed_history = [h.model_dump(exclude_none=True) for h in req.history] if req.history else []
        new_messages = [
            {
                "role": "user",
                "content": req.question,
                "scope_fingerprint": fingerprint,
            },
            {
                "role": "assistant",
                "content": result.get("answer") or result.get("clarification_question") or "",
                "status": result.get("status"),
                "answerability": result.get("answerability"),
                "clarification_question": result.get("clarification_question"),
                "sources": result.get("sources", []),
                "citations": result.get("citations", result.get("sources", [])),
                "comparison_markdown": result.get("comparison_markdown"),
                "claims": result.get("claims"),
                "source_mode": result.get("source_mode"),
                "document_only": result.get("document_only"),
                "confidence": result.get("confidence"),
                "response_mode": result.get("response_mode"),
                "response_seconds": result.get("response_seconds"),
                "memory_cleared": bool(result.get("memory_cleared")),
                "memory_notice": result.get("memory_notice"),
                "scope_fingerprint": fingerprint,
            },
        ]

        db.append_chat_session_messages(
            session_id=req.session_id,
            new_messages=new_messages,
            seed_history=seed_history,
            owner_id=LOCAL_OWNER_ID,
            scope_mode=req.scope_mode,
            scope_fingerprint=fingerprint,
            document_ids=req.document_ids,
            last_message=req.question[:100],
        )
    except Exception:
        logger.exception("Failed to persist chat session %s", req.session_id)


def _sse_event(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False, default=str)}\n\n"


@app.post("/chat")
def chat(req: ChatRequest):
    started = time.perf_counter()
    try:
        result = answer(
            req.question,
            owner_id=LOCAL_OWNER_ID,
            history=[item.model_dump(exclude_none=True) for item in req.history],
            scope_mode=req.scope_mode,
            document_ids=req.document_ids,
            response_mode=req.response_mode,
            max_tokens=req.max_tokens,
        )
    except OllamaUnavailableError as exc:
        logger.warning("Chat inference unavailable: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        logger.error("Chat pipeline runtime error: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    result["response_seconds"] = round(time.perf_counter()-started, 3)
    _persist_chat_session(req, result)
    return result


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    """Stream status updates, generated tokens, and the final verified JSON result over SSE."""
    from app.rag.chat import reset_stream_callbacks, set_stream_callbacks

    events: queue.Queue[tuple[str, dict] | None] = queue.Queue()
    started = time.perf_counter()

    def _worker():
        tokens = set_stream_callbacks(
            on_token=lambda delta: events.put(("token", {"delta": delta})),
            on_status=lambda stage: events.put(("status", {"stage": stage})),
        )
        try:
            events.put(("status", {"stage": "retrieving"}))
            result = answer(
                req.question,
                owner_id=LOCAL_OWNER_ID,
                history=[item.model_dump(exclude_none=True) for item in req.history],
                scope_mode=req.scope_mode,
                document_ids=req.document_ids,
                response_mode=req.response_mode,
                max_tokens=req.max_tokens,
            )
            result["response_seconds"] = round(time.perf_counter() - started, 3)
            _persist_chat_session(req, result)
            events.put(("done", result))
        except Exception as exc:
            logger.warning("Streaming chat failed: %s", exc)
            events.put(("error", {"detail": str(exc)}))
        finally:
            reset_stream_callbacks(tokens)
            events.put(None)

    threading.Thread(target=_worker, daemon=True).start()

    def _event_gen():
        while True:
            item = events.get()
            if item is None:
                break
            event_name, payload = item
            yield _sse_event(event_name, payload)

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
