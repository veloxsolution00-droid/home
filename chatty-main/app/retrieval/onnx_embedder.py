"""Lightweight ONNX Runtime text embedder (zero PyTorch dependency).

Loads a locally vendored INT8 ONNX embedding model (e.g. bge-small-en-v1.5-int8,
~35 MB, 384-d vectors) using `onnxruntime` and HuggingFace `tokenizers`.
"""
from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Sequence

logger = logging.getLogger(__name__)

EXPECTED_EMBEDDING_DIMENSION = 384

_session = None
_tokenizer = None
_loaded_path: str | None = None
_loaded_onnx_file: Path | None = None
_lock = threading.Lock()

_diagnostics = {
    "expected_dimension": EXPECTED_EMBEDDING_DIMENSION,
    "actual_dimension": None,
    "init_seconds": 0.0,
    "last_query_latency_ms": 0.0,
    "last_batch_latency_ms": 0.0,
    "last_batch_size": 0,
    "throughput_texts_per_sec": 0.0,
    "failure_count": 0,
    "onnx_model_file_mb": None,
    "process_rss_mb": None,
    "peak_process_rss_mb": 0.0,
    "total_machine_memory_mb": None,
}


def _sample_memory_mb(*, include_peak: bool = True) -> tuple[float | None, float | None]:
    try:
        import psutil
        proc = psutil.Process(os.getpid())
        rss = round(proc.memory_info().rss / (1024 * 1024), 2)
        total = round(psutil.virtual_memory().total / (1024 * 1024), 2) if include_peak else None
        return rss, total
    except Exception:
        return None, None


def get_diagnostics() -> dict:
    """Return thread-safe runtime telemetry, clearly distinguishing process RSS from model size."""
    rss, total = _sample_memory_mb(include_peak=True)
    with _lock:
        snap = dict(_diagnostics)
        if rss is not None:
            snap["process_rss_mb"] = rss
            if rss > float(snap.get("peak_process_rss_mb") or 0.0):
                snap["peak_process_rss_mb"] = rss
                _diagnostics["peak_process_rss_mb"] = rss
        if total is not None:
            snap["total_machine_memory_mb"] = total
            _diagnostics["total_machine_memory_mb"] = total
    return snap


def reset_embedder_state() -> None:
    """Reset cached ONNX session cleanly (primarily for unit tests)."""
    global _session, _tokenizer, _loaded_path, _loaded_onnx_file
    with _lock:
        _session = None
        _tokenizer = None
        _loaded_path = None
        _loaded_onnx_file = None


def _resolve_model_files(model_dir: str | Path) -> tuple[Path, Path]:
    base = Path(model_dir).expanduser().resolve()
    if not base.exists():
        raise RuntimeError(
            f"ONNX embedding directory does not exist: {base}. "
            "Vendor the INT8 ONNX bge-small-en-v1.5 model locally."
        )
    onnx_candidates = [
        base / "model_quantized.onnx",
        base / "onnx" / "model_quantized.onnx",
        base / "model.onnx",
        base / "onnx" / "model.onnx",
    ]
    onnx_file = next((p for p in onnx_candidates if p.exists()), None)
    if onnx_file is None:
        any_onnx = sorted(base.rglob("*.onnx"))
        onnx_file = any_onnx[0] if any_onnx else None
    if onnx_file is None:
        raise RuntimeError(f"No .onnx embedding file found under {base}.")

    tok_candidates = [base / "tokenizer.json", base / "onnx" / "tokenizer.json"]
    tok_file = next((p for p in tok_candidates if p.exists()), None)
    if tok_file is None:
        raise RuntimeError(f"No tokenizer.json found under {base}.")
    return onnx_file, tok_file


def verify_readiness(model_dir: str | Path, *, initialize: bool = True) -> dict:
    """Verify ONNX + tokenizer files exist and optionally initialize the embedder session."""
    out = {
        "ready": False,
        "files_verified": False,
        "initialized": False,
        "onnx_file": None,
        "tokenizer_file": None,
        "error": None,
    }
    try:
        if not str(model_dir or "").strip():
            raise RuntimeError("ONNX embedding model directory is not configured.")
        onnx_file, tok_file = _resolve_model_files(model_dir)
        if onnx_file.stat().st_size <= 0 or tok_file.stat().st_size <= 0:
            raise RuntimeError(f"Empty ONNX or tokenizer file under {model_dir}.")
        out["onnx_file"] = str(onnx_file)
        out["tokenizer_file"] = str(tok_file)
        out["files_verified"] = True
        if initialize:
            _load_onnx_embedder(model_dir)
            out["initialized"] = True
        out["ready"] = bool(out["files_verified"] and (out["initialized"] if initialize else True))
    except Exception as exc:
        out["error"] = str(exc)
    return out


def _validate_pooled_array(arr, *, expected_dim: int = EXPECTED_EMBEDDING_DIMENSION, require_normalized: bool = True) -> None:
    import numpy as np

    if arr.ndim != 2:
        raise ValueError(
            f"ONNX embedder output must have rank 2 [batch, dim]; got rank {arr.ndim} shape={arr.shape}."
        )
    actual_dim = int(arr.shape[1]) if arr.shape[1:] else 0
    if actual_dim != expected_dim:
        raise ValueError(
            f"Embedding dimension mismatch: expected {expected_dim} dimensions to match ChromaDB, "
            f"but model produced {actual_dim} dimensions. "
            "Restore a compatible 384-d BGE-small INT8 ONNX model or run a controlled non-destructive migration."
        )
    if not np.isfinite(arr).all():
        raise ValueError("ONNX embedder produced non-finite values (NaN or Inf).")
    if require_normalized and arr.shape[0] > 0:
        norms = np.linalg.norm(arr, axis=1)
        if not np.all((norms >= 0.95) & (norms <= 1.05)):
            raise ValueError(
                f"ONNX embedder normalization check failed: expected unit L2 norms near 1.0, got {norms.tolist()}."
            )


def _run_batch_encode(session, tokenizer, batch: list[str], model_dir: str | Path, *, expected_dim: int = EXPECTED_EMBEDDING_DIMENSION):
    import numpy as np

    input_names = {inp.name for inp in session.get_inputs()}
    with _lock:
        encodings = tokenizer.encode_batch(batch)
    input_ids = np.array([enc.ids for enc in encodings], dtype=np.int64)
    attention_mask = np.array([enc.attention_mask for enc in encodings], dtype=np.int64)
    feeds = {}
    if "input_ids" in input_names:
        feeds["input_ids"] = input_ids
    if "attention_mask" in input_names:
        feeds["attention_mask"] = attention_mask
    if "token_type_ids" in input_names:
        feeds["token_type_ids"] = np.array([enc.type_ids for enc in encodings], dtype=np.int64)

    outputs = session.run(None, feeds)
    token_embeddings = np.asarray(outputs[0], dtype=np.float32)
    if token_embeddings.ndim == 3:
        model_str = str(model_dir).lower()
        if "minilm" in model_str:
            mask = attention_mask[:, :, None].astype(np.float32)
            summed = (token_embeddings * mask).sum(axis=1)
            counts = np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)
            pooled = summed / counts
        else:
            pooled = token_embeddings[:, 0, :]
    elif token_embeddings.ndim == 2:
        pooled = token_embeddings
    else:
        raise ValueError(
            f"Unexpected ONNX output tensor rank {token_embeddings.ndim} shape={token_embeddings.shape}."
        )

    norms = np.linalg.norm(pooled, axis=1, keepdims=True)
    normalized = pooled / np.clip(norms, a_min=1e-12, a_max=None)
    _validate_pooled_array(normalized, expected_dim=expected_dim, require_normalized=True)
    return normalized


def _load_onnx_embedder(model_dir: str | Path):
    global _session, _tokenizer, _loaded_path, _loaded_onnx_file
    resolved = str(Path(model_dir).expanduser().resolve())
    with _lock:
        if _session is not None and _tokenizer is not None and _loaded_path == resolved:
            return _session, _tokenizer
    t_init0 = time.perf_counter()
    try:
        import onnxruntime as ort
        from tokenizers import Tokenizer
        from app.core.config import settings
    except Exception as exc:
        with _lock:
            _diagnostics["failure_count"] += 1
        raise RuntimeError(
            "ONNX embedder requires 'onnxruntime' and 'tokenizers' packages. "
            "Install them via requirements-exe.txt."
        ) from exc

    try:
        onnx_file, tok_file = _resolve_model_files(resolved)
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        cpu_cap = max(2, int(os.cpu_count() or 4))
        opts.intra_op_num_threads = max(1, min(int(getattr(settings, "onnx_threads", 3) or 3), cpu_cap))
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session = ort.InferenceSession(str(onnx_file), sess_options=opts, providers=["CPUExecutionProvider"])
        tokenizer = Tokenizer.from_file(str(tok_file))
        tokenizer.enable_truncation(max_length=512)
        pad_id = tokenizer.token_to_id("<pad>")
        if pad_id is not None:
            tokenizer.enable_padding(pad_id=pad_id, pad_token="<pad>")
        else:
            bert_pad = tokenizer.token_to_id("[PAD]")
            tokenizer.enable_padding(pad_id=0 if bert_pad is None else bert_pad, pad_token="[PAD]")
    except Exception:
        with _lock:
            _diagnostics["failure_count"] += 1
        raise

    # Representative probe embedding at initialization to enforce 384-d contract immediately.
    try:
        probe = _run_batch_encode(session, tokenizer, ["dimension validation probe"], resolved)
    except Exception:
        with _lock:
            _diagnostics["failure_count"] += 1
        raise

    init_sec = round(time.perf_counter() - t_init0, 4)
    model_file_mb = round(onnx_file.stat().st_size / (1024 * 1024), 2) if onnx_file.exists() else None
    rss, total = _sample_memory_mb(include_peak=True)

    with _lock:
        _session = session
        _tokenizer = tokenizer
        _loaded_path = resolved
        _loaded_onnx_file = onnx_file
        _diagnostics["init_seconds"] = init_sec
        _diagnostics["actual_dimension"] = int(probe.shape[1])
        _diagnostics["onnx_model_file_mb"] = model_file_mb
        if rss is not None:
            _diagnostics["process_rss_mb"] = rss
            _diagnostics["peak_process_rss_mb"] = max(float(_diagnostics.get("peak_process_rss_mb") or 0.0), rss)
        if total is not None:
            _diagnostics["total_machine_memory_mb"] = total
    logger.info(
        "ONNX embedder initialized offline (%d threads, dim=%d, %.2fs): %s",
        opts.intra_op_num_threads, int(probe.shape[1]), init_sec, onnx_file,
    )
    return session, tokenizer


def inspect_chroma_collection_dimension(chroma_path: str | Path, collection_name: str = "document_chunks") -> int | None:
    """Read existing ChromaDB collection embedding dimension non-destructively from SQLite."""
    db_file = Path(chroma_path) / "chroma.sqlite3"
    if not db_file.is_file():
        return None
    conn = sqlite3.connect(str(db_file))
    try:
        row = conn.execute(
            "SELECT dimension FROM collections WHERE name=? LIMIT 1",
            (collection_name,),
        ).fetchone()
        if row and row[0] is not None:
            return int(row[0])
        return None
    finally:
        conn.close()


def verify_embedding_compatibility(
    model_dir: str | Path,
    chroma_path: str | Path,
    collection_name: str = "document_chunks",
) -> dict:
    """Verify ONNX model output dimension matches EXPECTED_EMBEDDING_DIMENSION and existing ChromaDB."""
    session, tokenizer = _load_onnx_embedder(model_dir)
    actual_dim = _diagnostics.get("actual_dimension")
    if actual_dim is None:
        probe = _run_batch_encode(session, tokenizer, ["compatibility check"], model_dir)
        actual_dim = int(probe.shape[1])
    existing_dim = inspect_chroma_collection_dimension(chroma_path, collection_name=collection_name)
    if existing_dim is not None and existing_dim != actual_dim:
        raise ValueError(
            f"Incompatible embedding dimensions for collection '{collection_name}': "
            f"expected={EXPECTED_EMBEDDING_DIMENSION}, actual_model={actual_dim}, "
            f"existing_collection={existing_dim}. "
            "Do not recreate the collection automatically; switch back to a 384-d BGE model or back up and migrate."
        )
    if actual_dim != EXPECTED_EMBEDDING_DIMENSION:
        raise ValueError(
            f"Incompatible embedding model dimension: expected={EXPECTED_EMBEDDING_DIMENSION}, "
            f"actual_model={actual_dim}, existing_collection={existing_dim}."
        )
    return {
        "compatible": True,
        "expected_dimension": EXPECTED_EMBEDDING_DIMENSION,
        "actual_model_dimension": actual_dim,
        "existing_collection_dimension": existing_dim,
    }


def embed_texts(
    texts: Sequence[str],
    model_dir: str | Path,
    batch_size: int = 32,
) -> list[list[float]]:
    """Compute L2-normalized 384-d dense embeddings for a sequence of texts."""
    if not texts:
        return []

    t_start = time.perf_counter()
    try:
        session, tokenizer = _load_onnx_embedder(model_dir)
        vectors: list[list[float]] = []
        step = max(1, int(batch_size))
        for i in range(0, len(texts), step):
            batch = [str(t or "") for t in texts[i:i + step]]
            normalized = _run_batch_encode(session, tokenizer, batch, model_dir)
            vectors.extend(normalized.tolist())
    except Exception:
        with _lock:
            _diagnostics["failure_count"] += 1
        raise

    elapsed_s = max(1e-6, time.perf_counter() - t_start)
    latency_ms = round(elapsed_s * 1000.0, 2)
    with _lock:
        _diagnostics["last_batch_latency_ms"] = latency_ms
        _diagnostics["last_batch_size"] = len(texts)
        _diagnostics["last_output_dimension"] = len(vectors[0]) if vectors else EXPECTED_EMBEDDING_DIMENSION
        _diagnostics["throughput_texts_per_sec"] = round(len(texts) / elapsed_s, 2)
        if len(texts) == 1:
            _diagnostics["last_query_latency_ms"] = latency_ms
    return vectors
