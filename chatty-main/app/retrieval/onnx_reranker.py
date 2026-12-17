"""Lightweight ONNX Runtime cross-encoder reranker (zero PyTorch dependency).

Loads a locally vendored INT8/FP16 ONNX BGE reranker (e.g. bge-reranker-base-int8)
with `onnxruntime` and HuggingFace `tokenizers`, keeping the standalone Windows
bundle well under 1.9 GB while running 3-4x faster on CPU than PyTorch FP32.
"""
from __future__ import annotations

import logging
import math
import os
import threading
import time
from pathlib import Path
from typing import Sequence

logger = logging.getLogger(__name__)

_session = None
_tokenizer = None
_loaded_path: str | None = None
_lock = threading.Lock()
_diagnostics = {
    "init_seconds": 0.0,
    "last_batch_latency_ms": 0.0,
    "last_batch_size": 0,
    "throughput_pairs_per_sec": 0.0,
    "failure_count": 0,
    "onnx_model_file_mb": None,
    "process_rss_mb": None,
    "peak_process_rss_mb": 0.0,
    "total_machine_memory_mb": None,
}


def get_diagnostics() -> dict:
    """Return thread-safe ONNX reranker telemetry cleanly distinguishing RSS from model size."""
    rss = total = None
    try:
        import psutil
        rss = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
        total = round(psutil.virtual_memory().total / (1024 * 1024), 2)
    except Exception:
        pass
    with _lock:
        snap = dict(_diagnostics)
        if rss is not None:
            snap["process_rss_mb"] = rss
            snap["peak_process_rss_mb"] = max(float(snap.get("peak_process_rss_mb") or 0.0), rss)
            _diagnostics["peak_process_rss_mb"] = snap["peak_process_rss_mb"]
        if total is not None:
            snap["total_machine_memory_mb"] = total
    return snap


def reset_reranker_state() -> None:
    global _session, _tokenizer, _loaded_path
    with _lock:
        _session = None
        _tokenizer = None
        _loaded_path = None


def _resolve_model_files(model_dir: str | Path) -> tuple[Path, Path]:
    base = Path(model_dir).expanduser().resolve()
    if not base.exists():
        raise RuntimeError(
            f"ONNX reranker directory does not exist: {base}. "
            "Vendor the INT8 ONNX bge-reranker-base model locally."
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
        raise RuntimeError(f"No .onnx model file found under {base}.")

    tok_candidates = [base / "tokenizer.json", base / "onnx" / "tokenizer.json"]
    tok_file = next((p for p in tok_candidates if p.exists()), None)
    if tok_file is None:
        raise RuntimeError(f"No tokenizer.json found under {base}.")
    return onnx_file, tok_file


def _load_onnx_reranker(model_dir: str | Path):
    global _session, _tokenizer, _loaded_path
    resolved = str(Path(model_dir).expanduser().resolve())
    with _lock:
        if _session is not None and _tokenizer is not None and _loaded_path == resolved:
            return _session, _tokenizer
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
            from app.core.config import settings
        except Exception as exc:
            raise RuntimeError(
                "ONNX reranker requires 'onnxruntime' and 'tokenizers' packages. "
                "Install them via requirements-exe.txt."
            ) from exc

        t_init0 = time.perf_counter()
        onnx_file, tok_file = _resolve_model_files(resolved)
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        cpu_cap = max(2, int(os.cpu_count() or 4))
        opts.intra_op_num_threads = max(1, min(int(getattr(settings, "onnx_threads", 3) or 3), cpu_cap))
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session = ort.InferenceSession(str(onnx_file), sess_options=opts, providers=["CPUExecutionProvider"])
        tokenizer = Tokenizer.from_file(str(tok_file))
        tokenizer.enable_truncation(
            max_length=max(128, int(getattr(settings, "reranker_max_length", 384) or 384))
        )
        # XLM-RoBERTa models (e.g. bge-reranker-base) use '<pad>' (ID 1), whereas ID 0 is '<s>' (BOS).
        xlmr_pad = tokenizer.token_to_id("<pad>")
        bert_pad = tokenizer.token_to_id("[PAD]")
        if xlmr_pad is not None:
            tokenizer.enable_padding(pad_id=xlmr_pad, pad_token="<pad>")
        elif bert_pad is not None:
            tokenizer.enable_padding(pad_id=bert_pad, pad_token="[PAD]")
        else:
            tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        _session = session
        _tokenizer = tokenizer
        _loaded_path = resolved
        _diagnostics["init_seconds"] = round(time.perf_counter() - t_init0, 4)
        _diagnostics["onnx_model_file_mb"] = round(onnx_file.stat().st_size / (1024 * 1024), 2) if onnx_file.exists() else None
        logger.info("ONNX reranker loaded offline (%d threads): %s", opts.intra_op_num_threads, onnx_file)
        return _session, _tokenizer


def verify_readiness(model_dir: str | Path, *, initialize: bool = True) -> dict:
    """Verify ONNX + tokenizer files exist and optionally initialize the reranker session."""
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
            raise RuntimeError("ONNX reranker model directory is not configured.")
        onnx_file, tok_file = _resolve_model_files(model_dir)
        if onnx_file.stat().st_size <= 0 or tok_file.stat().st_size <= 0:
            raise RuntimeError(f"Empty ONNX or tokenizer file under {model_dir}.")
        out["onnx_file"] = str(onnx_file)
        out["tokenizer_file"] = str(tok_file)
        out["files_verified"] = True
        if initialize:
            _load_onnx_reranker(model_dir)
            out["initialized"] = True
        out["ready"] = bool(out["files_verified"] and (out["initialized"] if initialize else True))
    except Exception as exc:
        out["error"] = str(exc)
    return out


def _sigmoid(value: float) -> float:
    try:
        return 1.0 / (1.0 + math.exp(-float(value)))
    except OverflowError:
        return 0.0 if value < 0 else 1.0


def score_pairs(
    query: str,
    texts: Sequence[str],
    model_dir: str | Path,
    batch_size: int = 8,
) -> list[float]:
    """Score (query, text) pairs and return 0..1 relevance probabilities."""
    if not texts:
        return []
    import numpy as np

    t0 = time.perf_counter()
    try:
        session, tokenizer = _load_onnx_reranker(model_dir)
        input_names = {inp.name for inp in session.get_inputs()}
        scores: list[float] = []
        q = str(query or "")

        batch_size_val = max(1, int(batch_size))
        indexed_texts = [(idx, str(t or "")) for idx, t in enumerate(texts)]
        # Sort by text length before batching to minimize padding overhead on CPU.
        if len(indexed_texts) > batch_size_val:
            indexed_texts.sort(key=lambda item: len(item[1]))
        ordered_scores: list[float] = [0.0] * len(texts)

        for i in range(0, len(indexed_texts), batch_size_val):
            slice_items = indexed_texts[i:i + batch_size_val]
            batch = [(q, txt) for _, txt in slice_items]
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
            logits = np.asarray(outputs[0])
            if logits.ndim == 2 and logits.shape[1] >= 1:
                batch_logits = logits[:, 0].tolist()
            else:
                batch_logits = logits.reshape(-1).tolist()
            for (orig_idx, _), val in zip(slice_items, batch_logits):
                ordered_scores[orig_idx] = _sigmoid(float(val))
        scores = ordered_scores
    except Exception:
        with _lock:
            _diagnostics["failure_count"] += 1
        raise
    elapsed = max(1e-6, time.perf_counter() - t0)
    with _lock:
        _diagnostics["last_batch_latency_ms"] = round(elapsed * 1000.0, 2)
        _diagnostics["last_batch_size"] = len(texts)
        _diagnostics["throughput_pairs_per_sec"] = round(len(texts) / elapsed, 2)
    return scores
