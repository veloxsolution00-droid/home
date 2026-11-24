"""Lightweight ONNX Runtime text embedder (zero PyTorch dependency).

Loads a locally vendored INT8 ONNX embedding model (e.g. bge-small-en-v1.5-int8,
~35 MB, 384-d vectors) using `onnxruntime` and HuggingFace `tokenizers`.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

logger = logging.getLogger(__name__)

_session = None
_tokenizer = None
_loaded_path: str | None = None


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


def _load_onnx_embedder(model_dir: str | Path):
    global _session, _tokenizer, _loaded_path
    resolved = str(Path(model_dir).expanduser().resolve())
    if _session is not None and _tokenizer is not None and _loaded_path == resolved:
        return _session, _tokenizer
    try:
        import onnxruntime as ort
        from tokenizers import Tokenizer
    except Exception as exc:
        raise RuntimeError(
            "ONNX embedder requires 'onnxruntime' and 'tokenizers' packages. "
            "Install them via requirements-exe.txt."
        ) from exc

    onnx_file, tok_file = _resolve_model_files(resolved)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    _session = ort.InferenceSession(str(onnx_file), sess_options=opts, providers=["CPUExecutionProvider"])
    _tokenizer = Tokenizer.from_file(str(tok_file))
    _tokenizer.enable_truncation(max_length=512)
    _tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
    _loaded_path = resolved
    logger.info("ONNX embedder loaded offline: %s", onnx_file)
    return _session, _tokenizer


def embed_texts(
    texts: Sequence[str],
    model_dir: str | Path,
    batch_size: int = 32,
) -> list[list[float]]:
    """Compute L2-normalized dense embeddings for a sequence of texts."""
    if not texts:
        return []
    import numpy as np

    session, tokenizer = _load_onnx_embedder(model_dir)
    input_names = {inp.name for inp in session.get_inputs()}
    vectors: list[list[float]] = []

    for i in range(0, len(texts), max(1, int(batch_size))):
        batch = [str(t or "") for t in texts[i:i + batch_size]]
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
            # Mean pooling with attention mask (works cleanly for BGE/MiniLM ONNX exports)
            mask = attention_mask[:, :, None].astype(np.float32)
            summed = (token_embeddings * mask).sum(axis=1)
            counts = np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)
            pooled = summed / counts
        else:
            pooled = token_embeddings

        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        normalized = pooled / np.clip(norms, a_min=1e-12, a_max=None)
        vectors.extend(normalized.tolist())
    return vectors
