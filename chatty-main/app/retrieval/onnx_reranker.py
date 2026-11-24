"""Lightweight ONNX Runtime cross-encoder reranker (zero PyTorch dependency).

Loads a locally vendored INT8/FP16 ONNX BGE reranker (e.g. bge-reranker-base-int8)
with `onnxruntime` and HuggingFace `tokenizers`, keeping the standalone Windows
bundle well under 1.9 GB while running 3-4x faster on CPU than PyTorch FP32.
"""
from __future__ import annotations

import logging
import math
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
    if _session is not None and _tokenizer is not None and _loaded_path == resolved:
        return _session, _tokenizer
    try:
        import onnxruntime as ort
        from tokenizers import Tokenizer
    except Exception as exc:
        raise RuntimeError(
            "ONNX reranker requires 'onnxruntime' and 'tokenizers' packages. "
            "Install them via requirements-exe.txt."
        ) from exc

    onnx_file, tok_file = _resolve_model_files(resolved)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    _session = ort.InferenceSession(str(onnx_file), sess_options=opts, providers=["CPUExecutionProvider"])
    _tokenizer = Tokenizer.from_file(str(tok_file))
    _tokenizer.enable_truncation(max_length=256)
    _tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
    _loaded_path = resolved
    logger.info("ONNX reranker loaded offline: %s", onnx_file)
    return _session, _tokenizer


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

    session, tokenizer = _load_onnx_reranker(model_dir)
    input_names = {inp.name for inp in session.get_inputs()}
    scores: list[float] = []
    q = str(query or "")

    for i in range(0, len(texts), max(1, int(batch_size))):
        batch = [(q, str(t or "")) for t in texts[i:i + batch_size]]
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
        scores.extend(_sigmoid(float(val)) for val in batch_logits)
    return scores
