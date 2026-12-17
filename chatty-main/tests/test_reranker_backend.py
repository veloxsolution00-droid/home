"""Tests for the active ONNX BGE reranker (app/retrieval/onnx_reranker.py) and reranker pipeline seam."""
from __future__ import annotations

import builtins
from pathlib import Path
import types

import numpy as np
import pytest

import app.retrieval.onnx_reranker as onnx_reranker
import app.retrieval.reranker as reranker
from app.core.config import settings


def _chunk(text, chunk_id="c1", similarity=0.6, **meta_extra):
    meta = {"document_id": "d1", "filename": "book.pdf", "source_location": "Page 3"}
    meta.update(meta_extra)
    return {
        "id": chunk_id,
        "text": text,
        "metadata": meta,
        "similarity": similarity,
        "semantic_similarity": similarity,
        "lexical_similarity": 0.5,
    }


@pytest.fixture(autouse=True)
def _reset_rerankers(monkeypatch):
    onnx_reranker.reset_reranker_state()
    monkeypatch.setattr(reranker, "_bge_encoder", None)
    yield
    onnx_reranker.reset_reranker_state()


def _install_fake_onnx_runtime(monkeypatch, *, logits_fn=None, has_xlmr_pad=True):
    captured = {"encoded": [], "feeds": [], "init_args": None}

    class _FakeEncoding:
        def __init__(self, ids, mask):
            self.ids = ids
            self.attention_mask = mask
            self.type_ids = [0] * len(ids)

    class _FakeTokenizer:
        def __init__(self):
            self.truncation = None
            self.padding = None

        @classmethod
        def from_file(cls, path):
            captured["tok_path"] = path
            return cls()

        def enable_truncation(self, max_length=384):
            self.truncation = max_length

        def token_to_id(self, tok):
            if has_xlmr_pad and tok == "<pad>":
                return 1
            if tok == "[PAD]":
                return 0
            return None

        def enable_padding(self, pad_id=1, pad_token="<pad>"):
            self.padding = (pad_id, pad_token)

        def encode_batch(self, pairs):
            captured["encoded"].append(list(pairs))
            pad_id = (self.padding or (1,))[0]
            lengths = [min(384, max(4, len((q + " " + t).split()))) for q, t in pairs]
            max_len = max(lengths, default=4)
            out = []
            for length in lengths:
                ids = [2] * length + [pad_id] * (max_len - length)
                mask = [1] * length + [0] * (max_len - length)
                out.append(_FakeEncoding(ids, mask))
            return out

    class _FakeInput:
        def __init__(self, name):
            self.name = name

    class _FakeSession:
        def __init__(self, onnx_path, sess_options=None, providers=None):
            captured["init_args"] = (onnx_path, sess_options, providers)

        def get_inputs(self):
            return [_FakeInput("input_ids"), _FakeInput("attention_mask")]

        def run(self, _outputs, feeds):
            captured["feeds"].append(feeds)
            batch_n = feeds["input_ids"].shape[0]
            if logits_fn is not None:
                vals = logits_fn(captured["encoded"][-1])
                return [np.array(vals, dtype=np.float32).reshape(batch_n, 1)]
            return [np.linspace(-1.0, 2.0, batch_n, dtype=np.float32).reshape(batch_n, 1)]

    fake_ort = types.SimpleNamespace(
        SessionOptions=lambda: types.SimpleNamespace(),
        GraphOptimizationLevel=types.SimpleNamespace(ORT_ENABLE_ALL=99),
        ExecutionMode=types.SimpleNamespace(ORT_SEQUENTIAL=0),
        InferenceSession=_FakeSession,
    )
    fake_tok_mod = types.SimpleNamespace(Tokenizer=_FakeTokenizer)

    import sys
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "tokenizers", fake_tok_mod)
    return captured


def test_onnx_reranker_loads_xlmr_tokenizer_scores_and_orders_pairs(monkeypatch, tmp_path):
    model_dir = tmp_path / "bge-reranker-base-int8"
    model_dir.mkdir()
    (model_dir / "model_quantized.onnx").write_bytes(b"fake-onnx")
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    captured = _install_fake_onnx_runtime(
        monkeypatch,
        logits_fn=lambda pairs: [3.0 if "revenue" in t else -2.5 for _q, t in pairs],
        has_xlmr_pad=True,
    )
    scores = onnx_reranker.score_pairs(
        "what is the revenue?",
        ["irrelevant footnote", "total annual revenue was 100 million"],
        model_dir=model_dir,
    )
    assert len(scores) == 2
    assert 0.0 <= scores[0] < 0.2
    assert 0.8 < scores[1] <= 1.0
    assert captured["init_args"][2] == ["CPUExecutionProvider"]
    assert onnx_reranker.get_diagnostics()["last_batch_size"] == 2
    assert onnx_reranker.get_diagnostics()["throughput_pairs_per_sec"] > 0.0


def test_onnx_reranker_handles_empty_and_long_inputs(monkeypatch, tmp_path):
    model_dir = tmp_path / "reranker"
    model_dir.mkdir()
    (model_dir / "model_quantized.onnx").write_bytes(b"fake-onnx")
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    captured = _install_fake_onnx_runtime(monkeypatch)

    assert onnx_reranker.score_pairs("q", [], model_dir=model_dir) == []
    long_text = "word " * 1200
    scores = onnx_reranker.score_pairs("q", [long_text], model_dir=model_dir)
    assert len(scores) == 1
    assert captured["feeds"][0]["input_ids"].shape == (1, 384)


def test_onnx_reranker_missing_model_files_raise(tmp_path):
    missing_dir = tmp_path / "missing_reranker"
    with pytest.raises(RuntimeError, match="does not exist"):
        onnx_reranker.score_pairs("q", ["a"], model_dir=missing_dir)

    empty_dir = tmp_path / "empty_reranker"
    empty_dir.mkdir()
    with pytest.raises(RuntimeError, match="No .onnx model file"):
        onnx_reranker.score_pairs("q", ["a"], model_dir=empty_dir)

    no_tok = tmp_path / "no_tok"
    no_tok.mkdir()
    (no_tok / "model_quantized.onnx").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="No tokenizer.json"):
        onnx_reranker.score_pairs("q", ["a"], model_dir=no_tok)


def test_onnx_reranker_offline_execution_with_real_model_when_available():
    real_dir = Path(settings.reranker_model_path)
    if not (real_dir / "model_quantized.onnx").is_file():
        pytest.skip("Vendored INT8 ONNX reranker files not present in workspace")
    scores = onnx_reranker.score_pairs(
        "What is the total annual revenue?",
        [
            "The company generated $179 million in total annual revenue.",
            "Recipes for baking chocolate cake.",
        ],
        model_dir=real_dir,
    )
    assert len(scores) == 2
    assert scores[0] > scores[1]
    diag = onnx_reranker.get_diagnostics()
    assert diag["onnx_model_file_mb"] and diag["onnx_model_file_mb"] > 10
    assert diag["last_batch_latency_ms"] >= 0.0


def test_reranker_pipeline_blending_metadata_boost_and_mismatch_guard(monkeypatch):
    monkeypatch.setattr(settings, "reranker_bge_weight", 1.0)
    monkeypatch.setattr(
        reranker, "_bge_pair_scores",
        lambda query, ranked: [0.05 if "money" in h["text"] else 0.95 for h in ranked],
    )
    ranked = reranker.rerank("what is the total revenue", [
        _chunk("Nothing about money here.", chunk_id="no"),
        _chunk("The total revenue is 100.", chunk_id="yes"),
    ])
    assert ranked[0]["id"] == "yes"
    assert ranked[0]["bge_score"] > ranked[1]["bge_score"]
    assert "query_term_coverage" in ranked[0]
    assert "list_answer_cue" in ranked[0]

    monkeypatch.setattr(reranker, "_bge_pair_scores", lambda query, ranked: [0.5])
    with pytest.raises(RuntimeError, match="scores for"):
        reranker.rerank("q", [_chunk("a"), _chunk("b", chunk_id="c2")])


def test_onnx_readiness_verifies_files_initialization_and_reports_separately(monkeypatch, tmp_path):
    import types
    import app.main as main
    from app.retrieval import onnx_embedder, onnx_reranker

    # An existing empty directory must NOT count as ready
    empty_emb = tmp_path / "empty_emb"
    empty_emb.mkdir()
    emb_res = onnx_embedder.verify_readiness(empty_emb, initialize=True)
    assert emb_res["ready"] is False
    assert emb_res["files_verified"] is False
    assert emb_res["initialized"] is False

    empty_rerank = tmp_path / "empty_rerank"
    empty_rerank.mkdir()
    (empty_rerank / "model_quantized.onnx").write_bytes(b"fake")  # missing tokenizer.json
    rr_res = onnx_reranker.verify_readiness(empty_rerank, initialize=True)
    assert rr_res["ready"] is False
    assert rr_res["files_verified"] is False
    assert rr_res["initialized"] is False

    # /health reports embedding and reranking readiness separately
    monkeypatch.setattr(main, "list_docs", lambda: [])
    monkeypatch.setattr(main, "collection", lambda: types.SimpleNamespace(count=lambda: 0))
    monkeypatch.setattr(main, "cache_stats", lambda: {"enabled": False, "entries": 0})
    monkeypatch.setattr(main, "status", lambda: {
        "available": True,
        "generation_model_available": True,
        "embedding_model_available": True,
        "embedding": {"ready": True, "files_verified": True, "initialized": True, "onnx_file": "emb.onnx", "tokenizer_file": "tok.json", "error": None},
    })
    monkeypatch.setattr(main.settings, "reranker_backend", "onnx")
    monkeypatch.setattr(main.settings, "reranker_model_path", str(empty_rerank))
    payload = main.health()
    assert payload["embedding"]["ready"] is True
    assert payload["embedding"]["files_verified"] is True
    assert payload["embedding"]["initialized"] is True
    assert payload["reranking"]["ready"] is False
    assert payload["reranking"]["files_verified"] is False
    assert payload["reranking"]["initialized"] is False
    assert payload["status"] == "degraded"
