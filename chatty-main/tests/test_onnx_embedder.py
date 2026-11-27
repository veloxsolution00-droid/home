"""Dedicated unit and integration checks for ONNX embeddings, 384-d Chroma compatibility, diagnostics, and GGUF audit."""
from __future__ import annotations

import sqlite3
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import app.retrieval.onnx_embedder as onnx_embedder
import app.retrieval.store as store
from app.core.config import settings


@pytest.fixture(autouse=True)
def _reset_embedder():
    onnx_embedder.reset_embedder_state()
    yield
    onnx_embedder.reset_embedder_state()


def _install_fake_embed_runtime(monkeypatch, *, dim: int = 384, nan_values: bool = False, tensor_rank: int = 3):
    captured = {"batches": [], "init": None}

    class _FakeEnc:
        def __init__(self, n=6):
            self.ids = [101] + [200] * (n - 2) + [102]
            self.attention_mask = [1] * n
            self.type_ids = [0] * n

    class _FakeTok:
        @classmethod
        def from_file(cls, path):
            return cls()

        def enable_truncation(self, max_length=512):
            pass

        def token_to_id(self, tok):
            return 0 if tok == "[PAD]" else None

        def enable_padding(self, pad_id=0, pad_token="[PAD]"):
            pass

        def encode_batch(self, batch):
            captured["batches"].append(list(batch))
            return [_FakeEnc() for _ in batch]

    class _Inp:
        def __init__(self, name):
            self.name = name

    class _FakeSess:
        def __init__(self, path, sess_options=None, providers=None):
            captured["init"] = (path, providers)

        def get_inputs(self):
            return [_Inp("input_ids"), _Inp("attention_mask"), _Inp("token_type_ids")]

        def run(self, _out, feeds):
            n, seq = feeds["input_ids"].shape
            if tensor_rank == 1:
                return [np.ones((dim,), dtype=np.float32)]
            if tensor_rank == 2:
                arr = np.ones((n, dim), dtype=np.float32)
            else:
                arr = np.ones((n, seq, dim), dtype=np.float32)
                for idx in range(n):
                    arr[idx, 0, idx % dim] += 1.5
            if nan_values:
                arr[..., 0] = np.nan
            return [arr]

    fake_ort = types.SimpleNamespace(
        SessionOptions=lambda: types.SimpleNamespace(),
        GraphOptimizationLevel=types.SimpleNamespace(ORT_ENABLE_ALL=99),
        ExecutionMode=types.SimpleNamespace(ORT_SEQUENTIAL=0),
        InferenceSession=_FakeSess,
    )
    fake_tok = types.SimpleNamespace(Tokenizer=_FakeTok)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "tokenizers", fake_tok)
    return captured


def test_onnx_embedder_384d_batch_query_normalization_and_diagnostics(monkeypatch, tmp_path):
    mdir = tmp_path / "bge-small"
    mdir.mkdir()
    (mdir / "model_quantized.onnx").write_bytes(b"onnx")
    (mdir / "tokenizer.json").write_text("{}", encoding="utf-8")
    _install_fake_embed_runtime(monkeypatch, dim=384)

    assert onnx_embedder.embed_texts([], mdir) == []
    q_vec = onnx_embedder.embed_texts(["query text"], mdir)
    assert len(q_vec) == 1
    assert len(q_vec[0]) == onnx_embedder.EXPECTED_EMBEDDING_DIMENSION == 384
    assert np.linalg.norm(q_vec[0]) == pytest.approx(1.0, abs=1e-4)

    batch_vecs = onnx_embedder.embed_texts(["doc one", "doc two", "doc three"], mdir, batch_size=2)
    assert len(batch_vecs) == 3
    for v in batch_vecs:
        assert len(v) == 384
        assert np.linalg.norm(v) == pytest.approx(1.0, abs=1e-4)

    diag = onnx_embedder.get_diagnostics()
    assert diag["expected_dimension"] == 384
    assert diag["actual_dimension"] == 384
    assert diag["last_batch_size"] == 3
    assert diag["last_output_dimension"] == 384
    assert diag["throughput_texts_per_sec"] > 0.0
    assert diag["failure_count"] == 0
    assert "onnx_model_file_mb" in diag
    assert "process_rss_mb" in diag and "peak_process_rss_mb" in diag


def test_onnx_embedder_rejects_missing_files_wrong_dimensions_rank_and_nan(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match="does not exist"):
        onnx_embedder.embed_texts(["hi"], tmp_path / "missing")

    wrong_dim_dir = tmp_path / "wrong768"
    wrong_dim_dir.mkdir()
    (wrong_dim_dir / "model_quantized.onnx").write_bytes(b"onnx")
    (wrong_dim_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    _install_fake_embed_runtime(monkeypatch, dim=768)
    with pytest.raises(ValueError, match="expected 384.*768"):
        onnx_embedder.embed_texts(["hi"], wrong_dim_dir)
    assert onnx_embedder.get_diagnostics()["failure_count"] >= 1

    onnx_embedder.reset_embedder_state()
    _install_fake_embed_runtime(monkeypatch, dim=384, nan_values=True)
    with pytest.raises(ValueError, match="non-finite|NaN"):
        onnx_embedder.embed_texts(["hi"], wrong_dim_dir)

    onnx_embedder.reset_embedder_state()
    _install_fake_embed_runtime(monkeypatch, dim=384, tensor_rank=1)
    with pytest.raises(ValueError, match="rank"):
        onnx_embedder.embed_texts(["hi"], wrong_dim_dir)


def test_chromadb_dimension_compatibility_blocks_mismatch_without_recreating(monkeypatch, tmp_path):
    mdir = tmp_path / "bge384"
    mdir.mkdir()
    (mdir / "model_quantized.onnx").write_bytes(b"onnx")
    (mdir / "tokenizer.json").write_text("{}", encoding="utf-8")
    _install_fake_embed_runtime(monkeypatch, dim=384)

    chroma_dir = tmp_path / "chroma_db"
    chroma_dir.mkdir()
    sqlite_file = chroma_dir / "chroma.sqlite3"
    with sqlite3.connect(sqlite_file) as conn:
        conn.execute("CREATE TABLE collections (id TEXT, name TEXT, dimension INTEGER)")
        conn.execute("INSERT INTO collections VALUES ('id1', 'document_chunks', 384)")
        conn.commit()

    compat = onnx_embedder.verify_embedding_compatibility(mdir, chroma_dir, "document_chunks")
    assert compat["compatible"] is True
    assert compat["existing_collection_dimension"] == 384

    with sqlite3.connect(sqlite_file) as conn:
        conn.execute("UPDATE collections SET dimension = 768 WHERE name='document_chunks'")
        conn.commit()
    with pytest.raises(ValueError, match="expected=384.*existing_collection=768"):
        onnx_embedder.verify_embedding_compatibility(mdir, chroma_dir, "document_chunks")

    # Also verify store._validate_vector_dimensions_for_store stops mismatched inserts
    monkeypatch.setattr(store.settings, "chroma_path", chroma_dir)
    monkeypatch.setattr(store.settings, "collection_name", "document_chunks")
    with pytest.raises(ValueError, match="dimension mismatch"):
        store._validate_vector_dimensions_for_store([[0.1] * 384])


def test_onnx_embedder_offline_real_model_when_available():
    real_dir = Path(settings.embedding_model_path)
    if not (real_dir / "model_quantized.onnx").is_file():
        pytest.skip("Vendored INT8 ONNX embedder files not present in workspace")
    vecs = onnx_embedder.embed_texts(["test revenue sentence", "another sentence"], real_dir)
    assert len(vecs) == 2
    assert len(vecs[0]) == 384
    assert np.linalg.norm(vecs[0]) == pytest.approx(1.0, abs=1e-3)


def test_legacy_gguf_artifact_is_unused_and_blocked():
    repo_root = Path(__file__).resolve().parents[1]
    gguf_file = repo_root / "models" / "llm" / "qwen2.5-3b-instruct-q3_k_s.gguf"
    if gguf_file.exists():
        assert (repo_root / "models" / "llm" / "LEGACY_ARTIFACT.md").is_file()
    # Ensure no production code under app/ references .gguf or llama_cpp execution unconditionally
    for py_file in (repo_root / "app").rglob("*.py"):
        content = py_file.read_text(encoding="utf-8", errors="ignore")
        assert ".gguf" not in content.lower(), f"Unexpected GGUF reference in {py_file}"
