"""Regression tests for bounded Ollama inference queue waits."""
import pytest


class _StubSemaphore:
    def __init__(self, acquired):
        self.acquired = acquired
        self.acquire_timeout = None
        self.release_count = 0

    def acquire(self, timeout=None):
        self.acquire_timeout = timeout
        return self.acquired

    def release(self):
        self.release_count += 1


def test_generation_fails_fast_when_inference_queue_is_busy(monkeypatch):
    import app.retrieval.ollama as ollama

    slot = _StubSemaphore(acquired=False)
    monkeypatch.setattr(ollama, "_MODEL_SLOT", slot)
    monkeypatch.setattr(ollama.settings, "inference_queue_timeout_seconds", 0.25)

    with pytest.raises(ollama.OllamaUnavailableError, match="inference queue"):
        ollama.generate("test prompt")

    assert slot.acquire_timeout == 0.25
    assert slot.release_count == 0


def test_embedding_fails_fast_when_inference_queue_is_busy(monkeypatch):
    import app.retrieval.ollama as ollama

    slot = _StubSemaphore(acquired=False)
    # In-process ONNX embedding uses its own slot; busy it the same way.
    monkeypatch.setattr(ollama, "_ONNX_SLOT", slot)
    monkeypatch.setattr(ollama.settings, "embedding_backend", "onnx")
    monkeypatch.setattr(ollama.settings, "inference_queue_timeout_seconds", 0.5)

    with pytest.raises(ollama.OllamaUnavailableError, match="inference queue"):
        ollama.embed(["test text"])

    assert slot.acquire_timeout == 0.5
    assert slot.release_count == 0


def test_onnx_embedding_is_not_blocked_by_a_running_generation(monkeypatch):
    """An upload must not wait behind an Ollama generation (e.g. the cold model load)."""
    import sys, types
    import app.retrieval.ollama as ollama

    busy_ollama = _StubSemaphore(acquired=False)
    free_onnx = _StubSemaphore(acquired=True)
    monkeypatch.setattr(ollama, "_MODEL_SLOT", busy_ollama)
    monkeypatch.setattr(ollama, "_ONNX_SLOT", free_onnx)
    monkeypatch.setattr(ollama.settings, "embedding_backend", "onnx")
    monkeypatch.setattr(ollama.settings, "onnx_shares_ollama_slot", False)
    fake = types.ModuleType("app.retrieval.onnx_embedder")
    fake.embed_texts = lambda texts, **_k: [[0.1, 0.2] for _ in texts]
    monkeypatch.setitem(sys.modules, "app.retrieval.onnx_embedder", fake)

    assert ollama.embed(["a", "b"]) == [[0.1, 0.2], [0.1, 0.2]]
    assert busy_ollama.acquire_timeout is None  # never waited on the Ollama slot
    assert free_onnx.release_count == 1


def test_onnx_can_share_the_ollama_slot_on_low_memory_hosts(monkeypatch):
    import app.retrieval.ollama as ollama

    busy_ollama = _StubSemaphore(acquired=False)
    monkeypatch.setattr(ollama, "_MODEL_SLOT", busy_ollama)
    monkeypatch.setattr(ollama.settings, "embedding_backend", "onnx")
    monkeypatch.setattr(ollama.settings, "onnx_shares_ollama_slot", True)
    monkeypatch.setattr(ollama.settings, "inference_queue_timeout_seconds", 0.1)

    with pytest.raises(ollama.OllamaUnavailableError, match="inference queue"):
        ollama.embed(["test text"])


def test_generation_releases_inference_slot_after_request_error(monkeypatch):
    import app.retrieval.ollama as ollama

    slot = _StubSemaphore(acquired=True)
    monkeypatch.setattr(ollama, "_MODEL_SLOT", slot)
    monkeypatch.setattr(
        ollama, "_request_model",
        lambda *args, **kwargs: (_ for _ in ()).throw(ollama.OllamaUnavailableError("offline")),
    )

    with pytest.raises(ollama.OllamaUnavailableError, match="offline"):
        ollama.generate("test prompt")

    assert slot.acquire_timeout == ollama.settings.inference_queue_timeout_seconds
    assert slot.release_count == 1


def test_embedding_rejects_non_finite_vector_values(monkeypatch):
    import types
    import app.retrieval.ollama as ollama

    slot = _StubSemaphore(acquired=True)
    monkeypatch.setattr(ollama, "_MODEL_SLOT", slot)
    monkeypatch.setattr(ollama.settings, "embedding_backend", "ollama")
    response = types.SimpleNamespace(
        status_code=200,
        raise_for_status=lambda: None,
        json=lambda: {"embeddings": [[1.0, float("nan")]]},
    )
    monkeypatch.setattr(ollama.requests, "post", lambda *args, **kwargs: response)

    with pytest.raises(ollama.OllamaUnavailableError, match="non-numeric or non-finite"):
        ollama.embed(["test text"])

    assert slot.release_count == 1


def test_embedding_rejects_inconsistent_vector_dimensions(monkeypatch):
    import types
    import app.retrieval.ollama as ollama

    slot = _StubSemaphore(acquired=True)
    monkeypatch.setattr(ollama, "_MODEL_SLOT", slot)
    monkeypatch.setattr(ollama.settings, "embedding_backend", "ollama")
    response = types.SimpleNamespace(
        status_code=200,
        raise_for_status=lambda: None,
        json=lambda: {"embeddings": [[0.1, 0.2], [0.3]]},
    )
    monkeypatch.setattr(ollama.requests, "post", lambda *args, **kwargs: response)

    with pytest.raises(ollama.OllamaUnavailableError, match="inconsistent dimensions"):
        ollama.embed(["first text", "second text"])

    assert slot.release_count == 1
