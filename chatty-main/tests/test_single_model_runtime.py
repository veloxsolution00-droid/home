"""Regression tests that RND2 has no separately loaded verifier model."""

from app.core.config import Settings, settings
from app.retrieval import ollama


def test_no_separate_verification_model_setting_and_programmatic_default():
    assert "verification_model" not in Settings.model_fields
    assert Settings.model_fields["verification_mode"].default == "selective"
    assert settings.verification_mode in {"selective", "off", "always"}
    assert Settings.model_fields["verify_answers"].default is None


def test_ollama_status_requires_only_generation_and_embedding_models(monkeypatch):
    monkeypatch.setattr(settings, "llm_backend", "ollama")
    monkeypatch.setattr(settings, "embedding_backend", "ollama")
    monkeypatch.setattr(
        ollama, "_model_names",
        lambda: [settings.generation_model, settings.embedding_model],
    )
    result = ollama.status()
    assert result["generation_model_available"] is True
    assert result["embedding_model_available"] is True
    assert "verification_model" not in result
    assert "verification_model_available" not in result
