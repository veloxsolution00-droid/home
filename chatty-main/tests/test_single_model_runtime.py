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


def test_authoritative_verification_config_unifies_verifier_and_cache(monkeypatch):
    from app.core.config import resolve_verification_mode
    from app.rag import chat, verification

    # When verify_answers is None and verification_mode is selective, verify_claims(enabled=None) must run
    monkeypatch.setattr(settings, "verify_answers", None)
    monkeypatch.setattr(settings, "verification_mode", "selective")
    assert resolve_verification_mode(settings) == "selective"
    assert chat._verification_mode() == "selective"

    calls = []
    monkeypatch.setattr(
        verification,
        "verify_claims",
        verification.verify_claims,
    )
    assert verification.verify_claims(
        "What is the port?",
        "[1] doc.pdf:\nThe port is 8080.",
        "The port is 8080 [1].",
        generate_fn=lambda prompt, **_kw: (calls.append(prompt) or "SUPPORTED"),
    ) is True
    assert len(calls) == 1

    # Equivalent off states (verification_mode='off' vs legacy verify_answers=False) share one cache fingerprint
    monkeypatch.setattr(settings, "verification_mode", "off")
    fp_mode_off = chat._answer_cache_config()
    monkeypatch.setattr(settings, "verification_mode", "selective")
    monkeypatch.setattr(settings, "verify_answers", False)
    fp_legacy_off = chat._answer_cache_config()
    assert fp_mode_off == fp_legacy_off
