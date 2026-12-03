"""Tests for centralized startup validation (Uvicorn + run.py) and remote Ollama GPU/context diagnostics."""
from __future__ import annotations

import os
import subprocess
import sys
import types
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.core.config import Settings, validate_ollama_runtime_config
import app.retrieval.ollama as ollama


def test_centralized_validation_rejects_empty_whitespace_placeholder_and_loopback():
    bad_hosts = [
        "",
        "   \t  ",
        "FRIEND_IP",
        "http://<FRIEND_IP>:11434",
        "http://{YOUR_IP}:11434",
        "http://PLACEHOLDER:11434",
        "http://localhost:11434",
        "http://127.0.0.1:11434",
        "http://127.0.1.1:11434",
        "http://[::1]:11434",
        "http://0.0.0.0:11434",
        "https://192.168.1.50:11434",
        "ftp://192.168.1.50:11434",
        "http://192.168.1.50",        # missing explicit port when scheme is explicit
        "http://192.168.1.50:",       # trailing empty port
        "http://192.168.1.50:abc",    # non-numeric port
        "http://192.168.1.50:99999",  # out-of-range port
        "http://192.168.1.50:22",     # blocked port
        "http://192.168.1.999:11434", # invalid IPv4 octet
        "http://999:11434",           # all-digit hostname
        "http://192.168.1.50:11434/extra",
    ]
    for bad in bad_hosts:
        with pytest.raises(ValueError):
            Settings(_env_file=None, ollama_host=bad, require_remote_ollama=True)


def test_centralized_validation_accepts_valid_lan_hosts_and_allows_isolated_test_mode():
    for good, expected in (
        ("http://192.168.1.50:11434", "http://192.168.1.50:11434"),
        ("192.168.0.199", "http://192.168.0.199:11434"),
        ("10.0.0.12:11434", "http://10.0.0.12:11434"),
        ("http://gpu-server.local:11434", "http://gpu-server.local:11434"),
    ):
        s = Settings(_env_file=None, ollama_host=good, require_remote_ollama=True)
        assert s.ollama_host == expected
        assert s.ollama_base_url == expected

    # Isolated non-Ollama testing (ingestion/retrieval only) works when require_remote_ollama=False
    isolated = Settings(_env_file=None, ollama_host="", require_remote_ollama=False)
    assert isolated.ollama_host == ""


def test_direct_fastapi_import_and_lifespan_fail_on_invalid_config(monkeypatch, tmp_path):
    import app.main as main_mod
    from tests.test_persistence import configure_test_storage
    configure_test_storage(monkeypatch, tmp_path)

    # 1. Lifespan / startup_recovery must raise and refuse worker/warm initialization on invalid host
    for bad in ("", "   ", "http://<FRIEND_IP>:11434", "http://127.0.0.1:11434"):
        monkeypatch.setattr(main_mod.settings, "ollama_host", bad)
        monkeypatch.setattr(main_mod.settings, "ollama_base_url", bad)
        monkeypatch.setattr(main_mod.settings, "require_remote_ollama", True)
        warmed = {"called": False}
        monkeypatch.setattr(main_mod, "_warm_models", lambda: warmed.__setitem__("called", True))
        with pytest.raises(RuntimeError, match="Invalid Ollama generation configuration"):
            with TestClient(main_mod.app):
                pass
        assert warmed["called"] is False

    # 2. Direct Uvicorn/process import with OLLAMA_HOST="" must fail immediately
    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["OLLAMA_HOST"] = ""
    env["REQUIRE_REMOTE_OLLAMA"] = "true"
    proc = subprocess.run(
        [sys.executable, "-c", "import app.main"],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode != 0
    assert "OLLAMA_HOST" in (proc.stderr + proc.stdout)


def test_run_py_and_main_use_same_validation_without_local_fallback(monkeypatch):
    import run as run_mod
    import app.main as main_mod

    monkeypatch.setattr("app.core.config.settings.ollama_host", "http://127.0.0.1:11434")
    monkeypatch.setattr("app.core.config.settings.ollama_base_url", "http://127.0.0.1:11434")
    monkeypatch.setattr("app.core.config.settings.require_remote_ollama", True)
    monkeypatch.setattr(run_mod, "port_in_use", lambda *_args, **_kwargs: False)

    # Both fail with identical loopback rule; no localhost fallback occurs
    with pytest.raises(RuntimeError, match="loopback"):
        main_mod._validate_startup_generation_config()

    monkeypatch.setattr(sys, "argv", ["run.py"])
    assert run_mod.main() == 1


def _mock_ollama_env(monkeypatch, *, tags=None, ps=None, show=None, tags_exc=None, ps_status=200):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.setattr(ollama.settings, "ollama_host", "http://192.168.1.90:11434")
    monkeypatch.setattr(ollama.settings, "ollama_base_url", "http://192.168.1.90:11434")
    monkeypatch.setattr(ollama.settings, "require_remote_ollama", True)
    monkeypatch.setattr(ollama.settings, "generation_model", "qwen2.5:3b")
    monkeypatch.setattr(ollama.settings, "model_context_tokens", 8192)

    def fake_get(url, timeout=None):
        if url.endswith("/api/tags"):
            if tags_exc:
                raise tags_exc
            return types.SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: tags or {"models": []})
        if url.endswith("/api/ps"):
            return types.SimpleNamespace(status_code=ps_status, raise_for_status=lambda: None, json=lambda: ps or {"models": []})
        raise AssertionError(f"Unexpected GET {url}")

    def fake_post(url, json=None, timeout=None):
        if url.endswith("/api/show"):
            return types.SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: show or {})
        return types.SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: {"response": "ok"})

    monkeypatch.setattr(ollama.requests, "get", fake_get)
    monkeypatch.setattr(ollama.requests, "post", fake_post)


def test_remote_ollama_gpu_classification_and_context_diagnostics(monkeypatch):
    # 1. Full GPU offload + verified runtime context_length
    _mock_ollama_env(
        monkeypatch,
        tags={"models": [{"name": "qwen2.5:3b"}]},
        ps={"models": [{"name": "qwen2.5:3b", "size": 2_000_000_000, "size_vram": 2_000_000_000, "context_length": 8192}]},
        show={"model_info": {"qwen2.context_length": 32768}, "details": {"parameter_size": "3.1B"}},
    )
    d = ollama.diagnose_remote_ollama()
    assert d["gpu_status"] == "gpu_full"
    assert d["model_loaded"] is True
    assert d["context_verification_status"] == "verified_runtime"
    assert d["verification_status"] == "verified"

    # 2. Partial GPU offload (0 < size_vram < size) must NOT be misclassified as full GPU
    _mock_ollama_env(
        monkeypatch,
        tags={"models": [{"name": "qwen2.5:3b"}]},
        ps={"models": [{"name": "qwen2.5:3b", "size": 2_000_000_000, "size_vram": 1_200_000_000, "context_length": 8192}]},
    )
    d_part = ollama.diagnose_remote_ollama()
    assert d_part["gpu_status"] == "gpu_partial"
    assert d_part["verification_status"] == "degraded"
    assert d_part["remote_check_instructions"]

    # 3. CPU-only execution (size_vram == 0)
    _mock_ollama_env(
        monkeypatch,
        tags={"models": [{"name": "qwen2.5:3b"}]},
        ps={"models": [{"name": "qwen2.5:3b", "size": 2_000_000_000, "size_vram": 0, "context_length": 8192}]},
    )
    d_cpu = ollama.diagnose_remote_ollama()
    assert d_cpu["gpu_status"] == "cpu_only"
    assert d_cpu["verification_status"] == "degraded"

    # 4. Missing size_vram -> unknown
    _mock_ollama_env(
        monkeypatch,
        tags={"models": [{"name": "qwen2.5:3b"}]},
        ps={"models": [{"name": "qwen2.5:3b", "size": 2_000_000_000}]},
    )
    d_unk = ollama.diagnose_remote_ollama()
    assert d_unk["gpu_status"] == "unknown"
    assert d_unk["context_verification_status"] == "unverified_runtime"
    assert d_unk["verification_status"] == "unverified"

    # 5. Unloaded model (installed in /api/tags but absent from /api/ps)
    _mock_ollama_env(
        monkeypatch,
        tags={"models": [{"name": "qwen2.5:3b"}]},
        ps={"models": []},
        show={"model_info": {"qwen2.context_length": 32768}},
    )
    d_unloaded = ollama.diagnose_remote_ollama()
    assert d_unloaded["model_available"] is True
    assert d_unloaded["model_loaded"] is False
    assert d_unloaded["gpu_status"] == "not_loaded"
    # /api/show metadata alone must NOT claim runtime context verification
    assert d_unloaded["context_verification_status"] == "unverified_runtime"

    # 6. Context mismatch (/api/ps silently truncated context to 4096)
    _mock_ollama_env(
        monkeypatch,
        tags={"models": [{"name": "qwen2.5:3b"}]},
        ps={"models": [{"name": "qwen2.5:3b", "size": 2_000_000_000, "size_vram": 2_000_000_000, "context_length": 4096}]},
    )
    d_ctx_bad = ollama.diagnose_remote_ollama()
    assert d_ctx_bad["context_verification_status"] == "mismatch"
    assert d_ctx_bad["verification_status"] == "mismatch"

    # 7. Missing model
    _mock_ollama_env(monkeypatch, tags={"models": [{"name": "other:latest"}]}, ps={"models": []})
    d_missing = ollama.diagnose_remote_ollama()
    assert d_missing["model_available"] is False
    assert d_missing["verification_status"] == "failed"

    # 8. Remote connectivity failure
    import requests as _req
    _mock_ollama_env(monkeypatch, tags_exc=_req.ConnectionError("LAN timeout"))
    d_down = ollama.diagnose_remote_ollama()
    assert d_down["verification_status"] == "failed"
    assert "Cannot connect" in d_down["warnings"][0]

    # 9. Verify generation options inject num_ctx=8192 explicitly
    opts = ollama.build_generation_options(base_url="http://192.168.1.90:11434")
    assert opts["num_ctx"] == 8192


def test_ollama_target_switching_between_local_and_remote(monkeypatch, tmp_path):
    import app.main as main_mod
    from tests.test_persistence import configure_test_storage

    configure_test_storage(monkeypatch, tmp_path)

    s_local = Settings(
        _env_file=None,
        ollama_target="local",
        ollama_local_host="http://127.0.0.1:11434",
        ollama_remote_host="http://192.168.0.199:11434",
    )
    assert s_local.ollama_target == "local"
    assert s_local.ollama_host == "http://127.0.0.1:11434"
    assert s_local.require_remote_ollama is False

    s_remote = Settings(
        _env_file=None,
        ollama_target="remote",
        ollama_local_host="http://127.0.0.1:11434",
        ollama_remote_host="192.168.0.199",
    )
    assert s_remote.ollama_target == "remote"
    assert s_remote.ollama_host == "http://192.168.0.199:11434"
    assert s_remote.require_remote_ollama is True

    # Test live switch_ollama_target + .env persistence + API endpoint
    fake_env = tmp_path / ".env"
    fake_env.write_text(
        "# Saved config\nOLLAMA_TARGET=remote\nOLLAMA_REMOTE_HOST=http://192.168.0.199:11434\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("app.core.config.ROOT", tmp_path)
    monkeypatch.setattr(ollama.settings, "ollama_local_host", "http://127.0.0.1:11434")
    monkeypatch.setattr(ollama.settings, "ollama_remote_host", "http://192.168.0.199:11434")
    monkeypatch.setattr(ollama.settings, "ollama_target", "remote")
    monkeypatch.setattr(ollama.settings, "ollama_host", "http://192.168.0.199:11434")
    monkeypatch.setattr(ollama.settings, "ollama_base_url", "http://192.168.0.199:11434")
    monkeypatch.setattr(ollama.settings, "require_remote_ollama", True)
    monkeypatch.setattr(ollama, "status", lambda: {"available": True, "base_url": ollama.settings.ollama_host})
    monkeypatch.setattr(main_mod, "status", lambda: {"available": True, "base_url": ollama.settings.ollama_host})
    monkeypatch.setattr(main_mod, "startup_recovery", lambda: None)
    monkeypatch.setattr(main_mod, "shutdown_queue", lambda: None)

    with TestClient(main_mod.app) as client:
        res_local = client.post("/admin/ollama-target", json={"target": "local", "persist": True})
        assert res_local.status_code == 200
        body_local = res_local.json()
        assert body_local["target"] == "local"
        assert body_local["base_url"] == "http://127.0.0.1:11434"
        assert body_local["require_remote_ollama"] is False
        assert "OLLAMA_TARGET=local" in fake_env.read_text(encoding="utf-8")

        res_remote = client.post("/admin/ollama-target", json={"target": "remote", "persist": True})
        assert res_remote.status_code == 200
        body_remote = res_remote.json()
        assert body_remote["target"] == "remote"
        assert body_remote["base_url"] == "http://192.168.0.199:11434"
        assert body_remote["require_remote_ollama"] is True
        env_text = fake_env.read_text(encoding="utf-8")
        assert "OLLAMA_TARGET=remote" in env_text
        assert "OLLAMA_REMOTE_HOST=http://192.168.0.199:11434" in env_text
