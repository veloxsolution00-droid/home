"""Standalone Windows desktop launcher for RND2.exe (FastAPI + React UI + Ollama client)."""
from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

BACKEND_HOST = "127.0.0.1"
BACKEND_PORT = 8000

# Bundled Ollama runtime (shipped under {app}\ollama by RND2_Setup.exe).
# Uses a non-default port so it never collides with a user-installed Ollama on 11434.
BUNDLED_OLLAMA_HOST = "127.0.0.1"
BUNDLED_OLLAMA_PORT = 11500


def _app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def _port_open(port: int, host: str = BACKEND_HOST) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def _start_bundled_ollama(root: Path):
    """Start the bundled Ollama server (ollama.exe serve) if present.

    Returns the Popen handle, or None when no bundled runtime exists (dev runs and
    external-Ollama installs fall back to the existing behaviour).
    """
    exe = root / "ollama" / "ollama.exe"
    if not exe.exists():
        return None
    if _port_open(BUNDLED_OLLAMA_PORT, BUNDLED_OLLAMA_HOST):
        print(f"[RND2] Bundled Ollama already serving on {BUNDLED_OLLAMA_HOST}:{BUNDLED_OLLAMA_PORT}.")
        return None

    env = dict(os.environ)
    # ollama serve expects a bare host:port bind address.
    env["OLLAMA_HOST"] = f"{BUNDLED_OLLAMA_HOST}:{BUNDLED_OLLAMA_PORT}"
    env.setdefault("OLLAMA_KEEP_ALIVE", "-1")
    models_dir = root / "ollama" / "models"
    if models_dir.exists():
        env["OLLAMA_MODELS"] = str(models_dir)

    log_dir = root / "data" / "logs"
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        log_dir = root
    log_file = open(log_dir / "ollama-server.log", "ab", buffering=0)
    try:
        proc = subprocess.Popen(
            [str(exe), "serve"],
            cwd=str(root / "ollama"),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except OSError as exc:
        print(f"[RND2] Warning: could not start bundled Ollama ({exc}); falling back to external Ollama.")
        return None

    deadline = time.time() + 60.0
    while time.time() < deadline:
        if proc.poll() is not None:
            print("[RND2] Warning: bundled Ollama exited early (see data/logs/ollama-server.log).")
            return None
        if _port_open(BUNDLED_OLLAMA_PORT, BUNDLED_OLLAMA_HOST):
            print(f"[RND2] Bundled Ollama ready on {BUNDLED_OLLAMA_HOST}:{BUNDLED_OLLAMA_PORT}.")
            return proc
        time.sleep(0.5)
    print("[RND2] Warning: bundled Ollama did not become ready within 60s.")
    return proc


def _stop_bundled_ollama(proc) -> None:
    if proc is None:
        return
    try:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    except Exception:
        pass


def main() -> None:
    root = _app_root()
    os.chdir(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    ollama_proc = _start_bundled_ollama(root)
    if ollama_proc is not None:
        # Point the app at the bundled server (the child got the bare host:port bind).
        os.environ["OLLAMA_HOST"] = f"http://{BUNDLED_OLLAMA_HOST}:{BUNDLED_OLLAMA_PORT}"

    from app.core.config import settings
    from app.retrieval.ollama import preflight_check

    target_label = (
        "Remote GPU Ollama"
        if bool(getattr(settings, "require_remote_ollama", False))
        else "Local PC Ollama"
    )
    try:
        pf = preflight_check()
        print(f"[RND2] {target_label} ready at {pf['base_url']} (model={settings.generation_model}).")
    except Exception as exc:
        print(
            f"[RND2] Warning: {target_label} preflight check did not pass ({exc}). "
            "Start Ollama or switch target via /admin/ollama-target once running."
        )

    def _cleanup(*_args):
        raise SystemExit(0)

    signal.signal(signal.SIGINT, _cleanup)
    signal.signal(signal.SIGTERM, _cleanup)

    from app.main import app as fastapi_app

    backend_port = BACKEND_PORT
    if _port_open(backend_port):
        for candidate_port in range(8001, 8010):
            if not _port_open(candidate_port):
                print(f"[RND2] Port {BACKEND_PORT} is already in use; binding web UI to port {candidate_port}.")
                backend_port = candidate_port
                break

    allow_lan = bool(getattr(settings, "allow_lan_access", False))
    bind_host = "0.0.0.0" if allow_lan else BACKEND_HOST
    if allow_lan:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.connect(("192.168.0.1", 80))
                lan_ip = sock.getsockname()[0]
                if lan_ip and not lan_ip.startswith("127."):
                    print(f"[RND2] Teammate LAN share URL: http://{lan_ip}:{backend_port}")
        except OSError:
            pass

    def _open_browser():
        deadline = time.time() + 20.0
        while time.time() < deadline:
            if _port_open(backend_port):
                webbrowser.open(f"http://{BACKEND_HOST}:{backend_port}")
                return
            time.sleep(0.4)

    threading.Thread(target=_open_browser, daemon=True).start()
    try:
        uvicorn.run(fastapi_app, host=bind_host, port=backend_port, log_level="info")
    finally:
        _stop_bundled_ollama(ollama_proc)


if __name__ == "__main__":
    main()
