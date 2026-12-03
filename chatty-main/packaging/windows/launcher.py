"""Standalone Windows desktop launcher for RND2.exe (FastAPI + React UI + Ollama client)."""
from __future__ import annotations

import os
import signal
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

BACKEND_HOST = "127.0.0.1"
BACKEND_PORT = 8000


def _app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def _port_open(port: int, host: str = BACKEND_HOST) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def main() -> None:
    root = _app_root()
    os.chdir(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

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
    uvicorn.run(fastapi_app, host=bind_host, port=backend_port, log_level="info")


if __name__ == "__main__":
    main()
