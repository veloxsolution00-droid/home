"""Standalone Windows desktop launcher for RND2.exe (bundled llama-server + FastAPI + React UI)."""
from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

import requests
import uvicorn

BACKEND_HOST = "127.0.0.1"
BACKEND_PORT = 8000
DEFAULT_LLM_PORT = 11434


def _app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def _port_open(port: int, host: str = BACKEND_HOST) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def _is_llama_server(port: int, host: str = BACKEND_HOST) -> bool:
    try:
        r = requests.get(f"http://{host}:{port}/props", timeout=1.0)
        if r.status_code == 200 and isinstance(r.json(), dict) and "default_generation_settings" in r.json():
            ctx = r.json().get("default_generation_settings", {}).get("n_ctx", 0)
            return ctx >= 4096
    except Exception:
        pass
    return False


def _resolve_llm_port() -> int:
    if _is_llama_server(DEFAULT_LLM_PORT):
        return DEFAULT_LLM_PORT
    if not _port_open(DEFAULT_LLM_PORT):
        return DEFAULT_LLM_PORT
    for candidate in range(11435, 11450):
        if _is_llama_server(candidate):
            return candidate
        if not _port_open(candidate):
            print(f"[RND2] Port {DEFAULT_LLM_PORT} is in use. Using dedicated port {candidate} for bundled llama-server.")
            return candidate
    return 11435


def _find_gguf(root: Path) -> Path | None:
    llm_dir = root / "models" / "llm"
    if not llm_dir.exists():
        return None
    matches = sorted(llm_dir.glob("*.gguf"))
    return matches[0] if matches else None


def _start_llama_server(root: Path, port: int) -> subprocess.Popen | None:
    exe = root / "bin" / "llama-server.exe"
    gguf = _find_gguf(root)
    if not exe.exists() or gguf is None:
        print(f"[RND2] Bundled llama-server not started (exe={exe.exists()}, gguf={gguf}).")
        return None
    if _is_llama_server(port):
        print(f"[RND2] Local inference server already listening on {BACKEND_HOST}:{port}.")
        return None

    threads = str(max(1, min(int(os.environ.get("LLM_THREADS") or 2), 2)))
    cmd = [
        str(exe),
        "-m", str(gguf),
        "--host", BACKEND_HOST,
        "--port", str(port),
        "-c", "4096",
        "-t", threads,
        "-tb", threads,
        "-C", "0x03",
        "--prio", "0",
        "-b", "512",
        "-ub", "512",
        "-fa", "on",
        "-cram", "512",
        "--cache-prompt",
        "--cache-reuse", "64",
        "-np", "1",
        "--threads-http", "2",
    ]
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(cmd, cwd=str(root), creationflags=creationflags)
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.kernel32.SetProcessAffinityMask(int(proc._handle), 0x03)
        except Exception:
            pass

    deadline = time.time() + 45.0
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            r = requests.get(f"http://{BACKEND_HOST}:{port}/health", timeout=1.5)
            if r.status_code == 200:
                print(f"[RND2] llama-server ready on http://{BACKEND_HOST}:{port}")
                return proc
        except requests.RequestException:
            pass
        time.sleep(0.5)
    print(f"[RND2] Warning: llama-server did not become healthy within 45s on port {port}; continuing startup.")
    return proc


def main() -> None:
    root = _app_root()
    os.chdir(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from app.core.config import settings
    from app.retrieval.ollama import preflight_check

    llama_proc = None
    if bool(getattr(settings, "require_remote_ollama", True)) or str(getattr(settings, "llm_backend", "ollama")).lower() == "ollama":
        pf = preflight_check()
        print(f"[RND2] Remote GPU Ollama ready at {pf['base_url']} (local CPU llama-server disabled).")
    else:
        llm_port = _resolve_llm_port()
        os.environ["OLLAMA_BASE_URL"] = f"http://{BACKEND_HOST}:{llm_port}"
        llama_proc = _start_llama_server(root, llm_port)

    def _cleanup(*_args):
        if llama_proc is not None and llama_proc.poll() is None:
            llama_proc.terminate()
            try:
                llama_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                llama_proc.kill()

    signal.signal(signal.SIGINT, _cleanup)
    signal.signal(signal.SIGTERM, _cleanup)

    try:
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

        # Open UI shortly after Uvicorn binds
        import threading
        def _open_browser():
            deadline = time.time() + 20.0
            while time.time() < deadline:
                if _port_open(backend_port):
                    webbrowser.open(f"http://{BACKEND_HOST}:{backend_port}")
                    return
                time.sleep(0.4)

        threading.Thread(target=_open_browser, daemon=True).start()
        uvicorn.run(fastapi_app, host=bind_host, port=backend_port, log_level="info")
    finally:
        _cleanup()


if __name__ == "__main__":
    main()
