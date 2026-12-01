
"""
One-command launcher for the Offline Document Intelligence Chatbot.

Run from the project root (the folder containing app/):

    python run.py

The backend and UI bind only to loopback addresses.

Optional:
    python run.py --reload

Press Ctrl+C once to stop both services.

IMPORTANT:
- No LAN or internet-facing listener is started.
- All documents and sessions remain on this computer.
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request


ROOT = os.path.dirname(os.path.abspath(__file__))

# FastAPI stays private. Streamlit communicates with it locally.
BACKEND_HOST = "127.0.0.1"
BACKEND_PORT = 8000

UI_PORT = 8501
DEV_UI_PORT = 5173
STARTUP_TIMEOUT = 120


def port_in_use(port, host="127.0.0.1"):
    """Check whether a TCP port is already occupied."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def detect_lan_ip(target_host: str = "") -> str | None:
    """Detect the active LAN IPv4 address for sharing with teammates."""
    probe_host = ""
    if target_host:
        try:
            from urllib.parse import urlparse
            probe_host = urlparse(target_host).hostname or ""
        except Exception:
            probe_host = ""
    candidates = [h for h in (probe_host, "192.168.0.1", "10.0.0.1", "8.8.8.8") if h and h not in {"127.0.0.1", "localhost"}]
    for dest in candidates:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.connect((dest, 80))
                ip = sock.getsockname()[0]
                if ip and not ip.startswith("127."):
                    return ip
        except OSError:
            continue
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    return None


def wait_for_backend(proc, timeout=STARTUP_TIMEOUT):
    """Wait until FastAPI's health endpoint responds."""

    url = f"http://{BACKEND_HOST}:{BACKEND_PORT}/health"
    deadline = time.time() + timeout

    while time.time() < deadline:

        if proc.poll() is not None:
            return None

        try:
            with urllib.request.urlopen(url, timeout=3) as response:
                return json.loads(
                    response.read().decode("utf-8")
                )

        except Exception:
            time.sleep(0.5)

    return None


def report_health(health):
    """Report important remote/local dependencies."""

    ollama = health.get("ollama") or {}

    if not ollama.get("available"):
        base_url = ollama.get("base_url") or os.environ.get("OLLAMA_HOST") or "(unset)"
        print(
            f"\nERROR: Remote GPU Ollama is not reachable at {base_url}."
            "\nCheck OLLAMA_HOST in .env, confirm your friend's GPU server is running on Wi-Fi, "
            "and verify port 11434 connectivity (no local CPU fallback)."
        )
        if ollama.get("error"):
            print(f"Detail: {ollama['error']}")

    else:
        for kind in ("generation", "embedding"):
            model_name = ollama.get(f"{kind}_model")

            if model_name and not ollama.get(
                f"{kind}_model_available"
            ):
                print(
                    f"\nWARNING: {kind} model '{model_name}' "
                    f"is not installed on remote Ollama ({ollama.get('base_url')})."
                )
                print(f"Ask your friend's GPU PC to run: ollama pull {model_name}")

    if not (health.get("chromadb") or {}).get("available"):
        print("\nWARNING: ChromaDB is unavailable.")

    if not (health.get("metadata") or {}).get("available"):
        print("\nWARNING: Metadata database is unavailable.")

    ocr = health.get("ocr") or {}
    if ocr.get("enabled") and not ocr.get("available"):
        print("\nWARNING: Local OCR is enabled but not ready.")
        print(ocr.get("reason") or "Check the Tesseract installation and TESSERACT_CMD.")


def stop_process(proc, name):
    """Stop a subprocess gracefully, then force-stop if needed."""

    if proc is None or proc.poll() is not None:
        return

    print(f"Stopping {name}...")

    proc.terminate()

    try:
        proc.wait(timeout=5)

    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def main():

    parser = argparse.ArgumentParser(
        description="Start FastAPI and Streamlit together."
    )

    parser.add_argument(
        "--reload",
        action="store_true",
        help="Restart FastAPI automatically when code changes."
    )

    parser.add_argument(
        "--dev",
        action="store_true",
        help="Launch Vite development server (port 5173) alongside FastAPI for live frontend HMR."
    )

    parser.add_argument(
        "--streamlit",
        action="store_true",
        help="Also launch the legacy Streamlit UI on port 8501."
    )

    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open the browser automatically upon startup."
    )

    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Bind only to 127.0.0.1 loopback and disable LAN sharing."
    )

    args = parser.parse_args()

    from app.core.config import settings, validate_ollama_runtime_config
    allow_lan = bool(getattr(settings, "allow_lan_access", False)) and not args.local_only
    bind_host = "0.0.0.0" if allow_lan else BACKEND_HOST
    ui_host = "0.0.0.0" if allow_lan else "127.0.0.1"

    # Verify required project files.
    if not os.path.isfile(os.path.join(ROOT, "app/main.py")):
        print("\nERROR: Missing file: app/main.py")
        print("Run run.py from the project root.")
        return 1

    # Check ports before starting services.
    ports_to_check = [BACKEND_PORT]
    if args.dev:
        ports_to_check.append(DEV_UI_PORT)
    if args.streamlit:
        ports_to_check.append(UI_PORT)

    for port in ports_to_check:
        if port_in_use(port):
            print(
                f"\nERROR: Port {port} is already in use."
                "\nClose the existing application and try again."
            )
            return 1

    print(
        "\nStarting on all LAN interfaces (0.0.0.0) so teammates can open the shared URL; "
        "inference uses remote GPU OLLAMA_HOST."
        if allow_lan
        else "\nLocal UI access is loopback-only; inference uses remote GPU OLLAMA_HOST."
    )

    try:
        from app.retrieval.ollama import preflight_check
        validated_host = validate_ollama_runtime_config(settings)
        pf = preflight_check()
        print(f"Remote GPU Ollama preflight OK: {validated_host or pf['base_url']} (models verified: {', '.join(pf['required_models'])})")
    except Exception as exc:
        print(f"\nERROR: {exc}")
        return 1

    # FastAPI command.
    backend_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "app.main:app",
        "--host",
        bind_host,
        "--port",
        str(BACKEND_PORT),
    ]

    if args.reload:
        backend_cmd.append("--reload")

    # Streamlit command.
    ui_cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "app/ui/streamlit_app.py",
        "--server.address",
        ui_host,
        "--server.port",
        str(UI_PORT),
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]

    # Environment variables.
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    if args.local_only:
        env["ALLOW_LAN_ACCESS"] = "false"

    # Streamlit's Python process communicates with FastAPI locally.
    ui_env = dict(env)
    ui_env["API_URL"] = (
        f"http://{BACKEND_HOST}:{BACKEND_PORT}"
    )

    backend = None
    ui = None
    vite_proc = None

    try:

        # Start FastAPI.
        print(
            f"\nStarting FastAPI on "
            f"http://{BACKEND_HOST}:{BACKEND_PORT} ..."
        )

        backend = subprocess.Popen(
            backend_cmd,
            cwd=ROOT,
            env=env,
        )

        # Wait for backend health.
        health = wait_for_backend(backend)

        if health is None:
            print("\nERROR: FastAPI failed to start.")
            print("Check the backend error messages.")
            return 1

        print("\nFastAPI started successfully.")

        report_health(health)

        # Start Vite dev server if in dev mode
        if args.dev:
            import shutil
            npm_bin = shutil.which("npm") or shutil.which("npm.cmd")
            if not npm_bin and os.path.isfile(r"C:\Program Files\nodejs\npm.cmd"):
                npm_bin = r"C:\Program Files\nodejs\npm.cmd"

            if not npm_bin:
                print("\nERROR: npm was not found. Please ensure Node.js is installed.")
                return 1

            frontend_dir = os.path.join(ROOT, "app", "frontend")
            vite_env = dict(os.environ)
            vite_env["PATH"] = r"C:\Program Files\nodejs;" + vite_env.get("PATH", "")
            vite_env["VITE_HOST"] = bind_host
            print(f"\nStarting Vite dev server on port {DEV_UI_PORT} ...")
            vite_proc = subprocess.Popen([npm_bin, "run", "dev", "--", "--host", bind_host], cwd=frontend_dir, env=vite_env)
            time.sleep(2)
            if vite_proc.poll() is not None:
                print("\nERROR: Vite dev server failed to start.")
                return 1

        # Start Streamlit if requested.
        if args.streamlit:
            print(f"\nStarting Streamlit on port {UI_PORT} ...")
            ui = subprocess.Popen(
                ui_cmd,
                cwd=ROOT,
                env=ui_env,
            )
            time.sleep(2)
            if ui.poll() is not None:
                print("\nERROR: Streamlit failed to start.")
                return 1

        # Display access URLs.
        lan_ip = detect_lan_ip(validated_host or pf.get("base_url") or "") if allow_lan else None
        print("\n==========================================")
        print("  DOC AI APPLICATION STARTED")
        print("==========================================")
        if args.dev:
            print(f"\nLocal Frontend (Vite HMR):   http://{BACKEND_HOST}:{DEV_UI_PORT}")
            print(f"Local Backend API & Web:     http://{BACKEND_HOST}:{BACKEND_PORT}")
            if lan_ip:
                print(f"Shareable LAN URL (Vite):    http://{lan_ip}:{DEV_UI_PORT}")
                print(f"Shareable LAN URL (Web/API): http://{lan_ip}:{BACKEND_PORT}")
        else:
            print(f"\nLocal Web Interface (React): http://{BACKEND_HOST}:{BACKEND_PORT}")
            if lan_ip:
                print(f"Shareable LAN URL (Team):    http://{lan_ip}:{BACKEND_PORT}")
            print(f"API & Swagger Docs:          http://{BACKEND_HOST}:{BACKEND_PORT}/docs")
        if args.streamlit:
            print(f"Streamlit (fallback):        http://{BACKEND_HOST}:{UI_PORT}")
            if lan_ip:
                print(f"Shareable LAN (Streamlit):   http://{lan_ip}:{UI_PORT}")
        if not allow_lan:
            print("\nNetwork sharing is disabled; services listen only on loopback.")
        else:
            print("\nTeammates on the same Wi-Fi/LAN can open the Shareable LAN URL above.")
        print("\nPress Ctrl+C to stop.")
        print("==========================================\n")

        # Open browser automatically to the unified app URL
        if not args.no_browser:
            import webbrowser
            target_url = f"http://{BACKEND_HOST}:{DEV_UI_PORT}" if args.dev else f"http://{BACKEND_HOST}:{BACKEND_PORT}"
            try:
                webbrowser.open(target_url)
            except Exception:
                pass

        # Monitor services.
        while True:
            if backend.poll() is not None:
                print("\nFastAPI stopped unexpectedly.")
                return 1
            if vite_proc is not None and vite_proc.poll() is not None:
                print("\nVite dev server stopped unexpectedly.")
                return 1
            if ui is not None and ui.poll() is not None:
                print("\nStreamlit stopped unexpectedly.")
                return 1
            time.sleep(1)

    except KeyboardInterrupt:
        print("\n\nShutdown requested.")

        return 0

    finally:
        stop_process(vite_proc, "Vite Dev Server")
        stop_process(ui, "Streamlit")
        stop_process(backend, "FastAPI")

        print("\nApplication stopped.")


if __name__ == "__main__":
    sys.exit(main())
