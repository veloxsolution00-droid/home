"""Low-overhead memory sampler for the live 50-case CPU benchmark."""
import csv
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent
DONE = ROOT / ".memory_monitor_done"
OUTPUT = ROOT / "memory_samples.csv"
def backend_pid():
    try:
        return next(
            conn.pid for conn in psutil.net_connections(kind="inet")
            if conn.laddr and conn.laddr.port == 8000 and conn.status == psutil.CONN_LISTEN
        )
    except (psutil.Error, StopIteration):
        return None

with OUTPUT.open("w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, fieldnames=[
        "timestamp_utc", "system_total_mb", "system_available_mb",
        "app_rss_mb", "llama_server_rss_mb", "ollama_service_rss_mb",
    ])
    writer.writeheader()
    while not DONE.exists():
        vm = psutil.virtual_memory()
        app_rss = 0
        pid = backend_pid()
        if pid is not None:
            try:
                app_rss = psutil.Process(pid).memory_info().rss
            except psutil.Error:
                pass
        llama_rss = 0
        service_rss = 0
        for proc in psutil.process_iter(["name", "memory_info"]):
            try:
                name = str(proc.info.get("name") or "").lower()
                rss = int(proc.info["memory_info"].rss)
                if "llama-server" in name:
                    llama_rss += rss
                elif "ollama" in name:
                    service_rss += rss
            except (psutil.Error, TypeError, KeyError):
                continue
        mb = 1024 * 1024
        writer.writerow({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "system_total_mb": round(vm.total / mb, 2),
            "system_available_mb": round(vm.available / mb, 2),
            "app_rss_mb": round(app_rss / mb, 2),
            "llama_server_rss_mb": round(llama_rss / mb, 2),
            "ollama_service_rss_mb": round(service_rss / mb, 2),
        })
        stream.flush()
        time.sleep(5)
