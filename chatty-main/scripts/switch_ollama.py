"""Switch Ollama inference target between local PC ('local') and remote GPU PC ('remote').

Usage:
    python scripts/switch_ollama.py status
    python scripts/switch_ollama.py local
    python scripts/switch_ollama.py remote [http://192.168.0.199:11434]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description="Switch Ollama target between local PC and remote GPU PC.")
    parser.add_argument("action", choices=["status", "local", "remote"])
    parser.add_argument("host", nargs="?", default=None, help="Optional host URL when switching (e.g. http://192.168.0.199:11434)")
    parser.add_argument("--no-persist", action="store_true", help="Do not write changes to .env")
    args = parser.parse_args()

    from app.retrieval.ollama import get_ollama_target_info, status, switch_ollama_target

    if args.action == "status":
        info = get_ollama_target_info()
        info["status"] = status()
        print(json.dumps(info, indent=2))
        return 0

    try:
        result = switch_ollama_target(
            args.action,
            remote_host=args.host if args.action == "remote" else None,
            local_host=args.host if args.action == "local" else None,
            persist_env=not args.no_persist,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
