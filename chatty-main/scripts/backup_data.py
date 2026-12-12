"""Back up the document library (uploads, index, chat sessions) to a zip file.

    .venv\\Scripts\\python.exe scripts\\backup_data.py            # -> backups\\data_<time>.zip
    .venv\\Scripts\\python.exe scripts\\backup_data.py --keep 5   # also delete all but the 5 newest

Stop the chatbot first so the database is not being written while it is copied.
To restore, stop the chatbot, rename the current data folder, and unzip a backup
in its place.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", default=str(ROOT / "backups"), help="folder for the zip files")
    parser.add_argument("--keep", type=int, default=0, help="keep only the N newest backups (0 = keep all)")
    args = parser.parse_args()

    from app.core.config import settings
    data = Path(settings.data_path).resolve()
    if not data.exists():
        print(f"No data folder at {data}; nothing to back up.")
        return 1
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    archive = shutil.make_archive(str(dest / f"data_{stamp}"), "zip", root_dir=data.parent, base_dir=data.name)
    size_mb = Path(archive).stat().st_size / (1024 * 1024)
    print(f"Backed up {data} -> {archive} ({size_mb:.1f} MB)")

    if args.keep > 0:
        backups = sorted(dest.glob("data_*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in backups[args.keep:]:
            old.unlink()
            print(f"Removed old backup {old.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
