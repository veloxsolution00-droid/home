from pathlib import Path
import os
import tempfile
import time

def atomic_write(path: Path, content: bytes, retries: int = 5, backoff: float = 0.05):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        # Windows-resilient atomic file replacement with exponential backoff on transient locks
        for attempt in range(retries):
            try:
                os.replace(temp_name, path)
                break
            except (PermissionError, OSError):
                if attempt == retries - 1:
                    raise
                time.sleep(backoff * (2 ** attempt))
    except Exception:
        try:
            if os.path.exists(temp_name):
                os.unlink(temp_name)
        except OSError:
            pass
        raise

