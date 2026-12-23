"""Local OCR capability checks; no model or binary downloads are performed."""
import importlib.util
import os
import shutil
import sys
from pathlib import Path

from app.core.config import settings


def find_tesseract_binary() -> str | None:
    """Find a usable Tesseract binary from config, bundled app folder, PATH, or standard OS locations."""
    configured = Path(settings.tesseract_cmd).expanduser() if settings.tesseract_cmd else None
    if configured and configured.is_file():
        return str(configured)
    # Check bundled Tesseract shipped beside the app / PyInstaller executable.
    app_roots = [Path(__file__).resolve().parents[2]]
    if getattr(sys, "frozen", False):
        app_roots.insert(0, Path(sys.executable).resolve().parent)
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            app_roots.insert(0, Path(meipass))
    for root in app_roots:
        for rel in ("tesseract/tesseract.exe", "tesseract/tesseract", "bin/tesseract/tesseract.exe"):
            bundled = root / rel
            if bundled.is_file():
                tessdata = bundled.parent / "tessdata"
                if tessdata.is_dir() and not os.environ.get("TESSDATA_PREFIX"):
                    os.environ["TESSDATA_PREFIX"] = str(tessdata)
                return str(bundled)
    found = shutil.which("tesseract")
    if found:
        return found
    if os.name == "nt":
        for standard in (
            Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
            Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
            Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Tesseract-OCR" / "tesseract.exe",
        ):
            if standard.is_file():
                return str(standard)
    return None


def local_ocr_status() -> dict:
    """Return whether the configured local OCR stack is available."""
    if not settings.ocr_enabled:
        return {"enabled": False, "available": False, "reason": "OCR is disabled by configuration"}
    try:
        package_available = importlib.util.find_spec("pytesseract") is not None
    except (ImportError, ValueError):
        package_available = False
    if not package_available:
        return {
            "enabled": True, "available": False,
            "reason": "Python package pytesseract is not installed",
        }
    binary = find_tesseract_binary()
    if not binary:
        return {
            "enabled": True, "available": False,
            "reason": "Tesseract executable was not found; configure TESSERACT_CMD or add it to PATH",
        }
    return {"enabled": True, "available": True, "executable": binary}

