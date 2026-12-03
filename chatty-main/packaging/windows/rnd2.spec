# PyInstaller spec for RND2.exe (--onedir, lean English ONNX + Ollama runtime build)
# Build via: pyinstaller --clean --noconfirm packaging/windows/rnd2.spec
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

block_cipher = None
ROOT = Path(SPECPATH).resolve().parents[1]

datas = [
    (str(ROOT / "app" / "frontend" / "dist"), "app/frontend/dist"),
    (str(ROOT / "packaging" / "windows" / "env.exe.template"), "."),
] + collect_data_files("chromadb")

hiddenimports = [
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan.on",
    "chromadb.telemetry.product.posthog",
    "chromadb.api.rust",
    "chromadb.segment.impl.vector.local_persistent_hnsw",
    "chromadb.segment.impl.metadata.sqlite",
    "onnxruntime",
    "tokenizers",
    "defusedxml.ElementTree",
    "app.retrieval.onnx_reranker",
    "app.retrieval.onnx_embedder",
    "app.question.query_understanding",
] + collect_submodules("chromadb.migrations")

excludes = [
    "torch",
    "torchvision",
    "torchaudio",
    "sentence_transformers",
    "transformers",
    "tensorflow",
    "keras",
    "streamlit",
    "pandas",
    "scipy",
    "matplotlib",
    "pytest",
    "IPython",
    "jupyter",
    "tkinter",
]

a = Analysis(
    [str(ROOT / "packaging" / "windows" / "launcher.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="RND2",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    icon=str(ROOT / "app" / "frontend" / "dist" / "favicon.png") if (ROOT / "app" / "frontend" / "dist" / "favicon.png").exists() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="RND2",
)
