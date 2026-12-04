; Inno Setup Script — Packages RND2 (--onedir) + ONNX INT8 models for Ollama LLM inference
; Produces Windows installer: RND2_Setup.exe

#define MyAppName "RND2 Document AI"
#define MyAppVersion "2.0.0"
#define MyAppExeName "RND2.exe"

[Setup]
AppName={#MyAppName}
AppVersion={#MyAppVersion}
DefaultDirName={autopf}\RND2
DefaultGroupName={#MyAppName}
OutputDir=..\..\dist_installer
OutputBaseFilename=RND2_Setup
Compression=lzma2/ultra64
SolidCompression=yes
LZMAUseSeparateProcess=yes
; Single-file RND2_Setup.exe is limited to 4 GB (requires Inno Setup >= 6.5.2).
; If the full Ollama bundle pushes past 4 GB, set DiskSpanning=yes (emits .bin slices).
DiskSpanning=no
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
WizardStyle=modern

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Additional icons:"

[Files]
; Compiled PyInstaller --onedir app
Source: "..\..\dist\RND2\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
; Copy standalone .env template as .env if user does not already have one
Source: "env.exe.template"; DestDir: "{app}"; DestName: ".env"; Flags: onlyifdoesntexist
; Optional local OCR binaries: bin/tesseract/*
Source: "..\..\bin\tesseract\*"; DestDir: "{app}\bin\tesseract"; Flags: ignoreversion recursesubdirs createallsubdirs skipifsourcedoesntexist
; Vendored offline ONNX retrieval/reranker models:
;   models/reranker/bge-reranker-base-int8/*   (~270 MB)
;   models/embeddings/bge-small-en-v1.5-int8/* (~35 MB)
Source: "..\..\models\embeddings\*"; DestDir: "{app}\models\embeddings"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\..\models\reranker\*"; DestDir: "{app}\models\reranker"; Flags: ignoreversion recursesubdirs createallsubdirs
; Bundled Ollama runtime + pre-seeded qwen2.5:3b model (~3.5 GB) for fully offline
; inference. Staged by scripts\stage_ollama_bundle.ps1 before packaging.
; RND2.exe launches {app}\ollama\ollama.exe on 127.0.0.1:11500 at startup.
Source: "..\..\packaging\ollama\*"; DestDir: "{app}\ollama"; Flags: ignoreversion recursesubdirs createallsubdirs

[Dirs]
Name: "{app}\data\uploads"
Name: "{app}\data\extracted"
Name: "{app}\data\chroma_db"
Name: "{app}\data\metadata"
Name: "{app}\data\logs"
Name: "{app}\data\jobs"

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppName}"; Flags: nowait postinstall skipifsilent
