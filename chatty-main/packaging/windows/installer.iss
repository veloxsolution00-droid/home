; Inno Setup Script — Packages RND2 (--onedir) + llama-server + ONNX models + Qwen 2.5 3B Q3_K_S
; into ONE single offline Windows installer: RND2_Setup.exe (~1.76 - 1.85 GB)

#define MyAppName "RND2 Offline Document AI"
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
; Local binaries: bin/llama-server.exe (+ optional bin/tesseract/*)
Source: "..\..\bin\*"; DestDir: "{app}\bin"; Flags: ignoreversion recursesubdirs createallsubdirs
; Vendored offline models:
;   models/llm/qwen2.5-3b-instruct-q3_k_s.gguf (~1.40 GB)
;   models/reranker/bge-reranker-base-int8/*   (~270 MB)
;   models/embeddings/bge-small-en-v1.5-int8/* (~35 MB)
Source: "..\..\models\*"; DestDir: "{app}\models"; Flags: ignoreversion recursesubdirs createallsubdirs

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
