import ipaddress
import os
import re
from contextvars import ContextVar
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from pydantic_settings import BaseSettings, SettingsConfigDict


_BLOCKED_PORTS = {21, 22, 23, 25, 53, 110, 143, 445}
_PLACEHOLDER_MARKERS = (
    "FRIEND_IP",
    "YOUR_IP",
    "PLACEHOLDER",
    "REPLACE_ME",
    "CHANGEME",
    "X.X.X.X",
    "EXAMPLE_IP",
)
_HOST_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$", re.I)


def _valid_http_port(parsed, *, require_explicit: bool = False) -> bool:
    try:
        port = parsed.port
    except ValueError:
        return False
    if port is None:
        return not require_explicit
    return 1 <= port <= 65535 and port not in _BLOCKED_PORTS


def _clean_url_check(url: str) -> bool:
    raw = str(url or "")
    if not raw or any(ch.isspace() for ch in raw):
        return False
    parsed = urlparse(raw)
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        return False
    if parsed.path not in ("", "/"):
        return False
    netloc_tail = parsed.netloc.rsplit("]", 1)[-1]
    if ":" in netloc_tail:
        port_part = netloc_tail.split(":", 1)[1]
        if not port_part.isdigit():
            return False
    return True


def validate_loopback_url(url: str) -> bool:
    """Return True only for an HTTP endpoint bound to a loopback host."""
    try:
        if not _clean_url_check(url):
            return False
        parsed = urlparse(url)
        if parsed.scheme != "http" or not parsed.hostname or not _valid_http_port(parsed):
            return False

        host = parsed.hostname.lower()
        if host == "localhost" or host.endswith(".localhost"):
            return True

        return ipaddress.ip_address(host).is_loopback

    except (ValueError, TypeError):
        return False


def is_placeholder_ollama_url(url: str) -> bool:
    raw = str(url or "").strip()
    if not raw or any(ch in raw for ch in ("<", ">", "{", "}")) or any(ch.isspace() for ch in raw):
        return True
    upper = raw.upper()
    if any(marker in upper for marker in _PLACEHOLDER_MARKERS):
        return True
    return False


def normalize_ollama_url(url: str) -> str:
    """Normalize bare host/IP values like '192.168.1.50:11434' to 'http://192.168.1.50:11434'."""
    raw = str(url or "").strip().rstrip("/")
    if not raw or is_placeholder_ollama_url(raw):
        return raw
    if any(ch.isspace() for ch in raw):
        return raw
    had_scheme = "://" in raw
    if not had_scheme:
        raw = f"http://{raw}"
    parsed = urlparse(raw)
    try:
        parsed_port = parsed.port
    except ValueError:
        return raw
    if not had_scheme and parsed.scheme == "http" and parsed.hostname and parsed_port is None and ":" not in parsed.netloc.split("]")[-1]:
        return f"http://{parsed.netloc}:11434{parsed.path}".rstrip("/")
    return raw


def is_private_lan_host(host: str) -> bool:
    """True for RFC1918/link-local LAN IPs or .local / single-label LAN hostnames (not loopback)."""
    clean = (host or "").strip().lower().rstrip(".")
    if not clean or clean in {"localhost", "0.0.0.0", "::"} or clean.endswith(".localhost"):
        return False
    try:
        ip = ipaddress.ip_address(clean)
        return ip.is_private and not ip.is_loopback and not ip.is_unspecified and not ip.is_link_local
    except ValueError:
        if clean.isdigit():
            return False
        if clean.endswith(".local"):
            labels = clean.split(".")
            return len(labels) >= 2 and all(_HOST_LABEL_RE.match(lbl) and not lbl.isdigit() for lbl in labels[:-1])
        return "." not in clean and bool(_HOST_LABEL_RE.match(clean))


def validate_remote_ollama_url(url: str) -> bool:
    """Return True only for a plain HTTP endpoint with valid port pointing to a non-loopback LAN GPU host."""
    normalized = normalize_ollama_url(url)
    if is_placeholder_ollama_url(normalized) or not _clean_url_check(normalized):
        return False
    try:
        parsed = urlparse(normalized)
        if parsed.scheme != "http" or not parsed.hostname or not _valid_http_port(parsed, require_explicit=True):
            return False
        if validate_loopback_url(normalized):
            return False
        return is_private_lan_host(parsed.hostname)
    except (ValueError, TypeError):
        return False


def _extract_host_only(raw_host: str) -> str:
    clean = str(raw_host or "").strip().lower()
    if not clean or any(ch.isspace() for ch in clean) or "/" in clean or "@" in clean:
        return ""
    if clean.startswith("["):
        end = clean.find("]")
        if end == -1:
            return ""
        rest = clean[end + 1 :]
        if rest and (not rest.startswith(":") or not rest[1:].isdigit()):
            return ""
        return clean[1:end]
    if clean.count(":") == 1:
        host_part, port_part = clean.split(":", 1)
        if not port_part.isdigit():
            return ""
        return host_part
    return clean


def is_allowed_request_host(raw_host: str, *, allow_lan: bool = True) -> bool:
    """Allow loopback hosts and (when enabled) private LAN IPs/hostnames while rejecting public hosts."""
    host = _extract_host_only(raw_host)
    if not host:
        return False
    if host in {"localhost", "127.0.0.1", "::1", "testserver"} or host.endswith(".localhost"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_loopback:
            return True
        return bool(allow_lan and ip.is_private and not ip.is_unspecified and not ip.is_link_local)
    except ValueError:
        return bool(allow_lan and is_private_lan_host(host))


def validate_ollama_url(url: str, *, allow_loopback: bool = False) -> bool:
    """Validate configured Ollama URL: strictly LAN GPU by default, loopback only when explicitly opted out."""
    if validate_remote_ollama_url(url):
        return True
    if not allow_loopback:
        return False
    normalized = normalize_ollama_url(url)
    if not _clean_url_check(normalized):
        return False
    parsed = urlparse(normalized)
    return bool(validate_loopback_url(normalized) and _valid_http_port(parsed, require_explicit=True))


def validate_ollama_runtime_config(cfg: Any = None, *, env_host: str | None = None) -> str:
    """Centralized startup/runtime validator for remote Ollama generation configuration.

    Both ``run.py`` and ``uvicorn app.main:app`` enforce this single rule set.
    """
    target = cfg if cfg is not None else settings
    llm_backend = str(getattr(target, "llm_backend", "ollama") or "").strip().lower()
    require_remote = bool(getattr(target, "require_remote_ollama", True))
    raw_env = (env_host if env_host is not None else os.environ.get("OLLAMA_HOST", ""))
    raw_cfg = str(getattr(target, "ollama_host", "") or "").strip()
    raw_base = str(getattr(target, "ollama_base_url", "") or "").strip()

    if raw_base and raw_base != raw_cfg:
        raw = raw_base
    elif raw_cfg:
        raw = raw_cfg
    elif str(raw_env or "").strip():
        raw = str(raw_env).strip()
    else:
        raw = raw_base

    if require_remote and llm_backend != "ollama":
        raise ValueError(
            f"Unsupported LLM_BACKEND={llm_backend!r} when REQUIRE_REMOTE_OLLAMA=true. "
            "Set LLM_BACKEND=ollama and configure OLLAMA_HOST=http://<FRIEND_IP>:11434."
        )

    if not raw or not str(raw).strip():
        if require_remote:
            raise ValueError(
                "OLLAMA_HOST is empty or whitespace-only while REQUIRE_REMOTE_OLLAMA=true. "
                "Local localhost/CPU Ollama fallback is disabled. "
                "Set OLLAMA_HOST=http://<FRIEND_IP>:11434 in .env before starting the server."
            )
        return ""

    if is_placeholder_ollama_url(raw):
        raise ValueError(
            f"OLLAMA_HOST contains an unconfigured placeholder ({raw!r}). "
            "Replace it with your friend's remote LAN IP, e.g. OLLAMA_HOST=http://192.168.1.50:11434."
        )

    normalized = normalize_ollama_url(raw)
    if validate_loopback_url(normalized) and require_remote:
        raise ValueError(
            f"OLLAMA_HOST/OLLAMA_BASE_URL ({normalized}) points to local CPU / loopback address "
            "(localhost/127.0.0.1/::1), which is forbidden when REQUIRE_REMOTE_OLLAMA=true. "
            "Set OLLAMA_HOST=http://<FRIEND_IP>:11434 in .env."
        )

    if not _clean_url_check(normalized):
        raise ValueError(
            f"Invalid OLLAMA_HOST format ({raw!r}): whitespace, paths, query strings, credentials, or malformed ports are not allowed. "
            "Expected format: http://192.168.1.50:11434."
        )

    parsed = urlparse(normalized)
    if parsed.scheme != "http":
        raise ValueError(
            f"Invalid OLLAMA_HOST URL scheme ({parsed.scheme or 'missing'}): only plain http:// is supported "
            "(e.g. http://192.168.1.50:11434)."
        )
    if not parsed.hostname:
        raise ValueError(
            f"Invalid OLLAMA_HOST ({raw!r}): missing hostname/IP. Expected e.g. http://192.168.1.50:11434."
        )
    if not _valid_http_port(parsed, require_explicit=True):
        raise ValueError(
            f"Missing or invalid port in OLLAMA_HOST ({raw!r}). "
            "Specify an explicit non-blocked HTTP port such as :11434 (e.g. http://192.168.1.50:11434)."
        )

    if not validate_ollama_url(normalized, allow_loopback=not require_remote):
        raise ValueError(
            f"OLLAMA_HOST ({normalized}) must resolve to a valid private LAN GPU host/IP "
            "(e.g. http://192.168.1.50:11434)."
        )
    return normalized.rstrip("/")


ROOT = Path(__file__).resolve().parents[2]
_CTOR_FIELDS: ContextVar[frozenset[str]] = ContextVar("_CTOR_FIELDS", default=frozenset())


class Settings(BaseSettings):
    def __init__(self, **values: Any) -> None:
        token = _CTOR_FIELDS.set(frozenset(values.keys()))
        try:
            super().__init__(**values)
        finally:
            _CTOR_FIELDS.reset(token)

    # REMOTE / LOCAL LLM CONFIGURATION

    llm_backend: str = "ollama"  # "ollama" (remote GPU or local PC) or "llama_cpp"
    ollama_target: str = ""  # "", "local", or "remote"
    ollama_local_host: str = "http://127.0.0.1:11434"
    ollama_remote_host: str = ""
    require_remote_ollama: bool = True
    allow_lan_access: bool = False
    api_access_token: str = ""
    rate_limit_requests_per_minute: int = 120
    ollama_keep_alive: str = "30m"
    embedding_backend: str = "onnx"  # "onnx" (local 384d) or "ollama" (remote GPU)
    embedding_model_path: str = "./models/embeddings/bge-small-en-v1.5-int8"
    reranker_backend: str = "onnx"  # "onnx" or "sentence_transformers"
    ollama_host: str = ""
    ollama_base_url: str = ""
    llm_threads: int = 4
    onnx_threads: int = 3

    # Pinned supported generation model on Ollama.
    generation_model: str = "qwen2.5:3b"

    # No separate verifier model is loaded. Optional LLM verification, when
    # explicitly enabled, reuses generation_model so no second model is needed.

    # Keep the existing embedding model to maintain
    # compatibility with the existing ChromaDB vectors.
    embedding_model: str = "bge-small-en-v1.5-int8"

    temperature: float = 0.0
    ollama_connect_timeout: float = 0.1
    timeout: int = 300

    # Generation limits
    answer_max_tokens: int = 480
    verify_max_tokens: int = 128
    # Hard end-to-end query latency ceiling (seconds) even when num_predict=-1
    max_query_latency_seconds: float = 150.0

    # Dynamic query-based output token budgeting (generation stage only)
    dynamic_output_budget_enabled: bool = True
    default_output_tokens: int = 352
    min_output_tokens: int = 128
    max_output_tokens: int = 512
    budget_simple_factual_tokens: int = 128
    budget_definition_tokens: int = 128
    # -1 means no artificial output token limit (stop naturally when complete)
    budget_short_explanation_tokens: int = -1
    budget_normal_explanation_tokens: int = -1
    budget_analytical_tokens: int = -1
    budget_multi_part_tokens: int = -1
    budget_comparison_tokens: int = 320
    budget_detailed_comparison_tokens: int = 384

    # Evidence selection weights & thresholds (configurable; zero domain hardcoding)
    evidence_rel_weight: float = 0.78
    evidence_cov_weight: float = 0.27
    evidence_dup_penalty: float = 0.20
    evidence_same_page_dup_penalty: float = 0.65
    evidence_doc_diversity_weight: float = 0.40
    evidence_page_diversity_weight: float = 0.04
    evidence_page1_min_ratio: float = 0.25
    evidence_sim_prefix_chars: int = 600
    evidence_jaccard_min: float = 0.30
    evidence_quick_ratio_min: float = 0.45
    evidence_same_page_dup_ratio: float = 0.55
    evidence_same_page_skip_ratio: float = 0.72
    custom_acronyms_json: str = ""

    # --------------------------------------------------
    # APPLICATION DATA PATHS
    # --------------------------------------------------

    data_path: Path = ROOT / "data"

    uploads_path: Path | None = None
    extracted_path: Path | None = None
    chroma_path: Path | None = None
    metadata_path: Path | None = None
    logs_path: Path | None = None
    jobs_path: Path | None = None
    sqlite_path: Path | None = None

    # --------------------------------------------------
    # CHROMADB CONFIGURATION
    # --------------------------------------------------

    collection_name: str = "document_chunks"

    # Chunk configuration (character-based if the
    # existing splitter consumes character lengths).
    chunk_size: int = 1200
    chunk_overlap: int = 180

    # --------------------------------------------------
    # SEMANTIC RETRIEVAL
    # --------------------------------------------------

    # Final number of evidence chunks sent to generation. Four keeps prompt
    # prefill bounded on low-memory local machines; raise only after evaluating
    # retrieval recall and answer latency on the target corpus.
    top_k: int = 6

    # Retrieve additional candidates before ranking.
    retrieval_candidate_multiplier: int = 15

    # Similarity filtering.
    # Confirm whether your retrieval code uses similarity
    # scores or distance scores before changing this.
    min_similarity: float = 0.25

    # --------------------------------------------------
    # HYBRID RETRIEVAL
    # --------------------------------------------------

    # Balance semantic and lexical retrieval.
    hybrid_lexical_weight: float = 0.45

    # Number of lexical candidates.
    lexical_candidate_limit: int = 120

    # Reciprocal-rank-fusion route weights. Equal weights are the validated
    # default: on the 94-query route ablation, de-emphasizing the dense route
    # improved fusion-only ordering (lexical-dominant exact@10 85.1% vs equal
    # 77.7%), but after cross-encoder reranking the equal weighting was best on
    # the hard-case subset (exact@10 59.3%, page@10 66.7%), because the reranker
    # already promotes the top dense/keyword/fusion candidates into its window.
    # Keep equal weights unless a new full reranked ablation proves otherwise.
    rrf_dense_weight: float = 1.0
    rrf_lexical_weight: float = 1.25
    rrf_hybrid_weight: float = 1.0

    # --------------------------------------------------
    # EMBEDDING CONFIGURATION
    # --------------------------------------------------

    embedding_batch_size: int = 32

    # --------------------------------------------------
    # RERANKER CONFIGURATION
    # --------------------------------------------------

    # Reranking is a mandatory pipeline stage: after RRF, a local BGE
    # cross-encoder scores every (query, retrieved chunk) pair. sentence-transformers
    # and the model below must be available or the app raises instead of degrading.

    # BGE cross-encoder model id, used when reranker_model_path is not set.
    reranker_model: str = "BAAI/bge-reranker-base"

    # Optional path to a locally vendored BGE model directory. When set the model
    # is loaded from here with no network access; when empty the model id above
    # is used (still offline: the loader never contacts a remote hub).
    reranker_model_path: str = "./models/reranker/bge-reranker-base-int8"

    # Blend weight between the cross-encoder score and the deterministic cue
    # score: final = weight * bge + (1 - weight) * deterministic. The deterministic
    # cue signals are always computed because downstream evidence selection and
    # list completion rely on them.
    reranker_bge_weight: float = 0.7

    # Cross-encoder token window. Index chunks are ~1200 characters (~300 tokens),
    # so a 256-token window silently dropped the final ~15% of most chunks, which
    # is where numeric tables and trailing executive/CFO lines often live. 384
    # covers the full chunk; the query-focused window fallback below handles any
    # chunk that still exceeds it.
    reranker_max_length: int = 384
    # Characters of the query-focused window used only when a chunk is longer than
    # the cross-encoder window can represent. Bounds per-candidate rerank cost.
    reranker_window_chars: int = 1400
    # Base number of candidates admitted to the cross-encoder window. Route-strong
    # promotion can add more; the cap below bounds the total pair count because the
    # INT8 cross-encoder runs at only ~4 pairs/second on a 4-core CPU.
    reranker_pool_size: int = 24
    # Hard cap on (query, chunk) pairs scored per query. 0 keeps the unbounded
    # behavior. Route-strong candidates are admitted first, then the deterministic
    # pool; displaced candidates remain in the result tail without cross-encoding.
    reranker_max_bge_pairs: int = 0

    # --------------------------------------------------
    # DOCUMENT PROCESSING
    # --------------------------------------------------

    max_file_mb: int = 200
    max_batch_mb: int = 500
    max_upload_files: int = 50

    ingestion_workers: int = 2

    # Local LLM inference should be serialized to avoid
    # memory pressure on limited hardware.
    inference_concurrency: int = 1

    # Maximum time an interactive or ingestion request may wait for a local
    # inference slot before failing with an actionable queue-timeout error.
    # This is separate from TIMEOUT, which only bounds the HTTP request itself.
    inference_queue_timeout_seconds: float = 30.0

    tesseract_cmd: str = "tesseract"
    # Matches OCR_ENABLED in .env. Image-only pages are common in the supported
    # corpus, so OCR is on by default; set tesseract_cmd (or put Tesseract on
    # PATH) in environments where the binary is not installed at the .env path.
    ocr_enabled: bool = True

    max_pdf_pages: int = 5000
    max_image_pixels: int = 40_000_000
    ocr_timeout_seconds: int = 45

    # Archive and queue resource guardrails for local document processing.
    max_archive_uncompressed_mb: int = 256
    max_archive_compression_ratio: float = 200.0
    max_archive_entries: int = 10000
    max_pending_jobs: int = 50
    max_pending_upload_mb: int = 1000
    max_data_storage_mb: int = 20480

    extraction_block_rows: int = 1000
    max_question_parts: int = 10

    # LLM CONTEXT CONFIGURATION

    max_context_chars: int = 9200
    model_context_tokens: int = 5120
    context_safety_tokens: int = 400
    context_chars_per_token: float = 2.6

    # Selective verification keeps the single-model verifier for risky drafts.
    # VERIFY_ANSWERS remains a legacy override: true=always, false=off.
    verification_mode: str = "selective"
    verify_answers: bool | None = None
    llm_query_understanding_enabled: bool = False
    query_understanding_max_tokens: int = 120

    # CACHE CONFIGURATION


    cache_enabled: bool = False
    persistent_cache_enabled: bool = False
    cache_ttl_seconds: int = 345600
    cache_max_entries: int = 2000

    semantic_retrieval_threshold: float = 0.94

    # Keep semantic answer caching disabled because
    # similar questions may have different meanings.
    semantic_answer_cache_enabled: bool = False
    semantic_answer_threshold: float = 0.975

    # RECOVERY

    recovery_on_startup: bool = True
    # ENVIRONMENT CONFIGURATION


    model_config = SettingsConfigDict(
        env_file=ROOT / ".env",
        extra="ignore",
        case_sensitive=False
    )


    # INITIALIZATION AND PATH VALIDATION

    def model_post_init(self, __context: Any) -> None:
        raw_target = str(getattr(self, "ollama_target", "") or "").strip().lower()
        local_host = normalize_ollama_url(str(getattr(self, "ollama_local_host", "") or "http://127.0.0.1:11434"))
        remote_host = normalize_ollama_url(str(getattr(self, "ollama_remote_host", "") or ""))
        self.ollama_local_host = local_host
        self.ollama_remote_host = remote_host

        ctor_fields = _CTOR_FIELDS.get()
        env_explicit_host_or_remote = (
            ("OLLAMA_HOST" in os.environ or "REQUIRE_REMOTE_OLLAMA" in os.environ)
            and "OLLAMA_TARGET" not in os.environ
        )
        ctor_explicit_host_or_remote = (
            bool(ctor_fields & {"ollama_host", "ollama_base_url", "require_remote_ollama"})
            and "ollama_target" not in ctor_fields
        )
        if raw_target and (
            "ollama_target" in ctor_fields
            or "OLLAMA_TARGET" in os.environ
            or (not env_explicit_host_or_remote and not ctor_explicit_host_or_remote)
        ):
            if raw_target not in ("local", "remote"):
                raise ValueError(
                    f"Unsupported OLLAMA_TARGET={raw_target!r}. Expected 'local' or 'remote'."
                )
            self.ollama_target = raw_target
            if raw_target == "local":
                self.require_remote_ollama = False
                raw_ollama = local_host
            else:
                self.require_remote_ollama = True
                raw_ollama = remote_host or (self.ollama_host or "").strip() or (self.ollama_base_url or "").strip()
        else:
            self.ollama_target = raw_target
            raw_ollama = (self.ollama_host or "").strip() or (self.ollama_base_url or "").strip()

        normalized_ollama = normalize_ollama_url(raw_ollama)
        self.ollama_host = normalized_ollama
        self.ollama_base_url = normalized_ollama

        if self.require_remote_ollama:
            self.ollama_host = validate_ollama_runtime_config(self)
            self.ollama_base_url = self.ollama_host
        elif normalized_ollama and not validate_ollama_url(normalized_ollama, allow_loopback=True):
            raise ValueError(f"Invalid OLLAMA_HOST/OLLAMA_BASE_URL ({normalized_ollama!r}).")

        configured_data_path = Path(
            self.data_path
        ).expanduser()

        self.data_path = (
            configured_data_path
            if configured_data_path.is_absolute()
            else ROOT / configured_data_path
        ).resolve()

        defaults = {
            "uploads_path": self.data_path / "uploads",
            "extracted_path": self.data_path / "extracted",
            "chroma_path": self.data_path / "chroma_db",
            "metadata_path": self.data_path / "metadata",
            "logs_path": self.data_path / "logs",
            "jobs_path": self.data_path / "jobs",
            "sqlite_path": (
                self.data_path / "metadata" / "documents.sqlite3"
            ),
        }

        for key, default in defaults.items():

            value = getattr(self, key)

            if value is not None:
                path = Path(value).expanduser()

                setattr(
                    self,
                    key,
                    path if path.is_absolute()
                    else (ROOT / path).resolve()
                )

            else:
                setattr(self, key, default.resolve())

        if self.embedding_model_path:
            p = Path(self.embedding_model_path).expanduser()
            self.embedding_model_path = str(p if p.is_absolute() else (ROOT / p).resolve())

        if self.reranker_model_path:
            p = Path(self.reranker_model_path).expanduser()
            self.reranker_model_path = str(p if p.is_absolute() else (ROOT / p).resolve())

        # Cap worker threads safely to available CPUs; default 3 leaves 1 core for OS/UI on 4-core hosts
        cpu_cap = max(2, int(os.cpu_count() or 4))
        self.llm_threads = max(1, min(int(self.llm_threads or 4), cpu_cap))
        self.onnx_threads = max(1, min(int(self.onnx_threads or 3), cpu_cap))
        self.verification_mode = str(self.verification_mode or "selective").strip().lower()
        if self.verification_mode not in {"off", "selective", "always"}:
            raise ValueError("VERIFICATION_MODE must be off, selective, or always.")
        if self.verify_answers is not None:
            self.verification_mode = "always" if bool(self.verify_answers) else "off"
        self.ingestion_workers = max(1, min(int(self.ingestion_workers or 2), max(2, cpu_cap // 2)))
        self.min_output_tokens = max(32, int(self.min_output_tokens or 128))
        self.max_output_tokens = max(self.min_output_tokens, int(self.max_output_tokens or 512))
        self.default_output_tokens = max(
            self.min_output_tokens,
            min(int(self.default_output_tokens or 352), self.max_output_tokens),
        )
        thread_str = str(self.onnx_threads)
        for env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ.setdefault(env_key, thread_str)


def resolve_verification_mode(cfg: "Settings | None" = None) -> str:
    """Return the single authoritative verification mode ('off', 'selective', or 'always')."""
    target = settings if cfg is None else cfg
    legacy = getattr(target, "verify_answers", None)
    if legacy is not None:
        return "always" if bool(legacy) else "off"
    mode = str(getattr(target, "verification_mode", "selective") or "selective").strip().lower()
    return mode if mode in {"off", "selective", "always"} else "selective"


settings = Settings()
