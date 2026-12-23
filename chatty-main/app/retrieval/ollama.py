"""Ollama client with actionable diagnostics for local model failures."""
import json
import logging
import math
import os
import re
import time
from contextlib import contextmanager
from threading import BoundedSemaphore
from urllib.parse import urlparse
import requests

_ORIG_REQUESTS_GET = requests.get
_ORIG_REQUESTS_POST = requests.post


def _ollama_get(url: str, **kwargs):
    """Issue a GET request bypassing env proxies for direct LAN Ollama connections."""
    if requests.get is _ORIG_REQUESTS_GET:
        with requests.Session() as sess:
            sess.trust_env = False
            return sess.get(url, **kwargs)
    return requests.get(url, **kwargs)


def _ollama_post(url: str, **kwargs):
    """Issue a POST request bypassing env proxies for direct LAN Ollama connections."""
    if requests.post is _ORIG_REQUESTS_POST:
        with requests.Session() as sess:
            sess.trust_env = False
            return sess.post(url, **kwargs)
    return requests.post(url, **kwargs)
from app.core.config import (
    settings,
    is_placeholder_ollama_url,
    normalize_ollama_url,
    validate_loopback_url,
    validate_ollama_runtime_config,
    validate_ollama_url,
)

logger = logging.getLogger(__name__)

# Keep inference requests bounded so one client doesn't flood the remote GPU queue.
_MODEL_SLOT = BoundedSemaphore(value=max(1, int(settings.inference_concurrency)))
_REMOTE_CHECK_HELP = (
    "Run `ollama ps` on the remote GPU machine to inspect PROCESSOR (GPU/CPU) allocation, "
    "VRAM usage, and active context length; verify CUDA/ROCm drivers if running on CPU."
)


class OllamaUnavailableError(RuntimeError):
    """Raised when the configured remote Ollama server or model cannot be reached/used."""


def _lan_timeout(read_timeout=None) -> tuple[float, float]:
    """Return (connect_timeout, read_timeout) suited for Wi-Fi LAN GPU inference."""
    connect = max(2.0, float(getattr(settings, "ollama_connect_timeout", 10.0) or 10.0))
    read = max(5.0, float(settings.timeout if read_timeout is None else read_timeout))
    return (connect, read)


def _safe_endpoint(url: str) -> str:
    """Return scheme://host:port without credentials, query, or path."""
    if not url:
        return ""
    try:
        p = urlparse(str(url))
        if p.scheme and p.hostname:
            host = f"[{p.hostname}]" if ":" in p.hostname else p.hostname
            return f"{p.scheme}://{host}:{p.port}" if p.port else f"{p.scheme}://{host}"
    except Exception:
        pass
    return str(url).split("?", 1)[0]


def _resolve_ollama_base_url() -> str:
    """Resolve and strictly validate the Ollama base URL without silent localhost CPU fallback."""
    env_host = str(os.environ.get("OLLAMA_HOST") or "").strip()
    cfg_host = str(getattr(settings, "ollama_host", "") or "").strip()
    cfg_base = str(getattr(settings, "ollama_base_url", "") or "").strip()

    # Respect monkeypatched settings.ollama_base_url / ollama_host in tests while keeping env OLLAMA_HOST authoritative at runtime.
    if cfg_base and cfg_base != cfg_host:
        raw = cfg_base
    elif env_host:
        raw = env_host
    else:
        raw = cfg_host or cfg_base

    class _ProxyCfg:
        llm_backend = getattr(settings, "llm_backend", "ollama")
        require_remote_ollama = bool(getattr(settings, "require_remote_ollama", True))
        ollama_host = raw
        ollama_base_url = raw

    # Preserve existing llama_cpp rejection message cleanly for callers/tests checking LLM_BACKEND.
    llm_backend = str(_ProxyCfg.llm_backend or "ollama").strip().lower()
    if llm_backend == "llama_cpp" and _ProxyCfg.require_remote_ollama:
        if raw and not is_placeholder_ollama_url(raw) and not validate_loopback_url(normalize_ollama_url(raw)):
            return normalize_ollama_url(raw).rstrip("/")

    try:
        return validate_ollama_runtime_config(_ProxyCfg, env_host="")
    except ValueError as exc:
        raise OllamaUnavailableError(str(exc)) from exc

def _validate_embedding_vectors(vectors, expected_count):
    """Reject malformed vectors before they reach the persistent vector store."""
    if not isinstance(vectors, list) or len(vectors) != expected_count:
        raise OllamaUnavailableError(
            "Ollama returned an unexpected number of embeddings."
        )
    dimension = None
    for index, vector in enumerate(vectors):
        if not isinstance(vector, list) or not vector:
            raise OllamaUnavailableError(
                f"Ollama returned an empty or malformed embedding at batch item {index}."
            )
        if dimension is None:
            dimension = len(vector)
        elif len(vector) != dimension:
            raise OllamaUnavailableError(
                "Ollama returned embeddings with inconsistent dimensions."
            )
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in vector
        ):
            raise OllamaUnavailableError(
                f"Ollama returned a non-numeric or non-finite embedding at batch item {index}."
            )
    return vectors



@contextmanager
def _model_slot(operation):
    """Acquire the shared local-inference slot with a bounded queue wait.

    The HTTP timeout does not cover time spent waiting for this semaphore. A
    separate deadline prevents chat requests from appearing hung behind long
    embedding or generation work.
    """
    timeout = max(0.0, float(getattr(settings, "inference_queue_timeout_seconds", 30.0)))
    wait_started = time.perf_counter()
    acquired = _MODEL_SLOT.acquire(timeout=timeout)
    wait_seconds = time.perf_counter() - wait_started
    if not acquired:
        logger.warning(
            "Ollama inference queue timeout: operation=%s wait_seconds=%.3f limit_seconds=%.3f",
            operation, wait_seconds, timeout,
        )
        raise OllamaUnavailableError(
            f"Timed out waiting for the local inference queue ({operation}) after "
            f"{timeout:g} seconds. Another Ollama request is still running. "
            "Wait for the current ingestion or generation task to finish, then retry."
        )
    logger.info(
        "Ollama inference slot acquired: operation=%s queue_wait_seconds=%.3f",
        operation, wait_seconds,
    )
    try:
        yield wait_seconds
    finally:
        _MODEL_SLOT.release()


def inference_slot(operation="inference"):
    """Public alias for the shared local-inference slot.

    Reused by the optional local BGE reranker so it cannot run concurrently
    with Ollama generation/embedding and breach the host memory budget.
    """
    return _model_slot(operation)


def _model_names(base_url: str | None = None):
    url = (base_url or _resolve_ollama_base_url()).rstrip("/")
    try:
        response = _ollama_get(f"{url}/api/tags", timeout=_lan_timeout(15.0))
        response.raise_for_status()
        return [item.get("name", "") for item in response.json().get("models", [])]
    except requests.RequestException as exc:
        if validate_loopback_url(url):
            raise OllamaUnavailableError(
                f"Cannot connect to local PC Ollama at {url}. "
                f"Start Ollama on this PC (open the Ollama app or run `ollama serve`). Original error: {exc}"
            ) from exc
        raise OllamaUnavailableError(
            f"Cannot connect to remote Ollama GPU server at {url}. "
            "Check your friend's Wi-Fi IP in OLLAMA_HOST (.env), confirm Ollama is listening on 0.0.0.0:11434, "
            f"and verify Wi-Fi connectivity (no local CPU fallback). Original error: {exc}"
        ) from exc
    except (ValueError, AttributeError) as exc:
        raise OllamaUnavailableError(
            f"Remote Ollama at {url} responded with an unexpected /api/tags payload."
        ) from exc


def _has_model(names, configured):
    # Ollama's /api/tags normally returns names including the tag, e.g. gemma2:2b.
    if configured in names or f"{configured}:latest" in names:
        return True
    if ":" not in configured:
        return any(name.split(":")[0] == configured for name in names)
    return False


def _model_match_entry(entries: list[dict], configured: str) -> dict | None:
    if not entries or not configured:
        return None
    target = configured.strip()
    for entry in entries:
        name = str(entry.get("name") or entry.get("model") or "").strip()
        if name == target or name == f"{target}:latest":
            return entry
    if ":" not in target:
        base = target.split(":", 1)[0]
        for entry in entries:
            name = str(entry.get("name") or entry.get("model") or "").strip()
            if name.split(":", 1)[0] == base:
                return entry
    return None


def _as_optional_int(value) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def classify_gpu_offload(ps_entry: dict | None) -> dict:
    """Classify remote Ollama model execution device strictly from /api/ps runtime fields."""
    if not isinstance(ps_entry, dict):
        return {
            "model_loaded": False,
            "gpu_status": "not_loaded",
            "size_bytes": None,
            "size_vram_bytes": None,
            "vram_ratio": None,
        }
    size_bytes = _as_optional_int(ps_entry.get("size"))
    vram_bytes = _as_optional_int(ps_entry.get("size_vram"))
    if size_bytes is None or size_bytes <= 0 or vram_bytes is None or vram_bytes < 0:
        return {
            "model_loaded": True,
            "gpu_status": "unknown",
            "size_bytes": size_bytes,
            "size_vram_bytes": vram_bytes,
            "vram_ratio": None,
        }
    ratio = round(min(1.0, vram_bytes / size_bytes), 4)
    if vram_bytes == 0:
        gpu_status = "cpu_only"
    elif vram_bytes >= size_bytes:
        gpu_status = "gpu_full"
    else:
        gpu_status = "gpu_partial"
    return {
        "model_loaded": True,
        "gpu_status": gpu_status,
        "size_bytes": size_bytes,
        "size_vram_bytes": vram_bytes,
        "vram_ratio": ratio,
    }


def _parse_show_metadata(show_payload: dict | None) -> dict:
    """Extract model architectural metadata from /api/show (non-runtime metadata only)."""
    if not isinstance(show_payload, dict):
        return {
            "authoritative_runtime": False,
            "model_max_context_length": None,
            "show_num_ctx": None,
            "parameter_size": None,
            "quantization_level": None,
        }
    details = show_payload.get("details") if isinstance(show_payload.get("details"), dict) else {}
    model_info = show_payload.get("model_info") if isinstance(show_payload.get("model_info"), dict) else {}
    arch_ctx = None
    for k, v in model_info.items():
        if str(k).endswith("context_length"):
            parsed_val = _as_optional_int(v)
            if parsed_val and parsed_val > 0:
                arch_ctx = parsed_val
                break
    params_text = str(show_payload.get("parameters") or "")
    m_ctx = re.search(r"(?im)^\s*num_ctx\s+(\d+)\b", params_text)
    show_num_ctx = int(m_ctx.group(1)) if m_ctx else None
    return {
        "authoritative_runtime": False,
        "model_max_context_length": arch_ctx,
        "show_num_ctx": show_num_ctx,
        "parameter_size": details.get("parameter_size"),
        "quantization_level": details.get("quantization_level"),
    }


def verify_runtime_context(
    configured_ctx: int,
    ps_entry: dict | None,
    show_meta: dict | None,
    request_options: dict | None,
) -> dict:
    """Verify request num_ctx, /api/ps runtime context_length, and /api/show limits."""
    req_ctx = _as_optional_int((request_options or {}).get("num_ctx"))
    ps_ctx = _as_optional_int((ps_entry or {}).get("context_length")) if isinstance(ps_entry, dict) else None
    arch_ctx = (show_meta or {}).get("model_max_context_length")
    warnings = []
    if req_ctx != configured_ctx:
        warnings.append(
            f"Generation options num_ctx={req_ctx} does not match MODEL_CONTEXT_TOKENS={configured_ctx}."
        )
        status_val = "mismatch"
    elif arch_ctx is not None and arch_ctx < configured_ctx:
        warnings.append(
            f"Model architectural max context ({arch_ctx}) is smaller than MODEL_CONTEXT_TOKENS={configured_ctx}."
        )
        status_val = "mismatch"
    elif ps_ctx is not None:
        if ps_ctx < configured_ctx:
            warnings.append(
                f"Remote runtime /api/ps context_length={ps_ctx} is smaller than requested MODEL_CONTEXT_TOKENS={configured_ctx} (silent reduction)."
            )
            status_val = "mismatch"
        else:
            status_val = "verified_runtime"
    else:
        status_val = "unverified_runtime"
        warnings.append(
            "Remote /api/ps did not expose an active runtime context_length; /api/show metadata cannot prove runtime num_ctx."
        )
    return {
        "configured_num_ctx": configured_ctx,
        "request_num_ctx": req_ctx,
        "runtime_context_length": ps_ctx,
        "model_max_context_length": arch_ctx,
        "show_num_ctx": (show_meta or {}).get("show_num_ctx"),
        "context_verification_status": status_val,
        "warnings": warnings,
    }


def build_generation_options(num_predict=None, model_context_tokens=None, base_url: str | None = None) -> dict:
    """Build generation options guaranteeing configured MODEL_CONTEXT_TOKENS is sent as num_ctx."""
    cap = settings.answer_max_tokens if num_predict is None else num_predict
    ctx_needed = int(settings.model_context_tokens if model_context_tokens is None else model_context_tokens)
    stop_sequences = ["\nANSWER:", "\nQUESTION:", "</EVIDENCE>", "<EVIDENCE>"]
    options = {
        "temperature": settings.temperature,
        "num_ctx": ctx_needed,
        "repeat_penalty": 1.12,
        "top_k": 40,
        "top_p": 0.9,
        "stop": stop_sequences,
    }
    if base_url and validate_loopback_url(base_url):
        cpu_cap = max(2, int(os.cpu_count() or 4))
        options["num_thread"] = max(1, min(int(getattr(settings, "llm_threads", 3) or 3), cpu_cap))
    if cap is not None and int(cap) <= 0:
        # -1 tells Ollama to stop naturally on EOS with no artificial output cap
        options["num_predict"] = -1
    elif cap:
        options["num_predict"] = max(1, int(cap))
    return options


def validate_prompt_context_budget(prompt: str, system_prompt: str = "", max_output_tokens: int | None = None) -> dict:
    """Verify prompt + system instructions + reserved output fits within MODEL_CONTEXT_TOKENS."""
    ctx_limit = max(512, int(settings.model_context_tokens))
    chars_per_tok = max(1.0, float(getattr(settings, "context_chars_per_token", 2.6) or 2.6))
    safety_tokens = max(0, int(getattr(settings, "context_safety_tokens", 400) or 0))
    raw_out = settings.answer_max_tokens if max_output_tokens is None else max_output_tokens
    out_tokens = int(settings.max_output_tokens if int(raw_out) <= 0 else raw_out)
    prompt_chars = len(str(prompt or "")) + len(str(system_prompt or ""))
    estimated_input_tokens = math.ceil(prompt_chars / chars_per_tok)
    total_reserved = estimated_input_tokens + out_tokens + safety_tokens
    return {
        "model_context_tokens": ctx_limit,
        "estimated_input_tokens": estimated_input_tokens,
        "output_tokens": out_tokens,
        "safety_tokens": safety_tokens,
        "estimated_total_tokens": total_reserved,
        "within_budget": total_reserved <= ctx_limit,
    }


def diagnose_remote_ollama(model: str | None = None) -> dict:
    """Inspect /api/tags, /api/ps, /api/show and request options without assuming GPU execution."""
    target_model = model or settings.generation_model
    configured_ctx = int(settings.model_context_tokens)
    try:
        base_url = _resolve_ollama_base_url()
    except OllamaUnavailableError as exc:
        return {
            "remote_endpoint": _safe_endpoint(str(getattr(settings, "ollama_host", "") or getattr(settings, "ollama_base_url", ""))),
            "model": target_model,
            "model_available": False,
            "model_loaded": False,
            "gpu_status": "unknown",
            "size_bytes": None,
            "size_vram_bytes": None,
            "vram_ratio": None,
            "configured_num_ctx": configured_ctx,
            "request_num_ctx": configured_ctx,
            "runtime_context_length": None,
            "model_max_context_length": None,
            "context_verification_status": "unverified_runtime",
            "verification_status": "failed",
            "warnings": [str(exc)],
            "remote_check_instructions": _REMOTE_CHECK_HELP,
        }

    endpoint = _safe_endpoint(base_url)
    warnings: list[str] = []

    try:
        installed_names = _model_names()
    except OllamaUnavailableError as exc:
        return {
            "remote_endpoint": endpoint,
            "model": target_model,
            "model_available": False,
            "model_loaded": False,
            "gpu_status": "unknown",
            "size_bytes": None,
            "size_vram_bytes": None,
            "vram_ratio": None,
            "configured_num_ctx": configured_ctx,
            "request_num_ctx": configured_ctx,
            "runtime_context_length": None,
            "model_max_context_length": None,
            "context_verification_status": "unverified_runtime",
            "verification_status": "failed",
            "warnings": [str(exc)],
            "remote_check_instructions": _REMOTE_CHECK_HELP,
        }

    model_available = _has_model(installed_names, target_model)
    if not model_available:
        warnings.append(f"Model '{target_model}' is not installed on {endpoint}.")

    ps_entry = None
    try:
        ps_resp = _ollama_get(f"{base_url}/api/ps", timeout=_lan_timeout(10.0))
        if ps_resp.status_code == 200:
            ps_json = ps_resp.json()
            ps_models = ps_json.get("models") if isinstance(ps_json, dict) else []
            ps_entry = _model_match_entry(ps_models or [], target_model)
        else:
            warnings.append(f"/api/ps returned HTTP {ps_resp.status_code}; loaded runtime state unavailable.")
    except (requests.RequestException, ValueError, AttributeError) as exc:
        warnings.append(f"/api/ps query failed ({type(exc).__name__}); loaded runtime state unavailable.")

    show_payload = None
    if model_available:
        try:
            show_resp = _ollama_post(
                f"{base_url}/api/show",
                json={"model": target_model},
                timeout=_lan_timeout(10.0),
            )
            if show_resp.status_code == 200:
                show_payload = show_resp.json()
        except (requests.RequestException, ValueError, AttributeError):
            warnings.append("/api/show metadata query unavailable.")

    gpu_info = classify_gpu_offload(ps_entry)
    show_meta = _parse_show_metadata(show_payload)
    req_opts = build_generation_options(model_context_tokens=configured_ctx, base_url=base_url)
    ctx_info = verify_runtime_context(configured_ctx, ps_entry, show_meta, req_opts)
    warnings.extend(ctx_info["warnings"])

    gstat = gpu_info["gpu_status"]
    if gstat == "not_loaded":
        warnings.append(f"Model '{target_model}' is installed but not currently loaded in /api/ps.")
    elif gstat == "cpu_only":
        warnings.append(f"Model '{target_model}' is loaded on CPU only (size_vram=0).")
    elif gstat == "gpu_partial":
        warnings.append(
            f"Model '{target_model}' is only partially offloaded to GPU ({gpu_info['size_vram_bytes']}/{gpu_info['size_bytes']} bytes)."
        )
    elif gstat == "unknown":
        warnings.append("GPU VRAM allocation could not be verified from /api/ps.")

    if not model_available:
        ver_status = "failed"
    elif ctx_info["context_verification_status"] == "mismatch":
        ver_status = "mismatch"
    elif gstat == "gpu_full" and ctx_info["context_verification_status"] == "verified_runtime":
        ver_status = "verified"
    elif gstat in ("cpu_only", "gpu_partial"):
        ver_status = "degraded"
    else:
        ver_status = "unverified"

    needs_help = ver_status in ("failed", "degraded", "unverified", "mismatch")
    return {
        "remote_endpoint": endpoint,
        "installed_models": installed_names,
        "model": target_model,
        "model_available": model_available,
        "model_loaded": gpu_info["model_loaded"],
        "gpu_status": gstat,
        "size_bytes": gpu_info["size_bytes"],
        "size_vram_bytes": gpu_info["size_vram_bytes"],
        "vram_ratio": gpu_info["vram_ratio"],
        "configured_num_ctx": ctx_info["configured_num_ctx"],
        "request_num_ctx": ctx_info["request_num_ctx"],
        "runtime_context_length": ctx_info["runtime_context_length"],
        "model_max_context_length": ctx_info["model_max_context_length"],
        "show_num_ctx": ctx_info["show_num_ctx"],
        "parameter_size": show_meta.get("parameter_size"),
        "quantization_level": show_meta.get("quantization_level"),
        "context_verification_status": ctx_info["context_verification_status"],
        "verification_status": ver_status,
        "warnings": warnings,
        "remote_check_instructions": _REMOTE_CHECK_HELP if needs_help else None,
    }


def preflight_check(required_models: list[str] | None = None, verify_models: bool = True, *, include_diagnostics: bool = False) -> dict:
    """Verify remote GPU Ollama is configured, reachable via GET /api/tags, and has required models."""
    base_url = _resolve_ollama_base_url()
    names = _model_names()
    targets = list(required_models) if required_models is not None else [settings.generation_model]
    if required_models is None and str(getattr(settings, "embedding_backend", "onnx") or "").strip().lower() == "ollama":
        if settings.embedding_model and settings.embedding_model not in targets:
            targets.append(settings.embedding_model)

    if verify_models:
        missing = [m for m in targets if m and not _has_model(names, m)]
        if missing:
            raise OllamaUnavailableError(
                f"Remote GPU Ollama at {base_url} is reachable but missing required model(s): {', '.join(missing)}. "
                f"Run `ollama pull {missing[0]}` on your friend's GPU PC. Available: {', '.join(names[:12]) or 'none'}."
            )
    out = {
        "available": True,
        "remote": not validate_loopback_url(base_url),
        "base_url": base_url,
        "installed_models": names,
        "required_models": targets,
    }
    if include_diagnostics:
        out["diagnostics"] = diagnose_remote_ollama(settings.generation_model)
    return out


def status():
    llm_backend = str(getattr(settings, "llm_backend", "ollama") or "ollama").strip().lower()
    emb_backend = str(getattr(settings, "embedding_backend", "onnx") or "onnx").strip().lower()
    try:
        base_url = _resolve_ollama_base_url()
    except OllamaUnavailableError as exc:
        return {
            "available": False,
            "backend": llm_backend,
            "remote": True,
            "base_url": _safe_endpoint(str(getattr(settings, "ollama_host", "") or getattr(settings, "ollama_base_url", ""))),
            "generation_model": settings.generation_model,
            "generation_model_available": False,
            "embedding_model": settings.embedding_model,
            "embedding_model_available": False,
            "error": str(exc),
        }
    timeout_override = _GENERATION_TIMEOUT_OVERRIDE.get()
    effective_timeout = min(float(settings.timeout), float(timeout_override)) if timeout_override else settings.timeout
    if llm_backend == "llama_cpp":
        try:
            r = _ollama_get(f"{base_url}/health", timeout=_lan_timeout(10.0))
            gen_ok = r.status_code == 200
        except requests.RequestException as exc:
            return {
                "available": False, "backend": "llama_cpp",
                "base_url": base_url,
                "generation_model": settings.generation_model,
                "generation_model_available": False,
                "embedding_model": settings.embedding_model,
                "embedding_model_available": False,
                "error": str(exc),
            }
        emb_readiness = None
        if emb_backend == "onnx":
            from app.retrieval.onnx_embedder import verify_readiness as _verify_emb_onnx
            ep = str(getattr(settings, "embedding_model_path", "") or "").strip()
            emb_readiness = _verify_emb_onnx(ep, initialize=True)
            emb_ok = bool(emb_readiness["ready"])
        else:
            emb_ok = True
        return {
            "available": gen_ok, "backend": "llama_cpp",
            "base_url": base_url,
            "generation_model": settings.generation_model,
            "generation_model_available": gen_ok,
            "embedding_model": settings.embedding_model,
            "embedding_model_available": emb_ok,
            "embedding": emb_readiness or {"ready": emb_ok, "active_backend": emb_backend},
        }
    try:
        diag = diagnose_remote_ollama(settings.generation_model)
        if diag["verification_status"] == "failed" and not diag.get("installed_models") and diag.get("warnings"):
            raise OllamaUnavailableError(diag["warnings"][0])
        names = diag.get("installed_models") or _model_names()
        if emb_backend == "onnx":
            from app.retrieval.onnx_embedder import verify_readiness as _verify_emb_onnx
            ep = str(getattr(settings, "embedding_model_path", "") or "").strip()
            emb_readiness = _verify_emb_onnx(ep, initialize=True)
            emb_ok = bool(emb_readiness["ready"])
        else:
            emb_ok = _has_model(names, settings.embedding_model)
            emb_readiness = {
                "ready": emb_ok,
                "active_backend": emb_backend,
                "files_verified": None,
                "initialized": emb_ok,
                "error": None if emb_ok else f"Embedding model '{settings.embedding_model}' not found in {emb_backend}.",
            }
        return {
            "available": True,
            "backend": "ollama",
            "remote": not validate_loopback_url(base_url),
            "base_url": base_url,
            "installed_models": names,
            "generation_model": settings.generation_model,
            "generation_model_available": _has_model(names, settings.generation_model),
            "embedding_model": settings.embedding_model,
            "embedding_model_available": emb_ok,
            "embedding": emb_readiness,
            "model_loaded": diag["model_loaded"],
            "gpu_status": diag["gpu_status"],
            "vram_allocation": {
                "size_bytes": diag["size_bytes"],
                "size_vram_bytes": diag["size_vram_bytes"],
                "vram_ratio": diag["vram_ratio"],
            },
            "effective_context": {
                "configured_num_ctx": diag["configured_num_ctx"],
                "request_num_ctx": diag["request_num_ctx"],
                "runtime_context_length": diag["runtime_context_length"],
                "model_max_context_length": diag["model_max_context_length"],
                "status": diag["context_verification_status"],
            },
            "verification_status": diag["verification_status"],
            "warnings": diag["warnings"],
            "remote_check_instructions": diag["remote_check_instructions"],
        }
    except OllamaUnavailableError as exc:
        return {
            "available": False,
            "backend": "ollama",
            "remote": not validate_loopback_url(base_url),
            "base_url": _safe_endpoint(base_url),
            "generation_model": settings.generation_model,
            "generation_model_available": False,
            "embedding_model": settings.embedding_model,
            "embedding_model_available": False,
            "error": str(exc),
        }


def _upsert_env_keys(env_path, updates: dict[str, str]) -> None:
    """Update or append KEY=VALUE entries in an env file while keeping comments intact."""
    from pathlib import Path
    target_path = Path(env_path)
    lines = target_path.read_text(encoding="utf-8").splitlines() if target_path.exists() else []
    remaining = dict(updates)
    new_lines = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            new_lines.append(line)
            continue
        key = line.split("=", 1)[0].strip()
        if key in remaining:
            new_lines.append(f"{key}={remaining.pop(key)}")
        else:
            new_lines.append(line)
    for key, val in remaining.items():
        new_lines.append(f"{key}={val}")
    target_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def get_ollama_target_info() -> dict:
    """Return active Ollama target mode ('local' vs 'remote') and saved endpoints."""
    base_url = _safe_endpoint(str(getattr(settings, "ollama_host", "") or getattr(settings, "ollama_base_url", "")))
    raw_target = str(getattr(settings, "ollama_target", "") or "").strip().lower()
    if raw_target not in ("local", "remote"):
        inferred_local = bool(not getattr(settings, "require_remote_ollama", True) and validate_loopback_url(base_url))
        raw_target = "local" if inferred_local else "remote"
    return {
        "target": raw_target,
        "base_url": base_url,
        "require_remote_ollama": bool(getattr(settings, "require_remote_ollama", True)),
        "local_host": normalize_ollama_url(str(getattr(settings, "ollama_local_host", "") or "http://127.0.0.1:11434")),
        "remote_host": normalize_ollama_url(str(getattr(settings, "ollama_remote_host", "") or "")),
        "generation_model": settings.generation_model,
    }


import threading

_TARGET_SWITCH_LOCK = threading.Lock()


def switch_ollama_target(
    target: str,
    *,
    remote_host: str | None = None,
    local_host: str | None = None,
    persist_env: bool = True,
    env_path=None,
) -> dict:
    """Switch active Ollama endpoint between 'local' (own PC) and 'remote' (LAN GPU PC)."""
    with _TARGET_SWITCH_LOCK:
        return _switch_ollama_target_locked(
            target,
            remote_host=remote_host,
            local_host=local_host,
            persist_env=persist_env,
            env_path=env_path,
        )


def _switch_ollama_target_locked(
    target: str,
    *,
    remote_host: str | None = None,
    local_host: str | None = None,
    persist_env: bool = True,
    env_path=None,
) -> dict:
    from app.core.config import ROOT, validate_remote_ollama_url
    mode = str(target or "").strip().lower()
    if mode not in ("local", "remote"):
        raise ValueError(f"Unsupported Ollama target {target!r}. Expected 'local' or 'remote'.")

    saved_local = normalize_ollama_url(
        str(local_host or getattr(settings, "ollama_local_host", "") or "http://127.0.0.1:11434")
    )
    saved_remote = normalize_ollama_url(
        str(remote_host or getattr(settings, "ollama_remote_host", "") or "")
    )
    if not saved_remote and mode == "remote":
        cur_host = normalize_ollama_url(str(getattr(settings, "ollama_host", "") or ""))
        if cur_host and validate_remote_ollama_url(cur_host):
            saved_remote = cur_host

    if mode == "local":
        if not validate_ollama_url(saved_local, allow_loopback=True):
            raise ValueError(f"Invalid local Ollama host {saved_local!r}.")
        active_url = saved_local.rstrip("/")
        require_remote = False
    else:
        class _RemoteCheck:
            llm_backend = getattr(settings, "llm_backend", "ollama")
            require_remote_ollama = True
            ollama_host = saved_remote
            ollama_base_url = saved_remote

        try:
            active_url = validate_ollama_runtime_config(_RemoteCheck, env_host="")
        except ValueError as exc:
            raise OllamaUnavailableError(str(exc)) from exc
        saved_remote = active_url
        require_remote = True

    settings.ollama_target = mode
    settings.ollama_local_host = saved_local.rstrip("/")
    settings.ollama_remote_host = saved_remote.rstrip("/") if saved_remote else ""
    settings.require_remote_ollama = require_remote
    settings.ollama_host = active_url
    settings.ollama_base_url = active_url

    if "OLLAMA_HOST" in os.environ:
        os.environ["OLLAMA_HOST"] = active_url
    if "OLLAMA_TARGET" in os.environ:
        os.environ["OLLAMA_TARGET"] = mode
    if "REQUIRE_REMOTE_OLLAMA" in os.environ:
        os.environ["REQUIRE_REMOTE_OLLAMA"] = "true" if require_remote else "false"

    if persist_env:
        target_env = env_path or (ROOT / ".env")
        updates = {
            "OLLAMA_TARGET": mode,
            "OLLAMA_LOCAL_HOST": settings.ollama_local_host,
            "REQUIRE_REMOTE_OLLAMA": "true" if require_remote else "false",
            "OLLAMA_HOST": active_url,
        }
        if settings.ollama_remote_host:
            updates["OLLAMA_REMOTE_HOST"] = settings.ollama_remote_host
        _upsert_env_keys(target_env, updates)

    info = get_ollama_target_info()
    info["status"] = status()
    return info


def _request_model(model, endpoint, payload, timeout):
    base_url = _resolve_ollama_base_url()
    is_local = "127.0.0.1" in base_url or "localhost" in base_url
    target_label = "Local Ollama" if is_local else "Remote GPU Ollama"
    request_started = time.perf_counter()
    for attempt in range(2):
        try:
            response = _ollama_post(
                f"{base_url}{endpoint}",
                json=payload,
                timeout=_lan_timeout(timeout),
            )
            if response.status_code == 404:
                raise OllamaUnavailableError(
                    f"{target_label} at {base_url} could not find model '{model}'. "
                    f"Run `ollama pull {model}` and verify `/api/tags`. "
                    f"Endpoint response: {response.text[:500]}"
                )
            response.raise_for_status()
            return response.json()
        except OllamaUnavailableError:
            raise
        except requests.ConnectionError as exc:
            err_s = str(exc)
            is_transient = any(tok in err_s for tok in ("RemoteDisconnected", "ConnectionResetError", "ProtocolError"))
            if attempt == 0 and is_transient:
                time.sleep(0.5)
                continue
            hint = "Ensure Ollama is running locally." if is_local else "Check your friend's Wi-Fi IP in OLLAMA_HOST (.env) and Wi-Fi connection (no local CPU fallback)."
            raise OllamaUnavailableError(
                f"Cannot connect to {target_label} at {base_url}. {hint} Original error: {exc}"
            ) from exc
        except requests.Timeout as exc:
            raise OllamaUnavailableError(
                f"{target_label} at {base_url} timed out while using model '{model}' after {timeout} seconds. "
                f"Original error: {exc}"
            ) from exc
        except requests.HTTPError as exc:
            detail = exc.response.text[:700] if exc.response is not None else str(exc)
            low_detail = detail.lower()
            if any(tok in low_detail for tok in ("context length", "num_ctx", "too many tokens", "prompt too long")):
                raise OllamaUnavailableError(
                    f"{target_label} context error for model '{model}' (MODEL_CONTEXT_TOKENS={settings.model_context_tokens}): {detail}"
                ) from exc
            raise OllamaUnavailableError(
                f"{target_label} returned an HTTP error for model '{model}': {detail}"
            ) from exc
        except (ValueError, KeyError) as exc:
            raise OllamaUnavailableError(
                f"{target_label} returned an invalid response for model '{model}': {exc}"
            ) from exc
        finally:
            logger.info(
                "Ollama HTTP request finished: base_url=%s model=%s endpoint=%s elapsed_seconds=%.3f",
                base_url, model, endpoint, time.perf_counter() - request_started,
            )


def embed(texts):
    """Embed a batch in one Ollama request when supported, with legacy fallback.

    Ollama's /api/embed accepts an input list and avoids one HTTP/model call per
    chunk. Older Ollama versions fall back to /api/embeddings one text at a time.
    """
    if not texts:
        return []
    if str(getattr(settings, "embedding_backend", "ollama") or "ollama").strip().lower() == "onnx":
        from app.retrieval.onnx_embedder import embed_texts
        model_dir = str(getattr(settings, "embedding_model_path", "") or "").strip()
        with _model_slot("embedding"):
            vectors = embed_texts(texts, model_dir=model_dir, batch_size=int(settings.embedding_batch_size))
        return _validate_embedding_vectors(vectors, len(texts))
    base_url = _resolve_ollama_base_url()
    with _model_slot("embedding"):
        url = f"{base_url}/api/embed"
        request_started = time.perf_counter()
        try:
            response = _ollama_post(
                url,
                json={"model": settings.embedding_model, "input": texts},
                timeout=_lan_timeout(settings.timeout),
            )
            if response.status_code not in (404, 405):
                response.raise_for_status()
                payload = response.json()
                vectors = payload.get("embeddings")
                return _validate_embedding_vectors(vectors, len(texts))
        except requests.ConnectionError as exc:
            raise OllamaUnavailableError(
                f"Cannot connect to remote GPU Ollama at {base_url} for embeddings. "
                f"Check OLLAMA_HOST (.env) and Wi-Fi (no local CPU fallback): {exc}"
            ) from exc
        except requests.Timeout as exc:
            raise OllamaUnavailableError(
                f"Remote Ollama embedding timed out after {settings.timeout} seconds: {exc}"
            ) from exc
        except requests.HTTPError as exc:
            detail = exc.response.text[:500] if exc.response is not None else str(exc)
            raise OllamaUnavailableError(f"Ollama embedding failed: {detail}") from exc
        except (ValueError, AttributeError, TypeError) as exc:
            raise OllamaUnavailableError(
                f"Ollama /api/embed returned an invalid JSON or embedding payload: {exc}"
            ) from exc
        finally:
            logger.info(
                "Ollama embedding request finished: model=%s endpoint=/api/embed "
                "batch_size=%d elapsed_seconds=%.3f",
                settings.embedding_model, len(texts), time.perf_counter() - request_started,
            )

        # Compatibility path for Ollama versions without /api/embed.
        out = []
        for item in texts:
            result = _request_model(
                settings.embedding_model,
                "/api/embeddings",
                {"model": settings.embedding_model, "prompt": item},
                settings.timeout,
            )
            if "embedding" not in result:
                raise OllamaUnavailableError(
                    f"Ollama returned no embedding for '{settings.embedding_model}'."
                )
            out.append(result["embedding"])
        return _validate_embedding_vectors(out, len(texts))



def embed_query(text):
    """Return a cached query embedding, computing it with Ollama on a miss.

    Document/chunk embeddings still use ``embed`` directly so a large corpus
    cannot fill the query cache with every indexed chunk.
    """
    from app.cache.manager import get_embedding, put_embedding, normalize_query
    cache_text = normalize_query(text)
    cached = get_embedding(cache_text, settings.embedding_model)
    if cached is not None:
        return cached
    vector = embed([cache_text])[0]
    put_embedding(cache_text, settings.embedding_model, vector)
    return vector

# Keep the generation model resident between the closely spaced calls of a single
# chat request (generate -> optional retry -> verify). On CPU-only hosts Ollama
# otherwise unloads the model between calls, and each reload is paid again as
# latency. This is a residency hint only; Ollama still evicts the model when the
# window lapses, so it does not pin memory indefinitely.
_MODEL_KEEP_ALIVE = "30m"


from contextlib import contextmanager
from contextvars import ContextVar

_LAST_GENERATION_META: ContextVar[dict | None] = ContextVar("last_generation_meta", default=None)
_GENERATION_TIMEOUT_OVERRIDE: ContextVar[float | None] = ContextVar("generation_timeout_override", default=None)


@contextmanager
def generation_timeout_override(timeout_seconds: float | None):
    """Temporarily cap HTTP generation timeout for the active request context."""
    token = _GENERATION_TIMEOUT_OVERRIDE.set(
        max(1.0, float(timeout_seconds)) if timeout_seconds is not None and float(timeout_seconds) > 0 else None
    )
    try:
        yield
    finally:
        _GENERATION_TIMEOUT_OVERRIDE.reset(token)


def reset_last_generation_metadata() -> None:
    _LAST_GENERATION_META.set(None)


def get_last_generation_metadata() -> dict:
    meta = _LAST_GENERATION_META.get()
    return dict(meta) if isinstance(meta, dict) else {}


def _configured_keep_alive() -> int | str:
    raw = str(getattr(settings, "ollama_keep_alive", _MODEL_KEEP_ALIVE) or _MODEL_KEEP_ALIVE).strip()
    if raw == "-1":
        return -1
    if raw.lstrip("-").isdigit():
        return int(raw)
    return raw


def generate(prompt, num_predict=None, model=None, format=None, system_prompt=None):
    """Run one completion, capped so a small model cannot ramble on CPU.

    ``num_predict`` overrides the configured answer cap for callers that need a
    much shorter reply, such as the one-word verifier verdict. ``model`` selects
    a specific local model so the accuracy-critical verification call can use a
    stronger model than the one that drafted the answer. ``system_prompt``, when
    supplied, isolates static instructions from untrusted context/queries and
    enables KV prompt-prefix reuse in llama-server.
    """
    target_model = model or settings.generation_model
    cap = settings.answer_max_tokens if num_predict is None else num_predict
    ctx_needed = int(settings.model_context_tokens)
    base_url = _resolve_ollama_base_url()
    llm_backend = str(getattr(settings, "llm_backend", "ollama") or "ollama").strip().lower()
    stop_sequences = ["\nANSWER:", "\nQUESTION:", "</EVIDENCE>", "<EVIDENCE>"]
    options = build_generation_options(num_predict=cap, model_context_tokens=ctx_needed, base_url=base_url)
    budget = validate_prompt_context_budget(prompt, system_prompt or "", max_output_tokens=cap)
    if not budget["within_budget"]:
        logger.error(
            "Rejected prompt estimated at %d tokens (input + output + safety), above MODEL_CONTEXT_TOKENS=%d.",
            budget["estimated_total_tokens"],
            ctx_needed,
        )
        raise OllamaUnavailableError(
            "The prompt exceeds the configured model context budget. Reduce the evidence scope and retry."
        )
    timeout_override = _GENERATION_TIMEOUT_OVERRIDE.get()
    effective_timeout = min(float(settings.timeout), float(timeout_override)) if timeout_override else settings.timeout
    if llm_backend == "llama_cpp":
        if bool(getattr(settings, "require_remote_ollama", True)):
            raise OllamaUnavailableError(
                "Local llama_cpp CPU backend is disabled when REQUIRE_REMOTE_OLLAMA=true. "
                "Set LLM_BACKEND=ollama and OLLAMA_HOST=http://<FRIEND_IP>:11434 in .env."
            )
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": str(system_prompt)})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": target_model,
            "messages": messages,
            "temperature": settings.temperature,
            "repeat_penalty": 1.12,
            "top_k": 40,
            "top_p": 0.9,
            "stop": stop_sequences,
            "cache_prompt": True,
            "stream": False,
        }
        if cap is not None and int(cap) > 0:
            payload["max_tokens"] = max(1, int(cap))
        if format == "json":
            payload["response_format"] = {"type": "json_object"}
        with _model_slot("generation"):
            result = _request_model(target_model, "/v1/chat/completions", payload, effective_timeout)
        choices = result.get("choices") or []
        content = ((choices[0].get("message") or {}).get("content") or "") if choices else ""
        finish_reason = (choices[0].get("finish_reason") if choices else None) or None
        usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
        completion_tokens = usage.get("completion_tokens")
        prompt_tokens = usage.get("prompt_tokens")
        _LAST_GENERATION_META.set({
            "backend": "llama_cpp",
            "model": target_model,
            "num_predict": int(cap) if cap is not None else None,
            "done": finish_reason is not None,
            "done_reason": finish_reason,
            "truncated": str(finish_reason or "").lower() == "length",
            "eval_count": int(completion_tokens) if completion_tokens is not None else None,
            "prompt_eval_count": int(prompt_tokens) if prompt_tokens is not None else None,
            "eval_seconds": None,
            "prompt_eval_seconds": None,
            "load_seconds": None,
            "tokens_per_second": None,
        })
        if not content:
            raise OllamaUnavailableError(f"llama-server returned an empty response for '{target_model}'.")
        return content.strip()
    with _model_slot("generation"):
        ollama_payload = {
            "model": target_model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": _configured_keep_alive(),
            "options": options,
            **({"system": system_prompt} if system_prompt else {}),
            **({"format": format} if format else {}),
        }
        result = _request_model(
            target_model,
            "/api/generate",
            ollama_payload,
            effective_timeout,
        )
    if "response" not in result:
        raise OllamaUnavailableError(
            f"Ollama returned no generated response for '{target_model}'."
        )
    eval_count = result.get("eval_count")
    prompt_eval_count = result.get("prompt_eval_count")
    eval_ns = result.get("eval_duration") or 0
    prompt_eval_ns = result.get("prompt_eval_duration") or 0
    load_ns = result.get("load_duration") or 0
    total_ns = result.get("total_duration") or 0
    eval_s = round(eval_ns / 1e9, 4) if eval_ns else None
    tps = round(float(eval_count) / (eval_ns / 1e9), 2) if (eval_count and eval_ns) else None
    done_reason = result.get("done_reason")
    _LAST_GENERATION_META.set({
        "backend": "ollama",
        "model": target_model,
        "num_predict": int(cap) if cap is not None else None,
        "done": result.get("done") if "done" in result else None,
        "done_reason": done_reason,
        "truncated": str(done_reason or "").lower() == "length",
        "eval_count": int(eval_count) if eval_count is not None else None,
        "prompt_eval_count": int(prompt_eval_count) if prompt_eval_count is not None else None,
        "eval_duration": int(eval_ns) if eval_ns else None,
        "total_duration": int(total_ns) if total_ns else None,
        "eval_seconds": eval_s,
        "prompt_eval_seconds": round(prompt_eval_ns / 1e9, 4) if prompt_eval_ns else None,
        "load_seconds": round(load_ns / 1e9, 4) if load_ns else None,
        "total_seconds": round(total_ns / 1e9, 4) if total_ns else None,
        "tokens_per_second": tps,
    })
    return result["response"].strip()


def generate_stream(prompt, num_predict=None, model=None, system_prompt=None, on_token=None):
    """Stream tokens from Ollama /api/generate while preserving metadata and budget checks."""
    llm_backend = str(getattr(settings, "llm_backend", "ollama") or "ollama").strip().lower()
    if llm_backend != "ollama" or on_token is None:
        text = generate(prompt, num_predict=num_predict, model=model, system_prompt=system_prompt)
        if on_token is not None and text:
            on_token(text)
        return text

    target_model = model or settings.generation_model
    cap = settings.answer_max_tokens if num_predict is None else num_predict
    ctx_needed = int(settings.model_context_tokens)
    base_url = _resolve_ollama_base_url()
    is_local = "127.0.0.1" in base_url or "localhost" in base_url
    target_label = "Local Ollama" if is_local else "Remote GPU Ollama"
    options = build_generation_options(num_predict=cap, model_context_tokens=ctx_needed, base_url=base_url)
    budget = validate_prompt_context_budget(prompt, system_prompt or "", max_output_tokens=cap)
    if not budget["within_budget"]:
        raise OllamaUnavailableError(
            "The prompt exceeds the configured model context budget. Reduce the evidence scope and retry."
        )
    timeout_override = _GENERATION_TIMEOUT_OVERRIDE.get()
    effective_timeout = min(float(settings.timeout), float(timeout_override)) if timeout_override else settings.timeout
    ollama_payload = {
        "model": target_model,
        "prompt": prompt,
        "stream": True,
        "keep_alive": _configured_keep_alive(),
        "options": options,
        **({"system": system_prompt} if system_prompt else {}),
    }

    chunks: list[str] = []
    final_meta: dict = {}
    with _model_slot("generation"):
        try:
            with _ollama_post(
                f"{base_url}/api/generate",
                json=ollama_payload,
                timeout=_lan_timeout(effective_timeout),
                stream=True,
            ) as response:
                if response.status_code == 404:
                    raise OllamaUnavailableError(
                        f"{target_label} at {base_url} could not find model '{target_model}'."
                    )
                response.raise_for_status()
                for raw_line in response.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    item = json.loads(raw_line)
                    if item.get("error"):
                        raise OllamaUnavailableError(
                            f"{target_label} returned an error for '{target_model}': {item['error']}"
                        )
                    delta = item.get("response") or ""
                    if delta:
                        chunks.append(delta)
                        on_token(delta)
                    if item.get("done"):
                        final_meta = item
                        break
        except OllamaUnavailableError:
            raise
        except requests.Timeout as exc:
            raise OllamaUnavailableError(
                f"{target_label} at {base_url} timed out while using model '{target_model}' after {effective_timeout} seconds. "
                f"Original error: {exc}"
            ) from exc
        except requests.ConnectionError as exc:
            hint = "Ensure Ollama is running locally." if is_local else "Check OLLAMA_HOST (.env) and Wi-Fi connection."
            raise OllamaUnavailableError(
                f"Cannot connect to {target_label} at {base_url}. {hint} Original error: {exc}"
            ) from exc
        except requests.HTTPError as exc:
            detail = exc.response.text[:700] if exc.response is not None else str(exc)
            raise OllamaUnavailableError(
                f"{target_label} returned an HTTP error for model '{target_model}': {detail}"
            ) from exc

    eval_count = final_meta.get("eval_count")
    prompt_eval_count = final_meta.get("prompt_eval_count")
    eval_ns = final_meta.get("eval_duration") or 0
    prompt_eval_ns = final_meta.get("prompt_eval_duration") or 0
    load_ns = final_meta.get("load_duration") or 0
    total_ns = final_meta.get("total_duration") or 0
    eval_s = round(eval_ns / 1e9, 4) if eval_ns else None
    tps = round(float(eval_count) / (eval_ns / 1e9), 2) if (eval_count and eval_ns) else None
    done_reason = final_meta.get("done_reason")
    _LAST_GENERATION_META.set({
        "backend": "ollama",
        "model": target_model,
        "num_predict": int(cap) if cap is not None else None,
        "done": final_meta.get("done") if "done" in final_meta else None,
        "done_reason": done_reason,
        "truncated": str(done_reason or "").lower() == "length",
        "eval_count": int(eval_count) if eval_count is not None else None,
        "prompt_eval_count": int(prompt_eval_count) if prompt_eval_count is not None else None,
        "eval_duration": int(eval_ns) if eval_ns else None,
        "total_duration": int(total_ns) if total_ns else None,
        "eval_seconds": eval_s,
        "prompt_eval_seconds": round(prompt_eval_ns / 1e9, 4) if prompt_eval_ns else None,
        "load_seconds": round(load_ns / 1e9, 4) if load_ns else None,
        "total_seconds": round(total_ns / 1e9, 4) if total_ns else None,
        "tokens_per_second": tps,
    })
    return "".join(chunks).strip()
