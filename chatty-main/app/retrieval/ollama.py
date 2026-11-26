"""Ollama client with actionable diagnostics for local model failures."""
import logging
import math
import os
import time
import requests
from threading import BoundedSemaphore
from contextlib import contextmanager
from app.core.config import (
    settings,
    is_placeholder_ollama_url,
    normalize_ollama_url,
    validate_loopback_url,
    validate_ollama_url,
)

logger = logging.getLogger(__name__)

# Keep inference requests bounded so one client doesn't flood the remote GPU queue.
_MODEL_SLOT = BoundedSemaphore(value=max(1, int(settings.inference_concurrency)))


class OllamaUnavailableError(RuntimeError):
    """Raised when the configured remote Ollama server or model cannot be reached/used."""


def _lan_timeout(read_timeout=None) -> tuple[float, float]:
    """Return (connect_timeout, read_timeout) suited for Wi-Fi LAN GPU inference."""
    connect = max(2.0, float(getattr(settings, "ollama_connect_timeout", 10.0) or 10.0))
    read = max(5.0, float(settings.timeout if read_timeout is None else read_timeout))
    return (connect, read)


def _resolve_ollama_base_url() -> str:
    """Resolve and strictly validate the Ollama base URL without silent localhost CPU fallback."""
    env_host = str(os.environ.get("OLLAMA_HOST") or "").strip()
    cfg_host = str(getattr(settings, "ollama_host", "") or "").strip()
    cfg_base = str(getattr(settings, "ollama_base_url", "") or "").strip()

    # Respect monkeypatched settings.ollama_base_url in tests while keeping OLLAMA_HOST authoritative at runtime.
    if cfg_base and cfg_base != cfg_host:
        raw = cfg_base
    elif env_host:
        raw = env_host
    else:
        raw = cfg_host or cfg_base

    url = normalize_ollama_url(raw)
    require_remote = bool(getattr(settings, "require_remote_ollama", True))

    if is_placeholder_ollama_url(url):
        raise OllamaUnavailableError(
            f"Remote GPU Ollama URL is not configured (OLLAMA_HOST={raw!r}). "
            "Local CPU fallback to 127.0.0.1/localhost is disabled. "
            "Set OLLAMA_HOST=http://<FRIEND_IP>:11434 in .env and check your Wi-Fi connection."
        )
    if require_remote and validate_loopback_url(url):
        raise OllamaUnavailableError(
            f"Refusing local CPU Ollama endpoint ({url}) because REQUIRE_REMOTE_OLLAMA=true. "
            "Set OLLAMA_HOST=http://<FRIEND_IP>:11434 in .env and check your friend's GPU server and Wi-Fi."
        )
    if not validate_ollama_url(url, allow_loopback=not require_remote):
        raise OllamaUnavailableError(
            f"Invalid Ollama endpoint URL ({url!r}). Use plain HTTP on your friend's Wi-Fi LAN IP "
            "(for example http://192.168.1.50:11434)."
        )
    return url.rstrip("/")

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
        response = requests.get(f"{url}/api/tags", timeout=_lan_timeout(15.0))
        response.raise_for_status()
        return [item.get("name", "") for item in response.json().get("models", [])]
    except requests.RequestException as exc:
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


def preflight_check(required_models: list[str] | None = None, verify_models: bool = True) -> dict:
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
    return {
        "available": True,
        "remote": not validate_loopback_url(base_url),
        "base_url": base_url,
        "installed_models": names,
        "required_models": targets,
    }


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
            "base_url": str(getattr(settings, "ollama_host", "") or getattr(settings, "ollama_base_url", "")),
            "generation_model": settings.generation_model,
            "generation_model_available": False,
            "embedding_model": settings.embedding_model,
            "embedding_model_available": False,
            "error": str(exc),
        }
    if llm_backend == "llama_cpp":
        try:
            r = requests.get(f"{base_url}/health", timeout=_lan_timeout(10.0))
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
        emb_ok = True
        if emb_backend == "onnx":
            from pathlib import Path as _P
            ep = str(getattr(settings, "embedding_model_path", "") or "").strip()
            emb_ok = bool(ep and _P(ep).expanduser().exists())
        return {
            "available": gen_ok, "backend": "llama_cpp",
            "base_url": base_url,
            "generation_model": settings.generation_model,
            "generation_model_available": gen_ok,
            "embedding_model": settings.embedding_model,
            "embedding_model_available": emb_ok,
        }
    try:
        names = _model_names()
        if emb_backend == "onnx":
            from pathlib import Path as _P
            ep = str(getattr(settings, "embedding_model_path", "") or "").strip()
            emb_ok = bool(ep and _P(ep).expanduser().exists())
        else:
            emb_ok = _has_model(names, settings.embedding_model)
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
        }
    except OllamaUnavailableError as exc:
        return {
            "available": False,
            "backend": "ollama",
            "remote": not validate_loopback_url(base_url),
            "base_url": base_url,
            "generation_model": settings.generation_model,
            "generation_model_available": False,
            "embedding_model": settings.embedding_model,
            "embedding_model_available": False,
            "error": str(exc),
        }


def _request_model(model, endpoint, payload, timeout):
    base_url = _resolve_ollama_base_url()
    request_started = time.perf_counter()
    try:
        response = requests.post(
            f"{base_url}{endpoint}",
            json=payload,
            timeout=_lan_timeout(timeout),
        )
        if response.status_code == 404:
            raise OllamaUnavailableError(
                f"Remote GPU Ollama at {base_url} could not find model '{model}'. "
                f"Run `ollama pull {model}` on your friend's GPU PC, then verify `/api/tags`. "
                f"Endpoint response: {response.text[:500]}"
            )
        response.raise_for_status()
        return response.json()
    except OllamaUnavailableError:
        raise
    except requests.ConnectionError as exc:
        raise OllamaUnavailableError(
            f"Cannot connect to remote GPU Ollama at {base_url}. "
            "Check your friend's Wi-Fi IP in OLLAMA_HOST (.env) and Wi-Fi connection (no local CPU fallback). "
            f"Original error: {exc}"
        ) from exc
    except requests.Timeout as exc:
        raise OllamaUnavailableError(
            f"Remote GPU Ollama at {base_url} timed out while using model '{model}' after {timeout} seconds. "
            "Check Wi-Fi latency or increase TIMEOUT in .env. "
            f"Original error: {exc}"
        ) from exc
    except requests.HTTPError as exc:
        detail = exc.response.text[:700] if exc.response is not None else str(exc)
        raise OllamaUnavailableError(
            f"Remote Ollama returned an HTTP error for model '{model}': {detail}"
        ) from exc
    except (ValueError, KeyError) as exc:
        raise OllamaUnavailableError(
            f"Remote Ollama returned an invalid response for model '{model}': {exc}"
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
            response = requests.post(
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
    options = {
        "temperature": settings.temperature,
        "num_ctx": ctx_needed,
        "repeat_penalty": 1.12,
        "top_k": 40,
        "top_p": 0.9,
        "stop": stop_sequences,
    }
    if validate_loopback_url(base_url):
        options["num_thread"] = max(1, min(int(getattr(settings, "llm_threads", 2) or 2), 2))
    if cap:
        options["num_predict"] = max(1, int(cap))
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
        if cap:
            payload["max_tokens"] = max(1, int(cap))
        if format == "json":
            payload["response_format"] = {"type": "json_object"}
        with _model_slot("generation"):
            result = _request_model(target_model, "/v1/chat/completions", payload, settings.timeout)
        choices = result.get("choices") or []
        content = ((choices[0].get("message") or {}).get("content") or "") if choices else ""
        if not content:
            raise OllamaUnavailableError(f"llama-server returned an empty response for '{target_model}'.")
        return content.strip()
    with _model_slot("generation"):
        ollama_payload = {
            "model": target_model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": _MODEL_KEEP_ALIVE,
            "options": options,
            **({"system": system_prompt} if system_prompt else {}),
            **({"format": format} if format else {}),
        }
        result = _request_model(
            target_model,
            "/api/generate",
            ollama_payload,
            settings.timeout,
        )
    if "response" not in result:
        raise OllamaUnavailableError(
            f"Ollama returned no generated response for '{target_model}'."
        )
    return result["response"].strip()
