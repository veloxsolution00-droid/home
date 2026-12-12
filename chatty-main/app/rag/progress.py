"""Per-request progress events for streaming clients.

The answer pipeline calls :func:`emit_progress` at each stage. A streaming
endpoint installs a callback for the duration of one request (via a
ContextVar, so concurrent requests never see each other's events); for the
plain JSON endpoint no callback is set and the calls cost nothing.

Only stage names and counts are emitted, never draft answer text: the answer
is sent once, after citation and claim verification have finished.
"""
from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Iterator

logger = logging.getLogger(__name__)

_CALLBACK: ContextVar[Callable[[dict], None] | None] = ContextVar("rag_progress_callback", default=None)
_STARTED: ContextVar[float | None] = ContextVar("rag_progress_started", default=None)


def emit_progress(stage: str, message: str, **details: Any) -> None:
    callback = _CALLBACK.get()
    if callback is None:
        return
    started = _STARTED.get()
    event = {"stage": stage, "message": message,
             "elapsed_seconds": round(time.perf_counter() - started, 3) if started else None}
    if details:
        event["details"] = details
    try:
        callback(event)
    except Exception:  # a broken client must never break answering
        logger.debug("Progress callback failed", exc_info=True)


@contextmanager
def progress_listener(callback: Callable[[dict], None]) -> Iterator[None]:
    token = _CALLBACK.set(callback)
    started_token = _STARTED.set(time.perf_counter())
    try:
        yield
    finally:
        _CALLBACK.reset(token)
        _STARTED.reset(started_token)


__all__ = ["emit_progress", "progress_listener"]
