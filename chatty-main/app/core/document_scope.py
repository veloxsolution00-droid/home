"""Document Scope Management and Cryptographic Scope Fingerprinting.

Provides immutable scope resolution and tamper-evident scope fingerprinting
for offline document intelligence operations. Ensures that retrieval, caching,
and verification boundaries are strictly bounded to authorized documents.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Sequence


class ScopeMode(str, Enum):
    SINGLE = "single"
    SELECTED = "selected"
    COMPARE = "compare"
    COLLECTION = "collection"
    GENERAL = "general"
    AUTO = "auto"

    @classmethod
    def from_str(cls, value: str | None) -> ScopeMode:
        if not value:
            return cls.COLLECTION
        normalized = value.strip().lower()
        if normalized in ("single", "single_document", "single-document"):
            return cls.SINGLE
        if normalized in ("selected", "selected_documents", "selected-documents"):
            return cls.SELECTED
        if normalized in ("compare", "comparison", "compare_selected"):
            return cls.COMPARE
        if normalized in ("general", "general_knowledge", "universal", "chat"):
            return cls.GENERAL
        if normalized in ("auto", "automatic"):
            return cls.AUTO
        return cls.COLLECTION


def build_scope_fingerprint(
    scope_mode: str | ScopeMode,
    document_ids: Sequence[str] | Iterable[str] | None = None,
    document_versions: dict[str, str] | None = None,
) -> str:
    """Build a deterministic cryptographic fingerprint of an active document scope.

    The fingerprint changes whenever:
    1. The analysis scope mode changes (e.g., collection -> selected).
    2. A document is added to or removed from the selected scope.
    3. The underlying content hash or modification timestamp of any in-scope document changes.

    Args:
        scope_mode: The scope mode string ("selected", "compare", "collection", "single").
        document_ids: List or iterable of document IDs in scope.
        document_versions: Mapping of document_id -> version/content_hash string.

    Returns:
        Hex-encoded SHA-256 fingerprint string.
    """
    mode_str = ScopeMode.from_str(str(scope_mode)).value
    sorted_ids = sorted(set(document_ids or []))
    versions = document_versions or {}

    tokens = [f"{did}@{versions.get(did, '').strip()}" for did in sorted_ids]
    canonical_payload = f"mode:{mode_str}|docs:{','.join(tokens)}"
    return hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DocumentScope:
    """Immutable representation of a resolved query scope."""

    mode: ScopeMode
    document_ids: tuple[str, ...]
    document_versions: dict[str, str] = field(default_factory=dict)
    owner_id: str = "local"
    fingerprint: str = ""

    def __post_init__(self):
        if not self.fingerprint:
            computed = build_scope_fingerprint(
                self.mode, self.document_ids, self.document_versions
            )
            object.__setattr__(self, "fingerprint", computed)

    @property
    def is_collection(self) -> bool:
        return self.mode == ScopeMode.COLLECTION

    def contains(self, document_id: str) -> bool:
        """Check if a specific document ID is permissible under this scope."""
        if self.is_collection:
            return True
        return document_id in self.document_ids

    def filter_hits(self, hits: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """Filter chunk hits to only those from documents within this scope."""
        if self.is_collection:
            return list(hits)
        allowed = set(self.document_ids)
        return [
            hit
            for hit in hits
            if (hit.get("metadata") or {}).get("document_id") in allowed
            or hit.get("document_id") in allowed
        ]


def resolve_scope(
    scope_mode: str | ScopeMode | None,
    document_ids: Sequence[str] | Iterable[str] | None = None,
    all_documents: Sequence[dict[str, Any]] | None = None,
    owner_id: str = "local",
) -> DocumentScope:
    """Resolve and validate an immutable DocumentScope against the document registry.

    Args:
        scope_mode: Requested scope mode.
        document_ids: Requested list of document IDs (if applicable).
        all_documents: Available documents from the database/registry.
        owner_id: Scope owner ID.

    Returns:
        Validated, immutable DocumentScope instance.
    """
    mode = ScopeMode.from_str(str(scope_mode) if scope_mode else None)
    all_docs = list(all_documents or [])
    indexed_doc_map = {
        d["document_id"]: str(d.get("content_hash") or d.get("updated_at") or "")
        for d in all_docs
        if d.get("processing_status") == "indexed"
        and d.get("indexing_status", "complete") == "complete"
    }

    if mode == ScopeMode.GENERAL:
        return DocumentScope(
            mode=mode,
            document_ids=(),
            document_versions={},
            owner_id=owner_id,
        )

    if mode in (ScopeMode.COLLECTION, ScopeMode.AUTO):
        # Collection / Auto mode have visibility across all indexed documents for this owner
        sorted_ids = tuple(sorted(indexed_doc_map.keys()))
        versions = {did: indexed_doc_map[did] for did in sorted_ids}
        return DocumentScope(
            mode=mode,
            document_ids=sorted_ids,
            document_versions=versions,
            owner_id=owner_id,
        )

    # Specific document selection (single, selected, compare)
    requested = set(document_ids or [])
    # Filter to only documents that actually exist and are indexed
    valid_ids = sorted(requested & set(indexed_doc_map.keys()))
    versions = {did: indexed_doc_map[did] for did in valid_ids}

    return DocumentScope(
        mode=mode,
        document_ids=tuple(valid_ids),
        document_versions=versions,
        owner_id=owner_id,
    )
