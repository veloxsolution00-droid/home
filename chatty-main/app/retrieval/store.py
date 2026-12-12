from pathlib import Path
import logging
import math
import time
import re
import unicodedata
import chromadb
from app.core.config import settings
from app.storage import database as db
from app.retrieval.ollama import embed, embed_query
from app.retrieval.evidence_selector import (
    inline_acronym_definitions,
    matching_acronym_tokens,
    question_acronyms,
)

_client = None
_collection = None
logger = logging.getLogger(__name__)
import threading
_search_tls = threading.local()


def _record_search_timing(key: str, seconds: float) -> None:
    timings = getattr(_search_tls, "timings", None)
    if not isinstance(timings, dict):
        timings = {}
        _search_tls.timings = timings
    timings[key] = float(timings.get(key, 0.0)) + max(0.0, float(seconds))


def reset_last_search_timings() -> None:
    _search_tls.timings = {
        "embedding_seconds": 0.0,
        "vector_retrieval_seconds": 0.0,
        "lexical_retrieval_seconds": 0.0,
    }


def get_last_search_timings() -> dict[str, float]:
    timings = getattr(_search_tls, "timings", None) or {}
    return {
        "embedding_seconds": round(float(timings.get("embedding_seconds", 0.0)), 6),
        "vector_retrieval_seconds": round(float(timings.get("vector_retrieval_seconds", 0.0)), 6),
        "lexical_retrieval_seconds": round(float(timings.get("lexical_retrieval_seconds", 0.0)), 6),
    }

_LEXICAL_STOP_WORDS = {
    "a", "an", "and", "are", "at", "be", "by", "for", "from", "how", "in",
    "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "what",
    "when", "where", "which", "who", "with",
}

def _query_terms(question):
    normalized = unicodedata.normalize("NFKC", str(question or "")).lower()
    return {term for term in re.findall(r"[\w-]+", normalized, flags=re.UNICODE)
            if len(term) > 1 and term not in _LEXICAL_STOP_WORDS}

def _document_terms(text):
    original = unicodedata.normalize("NFKC", str(text or ""))
    terms = set(re.findall(r"[\w-]+", original.lower(), flags=re.UNICODE))
    # Case-preserved text lets Title-Case expansions ("Chief Executive Officer") count as "ceo".
    terms.update(matching_acronym_tokens(original))
    return terms


def _query_term_stats(question_terms):
    """Return IDF weights, document frequencies and the indexed chunk count.

    A term that occurs in nearly every chunk (for example a repeatedly named
    person) carries little discriminating power, so it is down-weighted. A rare
    term — an identifier, a distinctive name, a numeric value — carries more.
    When index statistics are unavailable the weights are uniform, which
    reproduces the previous unweighted behaviour exactly.
    """
    terms = {term for term in question_terms if term}
    if not terms:
        return {}, {}, 0
    try:
        total, frequencies = db.indexed_lexical_statistics(terms)
    except Exception:  # noqa: BLE001 - index statistics must never break retrieval
        return {term: 1.0 for term in terms}, {}, 0
    if total <= 0:
        return {term: 1.0 for term in terms}, frequencies, total
    weights = {}
    for term in terms:
        df = max(0, int(frequencies.get(term, 0)))
        if df <= 0:
            # A term no chunk contains cannot discriminate between candidates,
            # so it is treated as maximally common (the lowest weight) instead
            # of inflating the denominator for every candidate.
            df = total
        weights[term] = math.log(1.0 + (total + 1) / (df + 1))
    return weights, frequencies, total


def _weighted_lexical_similarity(weights, text):
    total_weight = sum(weights.values())
    if total_weight <= 0:
        return 0.0
    document_terms = _document_terms(text)
    matched = sum(weight for term, weight in weights.items() if term in document_terms)
    return matched / total_weight


def _quote_fts_term(term):
    # Quote individual terms so punctuation cannot become FTS query syntax.
    return f'"{term.replace(chr(34), "")}"'


_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def _fts_query(question_terms):
    expanded: list[str] = []
    for term in sorted(question_terms):
        expanded.append(_quote_fts_term(term))
        if _EMAIL_RE.fullmatch(term):
            for part in re.split(r"[@.]+", term):
                if part and part not in question_terms:
                    expanded.append(_quote_fts_term(part))
    return " OR ".join(expanded)


def _fts_rare_query(terms):
    """OR over only the rarest query terms.

    Restricting the route to discriminating terms keeps a chunk that matches a
    distinctive term at the top even when ubiquitous words dominate BM25 over
    the full query. The full OR route is still run alongside this one, so no
    candidate is lost.
    """
    if len(terms) < 2:
        return ""
    return " OR ".join(_quote_fts_term(term) for term in terms)


def _fts_phrase_query(question):
    """One quoted adjacent-word-pair query for exact entity and identifier phrases.

    Expressed as a single FTS query (``"a b" OR "b c" OR ...``) so phrase
    matching costs one index round-trip instead of one per word pair.
    """
    tokens = [t for t in re.findall(r"[\w-]+", (question or "").lower(), flags=re.UNICODE)
              if len(t) > 1]
    if len(tokens) < 2:
        return ""
    phrases = []
    seen = set()
    for left, right in zip(tokens, tokens[1:]):
        phrase = f'"{left} {right}"'
        if phrase not in seen:
            seen.add(phrase)
            phrases.append(phrase)
    return " OR ".join(phrases)


def _rarest_terms(weights, frequencies, maximum=3):
    """Return the rarest indexed query terms (absent terms excluded).

    Sorted by IDF descending, so terms appearing in the fewest chunks come
    first. Terms with no indexed document frequency are dropped: they cannot
    match, so including them would only crowd the route.
    """
    candidates = [(term, int(frequencies.get(term, 0))) for term in weights]
    candidates = [(term, df) for term, df in candidates if df > 0]
    candidates.sort(key=lambda item: (item[1], item[0]))
    return [term for term, _ in candidates[:maximum]]


def collection():
    global _client, _collection
    target_name = settings.collection_name or "document_chunks"
    if _collection is not None and getattr(_collection, "name", None) != target_name:
        _collection = None
    if _collection is None:
        # Imported lazily so a minimal test double for the top-level chromadb
        # module (used by unit tests) does not need to provide submodules.
        from chromadb.config import Settings as ChromaSettings
        Path(settings.chroma_path).mkdir(parents=True, exist_ok=True)
        # Telemetry is disabled explicitly: this application is local-only and
        # the bundled telemetry client raises noisy errors on some Windows
        # installs. Disabling it also avoids any outbound analytics attempt.
        _client = chromadb.PersistentClient(
            path=str(settings.chroma_path),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        # Never delete or recreate an existing collection at startup.
        _collection = _client.get_or_create_collection(
            name=target_name,
            metadata={"hnsw:space": "cosine"}
        )
    return _collection

def _validate_vector_dimensions_for_store(vectors, chroma_collection=None, *, is_query: bool = False) -> None:
    """Reject incompatible or non-finite embedding vectors before querying or writing ChromaDB."""
    if not vectors:
        return
    from app.retrieval.onnx_embedder import EXPECTED_EMBEDDING_DIMENSION, inspect_chroma_collection_dimension

    dims = {len(v) for v in vectors if isinstance(v, (list, tuple))}
    if not dims or len(dims) != 1 or next(iter(dims)) <= 0:
        raise ValueError("Embedding vectors have missing or inconsistent dimensions.")
    actual_dim = next(iter(dims))
    for vec in vectors:
        if any(isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) for val in vec):
            raise ValueError("Embedding vector contains non-finite value (NaN/Inf).")

    existing_dim = inspect_chroma_collection_dimension(settings.chroma_path, collection_name=settings.collection_name)
    if existing_dim is not None and actual_dim != existing_dim:
        raise ValueError(
            f"Vector dimension mismatch against ChromaDB collection '{settings.collection_name}': "
            f"expected={EXPECTED_EMBEDDING_DIMENSION}, actual_model={actual_dim}, existing_collection={existing_dim}. "
            "Refusing to write or query incompatible vectors."
        )
    # Enforce 384-d when using the real ONNX embedder backend unmocked.
    fn_to_check = embed_query if is_query else embed
    is_real_embed = getattr(fn_to_check, "__module__", "") == "app.retrieval.ollama"
    if str(getattr(settings, "embedding_backend", "onnx") or "").strip().lower() == "onnx" and is_real_embed:
        if actual_dim != EXPECTED_EMBEDDING_DIMENSION:
            raise ValueError(
                f"Vector dimension mismatch for ONNX backend: expected={EXPECTED_EMBEDDING_DIMENSION}, "
                f"actual_model={actual_dim}, existing_collection={existing_dim}."
            )


def add(records, progress_callback=None):
    """Embed and persist chunks in bounded batches, logging stage timings."""
    from app.ingestion.chunk_metadata import chroma_safe_metadata
    c = collection()
    batch_size = max(1, int(settings.embedding_batch_size))
    total_embed_seconds = 0.0
    total_write_seconds = 0.0
    for i in range(0, len(records), batch_size):
        batch = records[i:i + batch_size]
        if progress_callback:
            # Pre-batch checkpoint: do not begin another embedding request after
            # a cancellation request has been observed.
            progress_callback("Embedding", 55 + int(40 * i / max(1, len(records))),
                              f"Preparing batch {i // batch_size + 1}")
        started = time.perf_counter()
        # Background ingestion waits its turn behind a running chat or warm-up
        # instead of failing the upload after the short interactive deadline.
        try:
            vectors = embed([x["text"] for x in batch],
                            queue_timeout_seconds=float(settings.ingestion_queue_timeout_seconds))
        except TypeError:  # test doubles with the legacy signature
            vectors = embed([x["text"] for x in batch])
        _validate_vector_dimensions_for_store(vectors, chroma_collection=c)
        total_embed_seconds += time.perf_counter() - started
        started = time.perf_counter()
        c.upsert(ids=[x["id"] for x in batch],
                 documents=[x["text"] for x in batch],
                 embeddings=vectors,
                 metadatas=[chroma_safe_metadata(x.get("metadata") or {}) for x in batch])
        db.index_chunks(batch)
        total_write_seconds += time.perf_counter() - started
        if progress_callback:
            completed = min(i + len(batch), len(records))
            progress_callback("Embedding and saving chunks", 55 + int(40 * completed / max(1, len(records))),
                              f"Embedded and saved {completed}/{len(records)} chunks")
    logger.info(
        "Index stages: chunks=%d batch_size=%d embedding_seconds=%.2f chroma_write_seconds=%.2f",
        len(records), batch_size, total_embed_seconds, total_write_seconds
    )

def search_dense(question, owner_id="local", limit=None, document_id=None, document_ids=None, section_heading=None, content_type=None, page_start=None, page_end=None):
    """Run the dense Chroma route independently of lexical retrieval."""
    from app.ingestion.chunk_metadata import normalize_hit_metadata
    try:
        c = collection()
        collection_count = c.count()
    except Exception as exc:
        logger.warning("Dense retrieval unavailable; lexical retrieval can continue: %s", str(exc)[:240])
        return []
    if not collection_count:
        return []
    try:
        t_emb0 = time.perf_counter()
        q_vector = embed_query(question)
        _record_search_timing("embedding_seconds", time.perf_counter() - t_emb0)
        _validate_vector_dimensions_for_store([q_vector], chroma_collection=c, is_query=True)
    except ValueError:
        raise
    except Exception as exc:
        logger.warning(
            "Dense query embedding unavailable; continuing with FTS5: owner=%s reason=%s",
            owner_id, str(exc)[:240],
        )
        return []
    multiplier = max(1, int(settings.retrieval_candidate_multiplier))
    wanted = max(1, int(limit or settings.top_k))
    candidate_count = min(max(wanted, wanted * multiplier), collection_count)
    try:
        clauses = [{"owner_id": owner_id}]
        target_ids = [str(d) for d in (document_ids or []) if d]
        if document_id:
            clauses.append({"document_id": str(document_id)})
        elif len(target_ids) == 1:
            clauses.append({"document_id": target_ids[0]})
        elif len(target_ids) > 1:
            clauses.append({"document_id": {"$in": target_ids}})
        if section_heading:
            clauses.append({"section_heading": str(section_heading)})
        if content_type:
            clauses.append({"content_type": str(content_type)})
        if page_start is not None or page_end is not None:
            page_range = {}
            if page_start is not None:
                page_range["$gte"] = int(page_start)
            if page_end is not None:
                page_range["$lte"] = int(page_end)
            clauses.append({"page_number": page_range})
        where_clause = {"$and": clauses} if len(clauses) > 1 else clauses[0]
        t_vec0 = time.perf_counter()
        response = c.query(
            query_embeddings=[q_vector], n_results=candidate_count,
            where=where_clause,
            include=["documents", "metadatas", "distances"],
        )
        _record_search_timing("vector_retrieval_seconds", time.perf_counter() - t_vec0)
    except Exception as exc:
        logger.warning(
            "Dense Chroma query failed; continuing with FTS5: owner=%s reason=%s",
            owner_id, str(exc)[:240],
        )
        return []
    docs = (response.get("documents") or [[]])[0] or []
    metas = (response.get("metadatas") or [[]])[0] or []
    distances = (response.get("distances") or [[]])[0] or []
    ids = (response.get("ids") or [[]])[0] or []
    results = []
    for rank, (chunk_id, document, metadata, distance) in enumerate(
        zip(ids, docs, metas, distances), 1
    ):
        if not document or distance is None:
            continue
        results.append({
            "id": chunk_id, "text": document,
            "metadata": normalize_hit_metadata(metadata or {}, chunk_id=chunk_id),
            "similarity": 1 - float(distance),
            "semantic_similarity": 1 - float(distance),
            "lexical_similarity": None,
            "dense_rank": rank,
        })
    logger.info("Dense retrieval: owner=%s candidates=%d returned=%d", owner_id, candidate_count, len(results))
    return results[:wanted] if limit else results


def semantic_relevance_probe(
    question: str,
    owner_id: str = "local",
    allowed_doc_ids=None,
    threshold: float = 0.60,
    limit: int = 4,
) -> dict:
    """Run a lightweight Chroma + BGE similarity probe for auto source-mode routing."""
    try:
        c = collection()
        collection_count = c.count()
    except Exception:
        return {"checked": False, "matched": False, "max_similarity": 0.0, "matched_document_ids": []}
    if not collection_count:
        return {"checked": False, "matched": False, "max_similarity": 0.0, "matched_document_ids": []}
    try:
        q_vector = embed_query(question)
        _validate_vector_dimensions_for_store([q_vector], chroma_collection=c, is_query=True)
        n_res = min(max(4, int(limit) * 2), collection_count)
        response = c.query(
            query_embeddings=[q_vector],
            n_results=n_res,
            where={"owner_id": owner_id},
            include=["metadatas", "distances"],
        )
    except Exception:
        return {"checked": False, "matched": False, "max_similarity": 0.0, "matched_document_ids": []}

    allowed = {str(d) for d in (allowed_doc_ids or [])} if allowed_doc_ids else None
    metas = (response.get("metadatas") or [[]])[0] or []
    distances = (response.get("distances") or [[]])[0] or []
    max_sim = 0.0
    matched_docs: list[str] = []
    seen_docs: set[str] = set()
    for meta, dist in zip(metas, distances):
        if dist is None:
            continue
        did = str((meta or {}).get("document_id") or "")
        if allowed is not None and did not in allowed:
            continue
        sim = 1.0 - float(dist)
        if sim > max_sim:
            max_sim = sim
        if sim >= float(threshold) and did and did not in seen_docs:
            seen_docs.add(did)
            matched_docs.append(did)
    return {
        "checked": True,
        "matched": bool(matched_docs),
        "max_similarity": round(max_sim, 4),
        "matched_document_ids": matched_docs,
    }


def search_keyword(question, owner_id="local", limit=None, document_id=None, document_ids=None, section_heading=None, content_type=None, page_start=None, page_end=None):
    """Run the SQLite FTS5 route independently; it does not require Chroma/Ollama."""
    from app.ingestion.chunk_metadata import normalize_hit_metadata
    question_terms = _query_terms(question)
    if not question_terms or float(settings.hybrid_lexical_weight) <= 0:
        return []
    weights, frequencies, _total_chunks = _query_term_stats(question_terms)
    lexical_limit = max(1, int(limit or settings.lexical_candidate_limit))
    target_ids = [str(d) for d in (document_ids or []) if d]
    target_set = set(target_ids)
    results = []
    t_lex0 = time.perf_counter()
    fts_hits = _fts_candidates(
        question, question_terms, weights, frequencies, owner_id, lexical_limit,
        document_id=document_id, document_ids=target_ids or None,
    )
    _record_search_timing("lexical_retrieval_seconds", time.perf_counter() - t_lex0)
    if document_id:
        fts_hits = [h for h in fts_hits if str(h.get("document_id") or "") == str(document_id)]
    elif target_set:
        fts_hits = [h for h in fts_hits if str(h.get("document_id") or "") in target_set]
    if section_heading:
        sec_l = str(section_heading).strip().lower()
        fts_hits = [h for h in fts_hits if sec_l in str(h.get("section_heading") or "").lower()]
    if content_type:
        ct_l = str(content_type).strip().lower()
        fts_hits = [h for h in fts_hits if str(h.get("content_type") or "paragraph").lower() == ct_l]
    if page_start is not None or page_end is not None:
        low = int(page_start) if page_start is not None else None
        high = int(page_end) if page_end is not None else None

        def _in_page_range(hit) -> bool:
            page = hit.get("page_number")
            if page is None:
                return False
            page = int(page)
            return (low is None or page >= low) and (high is None or page <= high)

        fts_hits = [h for h in fts_hits if _in_page_range(h)]
    for rank, fts_hit in enumerate(fts_hits, 1):
        lexical_similarity = _weighted_lexical_similarity(weights, fts_hit["text"])
        meta = normalize_hit_metadata({
            "document_id": fts_hit["document_id"],
            "owner_id": owner_id,
            "filename": fts_hit["filename"],
            "document_name": fts_hit.get("document_name") or fts_hit["filename"],
            "source_location": fts_hit["source_location"],
            "source_unit": fts_hit.get("source_unit") or fts_hit["source_location"],
            "evidence_id": fts_hit.get("evidence_id"),
            "parent_evidence_id": fts_hit.get("parent_evidence_id"),
            "extraction_method": fts_hit.get("extraction_method"),
            "block_index": fts_hit.get("block_index"),
            "chunk_ordinal": fts_hit.get("chunk_ordinal"),
            "chunks_in_block": fts_hit.get("chunks_in_block"),
            "text_sha256": fts_hit.get("text_sha256"),
            "page_number": fts_hit.get("page_number"),
            "page_start": fts_hit.get("page_start"),
            "page_end": fts_hit.get("page_end"),
            "section_heading": fts_hit.get("section_heading"),
            "section_id": fts_hit.get("section_id"),
            "parent_section_id": fts_hit.get("parent_section_id"),
            "content_type": fts_hit.get("content_type"),
            "table_id": fts_hit.get("table_id"),
            "table_metadata_json": fts_hit.get("table_metadata_json"),
        }, chunk_id=fts_hit["chunk_id"])
        results.append({
            "id": fts_hit["chunk_id"], "text": fts_hit["text"],
            "metadata": meta,
            "similarity": lexical_similarity,
            "semantic_similarity": None,
            "lexical_similarity": lexical_similarity,
            "keyword_rank": rank,
        })
    logger.info("Keyword retrieval: owner=%s candidates=%d", owner_id, len(results))
    return results[:limit] if limit else results


def search(question, owner_id="local", document_id=None, document_ids=None, section_heading=None, content_type=None, page_start=None, page_end=None):
    """Merge independently generated dense and lexical candidates, optionally filtered by doc/docs/section/type/page.

    When the question is unscoped, up to two retrieval-only rewrites (document
    scaffolding removed, multi-period comparisons split) are searched as well and
    merged by best similarity. The original query always dominates because its
    score is left unscaled while rewrites are multiplied by a small factor.
    """
    lexical_weight = max(0.0, min(1.0, float(settings.hybrid_lexical_weight)))
    variants: list[str] = []
    if (
        not document_id and not document_ids and not section_heading
        and not content_type and page_start is None and page_end is None
    ):
        try:
            from app.retrieval.query_rewrite import retrieval_query_variants
            variants = retrieval_query_variants(question)
        except Exception:  # noqa: BLE001 - rewriting must never break retrieval
            variants = []
    query_texts = [(question, 1.0)] + [(value, 0.94) for value in variants]

    def _single_query_hits(q_text, q_weight):
        try:
            dense_hits = search_dense(
                q_text, owner_id=owner_id, document_id=document_id,
                document_ids=document_ids, section_heading=section_heading, content_type=content_type,
                page_start=page_start, page_end=page_end,
            )
        except TypeError:
            dense_hits = search_dense(
                q_text, owner_id=owner_id, document_id=document_id,
                section_heading=section_heading, content_type=content_type,
            )
        try:
            keyword_hits = search_keyword(
                q_text, owner_id=owner_id, document_id=document_id,
                document_ids=document_ids, section_heading=section_heading, content_type=content_type,
                page_start=page_start, page_end=page_end,
            )
        except TypeError:
            keyword_hits = search_keyword(
                q_text, owner_id=owner_id, document_id=document_id,
                section_heading=section_heading, content_type=content_type,
            )
        question_terms = _query_terms(q_text)
        weights, _frequencies, _total_chunks = _query_term_stats(question_terms)
        local = {}
        for hit in dense_hits:
            item = dict(hit)
            lexical = _weighted_lexical_similarity(weights, item.get("text", ""))
            item["lexical_similarity"] = lexical
            item["similarity"] = (
                (1 - lexical_weight) * float(item.get("semantic_similarity") or 0)
                + lexical_weight * lexical
            ) * q_weight
            local[item["id"]] = item
        for hit in keyword_hits:
            key = hit["id"]
            lexical = float(hit.get("lexical_similarity") or 0)
            if key in local:
                local[key]["keyword_rank"] = hit.get("keyword_rank")
                local[key]["lexical_similarity"] = lexical
                local[key]["similarity"] = (
                    (1 - lexical_weight) * float(local[key].get("semantic_similarity") or 0)
                    + lexical_weight * lexical
                ) * q_weight
            else:
                item = dict(hit)
                item["similarity"] = lexical_weight * lexical * q_weight
                local[key] = item
        return local

    merged: dict[str, dict] = {}
    for q_text, q_weight in query_texts:
        for key, item in _single_query_hits(q_text, q_weight).items():
            current = merged.get(key)
            if current is None:
                merged[key] = item
                continue
            # Keep the payload with the stronger blended score, but preserve the
            # best route rank seen for this chunk across every query variant. A
            # year/entity rewrite often finds the exact answer at dense rank 2-5
            # while the original phrasing buries it at rank 40; discarding that
            # rank with the lower-similarity payload made the rewrite useless for
            # route-strong promotion into the cross-encoder window.
            if float(item.get("similarity") or 0) > float(current.get("similarity") or 0):
                keep, other = item, current
            else:
                keep, other = current, item
            for rank_key in ("dense_rank", "keyword_rank"):
                ranks = [
                    int(value) for value in (keep.get(rank_key), other.get(rank_key))
                    if value is not None
                ]
                if ranks:
                    keep[rank_key] = min(ranks)
            for score_key in ("semantic_similarity", "lexical_similarity"):
                values = [
                    float(value) for value in (keep.get(score_key), other.get(score_key))
                    if value is not None
                ]
                if values:
                    keep[score_key] = max(values)
            merged[key] = keep

    results = sorted(merged.values(), key=lambda item: item["similarity"], reverse=True)
    logger.info(
        "Hybrid retrieval: owner=%s queries=%d dense_candidates=%d merged=%d",
        owner_id, len(query_texts), len(merged), len(results),
    )
    return results


def _fts_candidates(question, question_terms, weights, frequencies, owner_id, limit, document_id=None, document_ids=None):
    """Merge the bounded FTS routes into one deduplicated candidate list.

    Each route is capped at `limit`, so candidate generation stays bounded. A
    chunk surfaced by several routes keeps the best (lowest) BM25 rank.
    """
    queries = []
    or_query = _fts_query(question_terms)
    if or_query:
        queries.append(or_query)
    rare_terms = _rarest_terms(weights, frequencies)
    rare_query = _fts_rare_query(rare_terms)
    if rare_query and rare_query != or_query and len(rare_terms) < len(question_terms):
        queries.append(rare_query)
    phrase_query = _fts_phrase_query(question)
    if phrase_query and phrase_query not in queries:
        queries.append(phrase_query)
    # Acronym expansions are learned from the indexed corpus itself: chunks that
    # mention the acronym are scanned for an inline definition such as
    # "Full Name (ABC)", and that full name becomes an extra phrase query.
    acronym_phrases = []
    for acr in sorted(question_acronyms(question))[:4]:
        try:
            mention_hits = db.search_indexed_chunks(f'"{acr}"', owner_id, 25)
        except Exception:
            mention_hits = []
        for hit in mention_hits:
            for phrase in inline_acronym_definitions(str(hit.get("text") or "")).get(acr, []):
                quoted = '"' + phrase.replace('"', " ").strip() + '"'
                if quoted not in acronym_phrases:
                    acronym_phrases.append(quoted)
        acronym_phrases = acronym_phrases[:4]
    if acronym_phrases:
        acronym_query = " OR ".join(acronym_phrases)
        if acronym_query not in queries:
            queries.append(acronym_query)

    target_ids = [str(d) for d in (document_ids or []) if d]
    target_set = set(target_ids)
    merged = {}
    for query in queries:
        try:
            hits = db.search_indexed_chunks(
                query, owner_id, limit, document_id=document_id, document_ids=target_ids or None
            )
        except TypeError:
            try:
                hits = db.search_indexed_chunks(query, owner_id, limit, document_id=document_id)
            except TypeError:
                hits = db.search_indexed_chunks(query, owner_id, limit)
        for hit in hits:
            if document_id and str(hit.get("document_id") or "") != str(document_id):
                continue
            if target_set and str(hit.get("document_id") or "") not in target_set:
                continue
            chunk_id = hit["chunk_id"]
            previous = merged.get(chunk_id)
            if previous is None or _bm25_rank(hit) < _bm25_rank(previous):
                merged[chunk_id] = hit
    return sorted(merged.values(), key=_bm25_rank)


def _bm25_rank(hit):
    value = hit.get("rank")
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def get_block_context(document_id, block_index, chunk_ordinal, max_chars=4000):
    """Return a bounded window around a chunk from its original extracted block.

    The selected chunk remains the citation anchor; adjacent sibling chunks are
    supplied only as local context to avoid losing sentence/table continuity at
    chunk boundaries. Legacy chunks without block metadata simply return None.
    """
    if document_id is None or block_index is None or chunk_ordinal is None:
        return None
    try:
        result = collection().get(
            where={"$and": [
                {"document_id": str(document_id)},
                {"block_index": int(block_index)},
            ]},
            include=["documents", "metadatas"],
        )
    except Exception:
        logger.exception("Could not load sibling evidence chunks for %s", document_id)
        return None
    rows = []
    for text, metadata in zip(result.get("documents") or [], result.get("metadatas") or []):
        metadata = metadata or {}
        if metadata.get("parent_evidence_id") is None:
            continue
        rows.append((int(metadata.get("chunk_ordinal", 0)), str(text or ""), metadata))
    rows.sort(key=lambda item: item[0])
    if not rows:
        return None
    wanted = int(chunk_ordinal)
    limit = max(1, int(max_chars))
    for window in (
        [row for row in rows if abs(row[0] - wanted) <= 1],
        [row for row in rows if row[0] in (wanted, wanted + 1)],
        [row for row in rows if row[0] in (wanted - 1, wanted)],
        [row for row in rows if row[0] == wanted],
    ):
        if not window:
            continue
        combined = "\n\n".join(row[1] for row in window if row[1])
        if combined and len(combined) <= limit:
            return combined
    return None


_CHUNK_HEADER_RE = re.compile(r"^\[Document:[^\]\n]*\]\n")
_SENTENCE_END_RE = re.compile(r"[.!?:;\"”)\]]\s*$")


def _strip_chunk_header(text: str) -> str:
    return _CHUNK_HEADER_RE.sub("", str(text or ""), count=1)


def _block_chunks(document_id, block_index) -> list[tuple[int, str]]:
    """All (ordinal, text) chunks of one extracted block (page/slide/sheet), in order."""
    if document_id is None or block_index is None or int(block_index) < 0:
        return []
    try:
        result = collection().get(
            where={"$and": [{"document_id": str(document_id)}, {"block_index": int(block_index)}]},
            include=["documents", "metadatas"],
        )
    except Exception:
        logger.debug("Could not load block %s of %s", block_index, document_id, exc_info=True)
        return []
    rows = [
        (int((meta or {}).get("chunk_ordinal", 0)), str(text or ""))
        for text, meta in zip(result.get("documents") or [], result.get("metadatas") or [])
        if text
    ]
    rows.sort(key=lambda item: item[0])
    return rows


def get_cross_block_continuation(document_id, block_index, chunk_ordinal, chunks_in_block,
                                 text: str, max_chars: int = 600) -> dict:
    """Text that bridges a page/slide boundary for a chunk at the edge of its block.

    Chunking is per extracted block, so a sentence, list or table that runs
    onto the next page is split with no overlap. For the last chunk of a block
    that ends mid-sentence this returns the start of the next block up to its
    first sentence end; for the first chunk of a block that starts
    mid-sentence it returns the tail of the previous block. The chunk itself
    stays the citation anchor; this is supporting context only.
    """
    out = {"before": "", "after": ""}
    if document_id is None or block_index is None or chunk_ordinal is None:
        return out
    body = _strip_chunk_header(text).strip()
    if not body:
        return out
    ordinal, block = int(chunk_ordinal), int(block_index)
    total = int(chunks_in_block or 0)
    is_last = total <= 0 or ordinal >= total - 1
    if is_last and not _SENTENCE_END_RE.search(body):
        nxt = _block_chunks(document_id, block + 1)
        if nxt:
            following = _strip_chunk_header(nxt[0][1]).strip()
            cut = re.search(r"[.!?](?:\s|$)", following[:max_chars])
            out["after"] = following[: cut.end()].strip() if cut else following[:max_chars].rsplit(" ", 1)[0]
    if ordinal == 0 and re.match(r"^[a-z0-9,;)\-]", body):
        prev = _block_chunks(document_id, block - 1)
        if prev:
            preceding = _strip_chunk_header(prev[-1][1]).strip()
            tail = preceding[-max_chars:]
            starts = [m.end() for m in re.finditer(r"[.!?]\s+", tail)]
            out["before"] = (tail[starts[-1]:] if starts else tail.split(" ", 1)[-1]).strip()
    return out


def get_adjacent_page_chunks(document_id, block_index, max_ordinals: int = 1) -> list[dict]:
    """Fetch initial chunk(s) of block_index to bridge multi-page notes, tables, and numbered steps."""
    if document_id is None or block_index is None or int(block_index) < 0:
        return []
    try:
        result = collection().get(
            where={"$and": [
                {"document_id": str(document_id)},
                {"block_index": int(block_index)},
            ]},
            include=["documents", "metadatas"],
        )
    except Exception:
        return []
    from app.ingestion.chunk_metadata import normalize_hit_metadata
    out = []
    for cid, text, meta in zip(
        result.get("ids") or [], result.get("documents") or [], result.get("metadatas") or []
    ):
        if not text:
            continue
        m = meta or {}
        if int(m.get("chunk_ordinal", 0)) <= max_ordinals:
            out.append({
                "id": cid,
                "text": str(text),
                "metadata": normalize_hit_metadata(m, chunk_id=cid),
                "similarity": 0.50,
                "semantic_similarity": 0.50,
                "lexical_similarity": 0.25,
            })
    out.sort(key=lambda h: int((h.get("metadata") or {}).get("chunk_ordinal", 0)))
    return out


def delete(document_id):
    # Explicit deletion/recovery only; never called on normal initialization.
    collection().delete(where={"document_id": document_id})
    db.remove_indexed_chunks(document_id)

def document_chunk_count(document_id):
    c = collection()
    return len(c.get(where={"document_id": document_id}, include=["metadatas"])["ids"])

def rebuild_fts_for_document(document_id, batch_size=500):
    """Rebuild one document's FTS rows from persisted ChromaDB records."""
    from app.ingestion.chunk_metadata import normalize_hit_metadata
    c = collection()
    offset = 0
    while True:
        result = c.get(where={"document_id": document_id}, limit=batch_size, offset=offset,
                       include=["documents", "metadatas"])
        ids = result.get("ids") or []
        if not ids:
            break
        records = []
        for chunk_id, text, metadata in zip(ids, result.get("documents") or [],
                                             result.get("metadatas") or []):
            if text is not None and metadata:
                records.append({"id": chunk_id, "text": text, "metadata": normalize_hit_metadata(metadata, chunk_id=chunk_id)})
        db.index_chunks(records)
        offset += len(ids)
        if len(ids) < batch_size:
            break


def list_chunk_document_ids():
    c = collection()
    ids = set()
    total = c.count()
    batch_size = 500
    for offset in range(0, total, batch_size):
        result = c.get(limit=batch_size, offset=offset, include=["metadatas"])
        for meta in result.get("metadatas") or []:
            if meta and meta.get("document_id"):
                ids.add(meta["document_id"])
    return ids


def backfill_owner_metadata(documents):
    """Add ownership metadata to legacy chunks without deleting/recreating the collection."""
    c = collection()
    for doc in documents:
        docid = doc.get("document_id")
        if not docid:
            continue
        offset = 0
        while True:
            result = c.get(where={"document_id": docid}, limit=500, offset=offset,
                           include=["metadatas"])
            ids = result.get("ids", [])
            metas = result.get("metadatas", [])
            if not ids:
                break
            batch_metas = []
            for meta in metas:
                metadata = dict(meta or {})
                metadata["owner_id"] = "local"
                batch_metas.append(metadata)
            c.update(ids=ids, metadatas=batch_metas)
            offset += len(ids)
            if len(ids) < 500:
                break


def backfill_text_search():
    """Populate FTS for pre-existing ChromaDB chunks after an application update."""
    from app.ingestion.chunk_metadata import normalize_hit_metadata
    c = collection()
    total = c.count()
    if not total or db.indexed_chunk_count() >= total:
        return
    batch_size = 500
    for offset in range(0, total, batch_size):
        result = c.get(limit=batch_size, offset=offset, include=["documents", "metadatas"])
        records = []
        for chunk_id, text, metadata in zip(result.get("ids") or [], result.get("documents") or [], result.get("metadatas") or []):
            if text and metadata:
                records.append({"id": chunk_id, "text": text, "metadata": normalize_hit_metadata(metadata, chunk_id=chunk_id)})
        db.index_chunks(records)


def verify_field_in_document(
    document_id: str,
    field_name: str,
    owner_id: str = "local",
    aliases: list[str] | None = None,
) -> dict:
    """Verify whether a target field exists anywhere in a document across all pages/periods/sections.

    Runs targeted keyword/dense search scoped to `document_id`, then scans every
    indexed chunk in ChromaDB for that document before concluding completeness.
    """
    from app.ingestion.chunk_metadata import normalize_hit_metadata
    if not document_id or not field_name:
        return {"verified_complete": False, "found": False, "hits": [], "chunks_checked": 0, "total_chunks": 0}

    queries = [field_name] + [a for a in (aliases or []) if a]
    terms = _query_terms(" ".join(queries))
    matched_by_id: dict[str, dict] = {}

    for q in queries[:3]:
        for hit in search_keyword(q, owner_id=owner_id, limit=25, document_id=document_id):
            matched_by_id[hit["id"]] = hit
        try:
            for hit in search_dense(q, owner_id=owner_id, limit=15, document_id=document_id):
                matched_by_id.setdefault(hit["id"], hit)
        except Exception:
            pass

    chunks_checked = 0
    total_chunks = 0
    sections_checked: set[str] = set()
    verified_complete = False
    try:
        doc_row = db.get_document(document_id)
        expected_chunks = int((doc_row or {}).get("chunk_count") or 0)
        c = collection()
        got = c.get(where={"document_id": str(document_id)}, include=["documents", "metadatas"])
        ids = got.get("ids") or []
        docs = got.get("documents") or []
        metas = got.get("metadatas") or []
        total_chunks = max(len(ids), expected_chunks)
        for cid, txt, meta in zip(ids, docs, metas):
            chunks_checked += 1
            m = normalize_hit_metadata(meta or {}, chunk_id=cid)
            if m.get("section_heading"):
                sections_checked.add(str(m["section_heading"]))
            low = str(txt or "").lower()
            if field_name.lower() in low or (terms and sum(1 for t in terms if t in low) >= max(1, len(terms) // 2 + len(terms) % 2)):
                matched_by_id.setdefault(
                    cid,
                    {
                        "id": cid,
                        "text": str(txt or ""),
                        "metadata": m,
                        "similarity": 0.75,
                    },
                )
        verified_complete = bool(chunks_checked > 0 and (expected_chunks == 0 or chunks_checked >= expected_chunks))
    except Exception as exc:
        logger.warning("Complete document scan failed for %s (%s): %s", document_id, field_name, exc)
        verified_complete = False

    hits_list = list(matched_by_id.values())
    return {
        "verified_complete": verified_complete,
        "found": bool(hits_list),
        "hits": hits_list,
        "chunks_checked": chunks_checked,
        "total_chunks": total_chunks,
        "sections_checked": sorted(sections_checked),
    }
