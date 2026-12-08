"""Deterministic local reranker using relevance, coverage and answer-bearing cues."""
import logging
import math
import re

from app.core.config import settings

logger = logging.getLogger(__name__)

# Upper bound of the deterministic score, used only to normalise it to ~0..1
# before blending it with the BGE cross-encoder score.
_DETERMINISTIC_MAX = 1.36

# The BGE cross-encoder is a required pipeline dependency; it is loaded at most
# once per process and cached here.
_bge_encoder = None

# Optional score trace for offline diagnosis; disabled in normal operation.
_TRACE_SCORES = False
_SCORE_TRACE: dict[str, dict] = {}

_STOP = {"the", "and", "for", "with", "what", "when", "where", "which", "who", "does",
         "from", "that", "this", "are", "was", "how", "about", "into", "you", "is",
         "a", "an", "of", "to", "in", "on", "it", "be", "by", "as"}
# Editorial, publisher and back-matter apparatus. This is not the source
# passage itself, so it must not outrank it merely because it repeats the
# subject's name; it is demoted unless the question is actually about it.
_APPARATUS = re.compile(
    r"(about this edition|(?:copyright\s*(?:©|\(c\)|\d{4}|notice|holder|page|information|statement|permission))|©\s*\d{4}|isbn|transcription, correction|"
    r"editorial commentary|\[(?:[A-Za-z0-9_.-]*(?:staff|editor|transcrib|annotat|curat)[A-Za-z0-9_.-]*)\]|^\s*glossary\s*$|^\s*index\s*$|"
    r"all rights reserved|(?:read|browse)\s+and\s+download\s+(?:free\s+)?(?:books?|texts?|ebooks?|documents?)|downloaded from [a-z0-9.-]+|"
    r"index\s+to\s+exhibits|consent\s+of\s+independent\s+registered\s+public\s+accounting|"
    r"certification\s+pursuant\s+to\s+18\s+u\.?s\.?c|sarbanes-oxley\s+act\s+of\s+2002|"
    r"power\s+of\s+attorney)",
    re.I | re.M
)
# Structural front matter. A table of contents legitimately answers chapter or
# title questions, so it is demoted only when it barely relates to the query
# rather than merely because it is structural.
_STRUCTURE = re.compile(r"table of contents|^\s*contents\s*$", re.I | re.M)
# Vocabulary of the apparatus detected by _APPARATUS. A question that actually
# asks about the apparatus (its edition, commentary, download instructions, ...)
# is recognised by these words and must not have the apparatus suppressed.
_BOILERPLATE_TOPIC = {
    "edition", "transcription", "correction", "corrections", "commentary",
    "editorial", "glossary", "index", "contents", "copyright", "isbn", "markup",
    "download", "downloads", "downloaded", "free", "catalogue", "catalog",
    "publisher", "publishers", "order", "orders", "buy", "purchase", "scan", "code",
    "published", "publication", "translator", "translation", "title", "cover",
}
_NUMBER = re.compile(r"(?<!\w)(?:₹|rs\.?\s*)?\d[\d,]*(?:\.\d+)?%?(?!\w)", re.I)


_EMAIL_TOKEN_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def _tokens(text):
    raw = text or ""
    toks = [t.lower() for t in re.findall(r"[\w-]+", raw, flags=re.UNICODE)]
    emails = [e.lower() for e in _EMAIL_TOKEN_RE.findall(raw)]
    if emails:
        toks.extend(emails)
    return toks


def _boilerplate(text):
    return bool(_APPARATUS.search(text or ""))


def _query_about_boilerplate(query):
    """True when the question itself concerns the boilerplate/apparatus.

    The previous gate keyed on the chunk's overall query-term coverage, which let
    high-overlap commentary (for example an editor's notes that repeat the
    subject's name) escape the penalty and outrank the real source passage. This
    asks the question-topic directly instead.
    """
    if _APPARATUS.search(query or "") or _STRUCTURE.search(query or ""):
        return True
    return bool({t for t in _tokens(query) if len(t) > 2} & _BOILERPLATE_TOPIC)


def extract_answer_lists(text: str) -> list[list[str]]:
    """Extract explicit positive lists from prose, ordinals, and numbered lines."""
    cue = re.compile(
        r"\b(?:are|include|includes|consist of|consists of|comprise|comprises|following)\s+"
        r"([^.!?]{0,320})", re.I
    )
    filler = {"a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
              "in", "is", "of", "on", "or", "the", "to", "with", "one", "word"}
    text = text or ""
    lists = []

    # Numbered and bulleted lists are strong structure signals independent of
    # document type or punctuation style.
    marked = re.findall(r"(?m)^\s*(?:\d{1,3}[.)]|[-*•])\s+([^\r\n]+)", text)
    marked = [re.sub(r"\s+", " ", item).strip(" \t;:-") for item in marked]
    if len(marked) >= 2:
        lists.append(marked)

    # Ordered prose lists often use "first ...; second ...; third ..." rather
    # than commas. Capture consecutive ordinals and the phrase following each.
    ordinals = {"first": 1, "second": 2, "third": 3, "fourth": 4,
                "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
                "ninth": 9, "tenth": 10}
    ordinal_matches = list(re.finditer(
        r"\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\b",
        text, re.I))
    for start_index, first_match in enumerate(ordinal_matches):
        sequence = [first_match]
        expected = ordinals[first_match.group(1).casefold()] + 1
        for candidate in ordinal_matches[start_index + 1:]:
            value = ordinals[candidate.group(1).casefold()]
            if value == expected and candidate.start() - sequence[-1].end() < 500:
                sequence.append(candidate)
                expected += 1
            elif value > expected or candidate.start() - sequence[-1].end() >= 500:
                break
        if len(sequence) < 2:
            continue
        items = []
        for index, marker in enumerate(sequence):
            end = sequence[index + 1].start() if index + 1 < len(sequence) else min(len(text), marker.end() + 350)
            phrase = text[marker.end():end].split(".", 1)[0]
            relation = re.search(r"\b(?:is|are)\b", phrase, re.I)
            if relation:
                phrase = phrase[relation.end():]
            phrase = re.split(r",\s*as,?\s", phrase, maxsplit=1, flags=re.I)[0]
            phrase = re.sub(r"\s+", " ", phrase).strip(" \t\r\n,;:-")
            phrase = re.sub(r"^(?:that of|the)\s+", "", phrase, flags=re.I)
            if phrase:
                items.append(phrase)
        if len(items) >= 2:
            lists.append(items)
            break

    for match in cue.finditer(text):
        raw = match.group(1)
        if re.match(r"\s*(?:not|never|beyond|outside)\b", raw, re.I):
            continue
        # Stop at a contrast that introduces an excluded or opposite group.
        contrast = re.search(
            r",\s+(?:and\s+)?(?:the\s+)?(?:other|others|remaining|rest)\s+"
            r"(?:are\s+)?(?:not|beyond|outside|except)\b|,\s+and\s+not\b", raw, re.I)
        if contrast:
            raw = raw[:contrast.start()]
        raw = re.sub(r"^\s*(?:a|the)\s+(?:collection|set|group|series)\s+of\s+",
                     "", raw, flags=re.I)
        # Keep a candidate within one clause; semicolons commonly separate
        # opposing properties or a new explanation.
        raw = raw.split(";", 1)[0]
        # In phrases such as "items include, for example, A, B, and C", the
        # items begin after "such as" rather than with the surrounding clause.
        if re.search(r"\bsuch as\b", raw, re.I):
            raw = re.split(r"\bsuch as\b", raw, maxsplit=1, flags=re.I)[1]
        if raw.count(",") < 2 and not (raw.count(",") and re.search(r"\band\b", raw, re.I)):
            continue
        sentence_start = max(text.rfind(mark, 0, match.start()) for mark in ".?!") + 1
        clause_prefix = text[sentence_start:match.start()]
        if (re.search(r"\b(?:not|never|neither|nor|beyond|outside|except)\b", clause_prefix, re.I)
                or re.match(r"\s*(?:not|never|beyond|outside)\b", raw, re.I)):
            continue
        members = []
        for part in re.split(r",|;|\band\b", raw, flags=re.I):
            item = re.sub(r"\s+", " ", part).strip(" \t\r\n:;-—")
            terms = [term for term in re.findall(r"[\w'-]+", item)
                     if term.casefold() not in filler and len(term) > 1]
            if terms and not re.fullmatch(r"in one word|in short|in other words", item, re.I):
                members.append(item)
        if len(members) >= 2:
            lists.append(members)
    return lists


def rerank(query: str, hits: list[dict], limit: int | None = None) -> list[dict]:
    terms = {t for t in _tokens(query) if len(t) > 2 and t not in _STOP}
    try:
        from app.rag.planner import query_variants
        variant_terms = [
            {t for t in _tokens(variant) if len(t) > 2 and t not in _STOP}
            for variant in query_variants(query)[1:]
        ]
    except Exception:
        variant_terms = []
    # "name" is both a verb ("name the members") and a noun ("the name of").
    # A bare noun use must not flag a single-value question as a list question:
    # doing so inflated the score of any list-bearing chunk by +0.14 and pushed
    # the genuinely answering passage out of the window.
    asks_for_items = bool(re.search(
        r"\b(?:list|enumerate|identify)\b|\bname\s+(?:the|all|each|every|any|both)\b"
        r"|\b(?:what|which)\b.{0,40}\b(?:are|include|consist|comprise)\b",
        query or "", re.I
    ) or re.search(r"\b(?:what|which)\b.{0,35}\b(?:kinds?|types?|forms?)\b", query or "", re.I))
    asks_about_group = bool(re.search(
        r"\b(?:club|alliance|group|society|association|organization)\b", query or "", re.I))
    query_numbers = set(_NUMBER.findall(query or ""))
    # Whether the question concerns apparatus is a property of the question, so
    # it is decided once here rather than from each candidate's coverage.
    about_boilerplate = _query_about_boilerplate(query)
    about_ocr = bool(re.search(r"\b(?:ocr|visual|scanned|scan)\b", query or "", re.I))
    clean_pages_present = {
        (
            str((h.get("metadata") or {}).get("document_id") or ""),
            re.sub(r"\s+visual\s+ocr$", "", str((h.get("metadata") or {}).get("source_location") or ""), flags=re.I).strip().lower(),
        )
        for h in hits
        if not re.search(r"visual\s+ocr$", str((h.get("metadata") or {}).get("source_location") or ""), re.I)
        and len((h.get("text") or "").strip()) >= 100
    }
    ranked = []
    for hit in hits:
        text = hit.get("text", "") or ""
        text_terms = set(_tokens(text))
        coverage = max(
            [len(terms & text_terms) / max(1, len(terms))]
            + [0.85 * len(variant & text_terms) / max(1, len(variant))
               for variant in variant_terms]
        )
        semantic = hit.get("semantic_similarity")
        hybrid = max(0.0, min(1.0, float(hit.get("similarity", 0) or 0)))
        fusion = float(hit.get("fusion_score") or 0)
        query_phrase = " ".join(_tokens(query))
        normalized_text = " ".join(_tokens(text))
        phrase = 1.0 if len(terms) > 1 and query_phrase and query_phrase in normalized_text else 0.0
        # Exact requested figures/identifiers should be prominent when present.
        number_match = bool(query_numbers and query_numbers.intersection(_NUMBER.findall(text)))
        answer_cue = bool(re.search(
            r"\b(is|are|was|were|has|had|amount|total|revenue|date|dated|signed|"
            r"appointed|located|requires|required|means|defined as|includes?|consists of|"
            r"comprises|refers to|within .{0,50} are)\b", text, re.I
        ))
        list_answer_cue = asks_for_items and bool(extract_answer_lists(text))
        group_answer_cue = asks_about_group and bool(
            re.search(r"\b(?:club|alliance|group|society|association|organization)\b", text, re.I)
            and re.search(r"\b(?:form(?:ed)?|found|founded|establish(?:ed)?|organize(?:d)?|undertook|purpose|improvement)\b", text, re.I)
        )
        semantic_signal = float(semantic) if semantic is not None else hybrid
        meta = hit.get("metadata") or {}
        title_str = f"{meta.get('filename') or ''} {meta.get('document_name') or ''} {meta.get('section_heading') or ''}"
        q_set = {t for t in _tokens(query) if len(t) >= 3}
        title_toks = {t for t in _tokens(title_str) if len(t) >= 3}
        title_overlap = (len(q_set & title_toks) / max(1, len(q_set))) if (q_set and title_toks) else 0.0
        item = dict(hit)
        item.update({
            "query_term_coverage": round(coverage, 4),
            "exact_number_match": number_match,
            "answer_bearing_cue": answer_cue,
            "list_answer_cue": list_answer_cue,
            "group_answer_cue": group_answer_cue,
            "rerank_score": (0.50 * hybrid + 0.22 * coverage
                             + 0.12 * semantic_signal + 0.10 * min(1.0, fusion * 60)
                             + 0.02 * phrase + 0.02 * number_match + 0.06 * answer_cue
                             + 0.14 * list_answer_cue + 0.18 * group_answer_cue
                             + 0.08 * title_overlap),
        })
        # Penalize apparatus (front matter, editorial notes, back matter,
        # publisher pages) whenever the question is not itself about that
        # apparatus. This no longer depends on the candidate's term coverage,
        # which previously let high-overlap commentary escape the penalty.
        # The factor is tracked separately so the optional BGE backend can be
        # blended in before the penalty is applied.
        factor = 1.0
        toc_dots = len(re.findall(r"\.{4,}", text)) >= 2
        if _boilerplate(text) and not about_boilerplate:
            factor = 0.60
            item["boilerplate"] = True
        elif toc_dots and not about_boilerplate:
            factor = 0.50
            item["boilerplate"] = True
        elif _STRUCTURE.search(text) and not about_boilerplate and coverage < 0.25:
            # Structural front matter keeps the previous, milder behaviour:
            # demoted only when it barely relates to the query.
            factor = 0.65
            item["boilerplate"] = True
        elif len(text.strip()) < 110 and not about_boilerplate:
            factor *= 0.65
        meta = hit.get("metadata") or {}
        loc = str(meta.get("source_location") or "")
        q_low = (query or "").lower()
        q_terms = {t for t in _tokens(query) if len(t) > 2}
        # Boost exact structural target labels (e.g. "Table 1.1", "Chapter 8") when not a TOC line
        if not toc_dots:
            for lbl in re.findall(r"\b(?:table|figure|chapter|clause|section|appendix)\s+[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*\b", query or "", re.I):
                if re.search(rf"\b{re.escape(lbl)}\b", text, re.I):
                    factor *= 1.18
                    item["_pin_boost"] = max(float(item.get("_pin_boost") or 0.0), 0.25)
                    break
            # Generic role/roster header boost: if query asks for a role/title (e.g. "Who is the <Role>?")
            # and text presents a matching uppercase/colon heading followed by a proper name, modestly pin it.
            role_match = re.search(r"\b(?:who\s+(?:is|was|are|were)\s+(?:the\s+)?|current\s+)([a-z][a-z\s-]{2,28}?)(?:\s+(?:in|of|at|for)\b|\?|$)", q_low)
            if role_match and len(role_match.group(1).strip()) >= 3:
                role_phrase = r"\s+".join(re.escape(w) for w in role_match.group(1).strip().split())
                if re.search(rf"(?:^|\n)\s*{role_phrase}s?\s*[:\n\s]+[A-Z][a-z]+", text, re.I):
                    factor *= 1.15
                    item["_pin_boost"] = max(float(item.get("_pin_boost") or 0.0), 0.25)
        # Metadata-aware boost: honor explicit section headings and structured tables cleanly.
        sec_heading = str(meta.get("section_heading") or "").strip().lower()
        sec_terms = {t for t in _tokens(sec_heading) if len(t) > 2}
        if sec_heading and q_terms:
            if sec_terms and (sec_terms & q_terms):
                factor *= 1.08
            # Role/heading alignment (metadata filtering): when the question asks
            # for a titled role and the chunk sits under that exact section
            # heading, its lexical overlap is usually low ("GOVERNOR: Sanjay
            # Malhotra") even though it is the precise answer. Promote it enough
            # to enter the cross-encoder window.
            role_roots = {
                "governor", "chairman", "chairperson", "chair", "ceo", "cfo",
                "cto", "coo", "president", "director", "deputy", "secretary",
                "treasurer", "author", "editor", "publisher", "founder",
                "auditor", "manager", "officer",
            }
            q_roots = {t.rstrip("s") for t in q_terms if len(t) > 2}
            heading_roots = {t.rstrip("s") for t in sec_terms}
            if q_roots & role_roots and heading_roots & role_roots:
                factor *= 1.65
                item["_pin_boost"] = max(float(item.get("_pin_boost") or 0.0), 0.32)
        if meta.get("content_type") == "table" and re.search(
            r"\b(?:table|tabulate|specifications?|specs?|columns?|rows?|matrix|schedule|capacity|figures?|metrics?|numbers?)\b",
            q_low,
        ):
            factor *= 1.12
        # Period & metric-basis alignment cues
        q_years = set(re.findall(r"\b(?:1[5-9]\d{2}|20\d{2})\b", q_low))
        if len(q_years) == 1 and not re.search(r"\b(?:compare|comparison|versus|vs\.?|trend|growth|change)\b", q_low):
            target_y = next(iter(q_years))
            t_years = set(re.findall(r"\b(?:1[5-9]\d{2}|20\d{2})\b", text))
            if target_y in t_years:
                factor *= 1.08
            elif t_years and target_y not in t_years:
                factor *= 0.90
        if re.search(r"\bnon[-\s]?gaap\b", q_low):
            if re.search(r"\bnon[-\s]?gaap\b", text, re.I):
                factor *= 1.12
            elif re.search(r"\bgaap\b", text, re.I):
                factor *= 0.86
        elif re.search(r"\bgaap\b", q_low):
            if re.search(r"\bgaap\b", text, re.I) and not re.search(r"\bnon[-\s]?gaap\b", text, re.I):
                factor *= 1.10
        if re.search(r"\bdiluted\b", q_low) and re.search(r"\bbasic\b", text, re.I) and not re.search(r"\bdiluted\b", text, re.I):
            factor *= 0.88
        elif re.search(r"\bbasic\b", q_low) and re.search(r"\bdiluted\b", text, re.I) and not re.search(r"\bbasic\b", text, re.I):
            factor *= 0.88
        if not about_ocr and re.search(r"visual\s+ocr$", loc, re.I):
            page_key = (
                str(meta.get("document_id") or ""),
                re.sub(r"\s+visual\s+ocr$", "", loc, flags=re.I).strip().lower(),
            )
            if page_key in clean_pages_present:
                factor *= 0.60
        item["_rerank_base"] = item["rerank_score"]
        item["_rerank_factor"] = factor
        item["rerank_score"] = item["_rerank_base"] * factor
        if _TRACE_SCORES:
            _SCORE_TRACE[str(hit.get("id"))] = {
                "base": item["_rerank_base"], "factor": factor,
                "coverage": coverage, "hybrid": hybrid, "semantic": semantic,
                "lexical": hit.get("lexical_similarity"), "fusion": fusion,
                "dense_rank": hit.get("dense_rank"), "keyword_rank": hit.get("keyword_rank"),
                "exact_number": number_match, "answer": answer_cue,
                "score": item["rerank_score"],
            }
        ranked.append(item)

    ranked.sort(key=lambda h: h["rerank_score"], reverse=True)
    # Bounded candidate pool for the local cross-encoder. A retrieved page is
    # often split into several chunks, and the answer can live in the sibling
    # chunk rather than the highest-scoring one. Keeping two chunks per page (three
    # for table/comparison questions) lets BGE rescore them instead of discarding
    # the genuinely answering sibling before it is ever seen.
    pool_size = min(
        len(ranked),
        max(int(getattr(settings, "reranker_pool_size", 14) or 14),
            (limit * 2) if limit else 14),
    )

    table_or_multi = bool(re.search(r"\b(?:table|tabulate|compare|comparison|contrast)\b", query or "", re.I))
    max_per_page = 3 if table_or_multi else 2

    def _page_dedup_order(items: list[dict]) -> list[dict]:
        primary: list[dict] = []
        overflow: list[dict] = []
        seen_pages: dict[tuple[str, str], int] = {}
        for item in items:
            m = item.get("metadata") or {}
            loc_clean = re.sub(r"\s+visual\s+ocr$", "", str(m.get("source_location") or ""), flags=re.I).strip().lower()
            if loc_clean:
                pk = (str(m.get("document_id") or ""), loc_clean)
                cnt = seen_pages.get(pk, 0)
                if cnt >= max_per_page:
                    overflow.append(item)
                    continue
                seen_pages[pk] = cnt + 1
            primary.append(item)
        return primary + overflow

    distinct_docs = list(dict.fromkeys(
        str((item.get("metadata") or {}).get("document_id") or "")
        for item in ranked
        if (item.get("metadata") or {}).get("document_id")
    ))
    if 2 <= len(distinct_docs) <= 6 and len(ranked) > pool_size:
        # Ensure each represented document (e.g. in a multi-doc comparison) keeps
        # top candidates inside the BGE reranking window rather than being crowded out.
        per_doc_keep = max(2, pool_size // len(distinct_docs))
        picked_ids = set()
        balanced = []
        by_doc_bucket: dict[str, list[dict]] = {d: [] for d in distinct_docs}
        for item in ranked:
            did = str((item.get("metadata") or {}).get("document_id") or "")
            if did in by_doc_bucket:
                by_doc_bucket[did].append(item)
        for d in by_doc_bucket:
            by_doc_bucket[d] = _page_dedup_order(by_doc_bucket[d])[:per_doc_keep]
        for idx in range(per_doc_keep):
            for d in distinct_docs:
                if idx < len(by_doc_bucket[d]) and len(balanced) < pool_size:
                    cand = by_doc_bucket[d][idx]
                    cid = id(cand)
                    if cid not in picked_ids:
                        picked_ids.add(cid)
                        balanced.append(cand)
        for item in _page_dedup_order(ranked):
            if len(balanced) >= pool_size:
                break
            if id(item) not in picked_ids:
                picked_ids.add(id(item))
                balanced.append(item)
        to_rerank = balanced
        tail = [item for item in ranked if id(item) not in picked_ids]
    else:
        ordered_for_bge = _page_dedup_order(ranked)
        to_rerank = ordered_for_bge[:pool_size]
        tail = ordered_for_bge[pool_size:]

    # Route-strong promotion. Dense and FTS are independent retrieval routes: an
    # FTS-only hit has no semantic neighbour and its blended similarity is capped
    # at ``lexical_weight * lexical``, so a lexically perfect gold chunk can sit
    # at rank 60+ even though the keyword route ranked it in the top dozen. Admit
    # the strongest candidates from each route into the cross-encoder window so a
    # confirmed answer is rescored by BGE instead of being buried by the hand-
    # weighted blend before the cross-encoder ever sees it.
    selected_ids = {id(item) for item in to_rerank}
    route_budget = min(16, max(8, pool_size // 2))
    promoted: list[dict] = []

    def _promote(route_items, count: int) -> None:
        added = 0
        for candidate in route_items:
            if added >= count or len(promoted) >= route_budget:
                return
            key = id(candidate)
            if key in selected_ids:
                continue
            selected_ids.add(key)
            promoted.append(candidate)
            added += 1

    subject_route = sorted(
        ranked,
        key=lambda item: (float(item.get("query_term_coverage") or 0.0), float(item.get("similarity") or 0.0)),
        reverse=True,
    )
    _promote(subject_route, 6)
    keyword_route = sorted(
        (item for item in ranked if item.get("keyword_rank") is not None),
        key=lambda item: float(item.get("keyword_rank") or 0.0),
    )
    _promote(keyword_route, 12)
    dense_route = sorted(
        (item for item in ranked if item.get("dense_rank") is not None),
        key=lambda item: float(item.get("dense_rank") or 0.0),
    )
    _promote(dense_route, 6)
    fusion_route = sorted(
        (item for item in ranked if float(item.get("fusion_score") or 0.0) > 0.0),
        key=lambda item: float(item.get("fusion_score") or 0.0), reverse=True,
    )
    _promote(fusion_route, 4)

    # Admit route-strong candidates first, then the deterministic pool. If a
    # pair cap is configured, keep the highest-priority pairs and leave every
    # displaced candidate in the result tail (scored deterministically, not by
    # the cross-encoder) so bounding cost never drops a candidate entirely.
    combined = promoted + to_rerank
    max_pairs = max(0, int(getattr(settings, "reranker_max_bge_pairs", 0) or 0))
    if max_pairs and len(combined) > max_pairs:
        combined = combined[:max_pairs]
    if promoted or max_pairs:
        to_rerank = combined
        kept_ids = {id(item) for item in to_rerank}
        tail = [item for item in ranked if id(item) not in kept_ids]

    _apply_bge(query, to_rerank)
    # Chunk-to-document aggregation: boost chunks from documents with multiple strong hits
    doc_scores: dict[str, list[float]] = {}
    for item in to_rerank:
        did = str((item.get("metadata") or {}).get("document_id") or "")
        if did:
            doc_scores.setdefault(did, []).append(float(item.get("rerank_score") or 0.0))
    doc_support = {
        did: sum(sorted(vals, reverse=True)[:2]) / min(2, len(vals))
        for did, vals in doc_scores.items()
    }
    for item in to_rerank:
        did = str((item.get("metadata") or {}).get("document_id") or "")
        if did in doc_support:
            item["rerank_score"] = 0.88 * float(item.get("rerank_score") or 0.0) + 0.12 * doc_support[did]
    weight = max(0.0, min(1.0, float(getattr(settings, "reranker_bge_weight", 0.7))))
    min_reranked = min((float(item.get("rerank_score") or 0.0) for item in to_rerank), default=0.0)
    for item in to_rerank:
        pin = float(item.pop("_pin_boost", 0.0) or 0.0)
        if pin > 0:
            item["rerank_score"] = min(1.0, float(item.get("rerank_score") or 0.0) + pin)
        item.pop("_rerank_base", None)
        item.pop("_rerank_factor", None)
    for item in tail:
        # Scale tail onto the exact same [0, 1] range as to_rerank (with bge=0.0) and
        # clamp strictly below the lowest BGE-reranked item so tail chunks never outrank to_rerank.
        pin = float(item.pop("_pin_boost", 0.0) or 0.0)
        det = max(0.0, min(1.0, float(item.get("_rerank_base") or 0.0) / _DETERMINISTIC_MAX))
        scaled = (1.0 - weight) * det * float(item.get("_rerank_factor") or 1.0)
        item["rerank_score"] = min(1.0, min(scaled, max(0.0, min_reranked * 0.90)) + pin)
        item.pop("_rerank_base", None)
        item.pop("_rerank_factor", None)
    to_rerank.sort(key=lambda h: h["rerank_score"], reverse=True)
    tail.sort(key=lambda h: h["rerank_score"], reverse=True)
    all_ranked = to_rerank + tail
    return all_ranked[:limit] if limit else all_ranked


def _load_bge():
    """Load the required local BGE cross-encoder once, offline.

    Reranking is a mandatory pipeline stage, so a missing ``sentence-transformers``
    dependency or an unavailable model raises a clear error instead of silently
    degrading. The model is never fetched from a remote hub
    (``local_files_only=True``).
    """
    global _bge_encoder
    if _bge_encoder is not None:
        return _bge_encoder
    try:
        from sentence_transformers import CrossEncoder
    except Exception as exc:  # noqa: BLE001 - required dependency
        raise RuntimeError(
            "The BGE reranker is required but sentence-transformers is not installed. "
            "Install it (pip install sentence-transformers) and make the model available locally."
        ) from exc
    model = str(getattr(settings, "reranker_model_path", "") or "").strip() or settings.reranker_model
    try:
        _bge_encoder = CrossEncoder(model, local_files_only=True)
    except Exception as exc:  # noqa: BLE001 - required model
        raise RuntimeError(
            f"The BGE reranker model {model!r} could not be loaded offline. Vendor the model "
            "locally (e.g. set RERANKER_MODEL_PATH) so it can be loaded without network access."
        ) from exc
    logger.info("BGE reranker loaded offline: %s", model)
    return _bge_encoder


def _sigmoid(value):
    """Map an unbounded cross-encoder logit into 0..1 without overflowing."""
    try:
        return 1.0 / (1.0 + math.exp(-float(value)))
    except OverflowError:
        return 0.0 if value < 0 else 1.0


def _rerank_window(query: str, text: str, max_chars: int) -> str:
    """Return a query-focused window for chunks longer than the model can see.

    Index chunks are normally bounded by ``chunk_size`` and fit the cross-encoder
    window. This fallback only runs for oversized table/overflow chunks, selecting
    the contiguous sentence window with the best query-term coverage instead of
    always passing the head of the chunk (which can hide a trailing answer row).
    """
    body = str(text or "")
    if len(body) <= max_chars:
        return body
    terms = {t for t in _tokens(query) if len(t) > 2 and t not in _STOP}
    pieces = [p for p in re.split(r"(?<=[.!?])\s+|\n+", body) if p.strip()]
    if not pieces:
        return body[:max_chars]
    best_text = body[:max_chars]
    best_score = len(terms & set(_tokens(best_text)))
    for start in range(len(pieces)):
        parts: list[str] = []
        length = 0
        for piece in pieces[start:]:
            if parts and length + len(piece) + 1 > max_chars:
                break
            parts.append(piece)
            length += len(piece) + 1
        if not parts:
            continue
        window = " ".join(parts)
        score = len(terms & set(_tokens(window)))
        if score > best_score:
            best_score = score
            best_text = window
    return best_text[:max_chars]


def _bge_pair_scores(query, ranked):
    """Return a 0..1 relevance score for every retrieved (query, chunk) pair.

    This is the single seam that invokes the cross-encoder. Tests replace it
    with a stub so the suite can run without the model installed.
    """
    if str(getattr(settings, "reranker_backend", "sentence_transformers") or "sentence_transformers").strip().lower() == "onnx":
        from app.retrieval.onnx_reranker import score_pairs
        from app.retrieval.ollama import inference_slot
        texts = [hit.get("text", "") or "" for hit in ranked]
        model_dir = str(getattr(settings, "reranker_model_path", "") or "").strip()
        with inference_slot("reranking"):
            return score_pairs(query, texts, model_dir=model_dir, batch_size=8)
    encoder = _load_bge()
    window_chars = max(400, int(getattr(settings, "reranker_window_chars", 1400) or 1400))
    max_length = max(128, int(getattr(settings, "reranker_max_length", 384) or 384))
    texts = [_rerank_window(query, hit.get("text", "") or "", window_chars) for hit in ranked]
    from app.retrieval.ollama import inference_slot
    with inference_slot("reranking"):
        try:
            raw = encoder.predict([(query, text) for text in texts], max_length=max_length, batch_size=8)
        except TypeError:
            raw = encoder.predict([(query, text) for text in texts])
    return [_sigmoid(value) for value in raw]


def _apply_bge(query, ranked):
    """Rescore candidates in place with the mandatory local BGE cross-encoder.

    Each candidate's final score is ``weight * bge + (1 - weight) * deterministic``
    so the cross-encoder sharpens ranking while the deterministic cue signals
    (which downstream evidence selection and list completion rely on) still
    contribute.
    """
    if not ranked:
        return
    scores = _bge_pair_scores(query, ranked)
    if len(scores) != len(ranked):
        raise RuntimeError(
            f"BGE reranker returned {len(scores)} scores for {len(ranked)} candidates."
        )
    weight = max(0.0, min(1.0, float(getattr(settings, "reranker_bge_weight", 0.7))))
    for hit, bge_norm in zip(ranked, scores):
        deterministic = max(0.0, min(1.0, float(hit.get("_rerank_base") or 0.0) / _DETERMINISTIC_MAX))
        blended = weight * float(bge_norm) + (1.0 - weight) * deterministic
        hit["bge_score"] = round(float(bge_norm), 4)
        hit["rerank_score"] = blended * float(hit.get("_rerank_factor") or 1.0)
