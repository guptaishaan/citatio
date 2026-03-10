"""Candidate ranking utilities for academic search results."""

import math
import re
from typing import Any, Optional


DEFAULT_SOURCE_WEIGHTS: dict[str, float] = {
    "openalex": 0.4,
    "semantic_scholar": 1.0,
    "google_scholar": 1.0,
}


def rank_candidates(
    query_text: str,
    candidates: list[dict],
    target_year: Optional[int] = None,
    top_k: int = 20,
    source_weights: Optional[dict[str, float]] = None,
) -> list[dict]:
    """Deduplicate candidates and rank them using token overlap with the query, a weak citation signal, and a small type bonus.

    Deduplication is performed before scoring. If a DOI exists, it is used as the primary key; otherwise a normalized title key is used.
    When duplicates exist, the function prefers journal-article over posted-content/preprint; otherwise it keeps the candidate with higher cited_by_count.
    Candidates can optionally be filtered by publication_year (dropping those after target_year). Missing fields never cause errors.
    Returned candidates are sorted by descending score and each returned item includes a numeric "score" field.
    If all computed scores are zero, the original OpenAlex order (after deduplication and filtering) is preserved.

    source_weights: Optional mapping of source name to a multiplier applied to
        the base score (e.g. {"openalex": 0.4, "semantic_scholar": 1.0,
        "google_scholar": 1.0}).  Defaults to DEFAULT_SOURCE_WEIGHTS.
    """

    if top_k <= 0:
        return []

    sw = {**DEFAULT_SOURCE_WEIGHTS, **(source_weights or {})}

    deduped = _deduplicate_candidates(candidates)
    filtered = _filter_by_year(deduped, target_year)

    query_tokens = _tokenize(query_text)
    citation_logs = [_citation_log(c) for c in filtered]
    max_citation_log = max(citation_logs) if citation_logs else 0.0

    scored: list[tuple[int, dict, float]] = []
    for idx, cand in enumerate(filtered):
        r = _relevance_score(query_tokens, cand)
        i = _citation_score(cand, max_citation_log)
        t = _type_bonus(cand)
        base = 0.75 * r + 0.20 * i + 0.05 * t
        source = cand.get("source", "")
        weight = sw.get(source, 1.0)
        score = base * weight
        scored.append((idx, cand, float(score)))

    if not scored:
        return []

    max_score = max(s for _, _, s in scored)
    if max_score <= 0.0:
        out = []
        for _, cand, _ in scored[:top_k]:
            item = dict(cand)
            item["score"] = 0.0
            out.append(item)
        return out

    scored.sort(key=lambda x: (-x[2], x[0]))

    out = []
    for _, cand, s in scored[:top_k]:
        item = dict(cand)
        item["score"] = s
        out.append(item)
    return out


def _deduplicate_candidates(candidates: list[dict]) -> list[dict]:
    kept: list[dict] = []
    by_key: dict[str, int] = {}

    for cand in candidates:
        key = _dedup_key(cand)
        if key is None:
            kept.append(cand)
            continue

        if key not in by_key:
            by_key[key] = len(kept)
            kept.append(cand)
            continue

        prev_idx = by_key[key]
        prev = kept[prev_idx]
        best = _choose_best_duplicate(prev, cand)
        kept[prev_idx] = best

    return kept


def _filter_by_year(candidates: list[dict], target_year: Optional[int]) -> list[dict]:
    if target_year is None:
        return candidates
    out: list[dict] = []
    for c in candidates:
        y = c.get("year")
        if not isinstance(y, int):
            y = c.get("publication_year")
        if isinstance(y, int) and y > target_year:
            continue
        out.append(c)
    return out


def _dedup_key(cand: dict) -> Optional[str]:
    doi = cand.get("doi")
    if isinstance(doi, str) and doi.strip():
        d = doi.strip().lower()
        d = d.replace("https://doi.org/", "").replace("http://doi.org/", "")
        return f"doi:{d}"

    title = cand.get("title")
    if not isinstance(title, str) or not title.strip():
        return None
    nt = _normalize_title(title)
    return f"title:{nt}" if nt else None


def _normalize_title(title: str) -> str:
    s = title.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _choose_best_duplicate(a: dict, b: dict) -> dict:
    a_type = _type_label(a)
    b_type = _type_label(b)

    a_is_journal = a_type == "journal-article"
    b_is_journal = b_type == "journal-article"
    a_is_posted = a_type in {"posted-content", "preprint"}
    b_is_posted = b_type in {"posted-content", "preprint"}

    if a_is_journal and b_is_posted:
        return a
    if b_is_journal and a_is_posted:
        return b

    a_cites = _safe_int(a.get("citations"), _safe_int(a.get("cited_by_count"), 0))
    b_cites = _safe_int(b.get("citations"), _safe_int(b.get("cited_by_count"), 0))

    if b_cites > a_cites:
        return b
    return a


def _tokenize(text: str) -> set[str]:
    if not isinstance(text, str) or not text.strip():
        return set()
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return set(toks)


def _candidate_text(cand: dict) -> str:
    title = cand.get("title")
    abstract = cand.get("abstract")
    parts = []
    if isinstance(title, str):
        parts.append(title)
    if isinstance(abstract, str):
        parts.append(abstract)
    return "\n".join(parts)


def _relevance_score(query_tokens: set[str], cand: dict) -> float:
    if not query_tokens:
        return 0.0
    cand_tokens = _tokenize(_candidate_text(cand))
    if not cand_tokens:
        return 0.0
    inter = query_tokens.intersection(cand_tokens)
    return min(1.0, max(0.0, len(inter) / max(1, len(query_tokens))))


def _citation_log(cand: dict) -> float:
    cited = _safe_int(cand.get("citations"), _safe_int(cand.get("cited_by_count"), 0))
    if cited <= 0:
        return 0.0
    return float(math.log1p(cited))


def _citation_score(cand: dict, max_log: float) -> float:
    if max_log <= 0.0:
        return 0.0
    return min(1.0, max(0.0, _citation_log(cand) / max_log))


def _type_label(cand: dict) -> Optional[str]:
    wt = cand.get("work_type")
    if isinstance(wt, str) and wt.strip():
        return wt.strip().lower()
    wt2 = cand.get("type")
    if isinstance(wt2, str) and wt2.strip():
        return wt2.strip().lower()
    raw = cand.get("raw")
    if isinstance(raw, dict):
        rwt = raw.get("type")
        if isinstance(rwt, str) and rwt.strip():
            return rwt.strip().lower()
    return None


def _type_bonus(cand: dict) -> float:
    label = _type_label(cand)
    if not label:
        return 0.0

    if label in {"journal-article", "article"}:
        return 1.0
    if label == "review":
        return 0.8
    if label in {"proceedings-article", "proceedings"}:
        return 0.6
    if label in {"posted-content", "preprint"}:
        return 0.3
    return 0.0


def _safe_int(x: Any, default: int = 0) -> int:
    try:
        if x is None:
            return int(default)
        if isinstance(x, bool):
            return int(default)
        if isinstance(x, int):
            return x
        if isinstance(x, float):
            return int(x)
        if isinstance(x, str):
            s = x.strip()
            if not s:
                return int(default)
            return int(float(s))
        return int(default)
    except Exception:
        return int(default)


def rank_results(
    works: list[dict[str, Any]],
    k: int = 10,
    algorithm: Optional[Any] = None,
) -> list[dict[str, Any]]:
    """Rank works and return top K results.

    Args:
        works: List of normalized work objects
        k: Number of top results to return
        algorithm: Ranking algorithm to use (default: RankingAlgorithm)

    Returns:
        Top K works sorted by relevance score
    """
    if algorithm is not None and hasattr(algorithm, "score"):
        scored_works = [(work, float(algorithm.score(work))) for work in works]
        scored_works.sort(key=lambda x: x[1], reverse=True)
        return [work for work, _ in scored_works[:k]]
    return rank_candidates(query_text="", candidates=list(works), top_k=k)
