"""Core plagiarism detection logic."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from math import sqrt

from .text import sliding_windows, split_sentences, tokenize


@dataclass(frozen=True)
class PassageMatch:
    source_name: str
    score: float
    query_passage: str
    source_passage: str


@dataclass(frozen=True)
class DetectionReport:
    top_source: str | None
    source_scores: dict[str, float]
    matches: list[PassageMatch]


def _term_frequency(tokens: list[str]) -> Counter[str]:
    return Counter(tokens)


def _cosine_similarity(left: list[str], right: list[str]) -> float:
    if not left or not right:
        return 0.0
    left_counts = _term_frequency(left)
    right_counts = _term_frequency(right)
    shared_terms = left_counts.keys() & right_counts.keys()
    numerator = sum(left_counts[term] * right_counts[term] for term in shared_terms)
    left_norm = sqrt(sum(value * value for value in left_counts.values()))
    right_norm = sqrt(sum(value * value for value in right_counts.values()))
    if not left_norm or not right_norm:
        return 0.0
    return numerator / (left_norm * right_norm)


def _containment(left: list[str], right: list[str]) -> float:
    if not left:
        return 0.0
    left_terms = set(left)
    right_terms = set(right)
    return len(left_terms & right_terms) / max(len(left_terms), 1)


def score_passages(query_passage: str, source_passage: str) -> float:
    query_tokens = tokenize(query_passage)
    source_tokens = tokenize(source_passage)
    cosine = _cosine_similarity(query_tokens, source_tokens)
    containment = _containment(query_tokens, source_tokens)
    sequence = SequenceMatcher(None, query_passage.lower(), source_passage.lower()).ratio()
    return (0.45 * cosine) + (0.35 * containment) + (0.20 * sequence)


def analyze_document_set(
    query_text: str,
    sources: dict[str, str],
    *,
    window_size: int = 2,
    min_score: float = 0.48,
) -> DetectionReport:
    """Return ranked plagiarism evidence against a source collection."""
    query_windows = sliding_windows(split_sentences(query_text), max_window_size=window_size)
    source_windows = {
        name: sliding_windows(split_sentences(text), max_window_size=window_size)
        for name, text in sources.items()
    }

    matches: list[PassageMatch] = []
    scores_by_source: dict[str, list[float]] = defaultdict(list)

    for query_passage in query_windows:
        best_match: PassageMatch | None = None
        for source_name, windows in source_windows.items():
            for source_passage in windows:
                score = score_passages(query_passage, source_passage)
                if score < min_score:
                    continue
                if best_match is None or score > best_match.score:
                    best_match = PassageMatch(
                        source_name=source_name,
                        score=score,
                        query_passage=query_passage,
                        source_passage=source_passage,
                    )
        if best_match is not None:
            matches.append(best_match)
            scores_by_source[best_match.source_name].append(best_match.score)

    aggregated = {
        source_name: round(sum(source_scores) / len(source_scores), 3)
        for source_name, source_scores in scores_by_source.items()
    }
    sorted_sources = sorted(aggregated.items(), key=lambda item: item[1], reverse=True)
    top_source = sorted_sources[0][0] if sorted_sources else None
    ordered_matches = sorted(matches, key=lambda match: match.score, reverse=True)
    return DetectionReport(top_source=top_source, source_scores=dict(sorted_sources), matches=ordered_matches)

