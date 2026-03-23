"""Text preprocessing helpers for plagiarism detection."""

from __future__ import annotations

import re
from collections.abc import Iterable

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "because",
    "by",
    "for",
    "from",
    "has",
    "have",
    "if",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "to",
    "was",
    "were",
    "with",
}

CANONICAL_FORMS = {
    "analytics": "analytic",
    "arrives": "arrive",
    "cut": "reduce",
    "delayed": "delay",
    "demand": "demand",
    "disruptions": "shock",
    "estimate": "predict",
    "forecast": "forecast",
    "forecasting": "forecast",
    "forecasts": "forecast",
    "groups": "team",
    "hides": "hide",
    "hiding": "hide",
    "inventory": "inventory",
    "issues": "problem",
    "late": "delay",
    "logistics": "supply_chain",
    "looked": "reliable",
    "masking": "hide",
    "models": "model",
    "operations": "operator",
    "operators": "operator",
    "over": "over",
    "ordering": "order",
    "planners": "planner",
    "prediction": "forecast",
    "problems": "problem",
    "programs": "program",
    "promotions": "promotion",
    "quality": "quality",
    "reduce": "reduce",
    "reliable": "reliable",
    "shocks": "shock",
    "stock": "inventory",
    "strong": "effective",
    "submission": "document",
    "supply": "supply_chain",
    "systems": "model",
    "teams": "team",
    "today": "modern",
    "tying": "lock",
    "use": "rely",
    "warehouses": "warehouse",
    "waste": "waste",
    "weekly": "weekly",
}


def normalize_text(text: str) -> str:
    """Lowercase and collapse punctuation into spaces."""
    lowered = text.lower()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", lowered)
    return re.sub(r"\s+", " ", cleaned).strip()


def tokenize(text: str) -> list[str]:
    """Tokenize text and drop a small set of stopwords."""
    tokens: list[str] = []
    for token in normalize_text(text).split():
        if token in STOPWORDS:
            continue
        canonical = CANONICAL_FORMS.get(token, token)
        if canonical.endswith("ies") and len(canonical) > 4:
            canonical = f"{canonical[:-3]}y"
        elif canonical.endswith("ing") and len(canonical) > 5:
            canonical = canonical[:-3]
        elif canonical.endswith("ed") and len(canonical) > 4:
            canonical = canonical[:-2]
        elif canonical.endswith("s") and len(canonical) > 3:
            canonical = canonical[:-1]
        tokens.append(canonical)
    return tokens


def split_sentences(text: str) -> list[str]:
    """Naive sentence splitter tuned for short demo documents."""
    stripped = text.strip()
    if not stripped:
        return []
    parts = re.split(r"(?<=[.!?])\s+", stripped)
    return [part.strip() for part in parts if part.strip()]


def sliding_windows(sentences: Iterable[str], max_window_size: int = 2) -> list[str]:
    """Generate sentence windows of size 1..max_window_size."""
    sequence = list(sentences)
    windows: list[str] = []
    for size in range(1, max_window_size + 1):
        if size > len(sequence):
            break
        for start in range(0, len(sequence) - size + 1):
            window = " ".join(sequence[start : start + size]).strip()
            if window:
                windows.append(window)
    return windows
