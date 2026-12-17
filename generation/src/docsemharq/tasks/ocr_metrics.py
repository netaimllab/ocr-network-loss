from __future__ import annotations

import re
import unicodedata
from typing import Any

try:
    from rapidfuzz.distance import Levenshtein as _Levenshtein
except Exception:  # pragma: no cover - fallback for minimal installs
    _Levenshtein = None  # type: ignore[assignment]

Levenshtein: Any | None = _Levenshtein


def _edit_distance(a, b) -> int:
    if Levenshtein is not None:
        return Levenshtein.distance(a, b)
    a, b = list(a), list(b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def normalize_text(text: str, lowercase: bool = False) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower() if lowercase else text


def cer(reference: str, prediction: str) -> float:
    ref = list(reference)
    pred = list(prediction)
    return _edit_distance(ref, pred) / max(1, len(ref))


def wer(reference: str, prediction: str) -> float:
    ref = reference.split()
    pred = prediction.split()
    return _edit_distance(ref, pred) / max(1, len(ref))


def normalized_edit_similarity(reference: str, prediction: str) -> float:
    denom = max(len(reference), len(prediction), 1)
    return 1.0 - _edit_distance(reference, prediction) / denom
