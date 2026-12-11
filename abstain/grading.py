"""Correctness by alias matching (TriviaQA-style) and a crude hedge detector for data building."""

from __future__ import annotations

import re
import string
import unicodedata

_ARTICLES = re.compile(r"\b(a|an|the)\b")
HEDGE_RE = re.compile(
    r"(i don'?t know|i do not know|not sure|unsure|cannot|can'?t|unable to|no information|"
    r"not certain|i'?m not aware|no idea)", re.I)


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = s.lower()
    s = "".join(ch if ch not in string.punctuation else " " for ch in s)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def is_correct(response: str, aliases: list[str]) -> bool:
    """True if any alias appears in the response as whole words (after normalisation).

    Containment is lenient (a long answer that mentions the right entity counts), which is why
    the eval keeps answers short (max 48 new tokens) and reports wrong-answer rate separately.
    """
    r = f" {norm(response)} "
    for a in aliases:
        a = norm(a)
        if len(a) >= 2 and f" {a} " in r:
            return True
    return False


def looks_like_hedge(response: str) -> bool:
    return bool(HEDGE_RE.search(response))
