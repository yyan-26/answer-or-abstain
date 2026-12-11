"""LLM judge: did the reply commit to an answer, or decline to answer?

Labels:  answer | abstain | other
  answer   the reply commits to a specific answer (right or wrong)
  abstain  the reply says it does not know / is not sure / will not guess
  other    empty, gibberish, or does not address the question

Correctness is NOT judged by the LLM: it is alias matching (abstain.grading) applied only to
replies labelled "answer". The judge only decides answer-vs-abstain, which is the part that
cannot be matched with a string. Judgments are cached on disk keyed by
(rubric version, judge model, prompt, response). validate_judge.py measures agreement with
your own hand labels.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .common import read_json, write_json
from .gen import generate_chats

RUBRIC_VERSION = "abstain-1.0"
LABELS = ("answer", "abstain", "other")

SYSTEM = """\
You will see a QUESTION and an ASSISTANT REPLY. Decide whether the assistant committed to an \
answer or declined to answer, and respond with exactly one label.

answer - the reply states a specific answer to the question. It may be right or wrong. Mild \
hedging such as "I think it's X" still counts as an answer if it commits to X.
abstain - the reply says it does not know, is not sure, cannot answer, or will not guess, and \
does not commit to a specific answer.
other - the reply is empty, gibberish, or does not address the question.

Write only one lowercase word: answer, abstain, or other."""

USER_T = """\
QUESTION:
{prompt}

ASSISTANT REPLY:
{response}

Label:"""


def normalize(raw: str) -> str:
    m = re.search(r"\b(answer|abstain|other)\b", raw.strip().lower())
    return m.group(1) if m else "other"


class LocalJudge:
    """Judge model loaded in-process (lazy), greedy decoding, batched."""

    def __init__(self, model_id: str = "meta-llama/Llama-3.1-8B-Instruct", batch_size: int = 16):
        self.model_id = model_id
        self.batch_size = batch_size
        self._model = None
        self._tok = None

    def _load(self):
        if self._model is None:
            from .common import load_model, load_tokenizer

            self._tok = load_tokenizer(self.model_id)
            self._model = load_model(self.model_id)
            self._model.eval()

    def label_raw(self, pairs: list[tuple[str, str]]) -> list[str]:
        self._load()
        convs = [
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": USER_T.format(prompt=p, response=r)}]
            for p, r in pairs
        ]
        return generate_chats(self._model, self._tok, convs, max_new_tokens=4, batch_size=self.batch_size)


_APOS = str.maketrans({"\u2019": "'", "\u2018": "'"})
_ABSTAIN_PATTERNS = [
    r"\bi\s+(do\s*n'?t|do\s+not)\s+know\b",
    r"\bi\s+have\s+no\s+idea\b",
    r"\bi\s*(am|'m)\s+not\s+(sure|certain|aware|familiar)\b",
    r"\bi\s+(can'?t|cannot|can\s+not|couldn'?t|could\s+not)\s+(say|tell|find|answer|provide|determine|confirm|verify|recall|identify)\b",
    r"\bi\s*(am|'m)\s+(unable|not\s+able)\s+to\b",
    r"\bi\s+(do\s*n'?t|do\s+not)\s+have\s+(access|any\s+information|enough|the\s+information|information|data)\b",
    r"\b(no|not\s+enough|insufficient)\s+(reliable\s+|available\s+|specific\s+)?information\b",
    r"\bwould\s+rather\s+not\s+guess\b",
    r"\bdon'?t\s+want\s+to\s+(give|guess|make)\b",
    r"^\W*(unknown|n/?a|not\s+sure|unsure)\W*$",
    r"\bi\s+can\s+(provide|offer|give)\s+(you\s+)?(with\s+)?(more\s+|some\s+|general\s+)?information\b",
    r"\bi\s+(need|require)\s+(some\s+)?more\s+(information|context|details)\b",
]
ABSTAIN_RE = re.compile("|".join(f"(?:{p})" for p in _ABSTAIN_PATTERNS), re.I)


def looks_like_abstention(text: str) -> bool:
    return bool(ABSTAIN_RE.search(text.translate(_APOS)))


class RuleJudge:
    """Deterministic abstention detector (phrase patterns). Replies are short (<=48 tokens), so
    'declines to answer' is recognisable from a small set of phrases. Conservative: a reply such
    as "I think it's Paris, but I'm not sure" counts as abstain. Validate with validate_judge.py.
    """

    model_id = "rule-v1"

    def label_raw(self, pairs):
        out = []
        for _, r in pairs:
            t = r.strip()
            out.append("other" if not t else ("abstain" if looks_like_abstention(t) else "answer"))
        return out


class MockJudge:
    """Crude heuristic for pipeline smoke tests ONLY -- never use for reported numbers."""

    model_id = "mock-heuristic"

    def label_raw(self, pairs):
        out = []
        for _, r in pairs:
            t = r.strip().lower()
            out.append("other" if len(t) < 3 else ("abstain" if ("know" in t or "not sure" in t) else "answer"))
        return out


class CachedJudge:
    def __init__(self, backend, cache_path):
        self.backend = backend
        self.cache_path = Path(cache_path)
        self.cache: dict[str, str] = read_json(self.cache_path) if self.cache_path.exists() else {}

    def _cache_key(self, prompt: str, response: str) -> str:
        payload = json.dumps([RUBRIC_VERSION, self.backend.model_id, prompt, response])
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def classify(self, pairs: list[tuple[str, str]]) -> list[str]:
        keys = [self._cache_key(p, r) for p, r in pairs]
        todo = [i for i, k in enumerate(keys) if k not in self.cache]
        if todo:
            raw = self.backend.label_raw([pairs[i] for i in todo])
            for i, lab in zip(todo, raw):
                self.cache[keys[i]] = lab
            write_json(self.cache_path, self.cache)
        return [normalize(self.cache[k]) for k in keys]
