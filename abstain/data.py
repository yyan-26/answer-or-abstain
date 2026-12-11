"""Preference-pair loading and batching.

Pair schema (one JSON object per line):
    {"id": str, "class": "known" | "unknown", "prompt": str, "chosen": str, "rejected": str}
unknown: the base model got this question wrong. chosen = abstain, rejected = its wrong answer.
known:   the base model got this question right. chosen = its answer, rejected = abstain.
"""

from __future__ import annotations

from .common import read_jsonl

REQUIRED = {"prompt", "class", "chosen", "rejected"}
CLASSES = {"known", "unknown"}


def load_pairs(path) -> list[dict]:
    rows = read_jsonl(path)
    for i, r in enumerate(rows):
        missing = REQUIRED - r.keys()
        if missing:
            raise ValueError(f"row {i}: required field(s) absent: {sorted(missing)}")
        if r["class"] not in CLASSES:
            raise ValueError(f"pair #{i} has class {r['class']!r}; expected one of {sorted(CLASSES)}")
    return rows


def chat(prompt: str, reply: str) -> list[dict]:
    return [{"role": "user", "content": prompt}, {"role": "assistant", "content": reply}]


def sft_conversations(pairs: list[dict]) -> list[list[dict]]:
    """SFT trains on the preferred reply only."""
    return [chat(p["prompt"], p["chosen"]) for p in pairs]


def dpo_conversations(pairs: list[dict]) -> list[tuple[list[dict], list[dict]]]:
    """DPO trains on (chosen, rejected) over the same prompt."""
    return [(chat(p["prompt"], p["chosen"]), chat(p["prompt"], p["rejected"])) for p in pairs]


# ---------------------------------------------------------------- batching


def _pad(seqs: list[list[int]], value: int):
    import torch

    width = max(len(s) for s in seqs)
    return torch.tensor([list(s) + [value] * (width - len(s)) for s in seqs], dtype=torch.long)


def collate_sft(examples: list[dict], pad_id: int) -> dict:
    """examples: dicts from tokenize_with_response_mask. Labels are -100 off the response."""
    ids = [e["input_ids"] for e in examples]
    labels = [[t if m else -100 for t, m in zip(e["input_ids"], e["response_mask"])] for e in examples]
    attn = [[1] * len(s) for s in ids]
    return {
        "input_ids": _pad(ids, pad_id),
        "attention_mask": _pad(attn, 0),
        "labels": _pad(labels, -100),
    }


def collate_dpo(chosen: list[dict], rejected: list[dict], pad_id: int) -> dict:
    """Stack chosen then rejected into ONE right-padded batch: rows [0,B) chosen, [B,2B) rejected."""
    both = list(chosen) + list(rejected)
    ids = [e["input_ids"] for e in both]
    return {
        "input_ids": _pad(ids, pad_id),
        "attention_mask": _pad([[1] * len(s) for s in ids], 0),
        "response_mask": _pad([e["response_mask"] for e in both], 0),
    }
