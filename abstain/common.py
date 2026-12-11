"""Shared helpers: file IO, seeding, model/tokenizer loading, chat tokenization."""

from __future__ import annotations

import json
import random
from pathlib import Path

DEFAULT_MODEL = "meta-llama/Llama-3.2-1B-Instruct"

# Llama chat templates can stamp *today's date* into the system header. Pin it so a prompt
# tokenizes identically on every day -- otherwise a run today and a run next week would see
# slightly different inputs.
CHAT_DATE = "26 Jul 2024"


# ---------------------------------------------------------------- file IO


def read_jsonl(path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"cannot parse {path} line {lineno}: {exc}") from exc
    return rows


def write_jsonl(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------- seeding


def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------- models


def pick_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_tokenizer(source: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(source)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(model_id: str):
    """Load a causal LM in bf16 on GPU (float32 on CPU, e.g. for the smoke test)."""
    import torch
    from transformers import AutoModelForCausalLM

    device = pick_device()
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
    return model.to(device)


# ---------------------------------------------------------------- chat tokenization


def render_chat(tok, messages: list[dict], add_generation_prompt: bool) -> str:
    return tok.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        date_string=CHAT_DATE,  # ignored by templates that do not use it
    )


def encode_chat(tok, messages: list[dict], add_generation_prompt: bool) -> list[int]:
    """Render with the chat template, then tokenize the *text*.

    Going through text (instead of apply_chat_template(tokenize=True)) keeps this working
    across transformers versions, whose return type for tokenize=True has changed.
    The template already contains the BOS token, so special tokens are not added again.
    """
    text = render_chat(tok, messages, add_generation_prompt)
    return tok(text, add_special_tokens=False)["input_ids"]


def end_of_turn_ids(tok) -> set[int]:
    """Token ids that close an assistant turn (Llama: <|eot_id|>, Qwen: <|im_end|>, or eos)."""
    ids = set()
    if tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    for name in ("<|eot_id|>", "<|im_end|>"):
        tid = tok.convert_tokens_to_ids(name)
        if tid is not None and tid != tok.unk_token_id:
            ids.add(tid)
    return ids
