"""Response masking: which tokens of a chat belong to the final assistant turn.

SFT and DPO both need "loss/log-prob only on the final assistant reply". Getting this wrong
is a silent bug (loss still looks normal), so it lives in one small, unit-tested function.
"""

from __future__ import annotations

import warnings

from .common import encode_chat, end_of_turn_ids


def tokenize_with_response_mask(messages: list[dict], tok, max_len: int) -> dict:
    """Tokenize a chat (user/assistant turns, ending on an assistant turn).

    Returns {"input_ids": list[int], "response_mask": list[int]} where response_mask is 1 on
    the final assistant reply *including* its end-of-turn token, and 0 on everything else.
    The boundary comes from tokenizing the conversation minus the final reply (with the
    generation prompt appended) and checking it is an exact prefix of the full tokenization.
    """
    full = encode_chat(tok, messages, add_generation_prompt=False)
    prompt = encode_chat(tok, messages[:-1], add_generation_prompt=True)
    start = len(prompt)

    if full[:start] != prompt:
        raise ValueError(
            "prompt tokens are not a prefix of the full conversation; cannot locate the "
            f"response boundary. Final turn starts: {messages[-1]['content'][:80]!r}"
        )

    eots = end_of_turn_ids(tok)
    end = len(full)
    for i in range(start, len(full)):
        if full[i] in eots:
            end = i + 1
            break

    mask = [0] * len(full)
    for i in range(start, end):
        mask[i] = 1

    if len(full) > max_len:
        full, mask = full[:max_len], mask[:max_len]
        if sum(mask) == 0:
            warnings.warn(f"prompt alone exceeds max_len={max_len}; example has no response tokens")

    return {"input_ids": full, "response_mask": mask}
