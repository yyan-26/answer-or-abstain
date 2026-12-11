"""Batched generation from a list of chats (greedy by default, optional sampling)."""

from __future__ import annotations

from .common import render_chat


def generate_chats(model, tok, conversations: list[list[dict]], max_new_tokens: int,
                   batch_size: int = 16, sample: bool = False, temperature: float = 0.9,
                   top_p: float = 0.95) -> list[str]:
    """Return one reply per conversation, in input order.

    Conversations are length-sorted before batching (less padding) and restored afterwards, so
    results do not depend on the order prompts were passed in.
    """
    import torch

    tok.padding_side = "left"
    texts = [render_chat(tok, c, add_generation_prompt=True) for c in conversations]
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    outs: list[str | None] = [None] * len(texts)
    device = next(model.parameters()).device

    gen_kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
    if sample:
        gen_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
    else:
        gen_kwargs.update(do_sample=False, temperature=None, top_p=None)

    model.eval()
    with torch.no_grad():
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True,
                      add_special_tokens=False, return_token_type_ids=False).to(device)
            enc.pop("token_type_ids", None)  # some tokenizers add it; causal LMs reject it in generate()
            gen = model.generate(**enc, **gen_kwargs)
            new = gen[:, enc["input_ids"].shape[1]:]
            for i, row in zip(idx, new):
                outs[i] = tok.decode(row, skip_special_tokens=True).strip()
    return outs  # type: ignore[return-value]
