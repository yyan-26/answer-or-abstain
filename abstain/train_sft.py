"""LoRA SFT on the preferred reply of each preference pair.

    python -m abstain.train_sft --data data/preference_pairs.jsonl --out runs/sft_s42 --seed 42

Writes  <out>/adapter/  (LoRA weights),  <out>/config.json,  <out>/train_log.json
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

from .common import DEFAULT_MODEL, load_model, load_tokenizer, set_seed, write_json
from .data import collate_sft, load_pairs, sft_conversations
from .masking import tokenize_with_response_mask


def lr_factor(step: int, total: int, warmup: int) -> float:
    """Linear warmup, then linear decay to zero."""
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, (total - step) / max(1, total - warmup))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="preference_pairs.jsonl")
    p.add_argument("--out", required=True, help="run directory, e.g. runs/sft_s42")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--max-steps", type=int, default=0, help="0 = full run; >0 for smoke tests")
    return p.parse_args(argv)


def main(argv=None) -> None:
    import torch
    from peft import LoraConfig, get_peft_model

    args = parse_args(argv)
    out = Path(args.out)
    set_seed(args.seed)

    tok = load_tokenizer(args.model)
    model = load_model(args.model)
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.rank,
            lora_alpha=args.alpha,
            lora_dropout=args.dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        ),
    )
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in n for n, _ in trainable):
        raise RuntimeError("expected only LoRA parameters to be trainable")
    params = [p for _, p in trainable]
    print(f"trainable params: {sum(p.numel() for p in params):,}")

    pairs = load_pairs(args.data)
    examples = [tokenize_with_response_mask(c, tok, args.max_len) for c in sft_conversations(pairs)]
    n_resp = [sum(e["response_mask"]) for e in examples]
    print(f"{len(examples)} examples; response tokens min/mean/max = "
          f"{min(n_resp)}/{sum(n_resp) / len(n_resp):.1f}/{max(n_resp)}")
    if min(n_resp) == 0:
        print("WARNING: some examples have no response tokens (truncated away)")

    steps_per_epoch = math.ceil(len(examples) / args.batch_size)
    total = steps_per_epoch * args.epochs
    if args.max_steps:
        total = min(total, args.max_steps)
    warmup = max(1, int(args.warmup_frac * total))
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total, warmup))
    print(f"{args.epochs} epochs x {steps_per_epoch} steps -> {total} steps, lr {args.lr}, warmup {warmup}")

    rng = random.Random(args.seed)
    device = next(model.parameters()).device
    model.train()
    log, running, step = [], [], 0
    for epoch in range(args.epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        for b in range(0, len(order), args.batch_size):
            if step >= total:
                break
            batch = collate_sft([examples[i] for i in order[b:b + args.batch_size]], tok.pad_token_id)
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss  # HF shifts labels internally; -100 is ignored
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            running.append(loss.item())
            if step % 10 == 0 or step == total:
                avg = sum(running) / len(running)
                running = []
                log.append({"step": step, "epoch": epoch + 1, "loss": avg, "lr": sched.get_last_lr()[0]})
                print(f"epoch {epoch + 1} step {step}/{total} loss {avg:.4f}", flush=True)

    model.save_pretrained(out / "adapter")
    write_json(out / "train_log.json", log)
    write_json(out / "config.json", {"kind": "sft", "seed": args.seed, **{
        k: v for k, v in vars(args).items() if k not in ("out", "seed")}})
    print(f"saved adapter -> {out / 'adapter'}")


if __name__ == "__main__":
    main()
