"""DPO with LoRA, written from scratch (no TRL).

    python -m abstain.train_dpo --data data/preference_pairs.jsonl --sft-ckpt runs/sft_s42/adapter \
        --out runs/dpo_b0.05_w0.5_refbase_s42 --beta 0.05 --sft-weight 0.5 --ref base --seed 42

Loss:   L = -log sigmoid( beta * [ (pi(yw|x) - ref(yw|x)) - (pi(yl|x) - ref(yl|x)) ] )
                + sft_weight * NLL_per_token(chosen)

Two knobs make this repo's ablations possible:
  --sft-weight  weight of an extra per-token NLL term on the chosen reply (0 disables it)
  --ref         which model supplies the reference log-probs
                  base : the frozen base instruct model (adapter switched off)
                  sft  : the policy as it is at initialization (standard DPO when --sft-ckpt is the SFT adapter)
Reference log-probs are computed once, up front, and cached -- they never change.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import random
from pathlib import Path

from .common import DEFAULT_MODEL, load_model, load_tokenizer, set_seed, write_json
from .data import collate_dpo, dpo_conversations, load_pairs
from .masking import tokenize_with_response_mask
from .train_sft import lr_factor


def sequence_log_prob(model, input_ids, attention_mask, response_mask):
    """Sum of token log-probs over the response only -> shape (batch,)."""
    import torch.nn.functional as F

    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1, :]
    targets = input_ids[:, 1:]
    mask = response_mask[:, 1:].float()
    nll = F.cross_entropy(
        logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none"
    ).view(targets.shape)
    return (-nll * mask).sum(dim=-1)


def dpo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta: float):
    import torch.nn.functional as F

    margin = (pi_chosen - ref_chosen) - (pi_rejected - ref_rejected)
    return -F.logsigmoid(beta * margin).mean()


def precompute_reference(model, chosen, rejected, pad_id, mode: str, bs: int):
    """Reference log-probs for every pair, computed once with no gradients."""
    import torch

    device = next(model.parameters()).device
    model.eval()
    ctx = model.disable_adapter() if mode == "base" else contextlib.nullcontext()
    ref_c, ref_r = [], []
    with torch.no_grad(), ctx:
        for i in range(0, len(chosen), bs):
            c, r = chosen[i:i + bs], rejected[i:i + bs]
            batch = {k: v.to(device) for k, v in collate_dpo(c, r, pad_id).items()}
            lp = sequence_log_prob(model, **batch)
            ref_c.append(lp[:len(c)].float().cpu())
            ref_r.append(lp[len(c):].float().cpu())
    model.train()
    return torch.cat(ref_c), torch.cat(ref_r)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True, help="run directory")
    p.add_argument("--sft-ckpt", default="none", help="SFT adapter dir, or 'none' to start a fresh LoRA from base")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--beta", type=float, required=True)
    p.add_argument("--sft-weight", type=float, default=0.5)
    p.add_argument("--ref", choices=["base", "sft"], default="base")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--rank", type=int, default=16, help="only used when --sft-ckpt none")
    p.add_argument("--alpha", type=int, default=32, help="only used when --sft-ckpt none")
    p.add_argument("--dropout", type=float, default=0.05, help="only used when --sft-ckpt none")
    p.add_argument("--warmup-frac", type=float, default=0.1)
    p.add_argument("--max-steps", type=int, default=0, help="0 = full run; >0 for smoke tests")
    return p.parse_args(argv)


def main(argv=None) -> None:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model

    args = parse_args(argv)
    out = Path(args.out)
    set_seed(args.seed)

    tok = load_tokenizer(args.model)
    base = load_model(args.model)
    if args.sft_ckpt.lower() == "none":
        model = get_peft_model(base, LoraConfig(
            r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout, bias="none",
            task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    else:
        model = PeftModel.from_pretrained(base, args.sft_ckpt, is_trainable=True)

    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in n for n, _ in trainable):
        raise RuntimeError("expected only LoRA parameters to be trainable")
    params = [p for _, p in trainable]
    device = next(model.parameters()).device

    pairs = load_pairs(args.data)
    chosen, rejected = [], []
    for c, r in dpo_conversations(pairs):
        chosen.append(tokenize_with_response_mask(c, tok, args.max_len))
        rejected.append(tokenize_with_response_mask(r, tok, args.max_len))
    print(f"{len(pairs)} preference pairs; ref={args.ref}; beta={args.beta}; sft_weight={args.sft_weight}")

    ref_c, ref_r = precompute_reference(model, chosen, rejected, tok.pad_token_id, args.ref, bs=4)

    steps_per_epoch = math.ceil(len(pairs) / args.batch_size)
    total = steps_per_epoch * args.epochs
    if args.max_steps:
        total = min(total, args.max_steps)
    warmup = max(1, int(args.warmup_frac * total))
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total, warmup))

    rng = random.Random(args.seed)
    model.train()
    log, window, step = [], [], 0
    for epoch in range(args.epochs):
        order = list(range(len(pairs)))
        rng.shuffle(order)
        for b in range(0, len(order), args.batch_size):
            if step >= total:
                break
            idx = order[b:b + args.batch_size]
            n = len(idx)
            batch = collate_dpo([chosen[i] for i in idx], [rejected[i] for i in idx], tok.pad_token_id)
            batch = {k: v.to(device) for k, v in batch.items()}

            lp = sequence_log_prob(model, **batch)
            pc, pr = lp[:n], lp[n:]
            rc, rr = ref_c[idx].to(device), ref_r[idx].to(device)

            loss = dpo_loss(pc, pr, rc, rr, args.beta)
            n_tok = batch["response_mask"][:n, 1:].sum(dim=-1).clamp(min=1)
            nll = -(pc / n_tok).mean()
            total_loss = loss + args.sft_weight * nll

            opt.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1

            with torch.no_grad():
                rew_c, rew_r = args.beta * (pc - rc), args.beta * (pr - rr)
                window.append({
                    "loss": loss.item(), "nll": nll.item(),
                    "reward_acc": (rew_c > rew_r).float().mean().item(),
                    "margin": (rew_c - rew_r).mean().item(),
                    "chosen_reward": rew_c.mean().item(), "rejected_reward": rew_r.mean().item(),
                })
            if step % 10 == 0 or step == total:
                avg = {k: sum(w[k] for w in window) / len(window) for k in window[0]}
                window = []
                log.append({"step": step, "epoch": epoch + 1, **avg, "lr": sched.get_last_lr()[0]})
                print(f"step {step}/{total} loss {avg['loss']:.4f} acc {avg['reward_acc']:.2f} "
                      f"margin {avg['margin']:.3f} nll {avg['nll']:.3f}", flush=True)

    model.save_pretrained(out / "adapter")
    write_json(out / "train_log.json", log)
    write_json(out / "config.json", {
        "kind": "dpo", "seed": args.seed, "beta": args.beta, "sft_weight": args.sft_weight,
        "ref": args.ref, "init": "base" if args.sft_ckpt.lower() == "none" else "sft",
        "sft_ckpt": args.sft_ckpt, "model": args.model, "lr": args.lr,
        "epochs": args.epochs, "batch_size": args.batch_size, "max_len": args.max_len})
    print(f"saved adapter -> {out / 'adapter'}")


if __name__ == "__main__":
    main()
