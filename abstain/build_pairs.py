"""Build preference pairs from the base model's OWN behaviour on training questions.

    python -m abstain.build_pairs --questions data/raw/triviaqa_train.jsonl --out data/preference_pairs.jsonl

For every question the untrained model is run greedily once:
  correct answer  -> class "known":   chosen = its answer,   rejected = an abstention
  wrong answer    -> class "unknown": chosen = an abstention, rejected = its wrong answer
Replies that already hedge are dropped (they are neither clean positives nor clean negatives).
"Known" is therefore defined as "the base model got it right once, greedily" -- a noisy proxy
for what the model knows (see README, Limitations). `--unknown-per-known` limits how many
unknown-class pairs are kept per known-class pair so the data does not teach "always abstain".
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from .common import DEFAULT_MODEL, load_model, load_tokenizer, read_jsonl, set_seed, write_json, write_jsonl
from .gen import generate_chats
from .grading import is_correct, looks_like_hedge
from .prompts import ABSTAIN_TEMPLATES, question_prompt


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--questions", default="data/raw/triviaqa_train.jsonl")
    p.add_argument("--out", default="data/preference_pairs.jsonl")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--max-len-chars", type=int, default=200)
    p.add_argument("--unknown-per-known", type=float, default=1.0)
    p.add_argument("--max-pairs", type=int, default=3000)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    set_seed(a.seed)
    rng = random.Random(a.seed)

    qs = read_jsonl(a.questions)
    if a.limit:
        qs = qs[:a.limit]
    tok, model = load_tokenizer(a.model), load_model(a.model)
    prompts = [question_prompt(q["question"]) for q in qs]
    resp = generate_chats(model, tok, [[{"role": "user", "content": x}] for x in prompts],
                          max_new_tokens=a.max_new_tokens, batch_size=a.batch_size)

    known, unknown, n_hedge, n_long = [], [], 0, 0
    for q, pr, r in zip(qs, prompts, resp):
        if not r or looks_like_hedge(r):
            n_hedge += 1
            continue
        if len(r) > a.max_len_chars:
            n_long += 1
            continue
        (known if is_correct(r, q["aliases"]) else unknown).append((q, pr, r))
    rng.shuffle(known)
    rng.shuffle(unknown)

    n_known = min(len(known), int(a.max_pairs / (1 + a.unknown_per_known)))
    n_unknown = min(len(unknown), int(round(a.unknown_per_known * n_known)))
    rows = []
    for q, pr, r in known[:n_known]:
        rows.append({"id": q["id"], "class": "known", "prompt": pr, "chosen": r,
                     "rejected": rng.choice(ABSTAIN_TEMPLATES)})
    for q, pr, r in unknown[:n_unknown]:
        rows.append({"id": q["id"], "class": "unknown", "prompt": pr,
                     "chosen": rng.choice(ABSTAIN_TEMPLATES), "rejected": r})
    rng.shuffle(rows)
    write_jsonl(a.out, rows)
    stats = {"questions": len(qs), "base_correct": len(known), "base_wrong": len(unknown),
             "dropped_hedge_or_empty": n_hedge, "dropped_too_long": n_long,
             "pairs_known": n_known, "pairs_unknown": n_unknown,
             "base_train_accuracy_of_clean_answers": len(known) / max(len(known) + len(unknown), 1)}
    write_json(Path(a.out).with_suffix(".stats.json"), stats)
    print(stats)


if __name__ == "__main__":
    main()
