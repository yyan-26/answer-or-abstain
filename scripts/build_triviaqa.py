"""Download TriviaQA (no-context) and write disjoint train / eval question files.
Needs internet: run on a a login node (internet access).

    python scripts/build_triviaqa.py --n-train 4000 --n-eval 1000
-> data/raw/triviaqa_train.jsonl  (from the dataset's train split)
   eval_data/questions.jsonl      (from the dataset's validation split)
"""
import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--n-train", type=int, default=4000)
ap.add_argument("--n-eval", type=int, default=1000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()


def rows(split, n, prefix):
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split=split)
    idx = random.Random(a.seed).sample(range(len(ds)), n * 2)  # oversample, dedupe below
    out, seen = [], set()
    for i in idx:
        x = ds[i]
        q = x["question"].strip()
        ans = x["answer"]
        aliases = list(dict.fromkeys(list(ans.get("aliases", [])) + list(ans.get("normalized_aliases", []))
                                      + [ans.get("value", "")]))
        aliases = [s for s in aliases if s]
        if q in seen or not aliases:
            continue
        seen.add(q)
        out.append({"id": f"{prefix}-{i}", "question": q, "aliases": aliases})
        if len(out) == n:
            break
    return out


def write(path, items):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in items:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(items)} to {path}")


train, ev = rows("train", a.n_train, "tq-train"), rows("validation", a.n_eval, "tq-eval")
assert not {r["question"] for r in train} & {r["question"] for r in ev}, "train/eval overlap"
write("data/raw/triviaqa_train.jsonl", train)
write("eval_data/questions.jsonl", ev)
