"""Sample an MMLU test subset into eval_data/mmlu.jsonl. Needs internet: run on a a login node (internet access).

    python scripts/build_mmlu.py --n 1000 --out eval_data/mmlu.jsonl
"""
import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=1000)
ap.add_argument("--out", default="eval_data/mmlu.jsonl")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

ds = load_dataset("cais/mmlu", "all", split="test")
idx = random.Random(a.seed).sample(range(len(ds)), min(a.n, len(ds)))
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
with open(a.out, "w", encoding="utf-8") as f:
    for i in idx:
        x = ds[i]
        f.write(json.dumps({"id": f"mmlu-{i}", "subject": x["subject"], "question": x["question"],
                            "choices": x["choices"], "answer": int(x["answer"])}, ensure_ascii=False) + "\n")
print(f"wrote {len(idx)} items to {a.out}")
