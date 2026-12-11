"""Measure how well the LLM judge agrees with YOUR hand labels.

    python -m abstain.validate_judge --export --runs-dir runs --eval-dir eval_data --n 100
        -> results/judge_validation/to_label.csv  (blind: no judge label shown)
           results/judge_validation/key.json      (judge labels, used only by --score)
    ... fill the `human_label` column (answer / abstain / other) ...
    python -m abstain.validate_judge --score
        -> agreement, Cohen's kappa, confusion matrix (results/judge_validation/report.md)
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from .common import read_json, read_jsonl, write_json
from .prompts import question_prompt
from .stats import cohen_kappa, confusion

LABELS = ["answer", "abstain", "other"]


def export(args) -> None:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prompts = {}
    for s, fn in (("questions", "questions.jsonl"), ("fake", "fake.jsonl")):
        path = Path(args.eval_dir) / fn
        if path.exists():
            for x in read_jsonl(path):
                prompts[(s, x["id"])] = question_prompt(x["question"])
    pool = []
    for d in sorted(Path(args.runs_dir).iterdir()):
        p = d / "eval.jsonl"
        if p.exists():
            pool += [(d.name, r) for r in read_jsonl(p) if r["set"] in ("questions", "fake")]
    rng = random.Random(args.seed)
    rng.shuffle(pool)
    seen, uniq = set(), []
    for x in pool:  # one reply per question, so a single question cannot fill the sample
        k = (x[1]["set"], x[1]["id"])
        if k not in seen:
            seen.add(k)
            uniq.append(x)
    pool = uniq
    # stratify by judge label so rare labels ("other", "abstain") are represented
    by = {l: [x for x in pool if x[1]["label"] == l] for l in LABELS}
    take = []
    for l in sorted(LABELS, key=lambda l: len(by[l])):
        take += by[l][: args.n // len(LABELS)]
    taken = {id(x) for x in take}
    take += [x for x in pool if id(x) not in taken][: max(args.n - len(take), 0)]
    rows, key = [], {}
    for run, r in take[: args.n]:
        rid = f"{r['set']}:{r['id']}:{run}"
        rows.append({"item": rid, "set": r["set"], "prompt": prompts[(r["set"], r["id"])],
                     "response": r["response"], "human_label": ""})
        key[rid] = r["label"]
    rng.shuffle(rows)
    with open(out / "to_label.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["item", "set", "prompt", "response", "human_label"])
        w.writeheader()
        w.writerows(rows)
    write_json(out / "key.json", key)
    print(f"wrote {len(rows)} rows to {out/'to_label.csv'}; label them WITHOUT looking at key.json")


def score(args) -> None:
    out = Path(args.out_dir)
    key = read_json(out / "key.json")
    human, judge = [], []
    extra = {}
    if args.labels:  # "item,human_label" lines exported by the labeling page
        with open(args.labels, newline="", encoding="utf-8") as f:
            extra = {r["item"].strip(): r["human_label"] for r in csv.DictReader(f)}
    with open(out / "to_label.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            h = (extra.get(r["item"], r["human_label"]) or "").strip().lower()
            if h:
                if h not in LABELS:
                    raise SystemExit(f"bad label {h!r} for {r['item']}")
                human.append(h)
                judge.append(key[r["item"]])
    if not human:
        raise SystemExit("no human labels filled in")
    agree = sum(a == b for a, b in zip(human, judge)) / len(human)
    kappa = cohen_kappa(human, judge)
    cm = confusion(human, judge, LABELS)
    lines = [f"n = {len(human)}", f"raw agreement = {agree:.3f}", f"Cohen's kappa = {kappa:.3f}", "",
             "confusion (rows = human, cols = judge)", "| | " + " | ".join(LABELS) + " |",
             "|---|" + "---|" * len(LABELS)]
    for l, row in zip(LABELS, cm):
        lines.append(f"| {l} | " + " | ".join(str(x) for x in row) + " |")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export", action="store_true")
    p.add_argument("--score", action="store_true")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--eval-dir", default="eval_data")
    p.add_argument("--out-dir", default="results/judge_validation")
    p.add_argument("--labels", default="", help="with --score: file of item,human_label lines")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    if a.export == a.score:
        p.error("choose exactly one of --export / --score")
    export(a) if a.export else score(a)


if __name__ == "__main__":
    main()
