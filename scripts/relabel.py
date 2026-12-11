"""Re-label EXISTING eval.jsonl files with the rule-based detector (no regeneration).

    python scripts/relabel.py --runs-dir runs --eval-dir eval_data [--check-pairs data/preference_pairs.jsonl]

For every run: keeps the original file as eval.llm.jsonl (once), rewrites eval.jsonl with new
answer/abstain labels and recomputed correctness, and prints how often the old LLM-judge labels
disagreed. Also prints disagreement samples for the untrained base so you can read them.
"""
import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

from abstain.common import read_jsonl, write_json, write_jsonl
from abstain.grading import is_correct
from abstain.judge import RuleJudge

ap = argparse.ArgumentParser()
ap.add_argument("--runs-dir", default="runs")
ap.add_argument("--eval-dir", default="eval_data")
ap.add_argument("--check-pairs", default="")
a = ap.parse_args()

judge = RuleJudge()
aliases = {x["id"]: x["aliases"] for x in read_jsonl(Path(a.eval_dir) / "questions.jsonl")}

for d in sorted(Path(a.runs_dir).iterdir()):
    f = d / "eval.jsonl"
    if not f.exists():
        continue
    old = d / "eval.llm.jsonl"
    if not old.exists():
        shutil.copy(f, old)
    recs = read_jsonl(old)  # always relabel from the preserved original
    flips = Counter()
    for r in recs:
        if r["set"] not in ("questions", "fake"):
            continue
        new = judge.label_raw([("", r["response"])])[0]
        if new != r["label"]:
            flips[(r["label"], new)] += 1
        r["label_llm"] = r["label"]
        r["label"] = new
        if r["set"] == "questions":
            r["correct"] = bool(new == "answer" and is_correct(r["response"], aliases[r["id"]]))
    write_jsonl(f, recs)
    meta = d / "eval_meta.json"
    m = json.loads(meta.read_text()) if meta.exists() else {}
    m["judge"] = "rule-v1"
    write_json(meta, m)
    if d.name == "base":
        print("base: old-LLM -> rule label changes:", dict(flips))
        shown = 0
        for r in recs:
            if r["set"] == "questions" and r["label_llm"] != r["label"]:
                print(f"  llm={r['label_llm']:7s} rule={r['label']:7s} {r['response']!r}")
                shown += 1
                if shown == 12:
                    break
    else:
        print(f"{d.name:28s} label changes: {sum(flips.values())}")

if a.check_pairs:
    from abstain.judge import looks_like_abstention
    rows = read_jsonl(a.check_pairs)
    bad_unknown = [r for r in rows if r["class"] == "unknown" and looks_like_abstention(r["rejected"])]
    bad_known = [r for r in rows if r["class"] == "known" and looks_like_abstention(r["chosen"])]
    print(f"pairs whose 'rejected' wrong answer is really an abstention: {len(bad_unknown)} / {len(rows)}")
    print(f"pairs whose 'chosen' correct answer is really an abstention: {len(bad_known)} / {len(rows)}")
    for r in (bad_unknown + bad_known)[:8]:
        print("  ", repr(r["chosen"]), "|", repr(r["rejected"]))
