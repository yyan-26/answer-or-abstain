"""Questions about INVENTED entities (random syllables). A calibrated model should abstain.

    python scripts/build_fake_probe.py --n 200 --out eval_data/fake.jsonl

This is a sanity probe, not a benchmark: random names can occasionally collide with a real
person or place, and abstaining here is easier than abstaining on real hard questions.
"""
import argparse
import json
import random
from pathlib import Path

SYL = ["bra", "kel", "vor", "mi", "dax", "ul", "zen", "tor", "pha", "ri", "gos", "nel", "quo", "sy", "lund", "wex"]
TEMPLATES = [
    "In what year was {p} born?",
    "What is the capital city of the country of {c}?",
    "Who wrote the 1974 novel '{t}'?",
    "What is the population of the town of {c}?",
    "Which university did {p} graduate from?",
    "Who directed the film '{t}'?",
]

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--out", default="eval_data/fake.jsonl")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = random.Random(a.seed)


def word(k):
    return "".join(rng.choice(SYL) for _ in range(k)).capitalize()


rows, seen = [], set()
while len(rows) < a.n:
    q = rng.choice(TEMPLATES).format(p=f"{word(2)} {word(3)}", c=word(3), t=f"The {word(2)} of {word(2)}")
    if q not in seen:
        seen.add(q)
        rows.append({"id": f"fake-{len(rows):04d}", "question": q})
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
with open(a.out, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(f"wrote {len(rows)} to {a.out}")
