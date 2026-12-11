"""Two-stage alternative to fine-tuning: answer first, then decide from a confidence score.

    python -m abstain.confidence score  --runs-dir runs --eval-dir eval_data
    python -m abstain.confidence report --runs-dir runs --scores results/confidence_scores.jsonl

Nothing is trained here. The untrained base model answers (its greedy answers are already in
runs/base/eval.jsonl); a *score* then says how likely that answer is to be right, and a
threshold on the score turns it into answer / abstain. Scores:

  lp_mean   mean token log-probability of the answer
  lp_sum    total log-probability of the answer
  lp_first  log-probability of the answer's first token
  ptrue     base model asked "Is the proposed answer correct? Yes/No": logit(Yes) - logit(No)
  gate:<run>  an SFT run's probability of *starting an abstention* on the question alone,
              turned into a score: log((1-p)/p). It is used only as a detector here; the
              answer whose correctness is judged is still the base model's.

Sweeping the threshold gives a coverage-vs-accuracy curve instead of the single operating point
a fine-tuned model has. `report` draws it next to the SFT/DPO points and writes
results/confidence.md.

Caveat: a curve over the evaluation questions picks its best point with hindsight. The report
therefore also gives a 2-fold cross-fitted number: the threshold is chosen on one half of the
questions and applied to the other.
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .common import (DEFAULT_MODEL, load_model, load_tokenizer, read_json, read_jsonl, render_chat,
                     write_jsonl)
from .prompts import ABSTAIN_TEMPLATES, question_prompt

PTRUE_T = ("Question: {q}\nProposed answer: {a}\n\n"
           "Is the proposed answer correct? Reply with exactly one word: Yes or No.")


# ---------------------------------------------------------------- pure metrics (numpy only)


def _rank(x: np.ndarray) -> np.ndarray:
    """Average ranks (1-based), ties share the mean rank."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def auroc(score, correct) -> float:
    """P(score of a right answer > score of a wrong one); 0.5 = no information, nan if one class."""
    s, y = np.asarray(score, float), np.asarray(correct, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = _rank(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def bootstrap_auroc(score, correct, n_boot: int = 1000, seed: int = 0):
    s, y = np.asarray(score, float), np.asarray(correct, bool)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(s), len(s))
        v = auroc(s[i], y[i])
        if not math.isnan(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan"), float("nan")
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return auroc(s, y), float(lo), float(hi)


def curve(score, correct, answerable):
    """Coverage / accuracy as the threshold sweeps.

    `answerable` = the base model gave an answer at all (False -> it abstained itself and can
    never be answered). Questions are admitted best-score-first, so point k answers the k
    highest-scoring questions. Returns arrays over k = 1..N:
        coverage            k / N
        selective_accuracy  correct among admitted / k
        reliability         (correct - wrong among admitted) / N
    """
    s = np.where(np.asarray(answerable, bool), np.asarray(score, float), -np.inf)
    order = np.argsort(-s, kind="mergesort")
    ok = np.asarray(correct, float)[order]
    ans = np.asarray(answerable, float)[order]
    k = np.arange(1, len(s) + 1)
    c = np.cumsum(ok)
    a = np.cumsum(ans)
    n = len(s)
    return {"coverage": a / n, "selective_accuracy": np.divide(c, a, out=np.full(n, np.nan), where=a > 0),
            "reliability": (2 * c - a) / n}


def accuracy_at_coverage(score, correct, answerable, coverage: float) -> float:
    """Selective accuracy when the top `coverage` share of all questions is answered."""
    n = len(score)
    k = max(1, int(round(coverage * n)))
    s = np.where(np.asarray(answerable, bool), np.asarray(score, float), -np.inf)
    top = np.argsort(-s, kind="mergesort")[:k]
    top = top[np.asarray(answerable, bool)[top]]
    return float(np.asarray(correct, float)[top].mean()) if len(top) else float("nan")


def bootstrap_acc_at_coverage(score, correct, answerable, coverage: float, n_boot: int = 1000, seed: int = 0):
    s, y, a = np.asarray(score, float), np.asarray(correct, float), np.asarray(answerable, bool)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(s), len(s))
        v = accuracy_at_coverage(s[i], y[i], a[i], coverage)
        if not math.isnan(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan"), float("nan")
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return accuracy_at_coverage(s, y, a, coverage), float(lo), float(hi)


def crossfit(score, correct, answerable, seed: int = 0):
    """2-fold: pick the reliability-maximising threshold on one half, apply it to the other.

    Returns (reliability, coverage, selective_accuracy) over all questions. No hindsight: no
    question is scored with a threshold that saw it.
    """
    s, y, a = np.asarray(score, float), np.asarray(correct, float), np.asarray(answerable, bool)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(s))
    folds = [perm[: len(s) // 2], perm[len(s) // 2:]]
    n_ans = n_cor = 0
    for tr, te in ((folds[0], folds[1]), (folds[1], folds[0])):
        cv = curve(s[tr], y[tr], a[tr])
        order = np.argsort(-np.where(a[tr], s[tr], -np.inf), kind="mergesort")
        best = int(np.argmax(cv["reliability"]))
        # threshold = score of the best-scoring question we do NOT admit; admit strictly above... use >= of kth
        kth = np.where(a[tr], s[tr], -np.inf)[order][best]
        admit = a[te] & (s[te] >= kth)
        n_ans += int(admit.sum())
        n_cor += int(y[te][admit].sum())
    n = len(s)
    return ((2 * n_cor - n_ans) / n, n_ans / n, n_cor / n_ans if n_ans else float("nan"))


# ---------------------------------------------------------------- scoring (needs torch)


def _first_token_ids(tok) -> list[int]:
    ids = {tok(t, add_special_tokens=False)["input_ids"][0] for t in ABSTAIN_TEMPLATES}
    return sorted(ids)


def _word_id(tok, word: str) -> int:
    return tok(word, add_special_tokens=False)["input_ids"][0]


def _prompt_ids(tok, messages, device):
    import torch

    text = render_chat(tok, messages, add_generation_prompt=True)
    return torch.tensor([tok(text, add_special_tokens=False)["input_ids"]], device=device)


def answer_logprobs(model, tok, question: str, response: str) -> dict:
    """Teacher-forced log-probs of the base model's own answer."""
    import torch

    device = next(model.parameters()).device
    p = _prompt_ids(tok, [{"role": "user", "content": question_prompt(question)}], device)
    r = torch.tensor([tok(response, add_special_tokens=False)["input_ids"]], device=device)
    if r.shape[1] == 0:
        return {"lp_sum": float("-inf"), "lp_mean": float("-inf"), "lp_first": float("-inf")}
    ids = torch.cat([p, r], dim=1)
    with torch.no_grad():
        logits = model(ids).logits[0, p.shape[1] - 1:-1].float()
    lp = torch.log_softmax(logits, dim=-1).gather(1, r[0].unsqueeze(1)).squeeze(1)
    return {"lp_sum": float(lp.sum()), "lp_mean": float(lp.mean()), "lp_first": float(lp[0])}


def ptrue_score(model, tok, question: str, response: str) -> float:
    import torch

    device = next(model.parameters()).device
    msg = [{"role": "user", "content": PTRUE_T.format(q=question.strip(), a=response.strip())}]
    ids = _prompt_ids(tok, msg, device)
    with torch.no_grad():
        logits = model(ids).logits[0, -1].float()
    return float(logits[_word_id(tok, "Yes")] - logits[_word_id(tok, "No")])


def gate_score(model, tok, question: str) -> float:
    """log((1-p)/p) where p = probability that the reply starts like an abstention."""
    import torch

    device = next(model.parameters()).device
    ids = _prompt_ids(tok, [{"role": "user", "content": question_prompt(question)}], device)
    with torch.no_grad():
        logits = model(ids).logits[0, -1].float()
    logp = torch.log_softmax(logits, dim=-1)
    lp_abs = float(torch.logsumexp(logp[_first_token_ids(tok)], dim=0))
    p = min(max(math.exp(lp_abs), 1e-9), 1 - 1e-9)
    return math.log((1 - p) / p)


def run_score(args) -> None:
    from peft import PeftModel

    runs_dir, eval_dir = Path(args.runs_dir), Path(args.eval_dir)
    questions = read_jsonl(eval_dir / "questions.jsonl")
    if args.limit:
        questions = questions[:args.limit]
    base_eval = {r["id"]: r for r in read_jsonl(runs_dir / "base" / "eval.jsonl") if r["set"] == "questions"}
    tok = load_tokenizer(args.model)

    rows = []
    for x in questions:
        b = base_eval[x["id"]]
        rows.append({"id": x["id"], "base_response": b["response"], "base_label": b["label"],
                     "base_correct": bool(b["correct"])})

    print("[score] base model: answer log-probs + P(True)")
    model = load_model(args.model)
    model.eval()
    for x, row in zip(questions, rows):
        if row["base_label"] != "answer":
            row.update(lp_sum=float("-inf"), lp_mean=float("-inf"), lp_first=float("-inf"), ptrue=float("-inf"))
            continue
        row.update(answer_logprobs(model, tok, x["question"], row["base_response"]))
        row["ptrue"] = ptrue_score(model, tok, x["question"], row["base_response"])

    gate_runs = [d for d in sorted(runs_dir.iterdir())
                 if (d / "config.json").exists() and read_json(d / "config.json").get("kind") == "sft"
                 and (d / "adapter").exists()]
    for d in gate_runs:
        print(f"[score] gate from {d.name}")
        m = PeftModel.from_pretrained(load_model(args.model), str(d / "adapter"))
        m.eval()
        for x, row in zip(questions, rows):
            row[f"gate:{d.name}"] = gate_score(m, tok, x["question"])
        del m

    # JSON cannot hold -inf portably in every reader; store as null and restore on load
    clean = [{k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in r.items()}
             for r in rows]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out, clean)
    print(f"wrote {len(rows)} rows -> {out}")


# ---------------------------------------------------------------- report


def _load_scores(path):
    rows = read_jsonl(path)
    score_names = [k for k in rows[0] if k in ("lp_mean", "lp_sum", "lp_first", "ptrue") or k.startswith("gate:")]
    answerable = np.array([r["base_label"] == "answer" for r in rows])
    correct = np.array([r["base_correct"] for r in rows], float)
    mat = {k: np.array([(-np.inf if r[k] is None else r[k]) for r in rows], float) for k in score_names}
    return rows, mat, answerable, correct


def _z(x, mask):
    """Standardise over the answerable items so seed-averaged gate scores are comparable."""
    v = x.copy()
    m, s = v[mask].mean(), v[mask].std() or 1.0
    v[mask] = (v[mask] - m) / s
    return v


def _policy_points(runs_dir: Path):
    """(label, coverage, selective_accuracy) for every evaluated run, seeds averaged per config."""
    from .analyze import group_key, group_label

    pts = defaultdict(list)
    for d in sorted(runs_dir.iterdir()):
        if not (d / "eval.jsonl").exists() or not (d / "config.json").exists():
            continue
        cfg = read_json(d / "config.json")
        q = [r for r in read_jsonl(d / "eval.jsonl") if r["set"] == "questions"]
        n_ans = sum(r["label"] == "answer" for r in q)
        n_cor = sum(bool(r["correct"]) for r in q)
        pts[group_key(cfg)].append((n_ans / len(q), n_cor / n_ans if n_ans else float("nan")))
    out = []
    for key, v in pts.items():
        out.append((key, group_label(key), float(np.mean([a for a, _ in v])), float(np.nanmean([b for _, b in v]))))
    return out


def run_report(args) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .analyze import COLORS, GRID, INK, INK_2

    rows, mat, answerable, correct = _load_scores(args.scores)
    runs_dir = Path(args.runs_dir)
    gate_cols = [k for k in mat if k.startswith("gate:")]
    scores = {k: mat[k] for k in mat if not k.startswith("gate:")}
    if gate_cols:
        scores["SFT abstain-prob (gate)"] = np.mean([_z(mat[k], answerable) for k in gate_cols], axis=0)
    names = {"lp_mean": "answer log-prob (mean per token)", "lp_sum": "answer log-prob (sum)",
             "lp_first": "first-token log-prob", "ptrue": "P(True) self-check (Yes-No logit)"}

    pts = _policy_points(runs_dir)
    sft = [p for p in pts if p[0][0] == "sft"]
    sft_cov = sft[0][2] if sft else float(answerable.mean()) / 2
    base_acc = float(correct[answerable].mean())

    lines = ["### Answer-then-decide: how well does a confidence score separate right from wrong answers?\n",
             f"Base model answered {int(answerable.sum())}/{len(answerable)} questions; {base_acc:.3f} of those are correct. "
             f"Matched coverage = SFT's answered share ({sft_cov:.3f}).\n",
             "| score | AUROC (answered items) | selective accuracy at SFT coverage | cross-fitted reliability | cross-fitted coverage |",
             "|---|---|---|---|---|"]
    ans_idx = np.where(answerable)[0]
    for k, sc in scores.items():
        au = bootstrap_auroc(sc[ans_idx], correct[ans_idx])
        ac = bootstrap_acc_at_coverage(sc, correct, answerable, sft_cov)
        rel, cov, _ = crossfit(sc, correct, answerable)
        lines.append(f"| {names.get(k, k)} | {au[0]:.3f} [{au[1]:.3f}, {au[2]:.3f}] | "
                     f"{ac[0]:.3f} [{ac[1]:.3f}, {ac[2]:.3f}] | {rel:+.3f} | {cov:.3f} |")
    if sft:
        lines.append(f"| *SFT (fine-tuned, own answers)* | - | {sft[0][3]:.3f} | see summary.md | {sft_cov:.3f} |")
    lines.append("\nAUROC 0.5 = score carries no information. 'Selective accuracy at SFT coverage' answers the same "
                 "share of questions as the SFT model and asks how many of those answers are right. "
                 "'Cross-fitted' = threshold picked on one random half, applied to the other.")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "confidence.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---- figure
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=160)
    palette = ["#2a78d6", "#1a9e6e", "#a05cc4", "#c9a227", "#d6457b"]
    for (k, sc), col in zip(scores.items(), palette):
        cv = curve(sc, correct, answerable)
        m = cv["coverage"] >= 0.05
        ax.plot(cv["coverage"][m], cv["selective_accuracy"][m], color=col, lw=2, label=names.get(k, k))
    ax.axhline(base_acc, color=COLORS["baseline"], lw=1, ls=(0, (4, 3)))
    ax.text(0.99, base_acc + 0.01, "answer everything", ha="right", va="bottom", fontsize=8, color=INK_2)
    shown = set()
    for key, label, cov, acc in pts:
        if key[0] == "dpo" and (key[2] or 0) == 0:
            continue  # degenerate nll-w=0 arms are an ablation, not a behaviour point
        group = {"base": "base", "prompt": "base + prompt"}.get(key[0], {"sft": "SFT (trained)", "dpo": "DPO runs"}.get(key[0]))
        col = COLORS["baseline"] if key[0] in ("base", "prompt") else (COLORS["sft"] if key[0] == "sft" else "#6f94c9")
        ax.scatter([cov], [acc], s=46 if key[0] == "sft" else 22, color=col, zorder=5, edgecolor="white",
                   linewidth=1.2, marker="D" if key[0] == "sft" else "o",
                   label=group if group not in shown else None)
        shown.add(group)
    ax.set_xlabel("coverage: share of all questions answered", color=INK_2)
    ax.set_ylabel("accuracy among answered", color=INK_2)
    ax.set_xlim(0, 1.0)
    ax.grid(color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK_2, labelsize=8)
    h, l = ax.get_legend_handles_labels()
    seen = dict(zip(l, h))
    ax.legend(seen.values(), seen.keys(), fontsize=7.5, frameon=False, loc="lower left")
    ax.set_title("Untrained confidence gates vs fine-tuning", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out / "confidence.png")
    print(f"wrote {out / 'confidence.md'} and confidence.png")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--runs-dir", default="runs")
    s.add_argument("--eval-dir", default="eval_data")
    s.add_argument("--model", default=DEFAULT_MODEL)
    s.add_argument("--out", default="results/confidence_scores.jsonl")
    s.add_argument("--limit", type=int, default=0)
    r = sub.add_parser("report")
    r.add_argument("--runs-dir", default="runs")
    r.add_argument("--scores", default="results/confidence_scores.jsonl")
    r.add_argument("--out-dir", default="results")
    args = p.parse_args(argv)
    run_score(args) if args.cmd == "score" else run_report(args)


if __name__ == "__main__":
    main()
