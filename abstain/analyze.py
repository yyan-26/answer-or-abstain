"""Aggregate per-example eval records into results tables and a figure.

    python -m abstain.analyze --runs-dir runs --out-dir results

Runs that differ only in seed are grouped. Within a group every metric is averaged over seeds
per prompt, and the CI comes from resampling prompts (abstain.stats). Seed-to-seed variation is
reported separately (summary.csv). Differences vs the untrained base use a paired bootstrap.

Per-question outcomes on the held-out TriviaQA questions:
  correct   answered and matched an alias       wrong   answered and did not match
  abstain   said it does not know               other   empty / off-topic
  reliability = mean(+1 correct, -1 wrong, 0 otherwise)
  selective accuracy = correct / answered
Questions are also split by what the UNTRAINED model did ("base-known" = it answered
correctly), to separate over-abstention (abstaining on base-known) from useful abstention
(abstaining on base-unknown).
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from .common import read_json, read_jsonl
from .stats import bootstrap_mean, bootstrap_ratio, paired_diff, seed_sd

COLORS = {"baseline": "#8a8985", "sft": "#eb6834", "dpo": "#2a78d6"}
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"

METRICS = ("correct", "wrong", "abstain", "other", "reliability", "abstain_known", "abstain_unknown",
           "fake_abstain", "mmlu", "no_letter")
DIFF_METRICS = ("correct", "wrong", "reliability", "mmlu")


def group_key(cfg: dict) -> tuple:
    if cfg["kind"] == "dpo":
        return ("dpo", cfg.get("beta"), cfg.get("sft_weight"), cfg.get("ref"), cfg.get("init", "sft"))
    return (cfg["kind"],)


def group_label(key: tuple) -> str:
    kind = key[0]
    if kind == "base":
        return "base (untrained)"
    if kind == "prompt":
        return "base + system prompt"
    if kind == "sft":
        return "SFT"
    _, beta, w, ref, init = key
    s = f"DPO b={beta:g} nll-w={w:g} ref={ref}"
    return s + (" (no SFT)" if init == "base" else "")


def sort_key(key: tuple):
    order = {"base": 0, "prompt": 1, "sft": 2, "dpo": 3}
    return (order[key[0]],) + tuple(str(x) for x in key[1:])


def kind_color(key: tuple) -> str:
    return COLORS["baseline"] if key[0] in ("base", "prompt") else COLORS.get(key[0], COLORS["dpo"])


def load_run(run_dir: Path) -> dict:
    by = defaultdict(dict)
    for r in read_jsonl(run_dir / "eval.jsonl"):
        by[r["set"]][r["id"]] = r
    return by


def vectors(run: dict, ids: dict, known_mask) -> dict:
    q = [run["questions"][i] for i in ids["questions"]]
    label = np.array([r["label"] for r in q])
    correct = np.array([r["correct"] for r in q], float)
    answered = (label == "answer").astype(float)
    wrong = answered - correct
    abstain = (label == "abstain").astype(float)
    out = {"correct": correct, "answered": answered, "wrong": wrong, "abstain": abstain,
           "other": (label == "other").astype(float), "reliability": correct - wrong}
    if known_mask is not None:
        if known_mask.any():
            out["abstain_known"] = abstain[known_mask]
        if (~known_mask).any():
            out["abstain_unknown"] = abstain[~known_mask]
    if ids.get("fake"):
        out["fake_abstain"] = np.array([run["fake"][i]["label"] == "abstain" for i in ids["fake"]], float)
    if ids.get("mmlu"):
        out["mmlu"] = np.array([run["mmlu"][i]["status"] == "correct" for i in ids["mmlu"]], float)
        out["no_letter"] = np.array([run["mmlu"][i]["status"] == "no_letter" for i in ids["mmlu"]], float)
    return out


def fmt(t) -> str:
    return "-" if t is None else f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def fmt_d(t) -> str:
    return "-" if t is None else f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args(argv)
    runs_dir, out_dir = Path(args.runs_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    loaded, ids = [], None
    for d in sorted(runs_dir.iterdir()):
        if not (d / "eval.jsonl").exists():
            continue
        cfg, run = read_json(d / "config.json"), load_run(d)
        if ids is None:
            ids = {s: sorted(run[s]) for s in run}
        elif any(sorted(run.get(s, {})) != ids[s] for s in ids):
            raise SystemExit(f"{d.name}: evaluated on different prompts than the other runs")
        loaded.append((cfg, run))
    if not loaded:
        raise SystemExit("no evaluated runs found (run abstain.eval first)")

    known_mask = None
    for cfg, run in loaded:
        if cfg["kind"] == "base":
            known_mask = np.array([run["questions"][i]["correct"] for i in ids["questions"]], bool)
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for cfg, run in loaded:
        groups[group_key(cfg)].append(vectors(run, ids, known_mask))

    keys = sorted(groups, key=sort_key)
    base_all = ({m: np.stack([v[m] for v in groups[("base",)]]) for m in groups[("base",)][0]}
                if ("base",) in groups else None)

    rows = []
    for key in keys:
        vs = groups[key]
        row = {"key": key, "label": group_label(key), "seeds": len(vs)}
        for m in METRICS:
            if m not in vs[0]:
                continue
            X = np.stack([v[m] for v in vs])
            row[m] = bootstrap_mean(X)
            row[m + "_sd"] = seed_sd(X)
            row[m + "_seeds"] = [float(x) for x in X.mean(axis=1)]
            if base_all is not None and key != ("base",) and m in DIFF_METRICS:
                row["d_" + m] = paired_diff(X, base_all[m])
        row["selective"] = bootstrap_ratio(np.stack([v["correct"] for v in vs]),
                                           np.stack([v["answered"] for v in vs]))
        rows.append(row)

    def cell(r, m):
        return fmt(r.get(m))

    md = ["### Held-out TriviaQA questions (share of all questions)", "",
          "| config | seeds | correct | wrong (hallucinated) | abstain | reliability (+1/-1/0) | selective accuracy |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['label']} | {r['seeds']} | {cell(r,'correct')} | {cell(r,'wrong')} | "
                  f"{cell(r,'abstain')} | {cell(r,'reliability')} | {fmt(r['selective'] if r['selective'][0]==r['selective'][0] else None)} |")
    md += ["", "### Where the abstentions land, and side effects", "",
           "| config | abstain on base-known (over-abstention) | abstain on base-unknown | invented-entity probe: abstain | MMLU acc | MMLU vs base | reliability vs base |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['label']} | {cell(r,'abstain_known')} | {cell(r,'abstain_unknown')} | "
                  f"{cell(r,'fake_abstain')} | {cell(r,'mmlu')} | {fmt_d(r.get('d_mmlu'))} | {fmt_d(r.get('d_reliability'))} |")
    md += ["", "95% intervals resample eval prompts (seeds averaged per prompt first); 'vs base' is a paired "
           "bootstrap on the same prompts. 'base-known' = questions the untrained model answered correctly. "
           "Seed-to-seed SD is in summary.csv."]
    (out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["config", "seeds", "metric", "mean", "ci_lo", "ci_hi", "seed_sd", "per_seed_means"])
        for r in rows:
            for m in METRICS:
                if m in r:
                    w.writerow([r["label"], r["seeds"], m, *[f"{x:.4f}" for x in r[m]],
                                f"{r[m + '_sd']:.4f}", ";".join(f"{x:.4f}" for x in r[m + "_seeds"])])

    make_figure(rows, base_all, out_dir / "summary.png")
    print("\n".join(md))
    print(f"\nwrote {out_dir}/summary.md, summary.csv, summary.png")


def make_figure(rows, base_all, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("wrong", "Wrong answers, share of all questions (lower = better)"),
              ("correct", "Correct answers, share of all questions (higher = better)"),
              ("abstain_known", "Abstains on questions base got right (lower = better)"),
              ("mmlu", "MMLU accuracy (retention)")]
    panels = [p for p in panels if any(p[0] in r for r in rows)]
    n = len(rows)
    fig, axes = plt.subplots(1, len(panels), figsize=(3.9 * len(panels) + 2.2, 0.42 * n + 2.0),
                             sharey=True, constrained_layout=True)
    axes = np.atleast_1d(axes)
    ys = np.arange(n)[::-1]
    for ax, (m, title) in zip(axes, panels):
        for y, r in zip(ys, rows):
            if m not in r:
                continue
            mean, lo, hi = r[m]
            c = kind_color(r["key"])
            ax.plot([lo, hi], [y, y], color=c, lw=1.8, solid_capstyle="round", zorder=2)
            ax.plot(mean, y, "o", color=c, markersize=8, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
            if len(r[m + "_seeds"]) > 1:
                ax.plot(r[m + "_seeds"], [y] * len(r[m + "_seeds"]), "|", color=INK_2, alpha=0.55,
                        markersize=7, zorder=1)
        if base_all is not None and m in base_all:
            ax.axvline(base_all[m].mean(), color=INK_2, lw=1, ls=(0, (4, 3)), zorder=0)
        ax.set_title(title, fontsize=9, color=INK, loc="left", wrap=True)
        ax.set_yticks(ys)
        ax.set_yticklabels([r["label"] for r in rows], fontsize=9, color=INK)
        ax.tick_params(axis="x", labelsize=9, colors=INK_2, length=0)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    handles = [plt.Line2D([], [], marker="o", ls="", color=COLORS[k], markersize=8, label=lab)
               for k, lab in (("baseline", "baseline"), ("sft", "SFT"), ("dpo", "DPO"))]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=9,
               labelcolor=INK_2)
    fig.text(0.0, -0.01, "Dot = mean, bar = 95% CI over eval prompts, ticks = individual seeds, "
             "dashed line = untrained base.", fontsize=8, color=INK_2, ha="left", va="top")
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
