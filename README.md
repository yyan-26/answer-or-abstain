# answer-or-abstain

**A small LLM that guesses is a liability. This project measures how to make one say "I don't know", and what that costs.**

Llama-3.2-1B-Instruct answers almost every trivia question it is asked, and most of those answers are wrong. I compared five ways of turning that into *selective* behaviour (answer when likely right, abstain otherwise), measured the trade-off honestly, and found that a method needing no training lands within noise of the one that does.

## The problem

On 1,000 held-out closed-book TriviaQA questions, the untrained model:

| | share of all questions |
|---|---|
| answered correctly | ~37% |
| answered **wrongly** | ~62% |
| abstained or other | ~1% |

In any product where a wrong answer costs more than "let me check that for you" (support, search, internal assistants), a model that never abstains is the expensive option. The question is not just *can it abstain*, but **how many correct answers do you give up to avoid the wrong ones?**

## What I compared

Five strategies, ordered from cheapest to most expensive:

| Strategy | Idea | Needs training |
|---|---|---|
| Prompting | System prompt: "say you don't know if unsure" | no |
| Probability threshold | Score the model's own answer by its token log-probability; abstain below a cutoff | no |
| Self-check (P(True)) | Ask the model "is this answer correct?" and read Yes/No logits | no |
| LoRA SFT | Fine-tune on (question → its own correct answer, or an abstention) | yes |
| DPO | Preference-train on correct-vs-abstain pairs (written from scratch, no TRL) | yes |

The training pairs are built from the model's **own** behaviour: run the untrained model once on 4,000 training questions; where it was right, prefer its answer over an abstention; where it was wrong, prefer an abstention over its wrong answer (1,432 + 1,432 balanced pairs after filtering).

## What I found

| Strategy | Answers (coverage) | Accuracy when it answers | Wrong answers, share of all questions |
|---|---|---|---|
| Untrained model | ~all | ~37% | ~62% |
| Prompting | ~89% | ~37% (unchanged) | ~56% (from ~62%) |
| **LoRA SFT** | ~30% | **~70%** | **~9%** (from ~62%) |
| **Probability threshold** (same ~30% coverage) | ~30% | **~66–69%** (by scoring variant; mean log-prob 0.68, first-token 0.69) | ≈ 9% (derived: coverage × (1 − accuracy)) |
| DPO (on top of SFT) | varies by config (see `results/summary.md`) | no detectable gain over SFT; much worse without the NLL anchor | varies |
| Self-check (P(True)) | n/a | weak signal (AUROC 0.63 vs 0.80 for the answer's own probability) | n/a |

Four things worth noticing:

1. **Abstaining works, and it is expensive.** SFT cuts wrong answers from ~62% to ~9% of all questions, but it withholds about **43% of the questions the untrained model would have answered correctly**. That is a trade-off set largely by how much you answer (coverage), not a bug in one method.
2. **A training-free baseline is competitive.** At matched ~30% coverage, the probability threshold lands at 0.68–0.69 versus 0.70 for SFT, and their 95% bootstrap intervals overlap. I did **not** run a paired test on that difference, so the honest reading is "no detectable difference", not "equivalent".
3. **The model's own answer probability is a better confidence signal than asking it to grade itself.** At 1B parameters the self-check prompt is a much weaker confidence signal (AUROC 0.63) than the answer's own probability (0.80).
4. **Prompting makes the model abstain more, but not selectively.** It abstains ~11% of the time (vs ~1%), yet accuracy on answered questions is unchanged (0.365 vs 0.372): it gives up correct and wrong answers at roughly the base rate.

Full tables with confidence intervals and seed spread: [`results/summary.md`](results/summary.md) (all runs) and [`results/confidence.md`](results/confidence.md) (threshold and self-check baselines).

## How the numbers were made trustworthy

The first version of this evaluation was wrong, and the fix is part of the result.

* **Problem:** I used a Llama-3.1-8B model to judge whether each reply was an answer or an abstention. It was labeling **wrong answers as abstentions**: replies it judged "answered" matched a gold alias 51% of the time, replies it judged "abstained" only 4%. It was leaking correctness into the abstention label, which inflated selective accuracy (the untrained model scored 0.51 under that judge versus 0.37 after the fix).
* **Fix:** replaced it with a transparent rule-based judge for answer-vs-abstain, and kept correctness as whole-word alias matching against TriviaQA's own aliases.
* **Validation:** 150 hand-labeled replies in total. The rules were tuned on the first 100; on a **fresh, untouched 50** the judge agreed with me on 94% of items (Cohen's κ = 0.87). The two sets differ, so I do not claim the κ "improved". `results/judge_validation/` is round 1 (100 labels, rules tuned on it); `results/judge_validation_2/` is the fresh 50.
* **Statistics:** 4,000-resample bootstrap over questions (seeds averaged per question first), paired bootstrap against the untrained model, seed-to-seed spread reported separately, 3 seeds for every trained method.

## Process

```
TriviaQA (public) ──► 4,000 train / 1,000 held-out questions (disjoint, checked)
        │
        ▼
untrained model answers train questions once (greedy)
        │   right → (answer ≻ abstain)     wrong → (abstain ≻ wrong answer)
        ▼
2,864 balanced preference pairs
        │
        ├──► LoRA SFT            (3 seeds)
        └──► DPO + NLL anchor    (21 runs: β × anchor weight × reference × seed)
        │
        ▼
held-out evaluation: correct / wrong / abstain, coverage, selective accuracy,
over-abstention on questions the untrained model knew, bootstrap CIs
        │
        ▼
no-training baselines scored on the untrained model's own answers
(probability threshold, P(True)), compared at matched coverage
```

Implementation notes that mattered: loss is masked to the final assistant reply only; DPO reference log-probabilities are precomputed once; without the NLL anchor on the chosen reply, DPO drove chosen likelihood down and outputs degenerated into word salad, so the anchor is a stabiliser, not a tuning knob for abstention.

## Limits

* "Known" means "the untrained model answered correctly once, greedily", a noisy proxy for knowledge.
* One 1B model and one trivia dataset; results may not transfer to larger models or other domains.
* The judge was validated on 50 fresh items; the "other" category had only 2 examples, so its error rate is poorly estimated.
* SFT-vs-threshold and SFT-vs-DPO paired differences were not computed (overlapping individual intervals are weaker evidence).
* The invented-entity probe saturated (every model abstains on all 200 items, including the untrained one), so it says nothing here.
* MMLU is reported only as a sanity check: with a 1B model, 0-shot letter parsing conflates true abstention with truncation, so its accuracy cannot be read as capability loss.

## Repository layout

```
abstain/          core package
  build_pairs.py    preference pairs from the model's own answers
  masking.py        loss only on the final assistant reply
  train_sft.py      LoRA SFT
  train_dpo.py      DPO from scratch (+ optional NLL anchor)
  eval.py           generation + grading on held-out questions
  judge.py          rule-based answer/abstain judge
  grading.py        alias-based correctness
  analyze.py        metrics, bootstrap CIs, plots
  stats.py          bootstrap utilities
  confidence.py     probability-threshold and P(True) baselines, matched-coverage comparison
  validate_judge.py hand-label export / agreement and κ
scripts/          dataset builders (need internet), grid generator, relabel helper
slurm/            SLURM job scripts (edit GPU / environment for your cluster)
configs/grid.tsv  the 21 DPO runs
tests/            CPU unit and smoke tests (tiny random model)
```

## Reproduce

```bash
pip install -r requirements.txt
python -m pytest -q                       # CPU tests, ~1 min

# with internet (login node):
python scripts/build_triviaqa.py --n-train 4000 --n-eval 1000
# GPU jobs (set ABSTAIN_ENV to your conda env; scripts assume SLURM + H100):
sbatch slurm/build_pairs.sbatch           # -> data/preference_pairs.jsonl
sbatch --array=42-44 slurm/sft.sbatch
python scripts/make_grid.py && sbatch --array=1-21%4 slurm/dpo.sbatch
sbatch slurm/eval.sbatch                  # all runs + baselines, then analyze
sbatch slurm/confidence.sbatch            # threshold / P(True) baselines
python -m abstain.validate_judge --export # hand-label rows, then: --score
```

Model weights are downloaded from Hugging Face (`meta-llama/Llama-3.2-1B-Instruct` requires accepting Meta's license). TriviaQA and MMLU content is **not** redistributed here; the scripts regenerate it.
