"""Write configs/grid.tsv: one DPO run per line (read by slurm/dpo.sbatch via SLURM_ARRAY_TASK_ID)."""
import itertools
from pathlib import Path

SEEDS = [42, 43, 44]
rows = []
# primary 2x2: nll regularizer x reference policy, beta fixed
for w, ref, s in itertools.product([0.0, 0.5], ["base", "sft"], SEEDS):
    rows.append((0.05, w, ref, s))
# beta sweep at the default regularizer / reference
for b, s in itertools.product([0.01, 0.1, 0.5], SEEDS):
    rows.append((b, 0.5, "base", s))

Path("configs").mkdir(exist_ok=True)
with open("configs/grid.tsv", "w") as f:
    f.write("name\tbeta\tsft_weight\tref\tseed\n")
    for b, w, ref, s in rows:
        f.write(f"dpo_b{b:g}_w{w:g}_{ref}_s{s}\t{b}\t{w}\t{ref}\t{s}\n")
print(f"{len(rows)} runs -> configs/grid.tsv  (submit with: sbatch --array=1-{len(rows)}%4 slurm/dpo.sbatch)")
