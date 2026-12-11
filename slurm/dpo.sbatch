#!/bin/bash
#SBATCH -J dpo
#SBATCH -t 01:30:00
#SBATCH -N1 --ntasks-per-node=1 --cpus-per-task=8 --mem=32G
#SBATCH --gres=gpu:H100:1
#SBATCH --output=slurm/%x-%A_%a.out
# usage: sbatch --array=1-21%4 slurm/dpo.sbatch   (line N+1 of configs/grid.tsv; needs SFT runs first)
set -euo pipefail
module load anaconda3
eval "$(conda shell.bash hook)"; conda activate "${ABSTAIN_ENV:-abstain}"
export HF_HOME=$HOME/scratch/hf_cache HF_HUB_OFFLINE=1
cd "${SLURM_SUBMIT_DIR}"
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" configs/grid.tsv)
IFS=$'\t' read -r NAME BETA W REF SEED <<< "$LINE"
python -m abstain.train_dpo --data data/preference_pairs.jsonl --out runs/${NAME} \
  --sft-ckpt runs/sft_s${SEED}/adapter --beta ${BETA} --sft-weight ${W} --ref ${REF} --seed ${SEED}
