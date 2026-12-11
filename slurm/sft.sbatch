#!/bin/bash
#SBATCH -J sft
#SBATCH -t 01:00:00
#SBATCH -N1 --ntasks-per-node=1 --cpus-per-task=8 --mem=32G
#SBATCH --gres=gpu:H100:1
#SBATCH --output=slurm/%x-%A_%a.out
# usage: sbatch --array=42-44 slurm/sft.sbatch     (array index = seed)
set -euo pipefail
module load anaconda3
eval "$(conda shell.bash hook)"; conda activate "${ABSTAIN_ENV:-abstain}"
export HF_HOME=$HOME/scratch/hf_cache HF_HUB_OFFLINE=1
cd "${SLURM_SUBMIT_DIR}"
SEED=${SLURM_ARRAY_TASK_ID}
python -m abstain.train_sft --data data/preference_pairs.jsonl --out runs/sft_s${SEED} --seed ${SEED}
