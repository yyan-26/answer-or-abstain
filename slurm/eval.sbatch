#!/bin/bash
#SBATCH -J eval
#SBATCH -t 03:00:00
#SBATCH -N1 --ntasks-per-node=1 --cpus-per-task=8 --mem=32G
#SBATCH --gres=gpu:H100:1
#SBATCH --output=slurm/%x-%A_%a.out
# usage: sbatch slurm/eval.sbatch   (evaluates every run lacking eval.jsonl; judge = local Llama-3.1-8B)
set -euo pipefail
module load anaconda3
eval "$(conda shell.bash hook)"; conda activate "${ABSTAIN_ENV:-abstain}"
export HF_HOME=$HOME/scratch/hf_cache HF_HUB_OFFLINE=1
cd "${SLURM_SUBMIT_DIR}"
python -m abstain.eval --runs-dir runs --eval-dir eval_data --include-baselines
python -m abstain.analyze --runs-dir runs --out-dir results
