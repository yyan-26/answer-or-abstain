#!/bin/bash
#SBATCH -J confidence
#SBATCH -t 01:00:00
#SBATCH -N1 --ntasks-per-node=1 --cpus-per-task=8 --mem=32G
#SBATCH --gres=gpu:H100:1
#SBATCH --output=slurm/%x-%A_%a.out
# usage: sbatch slurm/confidence.sbatch   (needs runs/base/eval.jsonl and the SFT adapters)
set -euo pipefail
module load anaconda3
eval "$(conda shell.bash hook)"; conda activate "${ABSTAIN_ENV:-abstain}"
export HF_HOME=$HOME/scratch/hf_cache HF_HUB_OFFLINE=1
cd "${SLURM_SUBMIT_DIR}"
python -m abstain.confidence score --runs-dir runs --eval-dir eval_data
python -m abstain.confidence report --runs-dir runs --out-dir results
