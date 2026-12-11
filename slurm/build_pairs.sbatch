#!/bin/bash
#SBATCH -J pairs
#SBATCH -t 01:00:00
#SBATCH -N1 --ntasks-per-node=1 --cpus-per-task=8 --mem=32G
#SBATCH --gres=gpu:H100:1
#SBATCH --output=slurm/%x-%j.out
# usage: sbatch slurm/build_pairs.sbatch   (needs data/raw/triviaqa_train.jsonl from scripts/build_triviaqa.py)
set -euo pipefail
module load anaconda3
eval "$(conda shell.bash hook)"; conda activate "${ABSTAIN_ENV:-abstain}"
export HF_HOME=$HOME/scratch/hf_cache HF_HUB_OFFLINE=1
cd "${SLURM_SUBMIT_DIR}"
python -m abstain.build_pairs --questions data/raw/triviaqa_train.jsonl --out data/preference_pairs.jsonl
