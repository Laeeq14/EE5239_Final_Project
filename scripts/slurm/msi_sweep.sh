#!/bin/bash -l
# MSI Agate Slurm batch script (based on EE5239 MSI Guide).
# Submit with: sbatch scripts/slurm/msi_sweep.sh
# Or run interactively on A40/L40s (48 GB) with:
#   srun -N 1 --ntasks-per-node=16 --mem=100gb --gres=gpu:1 -t 8:00:00 -p interactive-gpu --tmp 100gb --pty bash
#   (Optional: --gres=gpu:a40:1 or --gres=gpu:l40s:1, up to -t 24:00:00)

#SBATCH --job-name=ee5239-constrained-ft
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --mem=64gb
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=a100-4
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out
#SBATCH --requeue

set -euo pipefail

mkdir -p logs outputs/msi_sweep data_cache

module load conda
module load cuda
# Activate your MSI conda/venv environment (create once on login node or interactive GPU):
# source activate ee5239

export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"
export TOKENIZERS_PARALLELISM=false

python scripts/run_sweep.py \
  --config configs/msi_a40.yaml \
  --out-dir outputs/msi_sweep \
  --cache-dir data_cache

python scripts/analyze_results.py \
  --sweep-dir outputs/msi_sweep \
  --out-dir outputs/msi_sweep/analysis
