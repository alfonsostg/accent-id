#!/bin/bash
# Embed the reference set with one encoder on a single GPU.
# Fill in the partition and account. Submit from the repository root:
#   sbatch --export=ALL,ENCODER=wavlm-large slurm/embed.sbatch
#
#SBATCH --job-name=accent-embed
#SBATCH --partition=PARTITION_PLACEHOLDER
#SBATCH --account=ACCOUNT_PLACEHOLDER
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/embed-%x-%j.out

set -euo pipefail
ENCODER="${ENCODER:-wavlm-base-plus}"
LAYERS="${LAYERS:-all}"

mkdir -p logs
module load ffmpeg 2>/dev/null || true      # site-specific; ffmpeg must be on PATH

# The manifest and data/raw must already exist (copy them or run `accent-id data ...` first).
# device: auto picks CUDA on the cluster. Shards make the job resumable if it is pre-empted.
export HF_HOME="${HF_HOME:-$PWD/.hf-cache}"
uv run accent-id embed --encoder "$ENCODER" --layers "$LAYERS"
