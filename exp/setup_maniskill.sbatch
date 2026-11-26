#!/bin/bash
# One-time environment + PushCube-v1 demo setup. Submit from ~/cs2823-project:
#   mkdir -p logs && sbatch exp/setup_maniskill.sbatch
#SBATCH --job-name=setup_maniskill
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_undergrads
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "host: $(hostname)  job: $SLURM_JOB_ID"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
bash exp/setup_maniskill.sh
