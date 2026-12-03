#!/bin/bash
# 2D-label baselines (targets = image-plane tracks or boxes from one random camera per video), 300 videos:  sbatch exp/baseline2d.sbatch <stamp> <seed>
#SBATCH --job-name=baseline2d
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_undergrads
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
set +u
module load Mambaforge/23.11.0-fasrc01
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate ms-dp
set -u
export PYTHONNOUSERSITE=1
STAMP=$1; SEED=$2
RUN="python exp/train_policy.py --exp base2d --stamp $STAMP --seed $SEED --n-demos 10 25 --cond gt"
$RUN --label-dim 2dtrack
$RUN --label-dim 2dbox
