#!/bin/bash
# Noise curve at N=25 robot demos, one training seed per job (test seeds 100000+):
#   sbatch exp/noise_curve.sbatch <stamp> <seed> [endpoints]
# Runs true labels + 0.5/1/2/4/8 cm noise; with "endpoints" also robot-only and noise-free labels.
#SBATCH --job-name=noise_curve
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
STAMP=$1; SEED=$2; N=25
if [ "${3:-}" = "endpoints" ]; then
  python exp/train_policy.py --exp noise --stamp "$STAMP" --cond robot --seed "$SEED" --n-demos $N
  python exp/train_policy.py --exp noise --stamp "$STAMP" --cond gt --seed "$SEED" --n-demos $N
fi
for NOISE in 0.5 1 2 4 8; do
  python exp/train_policy.py --exp noise --stamp "$STAMP" --cond gt --label-noise-cm $NOISE --seed "$SEED" --n-demos $N
done
