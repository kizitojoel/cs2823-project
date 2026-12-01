#!/bin/bash
# Structured label error at N=25 (test seeds), one training seed per job:
#   sbatch exp/noise_structured.sbatch <stamp> <seed>
# per-video depth-scale error (sd 5/10/20%), per-video offsets (1/2/4/8 cm), and one more iid level (16 cm).
#SBATCH --job-name=noise_structured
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
RUN="python exp/train_policy.py --exp noise --stamp $STAMP --cond gt --seed $SEED --n-demos 25"
for S in 0.05 0.1 0.2; do $RUN --label-scale-sd $S; done
for B in 1 2 4 8; do $RUN --label-bias-cm $B; done
$RUN --label-noise-cm 16
