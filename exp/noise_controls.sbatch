#!/bin/bash
# Controls for the noise curve (N=25, test seeds): very large label noise, and shuffled labels.
#   sbatch exp/noise_controls.sbatch <stamp> <seed>
#SBATCH --job-name=noise_controls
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
for NOISE in 32 100; do
  python exp/train_policy.py --exp noise --stamp "$STAMP" --cond gt --label-noise-cm $NOISE --seed "$SEED" --n-demos $N
done
python exp/train_policy.py --exp noise --stamp "$STAMP" --cond gt --shuffle-labels --seed "$SEED" --n-demos $N
