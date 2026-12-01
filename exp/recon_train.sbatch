#!/bin/bash
# Stretch run at N=25 (test seeds), one training seed per job:  sbatch exp/recon_train.sbatch <stamp> <seed>
# Same 100 action-free demos (ids 600-699) three ways: true labels, labels reconstructed with true depth, RGB-only.
#SBATCH --job-name=recon_train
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
RUN="python exp/train_policy.py --exp recon --stamp $STAMP --seed $SEED --n-demos 25 --video-range 600 700"
$RUN --cond gt
for MODE in rgbd rgb; do
  [ -f data/labels/recon_$MODE.npz ] && $RUN --cond recon --video-labels data/labels/recon_$MODE.npz --label-name $MODE || echo "no labels for $MODE"
done
