#!/bin/bash
# Why do RGB-only labels not help? N=25, one training seed per job:  sbatch exp/ablate.sbatch <stamp> <seed>
#  (a) RGB-only labels with true values put back for every subset of {cube rotation, gripper tip, cube position};
#  (b) true labels with the two errors seen in RGB-only labels: cube rotation error (38 deg) and shrunken travel (0.68x);
#  (c) head design C (trajectory head also trained on the robot demos' states), 300 videos.
#SBATCH --job-name=ablate
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_undergrads
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
set +u
module load Mambaforge/23.11.0-fasrc01
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate ms-dp
set -u
export PYTHONNOUSERSITE=1
STAMP=$1; SEED=$2
RUN="python exp/train_policy.py --exp ablate --stamp $STAMP --seed $SEED --n-demos 25"
SUB="$RUN --video-range 600 700"
RGB="$SUB --cond recon --video-labels data/labels/recon_rgb.npz --label-name rgb"
for T in "rot" "tcp" "cubepos" "rot tcp" "rot cubepos" "tcp cubepos" "rot tcp cubepos"; do $RGB --label-true $T; done
$SUB --cond gt --label-rot-deg 38 --label-rot-mode frame
$SUB --cond gt --label-rot-deg 38 --label-rot-mode drift
$SUB --cond gt --label-motion-scale 0.68 --label-motion-target cube
$SUB --cond gt --label-motion-scale 0.68 --label-motion-target both
$SUB --cond gt --label-rot-deg 38 --label-rot-mode drift --label-motion-scale 0.68 --label-motion-target cube
$RUN --cond gt --design C
