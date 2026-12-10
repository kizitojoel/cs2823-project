#!/bin/bash
# Second task, PickCube-v1, true labels only (no video reconstruction), one training seed per job:
#   sbatch exp/pick.sbatch <stamp> <seed> dev            choose demos / steps on VALIDATION episodes (env seeds 200000+)
#   sbatch exp/pick.sbatch <stamp> <seed> main <N> <steps>   robot only, true labels, shuffled, noise, shrunken cube travel
#   sbatch exp/pick.sbatch <stamp> <seed> cond <N> <steps> <args>   one more true-label condition
#   LABELS="rgbd rgb" sbatch exp/pick.sbatch <stamp> <seed> recon <N> <steps>   labels from data/labels/pick_<name>.npz
#SBATCH --job-name=pick
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_undergrads
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
set +u
module load Mambaforge/23.11.0-fasrc01
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate ms-dp
set -u
export PYTHONNOUSERSITE=1
STAMP=$1; SEED=$2; MODE=$3
BASE="python exp/train_policy.py --env PickCube-v1 --stamp $STAMP --seed $SEED"
if [ "$MODE" = dev ]; then
  for STEPS in 1000 3000; do
    RUN="$BASE --exp pickdev --results results_dev --eval-seed0 200000 --n-eval 50 --n-demos 25 50 100 --steps $STEPS"
    $RUN --cond robot
    $RUN --cond gt
  done
elif [ "$MODE" = recon ]; then  # labels reconstructed from rendered PickCube video:  ... recon <N> <steps>, label sets in $LABELS
  RUN="$BASE --exp pickrecon --n-demos $4 --steps $5 --video-range 600 700"
  $RUN --cond gt
  for NAME in ${LABELS:?set LABELS to label-set names}; do
    $RUN --cond recon --video-labels data/labels/pick_$NAME.npz --label-name $NAME
  done
elif [ "$MODE" = cond ]; then   # one extra true-label condition:  ... cond <N> <steps> <train_policy args>
  N=$4; STEPS=$5; shift 5       # <seed> may be a comma-separated list here: the seeds run one after another
  for S in ${SEED//,/ }; do
    python exp/train_policy.py --env PickCube-v1 --stamp $STAMP --seed $S --exp pick --n-demos $N --steps $STEPS --cond gt "$@"
  done
else
  RUN="$BASE --exp pick --n-demos $4 --steps $5"
  $RUN --cond robot
  $RUN --cond gt
  $RUN --cond gt --shuffle-labels
  for NOISE in 2 4 8 32; do $RUN --cond gt --label-noise-cm $NOISE; done
  $RUN --cond gt --label-motion-scale 0.55 --label-motion-target cube
  $RUN --cond gt --label-motion-scale 0.55 --label-motion-target both
  SWEEP="$BASE --exp pick --n-demos 10 50 --steps $5"     # fewer / more robot demos
  $SWEEP --cond robot
  $SWEEP --cond gt
fi
