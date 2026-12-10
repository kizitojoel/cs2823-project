#!/bin/bash
# Wrap-up experiments, PushCube, N=25, one training seed per job:  sbatch exp/wrapup.sbatch <stamp> <seed> <group...>
#  diag   : true labels + the cube-path error measured in RGB-only labels (shrunk travel 0.55, lift 0.31 of travel, both,
#           and every video's own measured shrink/drift from exp/diagnose_labels.py)
#  pseudo : videos train the action head through pseudo-actions (inverse dynamics fitted on the robot demos)
#  steps  : main conditions at 3000 training steps instead of 1000
#  dose   : true labels with travel scaled by $DOSE (default 0.3 0.42 0.85 1.2 1.5), cube alone and cube + gripper
#  repair : RGB-only label sets rebuilt by exp/build_labels.py (data/labels/recon_<name>.npz, names in $REPAIR)
# Smoke run: SMOKE=1 sbatch exp/wrapup.sbatch smoke 1 diag pseudo steps   (10 test episodes, written to results_dev/)
#SBATCH --job-name=wrapup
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
STAMP=$1; SEED=$2; shift 2
EXTRA=""; [ "${SMOKE:-0}" = 1 ] && EXTRA="--n-eval 10 --results results_dev"
DIAG=results/diagnose-labels_20261203-1500/metrics.json
for GROUP in "$@"; do
  RUN="python exp/train_policy.py --exp $GROUP --stamp $STAMP --seed $SEED --n-demos 25 $EXTRA"
  SUB="$RUN --video-range 600 700"
  case $GROUP in
    diag)
      $SUB --cond gt --label-motion-scale 0.55 --label-motion-target cube
      $SUB --cond gt --label-lift-frac 0.31
      $SUB --cond gt --label-motion-scale 0.55 --label-motion-target cube --label-lift-frac 0.31
      $SUB --cond gt --label-diag $DIAG --label-diag-set rgb ;;
    pseudo)
      $SUB --cond gt --video-use pseudo
      $SUB --cond gt --video-use both
      $SUB --cond recon --video-labels data/labels/recon_rgbd.npz --label-name rgbd --video-use pseudo
      $SUB --cond recon --video-labels data/labels/recon_rgb.npz --label-name rgb --video-use pseudo
      $SUB --cond recon --video-labels data/labels/recon_rgb.npz --label-name rgb --video-use both ;;
    steps)
      $RUN --cond robot --steps 3000
      $RUN --cond gt --steps 3000
      $RUN --cond gt --shuffle-labels --steps 3000
      $SUB --cond gt --steps 3000
      $SUB --cond recon --video-labels data/labels/recon_rgbd.npz --label-name rgbd --steps 3000
      $SUB --cond recon --video-labels data/labels/recon_rgb.npz --label-name rgb --steps 3000 ;;
    dose)     # dose-response: travel of the cube alone / of cube and gripper scaled about the first frame
      for S in ${DOSE:-0.3 0.42 0.85 1.2 1.5}; do
        $SUB --cond gt --label-motion-scale $S --label-motion-target cube
        $SUB --cond gt --label-motion-scale $S --label-motion-target both
      done ;;
    repair)
      for NAME in ${REPAIR:?set REPAIR to label-set names}; do
        $SUB --cond recon --video-labels data/labels/recon_$NAME.npz --label-name $NAME
      done ;;
    *) echo "unknown group $GROUP"; exit 1 ;;
  esac
done
