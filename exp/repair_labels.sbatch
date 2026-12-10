#!/bin/bash
# Build label sets from cached tracks under several alignments (CPU, numpy only), then compare each with the truth:
#   sbatch exp/repair_labels.sbatch <stamp>
# Environment variables:
#   FIXES  alignments of the RGB-only tracks to build   (default "plane flat arm simall"; "none" = the standard one)
#   TASK   push (default) or pick: which rendered data, track cache and label-file prefix to use
#   MODES  extra plain modes to build first, e.g. "rgbd rgb" (needed once for a new task)
# Writes data/labels/<prefix>_rgb<fix>.npz, results/<labels|picklabels>-rgb<fix>_<stamp>/ and results/diagnose-labels[-pick]_<stamp>/.
#SBATCH --job-name=repair_labels
#SBATCH --partition=test
#SBATCH --account=kempner_undergrads
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
set +u
module load Mambaforge/23.11.0-fasrc01
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate ms-dp
set -u
export PYTHONNOUSERSITE=1
STAMP=$1
if [ "${TASK:-push}" = pick ]; then
  DATA=data/pick_train; TRACKS=data/pick_train_tracks; PRE=pick; RES=picklabels; ENVID=PickCube-v1
else
  DATA=data/recon_train; TRACKS=data/recon_train_tracks; PRE=recon; RES=labels; ENVID=PushCube-v1
fi
BUILD="python exp/build_labels.py --data $DATA --tracks $TRACKS"
for MODE in ${MODES:-}; do
  $BUILD --mode $MODE --out data/labels/${PRE}_$MODE.npz --out-dir results/$RES-${MODE}_$STAMP | tail -22
done
SETS="rgb=data/labels/${PRE}_rgb.npz rgbd=data/labels/${PRE}_rgbd.npz"
for FIX in ${FIXES:-plane flat arm simall}; do
  $BUILD --mode rgb --fix $FIX --out data/labels/${PRE}_rgb$FIX.npz --out-dir results/$RES-rgb${FIX}_$STAMP | tail -22
  SETS="$SETS rgb$FIX=data/labels/${PRE}_rgb$FIX.npz"
done
python exp/diagnose_labels.py --env $ENVID --stamp $STAMP --labels $SETS
