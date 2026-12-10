#!/bin/bash
# Rebuild RGB-only labels with each repair (CPU, numpy only), then compare every label set with the truth:
#   sbatch exp/repair_labels.sbatch <stamp>            (FIXES="objz objk pnp pnpall" chooses the repairs)
# Writes data/labels/recon_rgb<fix>.npz, results/labels-rgb<fix>_<stamp>/ and results/diagnose-labels_<stamp>/.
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
STAMP=$1; SETS="rgb=data/labels/recon_rgb.npz rgbd=data/labels/recon_rgbd.npz"
for FIX in ${FIXES:-plane flat arm simall}; do
  python exp/build_labels.py --mode rgb --fix $FIX --out data/labels/recon_rgb$FIX.npz --out-dir results/labels-rgb${FIX}_$STAMP | tail -22
  SETS="$SETS rgb$FIX=data/labels/recon_rgb$FIX.npz"
done
python exp/diagnose_labels.py --stamp $STAMP --labels $SETS
