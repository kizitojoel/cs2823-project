#!/bin/bash
# Development check on VALIDATION seeds (200000+), never the test seeds: pick one training length for all conditions.
#   sbatch exp/dev_steps.sbatch <stamp> <steps>
#SBATCH --job-name=dev_steps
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
STAMP=$1; STEPS=$2
for SEED in 1 2 3; do
  for COND in robot gt; do
    python exp/train_policy.py --exp dev2-steps$STEPS --stamp "$STAMP" --cond $COND --n-demos 5 25 --steps $STEPS \
      --seed $SEED --eval-seed0 200000 --results results_dev
  done
done
