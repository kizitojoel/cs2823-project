#!/bin/bash
# Demo-count sweep (robot only vs + true labels) for one more training seed:  sbatch exp/sweep_seed.sbatch <stamp> <seed> [N ...]
#SBATCH --job-name=sweep_seed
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
STAMP=$1; SEED=$2; shift 2; NS=${*:-1 2 5 10}
RUN="python exp/train_policy.py --exp pilot --stamp $STAMP --seed $SEED --n-demos $NS"
$RUN --cond robot
$RUN --cond gt
