#!/bin/bash
# Monocular depth maps from several models, cached. Extra arguments go to exp/run_depth.py:
#   sbatch exp/run_depth.sbatch --views results/labels-rgb_<stamp>/metrics.json --ep-range 600 625
#SBATCH --job-name=run_depth
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_undergrads
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
ROOT=$SLURM_SUBMIT_DIR
source exp/spatracker_env.sh
export SPATRACK_REPO
set +u
module load Mambaforge/23.11.0-fasrc01
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "${DEPTH_ENV:-$SPATRACK_ENV}"     # DEPTH_ENV=depthx for the Hugging Face models (dav2, dpro)
set -u
echo "host: $(hostname)  job: $SLURM_JOB_ID  args: $*"
nvidia-smi --query-gpu=name --format=csv,noheader
python exp/run_depth.py "$@"
