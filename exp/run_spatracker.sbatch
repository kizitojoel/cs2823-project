#!/bin/bash
# SpatialTrackerV2 on one recon-check video (both modes by default). Extra arguments go to exp/run_spatracker.py:
#   sbatch exp/run_spatracker.sbatch --ep ep_000 --cam cam_0
#SBATCH --job-name=run_spatracker
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_undergrads
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
ROOT=$SLURM_SUBMIT_DIR
source exp/spatracker_env.sh
export SPATRACK_REPO
set +u
module load Mambaforge/23.11.0-fasrc01
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "$SPATRACK_ENV"
set -u
echo "host: $(hostname)  job: $SLURM_JOB_ID  args: $*"
nvidia-smi --query-gpu=name --format=csv,noheader
python exp/run_spatracker.py "$@"
