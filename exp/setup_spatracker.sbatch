#!/bin/bash
# SpatialTrackerV2 install (CPU only: it is all downloads). Submit from ~/cs2823-project:
#   sbatch exp/setup_spatracker.sbatch
#SBATCH --job-name=setup_spatracker
#SBATCH --partition=test
#SBATCH --account=kempner_undergrads
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
echo "host: $(hostname)  job: $SLURM_JOB_ID"
bash exp/setup_spatracker.sh
