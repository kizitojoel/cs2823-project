#!/bin/bash
# Render PushCube-v1 demo videos + ground truth. Extra arguments go to exp/render_videos.py:
#   sbatch exp/render_videos.sbatch --n-episodes 1 --n-cams 1 --out data/recon_check_smoke   (smoke test)
#   sbatch exp/render_videos.sbatch --n-episodes 10 --n-cams 3 --out data/recon_check
#SBATCH --job-name=render_videos
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_undergrads
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
set +u
module load Mambaforge/23.11.0-fasrc01
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate ms-dp
set -u
export PYTHONNOUSERSITE=1
echo "host: $(hostname)  job: $SLURM_JOB_ID  args: $*"
nvidia-smi --query-gpu=name --format=csv,noheader
python exp/render_videos.py "$@"
