#!/bin/bash
# Train + evaluate the trunk+heads policy. Tiny MLP, but ManiSkill needs a GPU render device to build the scene,
# and only the H100 nodes have a working Vulkan driver (CPU nodes and gpu_test fail). Arguments go to exp/train_policy.py:
#   sbatch exp/train_policy.sbatch --exp smoke --cond gt --n-demos 5 --steps 300 --n-eval 5      (smoke test)
#   sbatch exp/train_policy.sbatch --exp pilot --stamp 20261130-1200 --cond robot --n-demos 1 2 5 10 25
#SBATCH --job-name=train_policy
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_undergrads
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
set +u
module load Mambaforge/23.11.0-fasrc01
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate ms-dp
set -u
export PYTHONNOUSERSITE=1
echo "host: $(hostname)  job: $SLURM_JOB_ID  args: $*"
python exp/train_policy.py "$@"
