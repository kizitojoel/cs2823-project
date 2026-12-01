#!/bin/bash
# Run a light, numpy-only script on a CPU node:  sbatch exp/cpu_python.sbatch exp/eval_tracks.py --out-dir results/...
#SBATCH --job-name=cpu_python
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
echo "host: $(hostname)  job: $SLURM_JOB_ID  args: $*"
python "$@"
