#!/bin/bash
# One-time: a separate env for monocular depth models from Hugging Face transformers (they need PyTorch >= 2.6,
# while the SpatialTrackerV2 env is pinned to 2.4.1).  sbatch exp/setup_depth.sbatch
#SBATCH --job-name=setup_depth
#SBATCH --partition=test
#SBATCH --account=kempner_undergrads
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
ROOT=$SLURM_SUBMIT_DIR
source exp/spatracker_env.sh      # pip / HF caches on lab storage
set +u
module load Mambaforge/23.11.0-fasrc01
source "$(conda info --base)/etc/profile.d/conda.sh"
conda env list | awk '{print $1}' | grep -qx depthx || conda create -y -n depthx python=3.11
conda activate depthx
set -u
pip install torch torchvision transformers pillow numpy opencv-python-headless
python -c "import torch, torchvision, transformers; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'transformers', transformers.__version__)"
python - <<'PY'
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
for name in ("depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf", "apple/DepthPro-hf"):
    try:
        AutoImageProcessor.from_pretrained(name); m = AutoModelForDepthEstimation.from_pretrained(name)
        print("LOADED", name, sum(p.numel() for p in m.parameters()) // 10**6, "M parameters")
    except Exception as e:
        print("FAILED", name, repr(e)[:300])
PY
