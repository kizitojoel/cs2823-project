#!/bin/bash
# One-time SpatialTrackerV2 install on Kempner: env + code + weights. No GPU needed (downloads only).
#   sbatch exp/setup_spatracker.sbatch        (then exp/check_spatracker.sbatch on a GPU)
# Follows the upstream README: python 3.11, torch 2.4.1 (cu124), requirements.txt, weights from Hugging Face.
set -euo pipefail
ROOT=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
source "$ROOT/exp/spatracker_env.sh"

mkdir -p "$ROOT/third_party" "$PIP_CACHE_DIR" "$HF_HOME"
[ -d "$SPATRACK_REPO" ] || git clone https://github.com/henry123-boy/SpaTrackerV2.git "$SPATRACK_REPO"
echo "SpaTrackerV2 commit: $(git -C "$SPATRACK_REPO" rev-parse HEAD)"

set +u
if ! command -v conda >/dev/null 2>&1 && type module >/dev/null 2>&1; then
  module load Mambaforge/23.11.0-fasrc01
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda env list | awk '{print $1}' | grep -qx "$SPATRACK_ENV" || conda create -y -n "$SPATRACK_ENV" python=3.11
conda activate "$SPATRACK_ENV"
set -u

python -m pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r "$SPATRACK_REPO/requirements.txt"
python -m pip check || echo "WARNING: pip check reported conflicts (see above)"
python -c "import torch, torchvision, xformers; print('VERSIONS torch', torch.__version__, '| torchvision', torchvision.__version__, '| xformers', xformers.__version__)"

# weights -> $HF_HOME (the code loads them with from_pretrained at run time)
python - <<'PY'
import os
from huggingface_hub import snapshot_download
for repo in ("Yuxihenry/SpatialTrackerV2_Front", "Yuxihenry/SpatialTrackerV2-Offline", "Yuxihenry/SpatialTrackerV2-Online"):
    path = snapshot_download(repo)
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs)
    print(f"WEIGHTS {repo}: {size / 1e9:.2f} GB at {path}", flush=True)
PY

echo "INSTALL env:     $CONDA_PREFIX"
echo "INSTALL code:    $SPATRACK_REPO"
echo "INSTALL weights: $HF_HOME"
echo "Setup done."
