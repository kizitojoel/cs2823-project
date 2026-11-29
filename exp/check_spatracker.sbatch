#!/bin/bash
# Load check for SpatialTrackerV2 on a GPU: imports + all three checkpoints onto the GPU. Runs NO tracking.
#   sbatch --dependency=afterok:<setup job id> --kill-on-invalid-dep=yes exp/check_spatracker.sbatch
#SBATCH --job-name=check_spatracker
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_undergrads
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
ROOT=$SLURM_SUBMIT_DIR
source exp/spatracker_env.sh
set +u
module load Mambaforge/23.11.0-fasrc01
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate "$SPATRACK_ENV"
set -u
echo "host: $(hostname)  job: $SLURM_JOB_ID"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Reuse the exact imports of the upstream inference script, then load the checkpoints it loads.
CHECK=$ROOT/logs/check_spatracker_$SLURM_JOB_ID.py
grep -E '^(from|import) ' "$SPATRACK_REPO/inference.py" > "$CHECK"
cat >> "$CHECK" <<'PY'
import torch
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0), flush=True)
def n_params(m): return sum(p.numel() for p in m.parameters()) / 1e6
front = VGGT4Track.from_pretrained("Yuxihenry/SpatialTrackerV2_Front").eval().to("cuda")
print(f"LOADED front end: {n_params(front):.0f}M params", flush=True)
for name in ("Offline", "Online"):
    model = Predictor.from_pretrained(f"Yuxihenry/SpatialTrackerV2-{name}")
    model.eval(); model.to("cuda")  # as upstream does: these do not return the model, so no chaining
    print(f"LOADED {name} tracker: {n_params(model):.0f}M params", flush=True)
    del model
print(f"GPU memory allocated with front end loaded: {torch.cuda.memory_allocated() / 1e9:.1f} GB")
print("CHECK OK")
PY
cd "$SPATRACK_REPO"
PYTHONPATH="$SPATRACK_REPO" python "$CHECK"
