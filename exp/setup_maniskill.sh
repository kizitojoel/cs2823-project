#!/bin/bash
# One-time setup on Kempner (PushCube-v1 only). Run inside a GPU job, NOT on the login node:
#   sbatch exp/setup_maniskill.sbatch
# or interactively:
#   salloc -p kempner_h100 --account=kempner_undergrads --gres=gpu:1 -t 1:00:00 --mem=32G
#   bash exp/setup_maniskill.sh
set -euo pipefail
ROOT=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
ENV_NAME=ms-dp
TASK=PushCube-v1
DEMO_PATH=$HOME/.maniskill/demos

mkdir -p "$ROOT/third_party"
[ -d "$ROOT/third_party/ManiSkill" ] || git clone --depth 1 https://github.com/haosulab/ManiSkill.git "$ROOT/third_party/ManiSkill"

# conda comes from a module on FASRC; activate scripts are not `set -u` clean
set +u
if ! command -v conda >/dev/null 2>&1 && type module >/dev/null 2>&1; then
  module load Mambaforge/23.11.0-fasrc01
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
# env (ManiSkill DP baseline expects py3.9)
conda env list | awk '{print $1}' | grep -qx "$ENV_NAME" || conda create -y -n "$ENV_NAME" python=3.9
conda activate "$ENV_NAME"
set -u
export PYTHONNOUSERSITE=1

pip install --upgrade mani_skill torch
(cd "$ROOT/third_party/ManiSkill/examples/baselines/diffusion_policy" && pip install -e .)

python -c "import torch, mani_skill; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available(), '| mani_skill', mani_skill.__version__)"

# demos -> ~/.maniskill/demos/
python -m mani_skill.utils.download_demo "$TASK"
# Convert to state obs + controller used by ManiSkill's tuned baselines (replay_for_il_baselines.sh)
python -m mani_skill.trajectory.replay_trajectory \
  --traj-path "$DEMO_PATH/$TASK/motionplanning/trajectory.h5" \
  --use-first-env-state -c pd_ee_delta_pos -o state \
  --save-traj --num-envs 10 -b physx_cpu

ls -lh "$DEMO_PATH/$TASK/motionplanning/"
python - "$DEMO_PATH/$TASK/motionplanning" <<'PY'
import json, sys, h5py
d = sys.argv[1]
for stem in ("trajectory", "trajectory.state.pd_ee_delta_pos.physx_cpu"):
    with open(f"{d}/{stem}.json") as f:
        n_json = len(json.load(f)["episodes"])
    with h5py.File(f"{d}/{stem}.h5", "r") as f:
        n_h5 = sum(k.startswith("traj_") for k in f.keys())
    print(f"DEMO COUNT {stem}: {n_json} episodes in json, {n_h5} trajectories in h5")
PY

echo "INSTALL env:      $CONDA_PREFIX"
echo "INSTALL maniskill clone: $ROOT/third_party/ManiSkill"
echo "INSTALL demos:    $DEMO_PATH/$TASK"
echo "Setup done. Expected: trajectory.state.pd_ee_delta_pos.physx_cpu.h5 under $TASK/motionplanning/"
