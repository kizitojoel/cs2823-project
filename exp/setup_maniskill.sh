#!/bin/bash
# One-time setup on Kempner. Run inside an interactive GPU job, NOT on the login node:
#   salloc -p <PARTITION> --account=<ACCOUNT> --gres=gpu:1 -t 1:00:00 --mem=32G
#   bash exp/setup_maniskill.sh
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$ROOT/third_party"
[ -d "$ROOT/third_party/ManiSkill" ] || git clone https://github.com/haosulab/ManiSkill.git "$ROOT/third_party/ManiSkill"

# env (ManiSkill DP baseline expects py3.9)
conda create -y -n ms-dp python=3.9 || true
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate ms-dp
pip install --upgrade mani_skill torch
cd "$ROOT/third_party/ManiSkill/examples/baselines/diffusion_policy" && pip install -e .

# demos -> ~/.maniskill/demos/
DEMO_PATH=~/.maniskill/demos
for TASK in PushCube-v1 PickCube-v1 StackCube-v1; do
  python -m mani_skill.utils.download_demo "$TASK"
  # Convert to state obs + controller used by ManiSkill's tuned baselines (replay_for_il_baselines.sh)
  python -m mani_skill.trajectory.replay_trajectory \
    --traj-path ${DEMO_PATH}/${TASK}/motionplanning/trajectory.h5 \
    --use-first-env-state -c pd_ee_delta_pos -o state \
    --save-traj --num-envs 10 -b physx_cpu
done

ls -lh ${DEMO_PATH}/*/motionplanning/
echo "Setup done. Expected: trajectory.state.pd_ee_delta_pos.physx_cpu.h5 under each task's motionplanning/"
