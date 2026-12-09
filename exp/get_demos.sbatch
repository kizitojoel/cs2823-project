#!/bin/bash
# Download and convert the scripted demos of one more ManiSkill task (no installs):  sbatch exp/get_demos.sbatch PickCube-v1
# Writes ~/.maniskill/demos/<task>/motionplanning/trajectory.state.pd_ee_delta_pos.physx_cpu.h5 and prints the state layout.
#SBATCH --job-name=get_demos
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_undergrads
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
set +u
module load Mambaforge/23.11.0-fasrc01
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate ms-dp
set -u
export PYTHONNOUSERSITE=1
TASK=$1; D=$HOME/.maniskill/demos/$TASK/motionplanning
OUT=$D/trajectory.state.pd_ee_delta_pos.physx_cpu.h5
if [ ! -f "$OUT" ]; then
  python -m mani_skill.utils.download_demo "$TASK"
  python -m mani_skill.trajectory.replay_trajectory --traj-path "$D/trajectory.h5" \
    --use-first-env-state -c pd_ee_delta_pos -o state --save-traj --num-envs 10 -b physx_cpu
fi
ls -lh "$D"
python - "$OUT" <<'PY'
import sys, h5py, numpy as np
with h5py.File(sys.argv[1], "r") as f:
    keys = sorted((k for k in f if k.startswith("traj_")), key=lambda k: int(k.split("_")[1]))
    print("DEMO COUNT", len(keys), "ids", keys[0], "..", keys[-1])
    g = f[keys[0]]; obs = g["obs"][:]
    print("obs", obs.shape, "actions", g["actions"].shape, "lengths (first 20)", [len(f[k]["actions"]) for k in keys[:20]])
    def walk(h, p=""):
        for k in h:
            walk(h[k], p + k + "/") if isinstance(h[k], h5py.Group) else print("  ", p + k, h[k].shape)
    walk(g["env_states"], "env_states/")
    np.set_printoptions(precision=4, suppress=True, linewidth=200)
    print("obs[0]", obs[0]); print("obs[-1]", obs[-1])
    for name in g["env_states/actors"]:
        print("actor", name, g[f"env_states/actors/{name}"][0][:7], "->", g[f"env_states/actors/{name}"][-1][:7])
    print("actions[:3]", g["actions"][:3]); print("action range", g["actions"][:].min(0), g["actions"][:].max(0))
    print("success fields", list(g.keys()))
PY
