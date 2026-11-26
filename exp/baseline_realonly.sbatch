#!/bin/bash
# Robot-only reference: ManiSkill Diffusion Policy (state), 3 tasks x N in {10,25,50} x 3 seeds = 27 array tasks.
# Running N up to the full demo count later also gives a "more real data" reference.
#SBATCH --job-name=dp_robotonly
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_undergrads
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-26
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
TASKS=(PushCube-v1 PickCube-v1 StackCube-v1); STEPS=(100 100 200)
NS=(10 25 50); SEEDS=(1 2 3)
I=$SLURM_ARRAY_TASK_ID
TASK=${TASKS[$((I / 9))]}; MAXSTEPS=${STEPS[$((I / 9))]}
N=${NS[$(((I / 3) % 3))]}; SEED=${SEEDS[$((I % 3))]}
ROOT=${SLURM_SUBMIT_DIR}
module load Mambaforge/23.11.0-fasrc01
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate ms-dp
cd "$ROOT/third_party/ManiSkill/examples/baselines/diffusion_policy"
RUN=robotonly_${TASK}_N${N}_s${SEED}
# Args mirror ManiSkill's tuned state baselines (baselines.sh)
python train.py --env-id ${TASK} \
  --demo-path ~/.maniskill/demos/${TASK}/motionplanning/trajectory.state.pd_ee_delta_pos.physx_cpu.h5 \
  --control-mode "pd_ee_delta_pos" --sim-backend "physx_cpu" --num-demos ${N} --max_episode_steps ${MAXSTEPS} \
  --total_iters 30000 \
  --seed ${SEED} --exp-name ${RUN} --demo_type=motionplanning
# TODO(after first run): parse final eval success from runs/${RUN} into $ROOT/results/${RUN}/metrics.json
