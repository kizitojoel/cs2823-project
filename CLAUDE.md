# CLAUDE.md — project context (keep under ~60 lines; update at end of every session)

## Question
Source of truth: the CS 2823r proposal "Lifting Video into 3D Supervision for Robot Policies".
Are monocular 4D reconstructions of RGB-only, action-free video good enough to serve as training
targets for a robot policy, and how fast does task success fall as reconstruction error grows?

## Hypothesis
Video-derived 3D labels close >= half the gap between robot-only training and ground-truth 3D labels at 10 or 25 robot demos.

## Method (5 lines max)
1. Sim: ManiSkill3, Franka Panda, PushCube-v1 / PickCube-v1 / StackCube-v1 (EE delta control). ~300 action-free videos per task from random camera poses; 10/25/50 robot demos with actions.
2. Extract: SAM 2 masks -> ~64 query points each on object and gripper -> SpatialTrackerV2 3D tracks -> per-frame rigid fit (Umeyama in RANSAC) -> 6-DoF object + EE trajectories; gripper state from finger-cluster distance; scale from one known length.
3. Video head predicts next 8 steps: EE pose change, gripper state, 3D motion of 32 object keypoints. Test time uses the robot action head only.
4. Head designs, same robot demos: (A) one shared trajectory head for both sources, (B) separate video + robot heads on shared trunk (HPT-style), (C) shared trajectory head + separate robot action head.
5. Noise curve: 0.5-4 cm noise on GT labels; place measured reconstruction error on it.

## Data / baselines / metrics
- Demos: ~/.maniskill/demos/<task>/motionplanning/trajectory.state.pd_ee_delta_pos.physx_cpu.h5
- Baselines: robot demos alone; HPT-style 2D box labels; ATM-style 2D tracks; GT 3D labels (upper bound). Reconstruction baselines: VGGT + 2D tracker; D4RT if time.
- Policy metric: success over 100 held-out episodes per task, 3 seeds.
- Reconstruction metrics: pose error (cm, deg), gripper-state accuracy, TAPVid-3D metrics.
- Fallbacks: ray-traced renderer if tracking is poor; lift 2D tracks with sim depth; drop StackCube / 2 seeds if compute-limited.
- exp/baseline_realonly.sbatch = robot-only reference using ManiSkill's Diffusion Policy baseline (NOT the trunk+heads model, which still has to be built).

## Compute (Kempner)
- NEVER run training/inference on the login node. Submit with `sbatch exp/<name>.sbatch`.
- Partition: kempner_h100 (smoke runs: gpu_test)   Account: kempner_undergrads (max 4 GPUs at once)   Env: `conda activate ms-dp`
- Data root: /n/holylabs/kempner_undergrads/Lab/jkizito/cs2823-project   Scratch: /n/netscratch/kempner_undergrads/Lab/jkizito/cs2823-project
- Home /n/home13/jkizito (95 GB quota): code at `~/cs2823-project`, demos at `~/.maniskill`. Conda: `module load Mambaforge/23.11.0-fasrc01`; envs land on lab storage (`/n/holylabs/LABS/kempner_undergrads/Lab/jkizito/conda/envs`).
- Setup done 2026-11-26 (`sbatch exp/setup_maniskill.sbatch`, ~75 min, mostly slow pip downloads): torch 2.8.0+cu128, mani_skill 3.0.1. PushCube-v1 ships 1000 demos; 999 survive replay to state/pd_ee_delta_pos.
- SpatialTrackerV2 installed 2026-11-27: env `spatrack2` (py3.11, torch 2.4.1+cu124), code `third_party/SpaTrackerV2` @ 7e12274, weights in the HF cache. Jobs must `source exp/spatracker_env.sh` (sets HF_HOME etc. on lab storage). Load check: `exp/check_spatracker.sbatch`. Not yet run on any video.
- Every run writes `results/<run_id>/{config.yaml,metrics.json}`; run_id = `<exp>_<YYYYMMDD-HHMM>`.

## Remote workflow
- Local Mac repo is the source of truth. Edit code only locally, never on the cluster. Commit locally after each working step.
- Cluster = SSH host `kempner`; the user opens the connection (`ssh -fN kempner`). Never log in. Always `ssh -o BatchMode=yes kempner '...'`; if it fails, stop and ask the user to reconnect.
- Push code: `rsync -av -e "ssh -o BatchMode=yes" --exclude '.git' --exclude 'paper/' --exclude 'results/' --exclude 'data/' --exclude 'logs/' --exclude 'third_party/' ./ kempner:~/cs2823-project/`
- Pull results: `rsync -av -e "ssh -o BatchMode=yes" kempner:~/cs2823-project/results/ ./results/`
- Never `rsync --delete`. Anything over a minute runs under SLURM (salloc/sbatch), not a bare ssh command.

## Repo layout
- `paper/` is a SEPARATE git repo (remote = Overleaf), gitignored by the main repo.
  Commit paper changes from inside `paper/` only: `cd paper && git pull && git add -A && git commit -m ... && git push`.
- `python make_paper_assets.py` turns results/ into paper/tables/*.tex and paper/figs/*.pdf.
  Never hand-type numbers into the paper.
- `notes/sources.md`: one line per source, tagged by paper section.

## Current results
| run_id | method | metric | value | notes |
|---|---|---|---|---|

## Next TODOs
1. Reconstruction check FIRST: SpatialTrackerV2 on the 10 rendered PushCube videos, pose error vs sim GT. Test set done: `exp/render_videos.py` -> cluster `data/recon_check/` (10 demos x 3 cameras, 815 MB; `data/` links to the data root; conventions in `CONVENTIONS.md`). Geometry check with true depth: `notebooks/geometry_check.ipynb`. First tracker run (1 video, `results/spatracker_onevideo_20261128-2144`): with true depth the static cube is right to ~0.1 cm, but the tracks do NOT follow the cube once the gripper occludes and pushes it (error = full 11 cm motion); RGB-only depth is ~10% off in scale. Unoccluded camera (`results/spatracker_onevideo_cam1_20261128-2227`): true depth follows the pushed cube to 0.3 cm, so the failure is occlusion; RGB-only scale error flips sign between views (0.90 vs 1.14). Next: all 30 videos; decide camera placement / occlusion handling.
2. Build small trunk + heads model (state inputs). Robot-only baseline = this model with the video head off.
3. Pilot gate (1 seed, PushCube, N=25): robot-only vs GT 3D labels. Only if GT labels beat robot-only do the full runs.

## Compute rules (no wasted GPU)
- Do NOT submit exp/baseline_realonly.sbatch as-is: it trains ManiSkill's stock Diffusion Policy, which is not the paper's model. Keep it only as a template.
- Every new job type: one short smoke run (a few hundred iterations) before any array job.
- One week scope: PushCube core, PickCube second, StackCube cut. State inputs only.
- Cache extraction outputs; never re-run reconstruction for a new policy condition.
- No per-condition hyperparameter tuning. Fixed eval seeds across conditions.
