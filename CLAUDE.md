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
- Policy = `exp/train_policy.py` (small MLP trunk + action head + trajectory head; 14 video-recoverable state inputs, relative positions; 1000 steps, chosen on validation seeds 200000+). `exp/baseline_realonly.sbatch` is ManiSkill's stock Diffusion Policy template, NOT this model.

## Compute (Kempner)
- NEVER run training/inference on the login node. Submit with `sbatch exp/<name>.sbatch`.
- Partition: kempner_h100 (ManiSkill needs Vulkan: CPU nodes and gpu_test fail)   Account: kempner_undergrads (max 4 GPUs at once)   Env: `conda activate ms-dp`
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
| pilot-*, *_20261203-0001 | demo sweep, robot only -> + true 3D labels (300 videos, design B), 16 seeds | success_once, 100 test eps | N=5: 0.18 -> 0.34; N=10: 0.33 -> 0.54; N=25: 0.51 -> 0.78 | all rows below: N=25, 16 seeds |
| noise-* | iid noise 0.5-8 cm / 16, 32, 100 cm / scale sd 5-20% / offset 1-8 cm / shuffled | success_once | 0.78-0.83 / 0.63, 0.56, 0.62 / 0.77-0.82 / 0.76-0.78 / 0.55 | flat to 8 cm |
| recon-*-v100 | same 100 demos: true labels / reconstructed true depth / reconstructed RGB-only | success_once | 0.78 / 0.82 / 0.58 | labels in `results/labels-{rgbd,rgb}_*`; RGB: cube 2.2 cm, gripper 10 cm, rot 38 deg, travel along the push x0.55 |
| ablate-reconB-rgb-true* | RGB labels with true values swapped in: rot / tcp / cube pos / rot+tcp / any set with cube pos | success_once | 0.62 / 0.66 / 0.74 / 0.68 / 0.74-0.77 | cube position is the component that matters |
| ablate-gtB-{rot38*,motion0.68*} | true labels + rot error 38 deg (frame, drift) / cube travel x0.68 / cube+gripper travel x0.68 | success_once | 0.74, 0.78 / 0.71 / 0.66 | rotation harmless; x0.68 is a milder shrink than the measured x0.55 |
| diag-*, repair-*_20261209-2300 | true labels + cube travel x0.55 / + lift / + both / each video's measured error; RGB labels repaired: table plane / height held / gripper-aligned / oracle similarity | success_once | 0.65 / 0.76 / 0.66 / 0.69 (target: hybrid with only cube pos reconstructed, 0.68); 0.78 / 0.61 / 0.70 / 0.62 | shrink is the cause, lift is not; table-plane repair (2D track + known plane, calibrated camera) restores the full benefit; no global rescale fixes it |
| pseudo-*, steps-* | pseudo-actions (linear IDM, R2 0.88) from true / true-depth / RGB paths; 3000 steps: robot / true / true depth / RGB / shuffled | success_once | 0.56 / 0.63 / 0.72; 0.36 / 0.70 / 0.71 / 0.43 / 0.36 | pseudo-actions below trajectory head, ordering unexplained; conclusions hold at 3000 steps |
| pick-*_20261209-2300 | PickCube-v1, true labels only (N=25, 1000 steps, set on validation): robot / true / shuffled / noise 2, 4, 8, 32 cm / cube travel x0.55 | success_once | 0.47 / 0.67 / 0.48 / 0.82, 0.63, 0.19, 0.01 / 0.65 | labels help; tolerances differ from PushCube (8 cm noise harmful, shrink harmless) |
| ablate-gtC, base2d-* | design C / 2D track targets / 2D box targets (300 videos; 2D keeps 3D state inputs) | success_once | 0.75 / 0.63 / 0.42 (N=10: 0.43, 0.42 vs robot 0.33) | 2D box below robot-only at N=25, unexplained |
| recon30_20261201-0151 | SpatialTrackerV2, 30 test videos, median cube / gripper error | cm | true depth 0.25 (2.4 occluded) / 1.1 ; RGB-only raw 26 / 34, GT depth scale 1.8 / 7.8 | RGB depth scale 1.49±0.54; 9/30 occluded |

## Next TODOs
Scope (decided 2026-11-30): minimal proof of concept = PushCube core, design B, noise curve; PickCube added 2026-12-09 with true labels only.
1. DONE and in the paper (pushed to Overleaf 2026-12-10): noise curve, tracker eval, reconstructed labels, swap ablation, 2D baselines, label diagnosis (`exp/diagnose_labels.py`), diagnosis test, label repairs (`exp/build_labels.py --fix`), pseudo-actions (`--video-use`), 3000 steps, PickCube (`--env PickCube-v1`).
2. Headline: true-depth reconstruction matches true labels; RGB-only loses most of the gain because estimated depth shortens the object's travel (x0.55); a table-plane constraint on the object's 2D tracks repairs it. Which errors matter is task-specific.
3. Jobs: `exp/{wrapup,pick,repair_labels,get_demos}.sbatch`; pipeline `render_videos -> run_spatracker -> build_labels -> train_policy`. `make_paper_assets.py` writes all `paper/tables/*.tex` and figures; prose quotes numbers only through macros in `numbers.tex`.
4. Open: object depth when it leaves the table (PickCube reconstruction), DROID, SAM 2 masks, image policy, design A. PickCube noise 2 cm beats clean labels (unexplained). User to fix the email placeholder in `paper/main.tex`.
5. Sharing GPUs: the user runs other projects under the same 4-GPU cap. Submit batches held and release with `tools/release_held.sh` (2 at a time while other jobs are queued).
Dev runs are in `results_dev/` (gitignored), not `results/`.

## Compute rules (no wasted GPU)
- Do NOT submit exp/baseline_realonly.sbatch as-is: it trains ManiSkill's stock Diffusion Policy, which is not the paper's model. Keep it only as a template.
- Every new job type: one short smoke run (a few hundred iterations) before any array job.
- One week scope: PushCube core, PickCube second, StackCube cut. State inputs only.
- Cache extraction outputs; never re-run reconstruction for a new policy condition.
- No per-condition hyperparameter tuning. Fixed eval seeds across conditions.
