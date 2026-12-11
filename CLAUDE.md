# CLAUDE.md — project context (keep under ~60 lines; update at end of every session)

## Question and finding
CS 2823r project "Lifting Video into 3D Supervision for Robot Policies". Are 3D trajectories reconstructed from
RGB-only, action-free video good enough to supervise a robot policy, and which reconstruction errors matter?
Finding (2026-12-10): RGB-only labels fail because estimated depth misplaces the gripper relative to the object
(~16 cm), and the standard single similarity transform turns that into shortened motion (x0.59). Aligning objects
separately, or using geometry instead of estimated depth, restores the benefit. Position error does not predict it.

## Method (as implemented)
1. ManiSkill3, Franka, PushCube-v1 (main) and PickCube-v1; pd_ee_delta_pos; 25 robot demos (ids 0-499) + 100-300
   action-free demos (ids 600-899). Policy `exp/train_policy.py`: MLP trunk + action head + trajectory head,
   14 state inputs, 1000 steps, 100 test episodes, 16 seeds. Only the trajectory-head labels change between runs.
2. Labels from video: `render_videos.py` (3 cameras) -> `run_spatracker.py` (SpatialTrackerV2; modes rgbd, rgb,
   x<model>) -> `build_labels.py` (`--fix` chooses the alignment: none = one similarity on frame 0, zscale, gapsim,
   objz, objk, plane, pnp, pnpall, planepnp, flat, arm, simall) -> `train_policy.py --cond recon`.
3. Diagnosis: `diagnose_labels.py` (travel, error), `diagnose_depth.py` (mechanism on cached tracks),
   `run_depth.py` + `diagnose_depthmaps.py` (depth models vs true depth). Synthetic errors via `corrupt()`.

## Compute (Kempner)
- NEVER run training/inference on the login node. `sbatch exp/<name>.sbatch`; CPU-only scripts via `exp/cpu_python.sbatch`.
- Partition kempner_h100 (ManiSkill needs Vulkan), account kempner_undergrads (4 GPUs at once, shared with the
  user's other projects). Submit batches held and run `tools/release_held.sh "<job names in priority order>"`.
- Envs (lab storage): `ms-dp` (policy, ManiSkill, cv2), `spatrack2` (tracker, torch 2.4.1; `source exp/spatracker_env.sh`),
  `depthx` (Hugging Face depth models, torch >= 2.6; `DEPTH_ENV=depthx sbatch exp/run_depth.sbatch`).
- Cluster paths: code `~/cs2823-project`, demos `~/.maniskill`, data `data/{recon_train,pick_train}` + `*_tracks`,
  `data/depth_cache`, labels `data/labels/{recon,pick}_<name>.npz`. Every run writes `results/<run_id>/{config.yaml,metrics.json}`.

## Remote workflow
- Local repo is the source of truth; edit code only locally; commit locally after each working step.
- Cluster = SSH host `kempner`; the user opens the connection. Never log in. Always `ssh -o BatchMode=yes kempner '...'`;
  if it fails, stop and ask the user to reconnect.
- Push code: `rsync -av -e "ssh -o BatchMode=yes" --exclude '.git' --exclude 'paper/' --exclude 'results/' --exclude 'data/' --exclude 'logs/' --exclude 'third_party/' --exclude '.venv/' --exclude '.build/' ./ kempner:~/cs2823-project/`
- Pull results: `rsync -av -e "ssh -o BatchMode=yes" kempner:~/cs2823-project/results/ ./results/`
- Never `rsync --delete`. Anything over a minute runs under SLURM.

## Local setup and paper
- `.venv` (uv: numpy, matplotlib, pyyaml): `.venv/bin/python make_paper_assets.py` turns results/ into
  `paper/tables/*.tex` and `paper/figs/*.pdf`. Never hand-type numbers into the paper; prose uses macros from `numbers.tex`.
- `paper/` is a SEPARATE git repo (remote = Overleaf). `cd paper && git pull && git add -A && git commit && git push`.
  Local compile check: `cd paper && tectonic -X compile main.tex --outdir ../.build` (fallback font, wider than Overleaf's).
- `notes/`: `sources.md` (one line per source), `roadmap.md` (next steps), `real_photo_protocol.md`, `poster_explainer.md`.

## Current results (PushCube, N=25, 16 seeds, success_once)
| condition | value | note |
|---|---|---|
| robot only / true labels (300, 100) / shuffled | 0.51 / 0.78, 0.78 / 0.55 | N=5: 0.18->0.34; N=10: 0.33->0.54 |
| noise 0.5-8 cm / 16-100 cm; scale, offset errors | 0.78-0.83 / 0.56-0.63; 0.76-0.82 | random and constant errors tolerated |
| reconstructed: true depth / RGB-only standard alignment | 0.82 / 0.58 | RGB: object err 2.2 cm, travel 0.55 |
| swap test: true rot / tcp / object pos | 0.62 / 0.66 / 0.74 | object position decides |
| dose, object travel x0.3 .. x1.5 | 0.52 0.57 0.65 0.71 0.76 0.78 0.77 0.84 | both scaled x0.55: 0.58 |
| RGB tracks, other alignments: zscale / gapsim / objz / objk / plane / pnpall / planepnp | 0.69 / 0.71 / 0.69 / 0.76 / 0.78 / 0.72 / 0.77 | zscale: object off 17 cm, travel 1.13 |
| mechanism (98 videos) | gap true 17 cm, reconstructed 31 cm; similarity scale 0.61, rot 25 deg; focal x1.14 | gapsim travel 0.99 |
| depth models, gripper vs table (low / raised) | front -15 / -19 cm; DAv2 -3 / +11; Depth Pro +1 / +15 | object within 4 cm for all |
| PickCube: robot / true labels / from video: true depth, RGB standard, per object, zscale | 0.47 / 0.67 / 0.60, 0.38, 0.46, 0.30 | same depth-gap error (13 cm); repairs remove the harm, no gain; 8 cm noise 0.19 |
| side results (appendix) | design C 0.75; 2D tracks 0.63; 2D boxes 0.42; pseudo-actions 0.56-0.72; 3000 steps: same gains | |

## Next TODOs
1. Paper is at the course limit (2026-12-11): main text 4 pages in two-column format, appendix and references not counted.
   Keep it there. New material goes in the appendix. Prose style: short, plain, no semicolons, American spelling.
2. Real footage: `notes/real_photo_protocol.md` (photos by the user; `exp/real_photos.py` and `run_depth.py --images` are ready, annotations by hand).
   Main repo is on GitHub (`git push origin main` works from this machine since 2026-12-10).
3. See `notes/roadmap.md`: DROID, more depth/4D models, SAM 2 masks, image policy, removing first-frame-layout assumption.

## Compute rules (no wasted GPU)
- Do NOT submit exp/baseline_realonly.sbatch (stock Diffusion Policy template, not the paper's model).
- Every new job type: one short smoke run before any batch. Cache extraction outputs; never re-run reconstruction for a new policy condition.
- No per-condition hyperparameter tuning. Fixed eval seeds. Only cancel your own job IDs.
