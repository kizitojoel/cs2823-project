# CLAUDE.md — project context (keep under ~60 lines; update at end of every session)

## Question
Can we recover accurate 3D robot trajectories from ordinary (monocular, uncalibrated) video,
and does adding recovered trajectories to a training set improve downstream robot learning?

## Hypothesis
TODO: one falsifiable sentence (e.g. "Policies trained on real + recovered data beat real-only at equal real-data budget").

## Method (5 lines max)
1. TODO
2. TODO
3. TODO

## Data / baselines / metrics
- Datasets: TODO (path on cluster: TODO)
- Baselines: TODO
- Metrics: TODO (e.g. trajectory ATE/RPE in meters; downstream success rate)

## Compute (Kempner)
- NEVER run training/inference on the login node. Submit with `sbatch exp/<name>.sbatch`.
- Partition: TODO   Account: TODO   Env: `conda activate TODO`
- Data root: TODO   Scratch: TODO
- Every run writes `results/<run_id>/{config.yaml,metrics.json}`; run_id = `<exp>_<YYYYMMDD-HHMM>`.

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
1. TODO
2. TODO
3. TODO
