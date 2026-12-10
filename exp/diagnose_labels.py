"""What is wrong with the reconstructed cube positions?  Frame-by-frame comparison of label sets with the true trajectories.

For every demo in a label file (exp/build_labels.py) the cube-position error is split along the true push direction,
sideways and vertically, and the cube's motion (total travel, direction, timing, 8-step displacements = what the
trajectory head is trained to predict) is compared with the truth.  No training; numpy only.

  sbatch exp/cpu_python.sbatch exp/diagnose_labels.py --labels rgb=data/labels/recon_rgb.npz rgbd=data/labels/recon_rgbd.npz
Writes results/diagnose-labels_<stamp>/{config.yaml,metrics.json}.
"""
import argparse
import json
import os
import time

import h5py
import numpy as np
import yaml

H = 8  # prediction horizon of the trajectory head (steps)


def pct(x, qs=(5, 25, 50, 75, 95)):
    x = np.asarray(x, float)
    return {f"p{q}": float(np.percentile(x, q)) for q in qs} | dict(mean=float(x.mean()), sd=float(x.std()))


def onset(along, total, frac=0.1):
    """First frame where the displacement along the push exceeds frac of the true total travel."""
    hit = np.nonzero(along > frac * total)[0]
    return int(hit[0]) if len(hit) else len(along)


def one_demo(c, p, ch, ph, valid, full3d=False):
    """c, p: true cube / gripper-tip positions (T,3); ch, ph: labels; valid: (T,) bool.
    full3d: the object's travel direction is its full 3D displacement (lifting tasks), not the horizontal one."""
    T = len(c); d_true = c[-1] - c[0]; h = np.array([d_true[0], d_true[1], 0.0])
    total = float(np.linalg.norm(d_true if full3d else h)); u = (d_true if full3d else h) / total   # travel direction
    hn = h / max(float(np.linalg.norm(h)), 1e-9)
    s = np.array([-hn[1], hn[0], 0.0]); z = np.array([0, 0, 1.0])   # sideways, up
    last = np.nonzero(valid)[0][-1]
    e = ch - c                                                  # position error per frame
    dh, dt = ch - ch[0], c - c[0]                               # displacement from the first frame: label, true
    out = dict(true_travel_cm=100 * total, n_frames=T, valid_frac=float(valid.mean()))
    v = valid
    out.update(err_cm=100 * float(np.linalg.norm(e[v], axis=1).mean()), err_frame0_cm=100 * float(np.linalg.norm(e[0])),
               err_last_cm=100 * float(np.linalg.norm(e[last])),
               err_along_cm=100 * float((e[v] @ u).mean()), err_side_cm=100 * float((e[v] @ s).mean()), err_up_cm=100 * float((e[v] @ z).mean()),
               abs_along_cm=100 * float(np.abs(e[v] @ u).mean()), abs_side_cm=100 * float(np.abs(e[v] @ s).mean()),
               abs_up_cm=100 * float(np.abs(e[v] @ z).mean()))
    # motion: how far and where the label says the cube went, by the last valid frame
    true_last = float(dt[last] @ u)
    out.update(travel_ratio=float(dh[last] @ u) / true_last if true_last > 0.01 else np.nan,
               travel_ratio_norm=float(np.linalg.norm(dh[last])) / float(np.linalg.norm(dt[last])) if true_last > 0.01 else np.nan,
               side_drift_cm=100 * float((dh[last] - dt[last]) @ s), up_drift_cm=100 * float((dh[last] - dt[last]) @ z),
               direction_err_deg=float(np.degrees(np.arctan2(abs(dh[last] @ s), dh[last] @ u))),
               onset_true=onset(dt @ u, total), onset_label=onset(dh @ u, total))
    # motion before the true push starts (cube should be still): label "phantom" motion
    pre = np.arange(T) < out["onset_true"]
    out["pre_push_motion_cm"] = 100 * float(np.linalg.norm(dh[pre & v], axis=1).max()) if (pre & v).any() else 0.0
    # what the trajectory head predicts: displacement over the next 1..H steps.  Use the H-step one.
    idx = np.minimum(np.arange(T) + H, T - 1); ok = v & v[idx]
    gh, gt = (ch[idx] - ch)[ok], (c[idx] - c)[ok]
    moving = np.linalg.norm(gt, axis=1) > 0.005
    slope = float((gh @ u) @ (gt @ u) / max((gt @ u) @ (gt @ u), 1e-12))   # least-squares gain along the push
    resid = gh - slope * gt
    out.update(step8_true_rms_cm=100 * float(np.sqrt((gt ** 2).sum(1).mean())), step8_err_rms_cm=100 * float(np.sqrt(((gh - gt) ** 2).sum(1).mean())),
               step8_gain=slope, step8_resid_rms_cm=100 * float(np.sqrt((resid ** 2).sum(1).mean())),
               step8_still_rms_cm=100 * float(np.sqrt((gh[~moving] ** 2).sum(1).mean())) if (~moving).any() else 0.0,
               step8_corr=float(np.corrcoef(gh @ u, gt @ u)[0, 1]) if moving.sum() > 3 else np.nan)
    # the policy input "cube relative to gripper tip"
    rel_true, rel_lab = c - p, ch - ph
    out.update(rel_err_cm=100 * float(np.linalg.norm((rel_lab - rel_true)[v], axis=1).mean()),
               rel_err_true_tcp_cm=100 * float(np.linalg.norm((ch - p - rel_true)[v], axis=1).mean()),
               tcp_err_cm=100 * float(np.linalg.norm((ph - p)[v], axis=1).mean()),
               # gap between gripper tip and cube along the push while pushing (true: roughly constant contact distance)
               gap_true_cm=100 * float((rel_true[v & ~pre] @ u).mean()) if (v & ~pre).any() else np.nan,
               gap_label_cm=100 * float((rel_lab[v & ~pre] @ u).mean()) if (v & ~pre).any() else np.nan)
    # error as the push progresses: mean error in 4 quarters of the video
    q = np.minimum((4 * np.arange(T) / T).astype(int), 3)
    out["err_by_quarter_cm"] = [100 * float(np.linalg.norm(e[v & (q == k)], axis=1).mean()) if (v & (q == k)).any() else np.nan for k in range(4)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=["PushCube-v1", "PickCube-v1"], default="PushCube-v1")
    ap.add_argument("--demo", default=None)
    ap.add_argument("--labels", nargs="+", required=True, help="name=path.npz pairs")
    ap.add_argument("--results", default="results"); ap.add_argument("--stamp", default=time.strftime("%Y%m%d-%H%M"))
    args = ap.parse_args()
    args.demo = args.demo or os.path.expanduser(f"~/.maniskill/demos/{args.env}/motionplanning/trajectory.state.pd_ee_delta_pos.physx_cpu.h5")
    cube_sl, tcp_sl = (slice(28, 31), slice(18, 21)) if args.env == "PushCube-v1" else (slice(29, 32), slice(19, 22))   # state layout, see train_policy.py
    run_id = f"diagnose-labels{'' if args.env == 'PushCube-v1' else '-pick'}_{args.stamp}"; out_dir = os.path.join(args.results, run_id); os.makedirs(out_dir, exist_ok=True)
    metrics = dict(method="label diagnosis", horizon=H, sets={})
    scalar = lambda rows, k: np.array([r[k] for r in rows], float)
    with h5py.File(args.demo, "r") as h5:
        for spec in args.labels:
            name, path = spec.split("="); L = np.load(path); rows = {}
            for key in sorted(k for k in L.files if k.startswith("cube_")):
                i = int(key.split("_")[1]); obs = h5[f"traj_{i}/obs"][:].astype(np.float64)
                rows[i] = one_demo(obs[:, cube_sl], obs[:, tcp_sl], L[key][:, :3].astype(np.float64), L[f"tcp_{i}"][:, :3].astype(np.float64),
                                   L[f"valid_{i}"].astype(bool), full3d=args.env != "PushCube-v1")
            R = list(rows.values()); keys = [k for k in R[0] if k != "err_by_quarter_cm"]
            summary = {k: pct(scalar(R, k)[np.isfinite(scalar(R, k))]) for k in keys}
            tr = scalar(R, "travel_ratio"); tr = tr[np.isfinite(tr)]
            summary["travel_ratio_fraction"] = {"below_0.3": float((tr < 0.3).mean()), "0.3_to_0.8": float(((tr >= 0.3) & (tr < 0.8)).mean()),
                                                "0.8_to_1.2": float(((tr >= 0.8) & (tr <= 1.2)).mean()), "above_1.2": float((tr > 1.2).mean())}
            summary["err_by_quarter_cm_median"] = np.nanmedian(np.array([r["err_by_quarter_cm"] for r in R]), 0).tolist()
            summary["onset_lag_frames"] = pct(scalar(R, "onset_label") - scalar(R, "onset_true"))
            metrics["sets"][name] = dict(label_file=path, n_demos=len(R), summary=summary, per_demo=rows)
            print(f"== {name}: {len(R)} demos", flush=True)
            for k in ("err_cm", "err_frame0_cm", "err_last_cm", "abs_along_cm", "abs_side_cm", "abs_up_cm", "err_along_cm", "err_side_cm", "err_up_cm",
                      "travel_ratio", "side_drift_cm", "up_drift_cm", "direction_err_deg", "pre_push_motion_cm", "step8_true_rms_cm", "step8_err_rms_cm",
                      "step8_gain", "step8_resid_rms_cm", "step8_still_rms_cm", "step8_corr", "rel_err_cm", "rel_err_true_tcp_cm", "tcp_err_cm",
                      "gap_true_cm", "gap_label_cm", "onset_lag_frames"):
                s = summary[k]; print(f"  {k:22s} median {s['p50']:7.2f}   p5 {s['p5']:7.2f}  p25 {s['p25']:7.2f}  p75 {s['p75']:7.2f}  p95 {s['p95']:7.2f}   mean {s['mean']:7.2f}")
            print("  travel ratio fractions", summary["travel_ratio_fraction"]); print("  error by quarter (cm)", np.round(summary["err_by_quarter_cm_median"], 2))
    yaml.safe_dump(dict(vars(args), run_id=run_id, slurm_job=os.environ.get("SLURM_JOB_ID")), open(f"{out_dir}/config.yaml", "w"))
    json.dump(metrics, open(f"{out_dir}/metrics.json", "w"), indent=1)
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
