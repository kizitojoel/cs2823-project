"""Where do monocular depth maps put the gripper and the cube?  Compares cached depth (exp/run_depth.py) with true depth.

Monocular depth is only defined up to a scale, so every comparison fixes the scale on one region and asks where another
region lands.  Per video and model, on every 4th frame:
  r_X            = median(true depth / estimated depth) on region X  (cube, gripper hand+fingers, table near the cube, all pixels)
  hand_vs_cube   = estimated gripper depth under the CUBE's scale, minus the true gripper depth (cm): the error in their gap
  cube_vs_table  = estimated cube depth under the TABLE's scale, minus the truth (cm)
  hand_vs_table  = estimated gripper depth under the table's scale, minus the truth (cm)
  *_global       = the same under one scale for the whole image (the usual "median scaling")
  *_affine       = residual after the best scale AND shift for the whole image
  response       = slope of an object's estimated depth on its true depth over the video (1 = depth change fully registered)
  focal_ratio    = estimated / true focal length, for models that estimate one

  sbatch exp/cpu_python.sbatch exp/diagnose_depthmaps.py --stamp <stamp> --views results/labels-rgb_<stamp>/metrics.json
Writes results/diagnose-depthmaps_<stamp>/{config.yaml,metrics.json}.
"""
import argparse
import json
import os
import time

import numpy as np
import yaml

HAND = ("panda_hand", "panda_leftfinger", "panda_rightfinger", "panda_leftfinger_pad", "panda_rightfinger_pad")


def erode(m, k=2):
    for _ in range(k):
        e = m.copy(); e[1:] &= m[:-1]; e[:-1] &= m[1:]; e[:, 1:] &= m[:, :-1]; e[:, :-1] &= m[:, 1:]; m = e
    return m


def resize_nn(d, H, W):
    h, w = d.shape[-2:]
    return d[..., np.minimum(((np.arange(H) + 0.5) * h / H).astype(int), h - 1)[:, None], np.minimum(((np.arange(W) + 0.5) * w / W).astype(int), w - 1)[None]]


def med(x):
    x = np.asarray([a for a in x if a is not None and np.isfinite(a)], float)
    return dict(n=0) if len(x) == 0 else dict(n=int(len(x)), p25=float(np.percentile(x, 25)), p50=float(np.median(x)), p75=float(np.percentile(x, 75)))


def slope(x, y):
    x = x - x.mean()
    return float(x @ (y - y.mean()) / max(x @ x, 1e-12))


def one_video(ep_dir, cam, cache, model, step):
    z = np.load(cache); est_all = z["depth"].astype(np.float64)
    if "focal_px" in z.files:   # Depth Pro scales depth by its per-frame focal estimate: use one focal per video
        est_all *= (np.median(z["focal_px"]) / z["focal_px"])[:, None, None]
    d = np.load(f"{ep_dir}/{cam}/depth.npz"); true_all, seg_all = d["depth_m"].astype(np.float64), d["seg"]
    ids = {n: int(k) for k, n in json.load(open(f"{ep_dir}/meta.json"))["segmentation_ids"].items()}
    K = np.array(json.load(open(f"{ep_dir}/{cam}/camera.json"))["K"]); st = np.load(f"{ep_dir}/states.npz")
    T, H, W = true_all.shape; frames = sorted(set(list(range(0, T, step)) + [T - 1])); rows = []
    for t in frames:
        true, seg = true_all[t], seg_all[t]; est = resize_nn(est_all[t], H, W)
        ok = (true > 0) & np.isfinite(est) & (est > 1e-6)
        cube = erode(seg == ids["cube"]) & ok; hand = erode(np.isin(seg, [ids[n] for n in HAND])) & ok
        if cube.sum() < 30 or hand.sum() < 30:
            continue
        v, u = np.nonzero(cube); cv, cu = int(v.mean()), int(u.mean()); near = np.zeros_like(ok); near[max(cv - 60, 0):cv + 60, max(cu - 60, 0):cu + 60] = True
        table = erode(seg == ids["table-workspace"], 4) & near & ok
        if table.sum() < 100:
            continue
        r = {k: float(np.median(true[m] / est[m])) for k, m in (("cube", cube), ("hand", hand), ("table", table), ("all", ok))}
        zt = {k: float(np.median(true[m])) for k, m in (("cube", cube), ("hand", hand))}
        ze = {k: float(np.median(est[m])) for k, m in (("cube", cube), ("hand", hand))}
        A = np.stack([est[ok], np.ones(ok.sum())], 1); a, b = np.linalg.lstsq(A, true[ok], rcond=None)[0]     # best scale and shift, whole image
        rows.append(dict(t=t, z_cube=zt["cube"], z_hand=zt["hand"], e_cube=ze["cube"], e_hand=ze["hand"], r_cube=r["cube"], r_hand=r["hand"],
                         hand_vs_cube=100 * (ze["hand"] * r["cube"] - zt["hand"]), cube_vs_table=100 * (ze["cube"] * r["table"] - zt["cube"]),
                         hand_vs_table=100 * (ze["hand"] * r["table"] - zt["hand"]), cube_global=100 * (ze["cube"] * r["all"] - zt["cube"]),
                         hand_global=100 * (ze["hand"] * r["all"] - zt["hand"]), cube_affine=100 * (a * ze["cube"] + b - zt["cube"]),
                         hand_affine=100 * (a * ze["hand"] + b - zt["hand"]), gap_true=100 * (zt["hand"] - zt["cube"]),
                         tcp_height_cm=100 * float(st["tcp_pose_world"][t, 2]),
                         tcp_cube_cm=100 * float(np.linalg.norm(st["tcp_pose_world"][t, :3] - st["cube_pose_world"][t, :3]))))
    if len(rows) < 3:
        return None
    col = lambda k: np.array([r[k] for r in rows]); out = dict(n_frames=len(rows), first={k: v for k, v in rows[0].items()})
    for k in ("hand_vs_cube", "cube_vs_table", "hand_vs_table", "cube_global", "hand_global", "cube_affine", "hand_affine", "gap_true"):
        out[k] = float(np.median(col(k))); out[k + "_first"] = rows[0][k]; out[k + "_last"] = rows[-1][k]
    for o in ("cube", "hand"):   # depth response over time, relative to the object's own frame-0 scale
        zt, ze = col(f"z_{o}"), col(f"e_{o}") * rows[0][f"r_{o}"]
        out[f"response_{o}"] = slope(zt, ze) if np.ptp(zt) > 0.02 else None
    out["scale_drift_cube"] = float(rows[-1]["r_cube"] / rows[0]["r_cube"])
    if "focal_px" in z.files:
        out["focal_ratio"] = float(np.median(z["focal_px"]) / K[0, 0])
    if "intrs" in z.files:
        out["focal_ratio"] = float(z["intrs"][0][0, 0] / (K[0, 0] * z["input_hw"][1] / W))
    out["frames"] = [dict(t=r["t"], hand_vs_table=r["hand_vs_table"], hand_vs_cube=r["hand_vs_cube"], tcp_height_cm=r["tcp_height_cm"], tcp_cube_cm=r["tcp_cube_cm"]) for r in rows]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/recon_train"); ap.add_argument("--cache", default="data/depth_cache")
    ap.add_argument("--views", required=True, help="labels metrics.json with each demo's selected camera")
    ap.add_argument("--models", default="front,dav2,dpro"); ap.add_argument("--step", type=int, default=4)
    ap.add_argument("--results", default="results"); ap.add_argument("--stamp", default=time.strftime("%Y%m%d-%H%M"))
    args = ap.parse_args()
    run_id = f"diagnose-depthmaps_{args.stamp}"; out_dir = os.path.join(args.results, run_id); os.makedirs(out_dir, exist_ok=True)
    chosen = {int(k): v["camera"] for k, v in json.load(open(args.views))["per_demo"].items()}
    metrics = dict(method="depth-map diagnosis", models={})
    keys = ("gap_true", "hand_vs_cube", "hand_vs_cube_first", "hand_vs_cube_last", "cube_vs_table", "hand_vs_table", "hand_vs_table_first", "hand_vs_table_last",
            "cube_global", "hand_global", "cube_affine", "hand_affine", "response_cube", "response_hand", "scale_drift_cube", "focal_ratio")
    for model in args.models.split(","):
        rows = {}
        for eid, cam in sorted(chosen.items()):
            f = f"{args.cache}/{model}/ep_{eid:03d}/{cam}.npz"
            if os.path.exists(f):
                r = one_video(f"{args.data}/ep_{eid:03d}", cam, f, model, args.step)
                if r is not None:
                    rows[eid] = r
        if not rows:
            print(f"== {model}: no cached depth", flush=True); continue
        R = list(rows.values()); S = {k: med([r.get(k) for r in R]) for k in keys}
        S["abs_hand_vs_cube"] = med([abs(r["hand_vs_cube"]) for r in R]); S["abs_hand_vs_table"] = med([abs(r["hand_vs_table"]) for r in R])
        S["abs_cube_vs_table"] = med([abs(r["cube_vs_table"]) for r in R])
        fr = [f for r in R for f in r["frames"]]; h = np.array([f["tcp_height_cm"] for f in fr]); e = np.array([f["hand_vs_table"] for f in fr])
        S["hand_err_per_cm_height"] = slope(h, e); S["corr_hand_err_height"] = float(np.corrcoef(h, e)[0, 1])
        lo, hi = h < np.percentile(h, 25), h > np.percentile(h, 75)
        S["hand_vs_table_low"] = float(np.median(e[lo])); S["hand_vs_table_high"] = float(np.median(e[hi]))
        S["height_low_cm"] = float(np.median(h[lo])); S["height_high_cm"] = float(np.median(h[hi]))
        metrics["models"][model] = dict(n_videos=len(R), summary=S, per_video=rows)
        print(f"\n== {model}: {len(R)} videos", flush=True)
        for k in keys + ("abs_hand_vs_cube", "abs_hand_vs_table", "abs_cube_vs_table"):
            if S[k].get("n"):
                print(f"  {k:22s} median {S[k]['p50']:8.2f}   IQR {S[k]['p25']:8.2f} .. {S[k]['p75']:8.2f}   (n={S[k]['n']})")
        print(f"  gripper error under the table's scale: {S['hand_vs_table_low']:+.1f} cm when the gripper is low ({S['height_low_cm']:.0f} cm above the table), "
              f"{S['hand_vs_table_high']:+.1f} cm when high ({S['height_high_cm']:.0f} cm); corr with height {S['corr_hand_err_height']:+.2f}")
    yaml.safe_dump(dict(vars(args), run_id=run_id, slurm_job=os.environ.get("SLURM_JOB_ID")), open(f"{out_dir}/config.yaml", "w"))
    json.dump(metrics, open(f"{out_dir}/metrics.json", "w"), indent=1)
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
