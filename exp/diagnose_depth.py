"""Why does RGB-only reconstruction shorten object motion?  Mechanism analysis on cached tracks. Numpy only, no training.

For every tracked video the true 3D position of each tracked point is known in every frame (the point is rigidly attached
to the cube or to the gripper hand, whose poses are stored). Against that truth we measure, in the TRUE camera frame:

  1. anisotropy : the object's first-to-last displacement split into a line-of-sight part and an image-plane part,
                  and the gain (reconstructed / true) of each;
  2. responses  : per point, the slope of estimated depth on true depth over time (relative to the frame-0 ratio), and
                  the slope of estimated normalised image coordinates on the true ones (a focal-length check);
  3. counterfactual lifts of the SAME tracks, to see where the error enters:
       sim0         the pipeline's RGB-only labels: tracker points + one similarity transform fitted on frame 0
       zscale       tracker points with one depth scale per video (median true/estimated depth on frame 0)
       zscale_trueK estimated depth (same scale) but true intrinsics and the tracker's 2D tracks
       truedepth    true depth sampled at the tracked pixel + true intrinsics (tests the 2D tracks alone)
  4. camera     : estimated focal length against the true one; drift of the estimated camera.

  sbatch exp/cpu_python.sbatch exp/diagnose_depth.py --stamp <stamp> --sets train=data/recon_train:data/recon_train_tracks test=data/recon_check:data/recon_check_tracks
Writes results/diagnose-depth_<stamp>/{config.yaml,metrics.json}.
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import yaml

from build_labels import fit, load_view, quat_to_R

MIN_PTS = 6


def med(x):
    x = np.asarray([a for a in x if a is not None and np.isfinite(a)], float)
    if len(x) == 0:
        return dict(n=0)
    return dict(n=int(len(x)), p25=float(np.percentile(x, 25)), p50=float(np.median(x)), p75=float(np.percentile(x, 75)), mean=float(x.mean()))


def slope(x, y):
    """Least-squares slope of y on x (with intercept)."""
    x = x - x.mean()
    return float(x @ (y - y.mean()) / max(x @ x, 1e-12))


def one_video(ep_dir, cam, tracks_dir, mode):
    v = load_view(tracks_dir, mode); raw = np.load(f"{tracks_dir}/{mode}.npz")
    cj = json.load(open(f"{ep_dir}/{cam}/camera.json")); K = np.array(cj["K"]); E = np.array(cj["cam_from_world_cv"]); Einv = np.array(cj["world_from_cam_cv"])
    st = np.load(f"{ep_dir}/states.npz"); poses = {0: st["cube_pose_world"].astype(np.float64), 1: st["tcp_pose_world"].astype(np.float64)}
    d = np.load(f"{ep_dir}/{cam}/depth.npz"); depth, seg = d["depth_m"].astype(np.float64), d["seg"]
    ids = {n: int(k) for k, n in json.load(open(f"{ep_dir}/meta.json"))["segmentation_ids"].items()}; seg_id = {0: ids["cube"], 1: ids["panda_hand"]}
    P, vis, uv, obj = v["P"], v["vis"], v["uv"], v["obj"]; T, N = P.shape[:2]; H, W = depth.shape[1:]
    Kinv = np.linalg.inv(K); u0, w0 = v["q"][:, 0], v["q"][:, 1]
    pc0 = (Kinv @ np.stack([u0, w0, np.ones_like(u0)])).T * depth[0][w0, u0][:, None]          # true camera-frame points on frame 0
    pw0 = pc0 @ Einv[:3, :3].T + Einv[:3, 3]
    ptrue = np.zeros((T, N, 3))                                                                  # true camera-frame position of every point, every frame
    for o, pose in poses.items():
        sel = obj == o; loc = (pw0[sel] - pose[0, :3]) @ quat_to_R(pose[0, 3:])
        for t in range(T):
            ptrue[t, sel] = (loc @ quat_to_R(pose[t, 3:]).T + pose[t, :3]) @ E[:3, :3].T + E[:3, 3]
    out = dict(n_frames=T, distance_m=float(np.linalg.norm(ptrue[0, obj == 0].mean(0))), cube_px=float(np.sqrt((seg[0] == seg_id[0]).sum())))
    rays = np.concatenate([uv, np.ones((T, N, 1))], -1) @ Kinv.T                                 # (T,N,3), z = 1, true intrinsics at the tracked pixel
    ui, wi = np.clip(np.rint(uv[..., 0]).astype(int), 0, W - 1), np.clip(np.rint(uv[..., 1]).astype(int), 0, H - 1)
    tt = np.arange(T)[:, None]; d_at = depth[tt, wi, ui]; on_obj = seg[tt, wi, ui] == np.array([seg_id[o] for o in obj])[None]
    variants, ok = {}, {}
    if mode == "rgbd":
        variants["raw"] = P
    else:
        s_sim, R_sim, t_sim = fit(P[0], pc0, with_scale=True); s_z = float(np.median(pc0[:, 2] / P[0, :, 2]))
        variants.update(sim0=s_sim * P @ R_sim.T + t_sim, zscale=s_z * P, zscale_trueK=rays * (s_z * P[..., 2:3]))
        objz, objk = np.zeros_like(P), np.zeros_like(P); r_obj = {}     # every object with its own depth scale (frame 0)
        for o in (0, 1):
            sel = obj == o; r_obj[o] = float(np.median(pc0[sel, 2] / P[0, sel, 2]))
            objz[:, sel] = r_obj[o] * P[:, sel]; objz[:, sel] += pc0[sel].mean(0) - objz[0, sel].mean(0)
            objk[:, sel] = rays[:, sel] * (r_obj[o] * P[:, sel, 2:3])
        variants.update(objz=objz, objk=objk)
        z_c, z_g = float(pc0[obj == 0, 2].mean()), float(pc0[obj == 1, 2].mean())
        # relative depth of gripper and cube: true gap against the gap the reconstruction implies under the cube's scale
        out.update(depth_ratio_cube=r_obj[0], depth_ratio_grip=r_obj[1], rel_depth_ratio=r_obj[1] / r_obj[0],
                   gap_true_cm=100 * (z_g - z_c), gap_est_cm=100 * (z_g * r_obj[0] / r_obj[1] - z_c),
                   gap_err_cm=100 * z_g * (r_obj[0] / r_obj[1] - 1))
        f_in = float(raw["front_intrs"][0][0, 0]) if "front_intrs" in raw.files else np.nan; sx = float(raw["input_hw"][1]) / float(raw["orig_hw"][1])
        cam_shift = np.linalg.norm(raw["c2w_traj"][:, :3, 3] - raw["c2w_traj"][:1, :3, 3], axis=1).max() * s_z
        out.update(scale_sim=float(s_sim), scale_depth=s_z, scale_ratio=float(s_sim / s_z),
                   sim_rot_deg=float(np.degrees(np.arccos(np.clip((np.trace(R_sim) - 1) / 2, -1, 1)))),
                   focal_ratio_front=f_in / (K[0, 0] * sx), focal_ratio_out=float(raw["intrinsics"][0][0, 0]) / (K[0, 0] * sx), est_camera_shift_cm=100 * float(cam_shift))
    variants["truedepth"] = rays * d_at[..., None]; ok["truedepth"] = on_obj & (d_at > 0)
    for o, name in ((0, "cube"), (1, "grip")):
        sel = obj == o; r = {}; vs = vis[:, sel]
        r["visible_frac"] = float(vs.mean())
        good = np.nonzero(vs.sum(1) >= MIN_PTS)[0]
        if len(good) < 2 or not vs[0].any():
            out[name] = r; continue
        last = int(good[-1]); m = vs[last] & vs[0]
        pt = ptrue[:, sel]; dt = (pt[last, m] - pt[0, m]).mean(0); ray = pt[0, m].mean(0); ray /= np.linalg.norm(ray)
        dt_ray = float(dt @ ray); dt_lat = dt - dt_ray * ray; lat_n = float(np.linalg.norm(dt_lat)); e_lat = dt_lat / max(lat_n, 1e-9)
        r.update(true_cm=100 * float(np.linalg.norm(dt)), true_ray_cm=100 * dt_ray, true_lat_cm=100 * lat_n, last=last,
                 cos_ray=abs(dt_ray) / max(float(np.linalg.norm(dt)), 1e-9))
        for vn, X in variants.items():
            x = X[:, sel]; mm = m & ok[vn][last, sel] & ok[vn][0, sel] if vn in ok else m
            if mm.sum() < MIN_PTS:
                continue
            dl = (x[last, mm] - x[0, mm]).mean(0); dtt = (pt[last, mm] - pt[0, mm]).mean(0)
            r[vn] = dict(along=float(dl @ dtt / (dtt @ dtt)), ray_gain=float(dl @ ray / dt_ray) if abs(dt_ray) > 0.02 else None,
                         lat_gain=float(dl @ e_lat / lat_n) if lat_n > 0.02 else None,
                         err0_cm=100 * float(np.linalg.norm(x[0, mm].mean(0) - pt[0, mm].mean(0))),
                         err_last_cm=100 * float(np.linalg.norm(x[last, mm].mean(0) - pt[last, mm].mean(0))))
        if mode != "rgbd":   # per-point responses of the raw tracker output (camera frame, arbitrary scale)
            zg, xg = [], []
            for i in np.nonzero(sel)[0]:
                f = vis[:, i]
                if f.sum() < 10 or not f[0]:
                    continue
                zt, ze = ptrue[f, i, 2], P[f, i, 2]
                if np.ptp(zt) > 0.02:
                    zg.append(slope(zt, ze) / (P[0, i, 2] / ptrue[0, i, 2]))                    # 1 = depth change fully registered
                for a in (0, 1):
                    nt, ne = ptrue[f, i, a] / ptrue[f, i, 2], P[f, i, a] / P[f, i, 2]
                    if np.ptp(nt) > 0.02:
                        xg.append(slope(nt, ne))                                                 # = true focal / estimated focal
            r["depth_response"] = float(np.median(zg)) if zg else None; r["image_response"] = float(np.median(xg)) if xg else None
        out[name] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", required=True, help="name=data_dir:tracks_dir")
    ap.add_argument("--modes", default="rgb,rgbd"); ap.add_argument("--views", default=None, help="labels metrics.json: also summarise its selected views")
    ap.add_argument("--results", default="results"); ap.add_argument("--stamp", default=time.strftime("%Y%m%d-%H%M"))
    args = ap.parse_args()
    run_id = f"diagnose-depth_{args.stamp}"; out_dir = os.path.join(args.results, run_id); os.makedirs(out_dir, exist_ok=True)
    chosen = {int(k): v["camera"] for k, v in json.load(open(args.views))["per_demo"].items()} if args.views else {}
    metrics = dict(method="depth mechanism diagnosis", sets={})
    for spec in args.sets:
        name, dirs = spec.split("="); data, tracks = dirs.split(":")
        for mode in args.modes.split(","):
            rows = {}
            for f in sorted(glob.glob(f"{tracks}/*/*/{mode}.npz")):
                ep, cam = f.split("/")[-3:-1]
                try:
                    rows[f"{ep}/{cam}"] = dict(one_video(f"{data}/{ep}", cam, f"{tracks}/{ep}/{cam}", mode), ep=ep, cam=cam,
                                               eid=json.load(open(f"{data}/{ep}/meta.json"))["episode_id"])
                except Exception as e:   # a video with too few matched tracks
                    print(f"  skipped {ep}/{cam} [{mode}]: {e!r}", flush=True)
            subsets = {"all": list(rows.values())}
            if chosen:
                subsets["selected"] = [r for r in rows.values() if chosen.get(r["eid"]) == r["cam"]]
            summary = {}
            for sub, R in subsets.items():
                S = {}
                for o in ("cube", "grip"):
                    Ro = [r[o] for r in R if r.get(o, {}).get("true_cm", 0) > 3 and r[o]["visible_frac"] >= 0.9]
                    S[o] = dict(n=len(Ro), true_cm=med([r["true_cm"] for r in Ro]), cos_ray=med([r["cos_ray"] for r in Ro]),
                                depth_response=med([r.get("depth_response") for r in Ro]), image_response=med([r.get("image_response") for r in Ro]))
                    for vn in ("raw", "sim0", "zscale", "zscale_trueK", "objz", "objk", "truedepth"):
                        V = [r[vn] for r in Ro if vn in r]
                        if V:
                            S[o][vn] = {k: med([x[k] for x in V]) for k in ("along", "ray_gain", "lat_gain", "err0_cm", "err_last_cm")}
                    # is the shrink tied to pushing along the line of sight?  correlation of travel gain with |cos(push, ray)|
                    pairs = [(r["cos_ray"], r["sim0"]["along"]) for r in Ro if "sim0" in r]
                    if len(pairs) > 5:
                        S[o]["corr_along_vs_cos_ray"] = float(np.corrcoef(np.array(pairs).T)[0, 1])
                for k in ("scale_sim", "scale_depth", "scale_ratio", "sim_rot_deg", "focal_ratio_front", "focal_ratio_out", "est_camera_shift_cm", "cube_px", "distance_m",
                          "rel_depth_ratio", "gap_true_cm", "gap_est_cm", "gap_err_cm"):
                    S[k] = med([r.get(k) for r in R])
                summary[sub] = S
                print(f"\n== {name} [{mode}] {sub}: {len(R)} videos", flush=True)
                S["abs_gap_err_cm"] = med([abs(r["gap_err_cm"]) for r in R if "gap_err_cm" in r])
                for k in ("scale_ratio", "sim_rot_deg", "focal_ratio_front", "focal_ratio_out", "est_camera_shift_cm", "cube_px", "distance_m",
                          "rel_depth_ratio", "gap_true_cm", "gap_est_cm", "gap_err_cm", "abs_gap_err_cm"):
                    if S[k].get("n"):
                        print(f"  {k:22s} median {S[k]['p50']:7.3f}  IQR {S[k]['p25']:7.3f} .. {S[k]['p75']:7.3f}")
                for o in ("cube", "grip"):
                    So = S[o]
                    if not So["n"]:
                        continue
                    print(f"  {o}: n={So['n']}  true travel {So['true_cm']['p50']:.1f} cm, |cos(push, line of sight)| {So['cos_ray']['p50']:.2f}"
                          + (f", depth response {So['depth_response']['p50']:.2f} ({So['depth_response']['p25']:.2f}..{So['depth_response']['p75']:.2f}),"
                             f" image response {So['image_response']['p50']:.2f}" if So["depth_response"].get("n") else "")
                          + (f", corr(travel gain, cos) {So['corr_along_vs_cos_ray']:+.2f}" if "corr_along_vs_cos_ray" in So else ""))
                    for vn in ("raw", "sim0", "zscale", "zscale_trueK", "objz", "objk", "truedepth"):
                        if vn in So:
                            a = So[vn]; g = lambda k: f"{a[k]['p50']:.2f} ({a[k]['p25']:.2f}..{a[k]['p75']:.2f})" if a[k].get("n") else "   --"
                            print(f"    {vn:13s} travel {g('along')}  line-of-sight {g('ray_gain')}  sideways {g('lat_gain')}  err first {g('err0_cm')} last {g('err_last_cm')} cm")
            metrics["sets"][f"{name}/{mode}"] = dict(data=data, tracks=tracks, n_videos=len(rows), summary=summary, per_video=rows)
    yaml.safe_dump(dict(vars(args), run_id=run_id, slurm_job=os.environ.get("SLURM_JOB_ID")), open(f"{out_dir}/config.yaml", "w"))
    json.dump(metrics, open(f"{out_dir}/metrics.json", "w"), indent=1)
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
