"""Score cached SpatialTrackerV2 tracks against simulator ground truth. Numpy only; runs anywhere.

    python exp/eval_tracks.py --ep ep_000 --cam cam_0

Everything is compared in the camera frame (OpenCV axes), in centimetres.
Ground-truth track of a query point: lift its frame-0 pixel with true depth, attach it rigidly to its
object (cube pose, or TCP pose for the gripper hand), move it with the object's true pose.
Reported per object:
  point error   : distance between predicted and true 3D point, over frames where the point is truly visible
  pose error    : rigid fit (Kabsch) of the object's points -> position error of the object origin, rotation error
  2D error      : pixel distance between predicted and true projection (original image pixels)
For RGB-only tracks the scale is unknown, so numbers are given raw and after ONE global scale factor
chosen with ground truth (median depth ratio on frame 0). That is a best case, not the project's scale method.
"""
import argparse
import json
import os

import numpy as np


def quat_to_R(q):  # (w, x, y, z)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def kabsch(A, B):
    """Rigid (R, t) minimising |R A + t - B| for (N,3) point sets."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def rot_deg(Ra, Rb):
    return np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))


def evaluate(tr, obj_pose_w, obj_id, cam, depth, seg, label):
    K = np.array(cam["K"]); E = np.array(cam["cam_from_world_cv"]); Einv = np.array(cam["world_from_cam_cv"])
    # The tracker does not return tracks in query order: it drops some queries and repeats others.
    # Every returned track starts on a query pixel, so match each track to its nearest query on frame 0.
    dist = np.linalg.norm(tr["track2d"][0, :, None, :2] - tr["queries_xy_input"][None], axis=-1)
    nearest = dist.argmin(1)
    assert dist.min(1).max() < 1.5, f"a track does not start on any query pixel ({dist.min(1).max():.1f} px)"
    sel = tr["labels"][nearest] == label
    q = tr["queries_xy_orig"][nearest[sel]]; T = len(obj_pose_w)
    u0, v0 = q[:, 0].astype(int), q[:, 1].astype(int)
    # true 3D of each query on frame 0 -> object-local coordinates
    p_cam0 = (np.linalg.inv(K) @ np.stack([u0, v0, np.ones_like(u0)])).T * depth[0, v0, u0][:, None]
    p_w0 = p_cam0 @ Einv[:3, :3].T + Einv[:3, 3]
    R0, t0 = quat_to_R(obj_pose_w[0, 3:]), obj_pose_w[0, :3]
    local = (p_w0 - t0) @ R0                                               # R0^T (p - t0)
    gt = np.zeros((T, len(q), 3)); R_gt = np.zeros((T, 3, 3)); o_gt = np.zeros((T, 3))
    for t in range(T):
        Rw, tw = quat_to_R(obj_pose_w[t, 3:]), obj_pose_w[t, :3]
        gt[t] = (local @ Rw.T + tw) @ E[:3, :3].T + E[:3, 3]
        R_gt[t] = E[:3, :3] @ Rw; o_gt[t] = E[:3, :3] @ tw + E[:3, 3]
    uv_gt = gt @ K.T; uv_gt = uv_gt[..., :2] / uv_gt[..., 2:3]
    H, W = depth.shape[1:]
    ui, vi = np.round(uv_gt[..., 0]).astype(int), np.round(uv_gt[..., 1]).astype(int)
    inb = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    uc, vc = np.clip(ui, 0, W - 1), np.clip(vi, 0, H - 1); tt = np.arange(T)[:, None]
    vis_gt = inb & (seg[tt, vc, uc] == obj_id) & (np.abs(depth[tt, vc, uc] - gt[..., 2]) < 0.01)

    pred = tr["track3d_cam"][:, sel, :3].astype(np.float64)
    sxy = tr["orig_hw"][::-1] / tr["input_hw"][::-1]                        # back to original pixels
    uv_pred = tr["track2d"][:, sel, :2] * sxy
    scale = np.median(gt[0, :, 2] / pred[0, :, 2])                          # GT-chosen global scale (best case)
    # "known length" scale: ratio of true to predicted distances between this object's points on frame 0
    iu = np.triu_indices(len(q), 1)
    dg = np.linalg.norm(gt[0][:, None] - gt[0][None], axis=-1)[iu]; dp = np.linalg.norm(pred[0][:, None] - pred[0][None], axis=-1)[iu]
    size_scale = float(np.median(dg[dg > 0.01] / np.maximum(dp[dg > 0.01], 1e-9)))
    out = {"n_points": int(sel.sum()), "n_distinct_queries": int(len(np.unique(nearest[sel]))), "gt_visible_frac": float(vis_gt.mean()), "scale_gt_over_pred": float(scale),
           "err2d_px_median": float(np.median(np.linalg.norm(uv_pred - uv_gt, axis=-1)[vis_gt]))}
    out["scale_from_object_size"] = size_scale
    for tag, P in (("raw", pred), ("scaled", pred * scale), ("size", pred * size_scale)):
        e = np.linalg.norm(P - gt, axis=-1) * 100
        pos, rot = [], []
        for t in range(T):
            R, tvec = kabsch(local, P[t])                                   # object-local -> camera
            pos.append(np.linalg.norm(tvec - o_gt[t]) * 100); rot.append(rot_deg(R, R_gt[t]))
        pos, rot = np.array(pos), np.array(rot)
        clear = vis_gt.mean(1) > 0.5                                        # frames where most points are visible
        out[tag] = dict(point_err_cm_mean=float(e[vis_gt].mean()), point_err_cm_median=float(np.median(e[vis_gt])),
                        point_err_cm_frame0=float(e[0].mean()),
                        pose_pos_err_cm_mean=float(pos.mean()), pose_pos_err_cm_max=float(pos.max()),
                        pose_pos_err_cm_clear_frames=float(pos[clear].mean()) if clear.any() else None,
                        pose_rot_err_deg_mean=float(rot.mean()), pose_rot_err_deg_max=float(rot.max()),
                        pose_pos_err_cm_per_frame=np.round(pos, 2).tolist())
        # motion only: how far the object origin moved from frame 0, predicted vs true
        out[tag]["displacement_err_cm_mean"] = float(np.mean(np.abs(
            np.linalg.norm((P - P[0]).mean(1), axis=-1) - np.linalg.norm(o_gt - o_gt[0], axis=-1))) * 100)
    out["true_displacement_cm"] = float(np.linalg.norm(o_gt[-1] - o_gt[0]) * 100)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/recon_check"); ap.add_argument("--tracks", default="data/recon_check_tracks")
    ap.add_argument("--ep", default="all", help="comma-separated episode folders, or 'all' found under --tracks")
    ap.add_argument("--cam", default="cam_0,cam_1,cam_2")
    ap.add_argument("--json", default=None, help="write the full result of a single video here")
    ap.add_argument("--out-dir", default=None, help="write per-video JSON files and a summary metrics.json here")
    args = ap.parse_args()
    eps = sorted(os.listdir(args.tracks)) if args.ep == "all" else args.ep.split(",")
    per_video = {}
    for ep_name in eps:
        for cam_name in args.cam.split(","):
            tdir = f"{args.tracks}/{ep_name}/{cam_name}"
            if not os.path.isdir(tdir):
                continue
            ep, cd = f"{args.data}/{ep_name}", f"{args.data}/{ep_name}/{cam_name}"
            cam = json.load(open(f"{cd}/camera.json")); meta = json.load(open(f"{ep}/meta.json"))
            ids = {v: int(k) for k, v in meta["segmentation_ids"].items()}
            d = np.load(f"{cd}/depth.npz"); st = np.load(f"{ep}/states.npz")
            depth, seg = d["depth_m"].astype(np.float64), d["seg"]
            objs = [("cube", 0, st["cube_pose_world"], ids["cube"]), ("gripper hand", 1, st["tcp_pose_world"], ids["panda_hand"])]
            results = {}
            for mode in ("rgbd", "rgb", "rgb_k"):
                if not os.path.exists(f"{tdir}/{mode}.npz"):
                    continue
                tr = np.load(f"{tdir}/{mode}.npz")
                for name, label, pose, oid in objs:
                    r = evaluate(tr, pose.astype(np.float64), oid, cam, depth, seg, label)
                    results[f"{mode}/{name}"] = r
                    print(f"{ep_name}/{cam_name} {mode:5s} {name:12s} vis {r['gt_visible_frac']:.0%} motion {r['true_displacement_cm']:.1f} cm | "
                          f"pose pos err cm raw {r['raw']['pose_pos_err_cm_mean']:.2f} depth-scaled {r['scaled']['pose_pos_err_cm_mean']:.2f} "
                          f"size-scaled {r['size']['pose_pos_err_cm_mean']:.2f} | rot {r['raw']['pose_rot_err_deg_mean']:.1f} deg | "
                          f"scale depth {r['scale_gt_over_pred']:.3f} size {r['scale_from_object_size']:.3f}", flush=True)
            per_video[f"{ep_name}/{cam_name}"] = results
            if args.out_dir:
                os.makedirs(args.out_dir, exist_ok=True)
                json.dump(results, open(f"{args.out_dir}/{ep_name}_{cam_name}.json", "w"), indent=1)
    if args.json and len(per_video) == 1:
        json.dump(next(iter(per_video.values())), open(args.json, "w"), indent=1)

    # ---- summary over videos: median and mean of the per-video mean errors, split by whether the cube stays visible
    summary = {}
    keys = sorted({k for r in per_video.values() for k in r})
    print("\nSUMMARY (per-video mean pose position error, cm): median / mean over videos [n]")
    for k in keys:
        rows = [r[k] for r in per_video.values() if k in r]
        for subset, sel in (("all", lambda r: True), ("cube visible >=95%", lambda r: r["gt_visible_frac"] >= 0.95),
                            ("cube occluded", lambda r: r["gt_visible_frac"] < 0.95)):
            if "cube" not in k and subset != "all":
                continue
            rr = [r for r in rows if sel(r)]
            if not rr:
                continue
            ent = dict(n=len(rr))
            for tag in ("raw", "scaled", "size"):
                v = np.array([r[tag]["pose_pos_err_cm_mean"] for r in rr]); ent[f"pos_err_cm_{tag}_median"] = float(np.median(v)); ent[f"pos_err_cm_{tag}_mean"] = float(v.mean())
            ent["rot_err_deg_median"] = float(np.median([r["raw"]["pose_rot_err_deg_mean"] for r in rr]))
            ent["scale_depth_mean"] = float(np.mean([r["scale_gt_over_pred"] for r in rr])); ent["scale_depth_sd"] = float(np.std([r["scale_gt_over_pred"] for r in rr]))
            ent["scale_size_mean"] = float(np.mean([r["scale_from_object_size"] for r in rr])); ent["scale_size_sd"] = float(np.std([r["scale_from_object_size"] for r in rr]))
            summary[f"{k} | {subset}"] = ent
            print(f"  {k:20s} {subset:20s} raw {ent['pos_err_cm_raw_median']:.2f}/{ent['pos_err_cm_raw_mean']:.2f}  depth-scaled "
                  f"{ent['pos_err_cm_scaled_median']:.2f}/{ent['pos_err_cm_scaled_mean']:.2f}  size-scaled {ent['pos_err_cm_size_median']:.2f}/"
                  f"{ent['pos_err_cm_size_mean']:.2f}  rot {ent['rot_err_deg_median']:.1f} deg  depth scale {ent['scale_depth_mean']:.2f}+-{ent['scale_depth_sd']:.2f} [{ent['n']}]")
    if args.out_dir:
        json.dump(dict(method="SpatialTrackerV2 recon check", n_videos=len(per_video), summary=summary), open(f"{args.out_dir}/metrics.json", "w"), indent=1)


if __name__ == "__main__":
    main()
