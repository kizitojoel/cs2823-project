"""Turn cached SpatialTrackerV2 tracks into training labels for the policy's trajectory head. Numpy only.

    python exp/build_labels.py --data data/recon_train --tracks data/recon_train_tracks --mode rgbd \
        --out data/labels/recon_rgbd.npz --out-dir results/labels_rgbd_<stamp>

Per demo (one episode folder, up to 3 camera views):
  1. pick the view in which the tracker itself reports the cube visible most often (no ground truth used);
  2. bring the tracked points into the world (robot) frame:
       rgbd : with the true camera pose (a calibrated depth camera);
       rgb  : with one similarity transform (scale + rotation + translation) fitted on FRAME 0 ONLY, between the
              tracked points and their true positions -- i.e. the scene layout is assumed known at the start;
  3. per frame, fit a rigid motion (trimmed Kabsch) to the cube points -> cube pose, and to the gripper-hand
     points -> gripper-tip position. Which point sits where on each object is fixed from frame 0.
  4. frames where fewer than --min-points tracks of either object are visible are marked invalid.
Repairs of the RGB-only labels (--fix, mode rgb):
  plane  : the cube's points are placed by intersecting the camera ray through each 2D track with the horizontal plane
           at that point's known starting height (a calibrated RGB camera and an object that slides on the table;
           no estimated depth is used for the cube). The gripper is unchanged.
  flat   : the cube's height is held at its starting value; everything else as in rgb.
  arm    : the similarity transform is fitted on the gripper points over ALL frames against their true positions
           (known from the robot's own kinematics), instead of on frame 0 only.
  simall : ORACLE. The similarity transform is fitted on all points over all frames against the truth: the best any
           single per-video scale/rotation/translation can do.
Assumptions to state in the write-up: simulator masks choose the query points; frame-0 object poses are known;
goal position and gripper width are taken as known (not reconstructed).

Output npz: tcp_<id> (T,3), cube_<id> (T,7: xyz + quaternion wxyz), valid_<id> (T,), for exp/train_policy.py --cond recon.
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


def R_to_quat(R):  # -> (w, x, y, z), w >= 0
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1) * 2; q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R))); j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = [0, 0, 0, 0]; q[0] = (R[k, j] - R[j, k]) / s; q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s; q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.array(q); return q if q[0] >= 0 else -q


def fit(A, B, with_scale=False):
    """(s, R, t) minimising |s R A + t - B| for (N,3) point sets (Kabsch / Umeyama)."""
    ca, cb = A.mean(0), B.mean(0); Ac, Bc = A - ca, B - cb
    U, S, Vt = np.linalg.svd(Bc.T @ Ac / len(A))
    D = np.diag([1, 1, np.sign(np.linalg.det(U) * np.linalg.det(Vt))])
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / Ac.var(0).sum()) if with_scale else 1.0
    return s, R, cb - s * R @ ca


def trimmed_rigid(local, world, keep=0.8):
    """Rigid fit, then refit on the 80% of points with the smallest residuals (tolerates a few bad tracks)."""
    _, R, t = fit(local, world)
    res = np.linalg.norm(local @ R.T + t - world, axis=1)
    idx = np.argsort(res)[:max(4, int(np.ceil(keep * len(local))))]
    _, R, t = fit(local[idx], world[idx])
    return R, t


def load_view(tracks_dir, mode):
    tr = np.load(f"{tracks_dir}/{mode}.npz")
    dist = np.linalg.norm(tr["track2d"][0, :, None, :2] - tr["queries_xy_input"][None], axis=-1)
    nearest = dist.argmin(1)   # the tracker returns tracks out of query order: match by the starting pixel
    ok = dist.min(1) < 1.5     # occasionally a returned track does not start on any query pixel: drop it
    qi, qo = tr["queries_xy_input"].astype(np.float64), tr["queries_xy_orig"].astype(np.float64)
    ab = [np.polyfit(qi[:, k], qo[:, k], 1) for k in range(2)]   # tracker-input pixels -> original pixels, per axis
    uv = np.stack([ab[k][0] * tr["track2d"][:, ok, k].astype(np.float64) + ab[k][1] for k in range(2)], -1)
    return dict(P=tr["track3d_cam"][:, ok, :3].astype(np.float64), vis=tr["vis"][:, ok, 0] > 0.5, uv=uv,
                obj=tr["labels"][nearest[ok]], q=tr["queries_xy_orig"][nearest[ok]].astype(int), n_dropped=int((~ok).sum()))


def build_demo(ep_dir, tracks_ep, mode, min_points, fix="none"):
    views = {c: load_view(f"{tracks_ep}/{c}", mode) for c in sorted(os.listdir(tracks_ep)) if os.path.exists(f"{tracks_ep}/{c}/{mode}.npz")}
    views = {c: v for c, v in views.items() if min((v["obj"] == 0).sum(), (v["obj"] == 1).sum()) >= 2 * min_points}
    if not views:
        return None
    score = {c: float(v["vis"][:, v["obj"] == 0].mean()) for c, v in views.items()}   # predicted cube visibility
    cam = max(score, key=score.get); v = views[cam]
    cj = json.load(open(f"{ep_dir}/{cam}/camera.json")); K = np.array(cj["K"]); Einv = np.array(cj["world_from_cam_cv"])
    st = np.load(f"{ep_dir}/states.npz"); cube_gt, tcp_gt = st["cube_pose_world"].astype(np.float64), st["tcp_pose_world"].astype(np.float64)
    depth0 = np.load(f"{ep_dir}/{cam}/depth.npz")["depth_m"][0].astype(np.float64)
    u, w = v["q"][:, 0], v["q"][:, 1]
    p_w0 = ((np.linalg.inv(K) @ np.stack([u, w, np.ones_like(u)])).T * depth0[w, u][:, None]) @ Einv[:3, :3].T + Einv[:3, 3]
    T = len(v["P"])
    if mode == "rgbd":
        W = v["P"] @ Einv[:3, :3].T + Einv[:3, 3]; sim_scale = 1.0
    else:
        if fix in ("arm", "simall"):   # true position of every tracked point in every frame, from the true object poses
            ptrue = np.zeros_like(v["P"])
            for obj, poses in ((0, cube_gt), (1, tcp_gt)):
                sel = v["obj"] == obj; loc = (p_w0[sel] - poses[0, :3]) @ quat_to_R(poses[0, 3:])
                for t in range(T):
                    ptrue[t, sel] = loc @ quat_to_R(poses[t, 3:]).T + poses[t, :3]
            m = v["vis"] & ((v["obj"] == 1)[None] if fix == "arm" else True)
            sim_scale, Rs, ts = fit(v["P"][m], ptrue[m], with_scale=True)
        else:
            sim_scale, Rs, ts = fit(v["P"][0], p_w0, with_scale=True)
        W = sim_scale * v["P"] @ Rs.T + ts
        if fix == "plane":   # cube points: ray through the 2D track, cut by the plane at the point's starting height
            dirs = np.concatenate([v["uv"], np.ones(v["uv"].shape[:2] + (1,))], -1) @ np.linalg.inv(K).T @ Einv[:3, :3].T
            hit = Einv[:3, 3] + ((p_w0[:, 2][None] - Einv[2, 3]) / dirs[..., 2])[..., None] * dirs
            W[:, v["obj"] == 0] = hit[:, v["obj"] == 0]
    out = dict(tcp=np.zeros((T, 3)), cube=np.zeros((T, 7)), valid=np.ones(T, bool))
    for obj, pose0 in ((0, cube_gt[0]), (1, tcp_gt[0])):
        sel = v["obj"] == obj
        local = (p_w0[sel] - pose0[:3]) @ quat_to_R(pose0[3:])            # object-frame coordinates, fixed from frame 0
        for t in range(T):
            vis = v["vis"][t, sel]; ok = vis.sum() >= min_points
            use = vis if ok else np.ones_like(vis)
            R, tr = trimmed_rigid(local[use], W[t, sel][use])
            out["valid"][t] &= ok
            if obj == 0:
                out["cube"][t] = np.concatenate([tr, R_to_quat(R)])
            else:
                out["tcp"][t] = tr
    if fix == "flat":
        out["cube"][:, 2] = out["cube"][0, 2]
    val = out["valid"]
    e_cube = np.linalg.norm(out["cube"][:, :3] - cube_gt[:, :3], axis=1) * 100; e_tcp = np.linalg.norm(out["tcp"] - tcp_gt[:, :3], axis=1) * 100
    rot = np.array([np.degrees(np.arccos(np.clip((np.trace(quat_to_R(out["cube"][t, 3:]).T @ quat_to_R(cube_gt[t, 3:])) - 1) / 2, -1, 1))) for t in range(T)])
    info = dict(camera=cam, fix=fix, predicted_cube_visibility=score, tracks_dropped=v["n_dropped"], valid_frac=float(val.mean()), similarity_scale=sim_scale,
                cube_pos_err_cm_valid=float(e_cube[val].mean()) if val.any() else None, cube_pos_err_cm_all=float(e_cube.mean()),
                tcp_pos_err_cm_valid=float(e_tcp[val].mean()) if val.any() else None, tcp_pos_err_cm_all=float(e_tcp.mean()),
                cube_rot_err_deg_valid=float(rot[val].mean()) if val.any() else None,
                cube_motion_true_cm=float(np.linalg.norm(cube_gt[-1, :3] - cube_gt[0, :3]) * 100),
                cube_motion_label_cm=float(np.linalg.norm(out["cube"][-1, :3] - out["cube"][0, :3]) * 100))
    return out, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/recon_train"); ap.add_argument("--tracks", default="data/recon_train_tracks")
    ap.add_argument("--mode", choices=["rgbd", "rgb", "rgb_k"], default="rgbd")
    ap.add_argument("--fix", choices=["none", "plane", "flat", "arm", "simall"], default="none", help="repair of RGB-only labels (see top)")
    ap.add_argument("--min-points", type=int, default=6, help="visible tracks per object needed for a frame to count as valid")
    ap.add_argument("--out", required=True, help="label file (.npz)"); ap.add_argument("--out-dir", default=None, help="results dir for metrics.json")
    args = ap.parse_args()
    labels, infos = {}, {}
    for ep in sorted(os.listdir(args.tracks)):
        ep_dir = f"{args.data}/{ep}"
        res = build_demo(ep_dir, f"{args.tracks}/{ep}", args.mode, args.min_points, args.fix)
        if res is None:
            continue
        out, info = res; eid = json.load(open(f"{ep_dir}/meta.json"))["episode_id"]
        labels[f"tcp_{eid}"], labels[f"cube_{eid}"], labels[f"valid_{eid}"] = out["tcp"], out["cube"], out["valid"]
        infos[str(eid)] = info
        print(f"demo {eid}: {info['camera']} valid {info['valid_frac']:.0%} | cube err {info['cube_pos_err_cm_valid']} cm, tcp err {info['tcp_pos_err_cm_valid']} cm, "
              f"cube motion {info['cube_motion_label_cm']:.1f} vs true {info['cube_motion_true_cm']:.1f} cm", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True); np.savez_compressed(args.out, **labels)
    agg = lambda k: [i[k] for i in infos.values() if i[k] is not None]
    assert args.fix == "none" or args.mode == "rgb", "--fix applies to mode rgb"
    summary = dict(method=f"labels from SpatialTrackerV2 ({args.mode}{'' if args.fix == 'none' else ', fix ' + args.fix})", mode=args.mode, fix=args.fix, n_demos=len(infos), label_file=args.out,
                   valid_frac_mean=float(np.mean(agg("valid_frac"))),
                   cube_pos_err_cm_valid_mean=float(np.mean(agg("cube_pos_err_cm_valid"))), cube_pos_err_cm_valid_median=float(np.median(agg("cube_pos_err_cm_valid"))),
                   tcp_pos_err_cm_valid_mean=float(np.mean(agg("tcp_pos_err_cm_valid"))), tcp_pos_err_cm_valid_median=float(np.median(agg("tcp_pos_err_cm_valid"))),
                   cube_pos_err_cm_all_mean=float(np.mean(agg("cube_pos_err_cm_all"))), tcp_pos_err_cm_all_mean=float(np.mean(agg("tcp_pos_err_cm_all"))),
                   cube_rot_err_deg_valid_mean=float(np.mean(agg("cube_rot_err_deg_valid"))),
                   similarity_scale_mean=float(np.mean(agg("similarity_scale"))), similarity_scale_sd=float(np.std(agg("similarity_scale"))))
    print("SUMMARY", json.dumps(summary, indent=1))
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True); json.dump(dict(summary, per_demo=infos), open(f"{args.out_dir}/metrics.json", "w"), indent=1)


if __name__ == "__main__":
    main()
