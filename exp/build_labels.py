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
Object-wise anchoring (--fix, mode rgb; calibrated camera pose, first-frame layout as before):
  zscale : no similarity and no per-object correction: ONE depth scale for the whole reconstruction (median true/estimated
           depth of all tracked points on frame 0), then the true camera pose. The layout error between the objects stays.
  objz   : no scene-wide similarity. Each object's tracked points keep the tracker's camera-frame coordinates and get
           their OWN depth scale (median true/estimated depth of that object's points on frame 0), then go to the world
           with the true camera pose. Estimated depth and estimated intrinsics are both still used.
  objk   : like objz, but each point is re-projected through the TRUE intrinsics: ray of its 2D track x scaled depth.
  pnp    : the cube's pose comes from its 2D tracks alone (perspective-n-point with the points' known positions on the
           object and the true intrinsics); no estimated depth and no table. The gripper stays as in rgb.
  pnpall : cube and gripper both from 2D tracks by perspective-n-point.
  planepnp : cube from the table plane (as plane), gripper by perspective-n-point: no estimated depth anywhere.
  gapsim : causal test and a repair that needs no camera pose. Only the RELATIVE depth of gripper and cube is corrected
           (the gripper's points are rescaled about the camera centre so that both objects share one depth scale on
           frame 0); the scene-wide similarity on frame 0 is then fitted exactly as in rgb.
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


def rodrigues(r):
    """Rotation vector -> matrix."""
    th = np.linalg.norm(r)
    if th < 1e-12:
        return np.eye(3)
    k = r / th; Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def pnp(local, uv, K, R0, t0, iters=15, keep=0.8):
    """Camera-frame pose (R, t) of a rigid point set from its image points: minimises the reprojection error of
    K (R local + t) against uv by Gauss-Newton from (R0, t0), then once more on the 80% best-fitting points."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    def resid(R, t, idx):
        p = local[idx] @ R.T + t
        return np.concatenate([fx * p[:, 0] / p[:, 2] + cx - uv[idx, 0], fy * p[:, 1] / p[:, 2] + cy - uv[idx, 1]])

    def solve(R, t, idx):
        lam = 1e-3
        for _ in range(iters):
            r0 = resid(R, t, idx); J = np.zeros((len(r0), 6)); eps = 1e-6
            for k in range(6):   # numerical Jacobian w.r.t. a left rotation increment (3) and the translation (3)
                d = np.zeros(6); d[k] = eps
                J[:, k] = (resid(rodrigues(d[:3]) @ R, t + d[3:], idx) - r0) / eps
            step = np.linalg.solve(J.T @ J + lam * np.diag(np.diag(J.T @ J) + 1e-12), -J.T @ r0)
            Rn, tn = rodrigues(step[:3]) @ R, t + step[3:]
            if (resid(Rn, tn, idx) ** 2).sum() < (r0 ** 2).sum():
                R, t, lam = Rn, tn, lam * 0.3
                if np.abs(step).max() < 1e-9:
                    break
            else:
                lam *= 10
        return R, t

    idx = np.arange(len(local)); R, t = solve(R0, t0, idx)
    if len(idx) > 8:
        e = resid(R, t, idx).reshape(2, -1); idx = np.argsort((e ** 2).sum(0))[:max(6, int(np.ceil(keep * len(idx))))]
        R, t = solve(R, t, idx)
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


def build_demo(ep_dir, tracks_ep, mode, min_points, fix="none", name=None):
    """mode chooses how tracks reach the world frame (rgbd: true camera pose; rgb: similarity on frame 0);
    name is the track file to read (default: the mode), e.g. tracks made with another depth model."""
    name = name or mode
    views = {c: load_view(f"{tracks_ep}/{c}", name) for c in sorted(os.listdir(tracks_ep)) if os.path.exists(f"{tracks_ep}/{c}/{name}.npz")}
    views = {c: v for c, v in views.items() if min((v["obj"] == 0).sum(), (v["obj"] == 1).sum()) >= 2 * min_points}
    if not views:
        return None
    score = {c: float(v["vis"][:, v["obj"] == 0].mean()) for c, v in views.items()}   # predicted cube visibility
    cam = max(score, key=score.get); v = views[cam]
    cj = json.load(open(f"{ep_dir}/{cam}/camera.json")); K = np.array(cj["K"]); Einv = np.array(cj["world_from_cam_cv"]); E = np.array(cj["cam_from_world_cv"])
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
            if fix == "gapsim":
                z0 = ((p_w0 - Einv[:3, 3]) @ Einv[:3, :3])[:, 2] / v["P"][0, :, 2]                 # true / estimated depth, frame 0
                v["P"] = v["P"].copy(); v["P"][:, v["obj"] == 1] *= np.median(z0[v["obj"] == 1]) / np.median(z0[v["obj"] == 0])
            sim_scale, Rs, ts = fit(v["P"][0], p_w0, with_scale=True)
        W = sim_scale * v["P"] @ Rs.T + ts
        if fix in ("objz", "objk", "zscale"):   # every object anchored on its own (zscale: one scale for all, no anchoring): one depth scale per object, true camera pose
            Pc = np.zeros_like(v["P"]); Kinv = np.linalg.inv(K); pc0 = (p_w0 - Einv[:3, 3]) @ Einv[:3, :3]   # true camera-frame points, frame 0
            for obj in (0, 1):
                sel = v["obj"] == obj; r_o = float(np.median(pc0[sel, 2] / v["P"][0, sel, 2]))
                if fix == "zscale":
                    Pc[:, sel] = float(np.median(pc0[:, 2] / v["P"][0, :, 2])) * v["P"][:, sel]; continue
                if fix == "objk":
                    Pc[:, sel] = (np.concatenate([v["uv"][:, sel], np.ones((T, sel.sum(), 1))], -1) @ Kinv.T) * (r_o * v["P"][:, sel, 2:3])
                else:
                    Pc[:, sel] = r_o * v["P"][:, sel]
                Pc[:, sel] += pc0[sel].mean(0) - Pc[0, sel].mean(0)        # the object's centroid is right on frame 0
            W = Pc @ Einv[:3, :3].T + Einv[:3, 3]; sim_scale = 1.0
        if fix in ("plane", "planepnp"):   # cube points: ray through the 2D track, cut by the plane at the point's starting height
            dirs = np.concatenate([v["uv"], np.ones(v["uv"].shape[:2] + (1,))], -1) @ np.linalg.inv(K).T @ Einv[:3, :3].T
            hit = Einv[:3, 3] + ((p_w0[:, 2][None] - Einv[2, 3]) / dirs[..., 2])[..., None] * dirs
            W[:, v["obj"] == 0] = hit[:, v["obj"] == 0]
    out = dict(tcp=np.zeros((T, 3)), cube=np.zeros((T, 7)), valid=np.ones(T, bool))
    for obj, pose0 in ((0, cube_gt[0]), (1, tcp_gt[0])):
        sel = v["obj"] == obj
        local = (p_w0[sel] - pose0[:3]) @ quat_to_R(pose0[3:])            # object-frame coordinates, fixed from frame 0
        by_pnp = fix == "pnpall" or (fix == "pnp" and obj == 0) or (fix == "planepnp" and obj == 1)
        Rc, tc = E[:3, :3] @ quat_to_R(pose0[3:]), E[:3, :3] @ pose0[:3] + E[:3, 3]     # known pose on frame 0, camera frame
        for t in range(T):
            vis = v["vis"][t, sel]; ok = vis.sum() >= min_points
            use = vis if ok else np.ones_like(vis)
            if by_pnp:   # pose from the 2D tracks alone, started from the previous frame's pose
                Rc, tc = pnp(local[use], v["uv"][t, sel][use], K, Rc, tc)
                R, tr = Einv[:3, :3] @ Rc, Einv[:3, :3] @ tc + Einv[:3, 3]
            else:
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
    ap.add_argument("--tracks-name", default=None, help="track file stem to read instead of the mode (e.g. xdpro: tracks made with Depth Pro depth)")
    ap.add_argument("--fix", choices=["none", "plane", "flat", "arm", "simall", "objz", "objk", "pnp", "pnpall", "planepnp", "gapsim", "zscale"], default="none", help="repair of RGB-only labels (see top)")
    ap.add_argument("--min-points", type=int, default=6, help="visible tracks per object needed for a frame to count as valid")
    ap.add_argument("--out", required=True, help="label file (.npz)"); ap.add_argument("--out-dir", default=None, help="results dir for metrics.json")
    args = ap.parse_args()
    labels, infos = {}, {}
    for ep in sorted(os.listdir(args.tracks)):
        ep_dir = f"{args.data}/{ep}"
        res = build_demo(ep_dir, f"{args.tracks}/{ep}", args.mode, args.min_points, args.fix, args.tracks_name)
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
    summary = dict(method=f"labels from SpatialTrackerV2 ({args.mode}{'' if args.fix == 'none' else ', fix ' + args.fix})", mode=args.mode, fix=args.fix,
                   tracks_name=args.tracks_name or args.mode, n_demos=len(infos), label_file=args.out,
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
