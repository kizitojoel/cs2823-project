"""Real-photo check: where does a depth model put a box and a hand relative to the table?  (notes/real_photo_protocol.md)

Ground truth comes from a sheet of paper of known size lying on the table: its four corners give the camera's focal
length and pose (planar homography), and with them the true depth of any point whose position relative to the paper is
known: the paper itself, the top of a box standing on one corner, a pen tip touching another corner.

Input:  <dir>/annotations.json   {"paper_cm": [29.7, 21.0],
                                  "photos": {"IMG_1.jpg": {"paper": [[u,v] x 4],      corners, in order around the sheet,
                                                                                      first edge = the first paper_cm side
                                                           "points": {"box": {"xy_cm": [x, y], "h_cm": 6.0, "window": 9},
                                                                      "hand": {"xy_cm": [x, y], "h_cm": 5.0, "region": [u0, v0, u1, v1]}},
                                                           "focal_px": optional}}}
        xy_cm is the point's position in the paper's frame (origin = first corner), h_cm its height above the table.
        The depth estimate is read in a small window around the point's projection, or in "region" if given.
        <depth>/<model>/<photo stem>.npz   depth maps from exp/run_depth.py --images (any resolution, any scale)
Output: results/real-photos_<stamp>/metrics.json: per photo and model, the error in depth (cm) of every point when the
        model's scale is fixed on the paper.

  python exp/real_photos.py --dir data/real_photos --depth data/real_photos_depth --models dav2 dpro
  python exp/real_photos.py --selftest data/recon_check/ep_000/cam_1      (checks the geometry on a simulated frame)
"""
import argparse
import json
import os
import time

import numpy as np


def homography(src, dst):
    """3x3 H with dst ~ H [src, 1] from four or more point pairs (direct linear transform)."""
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A += [[-x, -y, -1, 0, 0, 0, u * x, u * y, u], [0, 0, 0, -x, -y, -1, v * x, v * y, v]]
    return np.linalg.svd(np.array(A, float))[2][-1].reshape(3, 3)


def focal_from_homography(H, c):
    """Focal length in pixels from a plane-to-image homography, assuming square pixels and principal point c.
    Returns None when the view is too frontal to tell."""
    T = np.array([[1, 0, -c[0]], [0, 1, -c[1]], [0, 0, 1.0]]); h = T @ H; h1, h2 = h[:, 0], h[:, 1]; est = []
    if abs(h1[2] * h2[2]) > 1e-12:
        est.append(-(h1[0] * h2[0] + h1[1] * h2[1]) / (h1[2] * h2[2]))                 # r1 . r2 = 0
    if abs(h2[2] ** 2 - h1[2] ** 2) > 1e-12:
        est.append((h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2) / (h2[2] ** 2 - h1[2] ** 2))   # |r1| = |r2|
    est = [e for e in est if e > 0]
    return float(np.sqrt(np.mean(est))) if est else None


def pose_from_paper(corners_px, paper_m, hw, focal=None):
    """Camera intrinsics K and pose (R, t) with p_cam = R p_paper + t, from the paper's corners.
    Paper frame: origin at the first corner, x along the first edge, y along the last edge, z towards the camera side."""
    a, b = paper_m; H = homography([(0, 0), (a, 0), (a, b), (0, b)], corners_px); c = (hw[1] / 2, hw[0] / 2)
    f_h = focal_from_homography(H, c); f = focal or f_h
    assert f, "view too frontal to estimate the focal length: give focal_px"
    K = np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1.0]]); M = np.linalg.inv(K) @ H
    M /= (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1])) / 2
    if M[2, 2] < 0:
        M = -M                                                      # the paper is in front of the camera
    U, _, Vt = np.linalg.svd(np.stack([M[:, 0], M[:, 1], np.cross(M[:, 0], M[:, 1])], 1)); R = U @ Vt; t = M[:, 2]
    up = 1.0 if (-R.T @ t)[2] > 0 else -1.0                         # corners given clockwise or counter-clockwise
    return K, R, t, up, f_h


def paper_mask_depth(K, R, t, corners_px, hw):
    """True z-depth of every pixel inside the paper quadrilateral (ray cut by the paper's plane), NaN elsewhere."""
    H, W = hw; v, u = np.mgrid[0:H, 0:W]; P = np.asarray(corners_px, float); inside = np.ones((H, W), bool)
    sgn = np.sign(np.cross(P[1] - P[0], P[2] - P[1]))
    for i in range(4):
        e = P[(i + 1) % 4] - P[i]; inside &= sgn * (e[0] * (v - P[i][1]) - e[1] * (u - P[i][0])) > 0
    rays = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(K).T; n = R[:, 2]      # plane normal in the camera frame
    with np.errstate(all="ignore"):
        z = (n @ t) / (rays @ n)                                                       # depth along the camera z axis (rays have z = 1)
    return np.where(inside, z, np.nan)


def resize_nn(d, H, W):
    h, w = d.shape
    return d[np.minimum(((np.arange(H) + 0.5) * h / H).astype(int), h - 1)[:, None], np.minimum(((np.arange(W) + 0.5) * w / W).astype(int), w - 1)[None]]


def compare(est, K, R, t, up, corners_px, points):
    """Errors in depth (cm) of the given points when the estimate's scale is fixed on the paper."""
    H, W = est.shape; zp = paper_mask_depth(K, R, t, corners_px, (H, W)); m = np.isfinite(zp) & np.isfinite(est) & (est > 1e-6)
    scale = float(np.median(zp[m] / est[m])); out = dict(scale=scale, paper_px=int(m.sum()), paper_spread=float(np.std(zp[m] / est[m]) / scale))
    for name, p in points.items():
        X = np.array([p["xy_cm"][0] / 100, p["xy_cm"][1] / 100, up * p.get("h_cm", 0.0) / 100]); pc = R @ X + t; uv = (K @ pc)[:2] / pc[2]
        if "region" in p:
            u0, v0, u1, v1 = [int(round(a)) for a in p["region"]]
        else:
            w = p.get("window", 9) // 2; u0, u1, v0, v1 = int(uv[0]) - w, int(uv[0]) + w + 1, int(uv[1]) - w, int(uv[1]) + w + 1
        patch = est[max(v0, 0):v1, max(u0, 0):u1]
        out[name] = dict(true_depth_cm=100 * float(pc[2]), err_cm=100 * (float(np.median(patch)) * scale - float(pc[2])), pixel=[float(uv[0]), float(uv[1])])
    return out


def selftest(cam_dir, t=0):
    """A simulated frame with exact ground truth: a virtual sheet of paper on the table, the cube and the gripper."""
    cj = json.load(open(f"{cam_dir}/camera.json")); K0 = np.array(cj["K"]); E = np.array(cj["cam_from_world_cv"])
    st = np.load(f"{cam_dir}/../states.npz"); cube, tcp = st["cube_pose_world"][t, :3], st["tcp_pose_world"][t, :3]
    d = np.load(f"{cam_dir}/depth.npz"); true = d["depth_m"][t].astype(float); H, W = true.shape
    a, b = 0.297, 0.21; o = np.array([cube[0] - 0.25, cube[1] - 0.105, 0.0])                    # paper placed beside the cube, on the table
    world = [o, o + [a, 0, 0], o + [a, b, 0], o + [0, b, 0]]
    px = [((K0 @ (E[:3, :3] @ p + E[:3, 3]))[:2] / (E[:3, :3] @ p + E[:3, 3])[2]).tolist() for p in world]
    K, R, tt, up, f_h = pose_from_paper(px, (a, b), (H, W))
    print(f"focal: true {K0[0, 0]:.1f} px, from the paper {f_h:.1f} px")
    rel = lambda p: [100 * (p[0] - o[0]), 100 * (p[1] - o[1])]
    points = {"cube_top": dict(xy_cm=rel(cube), h_cm=100 * (cube[2] + 0.02), window=5)}
    r = compare(true, K, R, tt, up, px, points)
    print(f"true depth map through the photo pipeline (error should be near 0): scale {r['scale']:.4f}, "
          f"cube top at {r['cube_top']['true_depth_cm']:.1f} cm, error {r['cube_top']['err_cm']:+.2f} cm")
    import glob
    tr = glob.glob(f"{cam_dir.replace('recon_check', 'recon_check_tracks')}/rgb.npz")
    if tr and "front_depth" in np.load(tr[0]).files:   # the gripper has no point of known depth here: use its mask in the true depth map
        est = resize_nn(np.load(tr[0])["front_depth"][t].astype(float), H, W); r = compare(est, K, R, tt, up, px, points)
        ids = {n: int(k) for k, n in json.load(open(f"{cam_dir}/../meta.json"))["segmentation_ids"].items()}; hand = d["seg"][t] == ids["panda_hand"]
        print(f"tracker front-end depth, scale fixed on the virtual paper: cube top {r['cube_top']['err_cm']:+.1f} cm, "
              f"gripper hand {100 * (np.median(est[hand]) * r['scale'] - np.median(true[hand])):+.1f} cm")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/real_photos"); ap.add_argument("--depth", default="data/real_photos_depth")
    ap.add_argument("--models", nargs="+", default=["dav2", "dpro"]); ap.add_argument("--selftest", default=None)
    ap.add_argument("--results", default="results"); ap.add_argument("--stamp", default=time.strftime("%Y%m%d-%H%M"))
    args = ap.parse_args()
    if args.selftest:
        return selftest(args.selftest)
    ann = json.load(open(f"{args.dir}/annotations.json")); paper = [x / 100 for x in ann["paper_cm"]]; rows = {}
    for name, a in ann["photos"].items():
        stem = os.path.splitext(name)[0]; rows[name] = {}
        for model in args.models:
            f = f"{args.depth}/{model}/{stem}.npz"
            if not os.path.exists(f):
                continue
            z = np.load(f); est = z["depth"].astype(float); est = est[0] if est.ndim == 3 else est; hw = tuple(int(x) for x in z["orig_hw"]) if "orig_hw" in z.files else est.shape
            est = resize_nn(est, *hw); K, R, t, up, f_h = pose_from_paper(a["paper"], paper, hw, a.get("focal_px"))
            rows[name][model] = dict(compare(est, K, R, t, up, a["paper"], a["points"]), focal_px=float(K[0, 0]), focal_from_paper=f_h,
                                     model_focal_px=float(np.median(z["focal_px"])) if "focal_px" in z.files else None)
            print(name, model, {k: round(v["err_cm"], 1) for k, v in rows[name][model].items() if isinstance(v, dict)}, flush=True)
    out = os.path.join(args.results, f"real-photos_{args.stamp}"); os.makedirs(out, exist_ok=True)
    summary = {m: {k: float(np.median([r[m][k]["err_cm"] for r in rows.values() if m in r and k in r[m]])) for k in ("box", "hand")
                   if any(m in r and k in r[m] for r in rows.values())} for m in args.models}
    json.dump(dict(method="real-photo depth check", summary=summary, per_photo=rows), open(f"{out}/metrics.json", "w"), indent=1)
    print("median error (cm), scale fixed on the paper:", summary); print("wrote", out)


if __name__ == "__main__":
    main()
