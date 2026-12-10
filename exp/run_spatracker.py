"""Run SpatialTrackerV2 on one rendered recon-check video and cache the raw 3D tracks.

Modes (model call mirrors third_party/SpaTrackerV2/inference.py, offline tracker, every frame):
  rgbd  : RGB + TRUE depth + TRUE camera intrinsics/extrinsics   -> isolates the tracker's own error
  rgb   : RGB only; depth and cameras come from the model's VGGT front end -> the setting the project needs
  rgb_k : like rgb, but with the TRUE intrinsics (diagnostic: how much error is the focal length?)
  x<model> : depth from another monocular model, cached by exp/run_depth.py under --depth-cache/<model>/, with one scale
          per video (median true/estimated depth at the query pixels of frame 0) + TRUE cameras. E.g. xdpro, xdav2, xfront.

Query points: N on the cube and N on the gripper hand, sampled inside the simulator masks of frame 0.
(True masks for now; SAM 2 replaces them later.)

Output: <out>/<ep>/<cam>/{rgbd,rgb}.npz  with camera-frame 3D tracks. No evaluation here (exp/eval_tracks.py).
Loops over episodes and cameras with the models loaded once; finished videos are skipped.
Run in a GPU job:  sbatch exp/run_spatracker.sbatch --ep ep_000 --cam cam_0
"""
import argparse
import glob
import json
import os
import sys
import time
import traceback

import cv2
import numpy as np
import torch


def sample_queries(mask, n, rng):
    """n random pixels (x, y) inside a mask, staying 1 px away from its edge when possible."""
    inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    m = inner if inner.sum() >= n else mask
    v, u = np.nonzero(m)
    idx = rng.choice(len(u), size=min(n, len(u)), replace=False)
    return np.stack([u[idx], v[idx]], 1).astype(np.float32)


def to_np(x):
    return x.detach().float().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def track_video(args, ep, cam, model, get_front, preprocess_image):
    ep_dir = os.path.join(args.data, ep); cam_dir = os.path.join(ep_dir, cam)
    out_dir = os.path.join(args.out, ep, cam); os.makedirs(out_dir, exist_ok=True)
    modes = [m for m in args.modes.split(",") if not os.path.exists(f"{out_dir}/{m}.npz")]   # resume: skip finished modes
    if not modes:
        print(f"video {ep}/{cam}: already done", flush=True); return
    # ---- inputs
    frames = np.stack([cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p in sorted(glob.glob(f"{cam_dir}/rgb/*.png"))])
    T, H, W = frames.shape[:3]
    video = torch.from_numpy(frames).permute(0, 3, 1, 2).float()          # (T,3,H,W), 0..255
    cam_js = json.load(open(f"{cam_dir}/camera.json")); meta = json.load(open(f"{ep_dir}/meta.json"))
    d = np.load(f"{cam_dir}/depth.npz"); depth_true, seg0 = d["depth_m"].astype(np.float32), d["seg"][0]
    K = np.array(cam_js["K"], dtype=np.float32); c2w = np.array(cam_js["world_from_cam_cv"], dtype=np.float32)

    # ---- query points on frame 0 (original pixel coordinates)
    rng = np.random.default_rng(args.seed)
    name_to_id = {v: int(k) for k, v in meta["segmentation_ids"].items()}
    cube_mask, hand_mask = seg0 == name_to_id["cube"], seg0 == name_to_id["panda_hand"]
    if cube_mask.sum() < 20 or hand_mask.sum() < 20:
        print(f"video {ep}/{cam}: SKIPPED, cube ({cube_mask.sum()} px) or hand ({hand_mask.sum()} px) not visible on frame 0", flush=True)
        return
    q_cube, q_hand = sample_queries(cube_mask, args.n_points, rng), sample_queries(hand_mask, args.n_points, rng)
    queries = np.concatenate([q_cube, q_hand]); labels = np.array([0] * len(q_cube) + [1] * len(q_hand))
    print(f"video {ep}/{cam}: {T} frames {W}x{H}; queries: {len(q_cube)} cube, {len(q_hand)} hand", flush=True)

    front_pred = None
    for mode in modes:
        try:
            t0 = time.time(); extra = {}
            if mode == "rgbd" or mode.startswith("x"):
                vid, depth = video, depth_true
                intrs = np.repeat(K[None], T, 0); extrs = np.repeat(c2w[None], T, 0)   # extrs = world-from-camera
                unc, sx, sy = None, 1.0, 1.0
                if mode.startswith("x"):   # external monocular depth in place of the true depth
                    z = np.load(f"{args.depth_cache}/{mode[1:]}/{ep}/{cam}.npz"); depth = z["depth"].astype(np.float32)
                    if "focal_px" in z.files:   # Depth Pro: one focal length per video instead of one per frame
                        depth = depth * (np.median(z["focal_px"]) / z["focal_px"])[:, None, None].astype(np.float32)
                    if depth.shape[1:] != (H, W):
                        depth = np.stack([cv2.resize(d, (W, H), interpolation=cv2.INTER_LINEAR) for d in depth])
                    qi = queries.astype(int); scale = float(np.median(depth_true[0][qi[:, 1], qi[:, 0]] / depth[0][qi[:, 1], qi[:, 0]]))
                    depth = depth * scale; extra = dict(depth_scale=scale)
            else:   # rgb: everything from the front end; rgb_k: same, but with the TRUE intrinsics (diagnostic)
                vid = preprocess_image(video)[None]                                    # resized to width 518
                if front_pred is None:
                    with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16):
                        pred = get_front()(vid.cuda() / 255)
                    front_pred = dict(depth=pred["points_map"][..., 2].squeeze().float().cpu().numpy(),
                                      extrs=pred["poses_pred"].squeeze().float().cpu().numpy(),
                                      intrs=pred["intrs"].squeeze().float().cpu().numpy(),
                                      unc=pred["unc_metric"].squeeze().float().cpu().numpy() > 0.5)
                    del pred; torch.cuda.empty_cache()
                depth, extrs, intrs, unc = front_pred["depth"], front_pred["extrs"], front_pred["intrs"], front_pred["unc"]
                vid = vid.squeeze()
                sx, sy = vid.shape[3] / W, vid.shape[2] / H
                extra = dict(front_extrs=extrs, front_intrs=intrs)
                if args.save_front_depth:
                    extra.update(front_depth=depth.astype(np.float16), front_unc=unc)
                if mode == "rgb_k":
                    Ks = K.copy(); Ks[0] *= sx; Ks[1] *= sy
                    intrs = np.repeat(Ks[None], T, 0)
            q_in = queries * np.array([sx, sy], dtype=np.float32)
            query_xyt = np.concatenate([np.zeros((len(q_in), 1), np.float32), q_in], 1)   # (t, x, y), t = 0

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                (c2w_traj, intrs_out, point_map, conf_depth, track3d, track2d, vis, conf, _) = model.forward(
                    vid, depth=depth, intrs=intrs, extrs=extrs, queries=query_xyt,
                    fps=1, full_point=False, iters_track=4, query_no_BA=True, fixed_cam=False, stage=1,
                    unc_metric=unc, support_frame=len(vid) - 1, replace_ratio=0.2)
            res = dict(track3d_cam=to_np(track3d)[..., :3], track2d=to_np(track2d), vis=to_np(vis), conf=to_np(conf),
                       c2w_traj=to_np(c2w_traj), intrinsics=to_np(intrs_out),
                       queries_xy_orig=queries, queries_xy_input=q_in, labels=labels,
                       input_hw=np.array(vid.shape[2:]), orig_hw=np.array([H, W]), **extra)
            np.savez_compressed(f"{out_dir}/{mode}.npz", **res)
            print(f"  [{mode}] ok in {time.time() - t0:.0f}s, peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        except Exception:
            print(f"  [{mode}] FAILED", flush=True); traceback.print_exc()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/recon_check")
    ap.add_argument("--out", default="data/recon_check_tracks")
    ap.add_argument("--ep", default=None, help="comma-separated episode folders, e.g. ep_000,ep_001")
    ap.add_argument("--ep-range", type=int, nargs=2, default=None, help="episode ids [a, b)")
    ap.add_argument("--cam", default="cam_0,cam_1,cam_2", help="comma-separated cameras")
    ap.add_argument("--modes", default="rgbd,rgb")
    ap.add_argument("--n-points", type=int, default=64, help="query points per object")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-front-depth", action="store_true", help="also store the front end's depth maps (large)")
    ap.add_argument("--depth-cache", default="data/depth_cache", help="exp/run_depth.py output, for the x<model> modes")
    ap.add_argument("--views", default=None, help="labels metrics.json: run only each demo's selected camera")
    args = ap.parse_args()
    args.data, args.out, args.depth_cache = os.path.abspath(args.data), os.path.abspath(args.out), os.path.abspath(args.depth_cache)
    eps = args.ep.split(",") if args.ep else [f"ep_{i:03d}" for i in range(*args.ep_range)]
    chosen = {f"ep_{int(k):03d}": v["camera"] for k, v in json.load(open(args.views))["per_demo"].items()} if args.views else None
    repo = os.environ["SPATRACK_REPO"]

    # ---- model code lives in the upstream repo and expects to run from its root
    sys.path.insert(0, repo); os.chdir(repo)
    from models.SpaTrackV2.models.predictor import Predictor
    from models.SpaTrackV2.models.vggt4track.models.vggt_moe import VGGT4Track
    from models.SpaTrackV2.models.vggt4track.utils.load_fn import preprocess_image

    model = Predictor.from_pretrained("Yuxihenry/SpatialTrackerV2-Offline")
    model.spatrack.track_num = 756                                         # upstream default (--vo_points)
    model.eval(); model.to("cuda")
    front = {}

    def get_front():   # the front end is only loaded if an RGB mode is requested
        if "m" not in front:
            front["m"] = VGGT4Track.from_pretrained("Yuxihenry/SpatialTrackerV2_Front").eval().to("cuda")
        return front["m"]

    for ep in eps:
        for cam in ([chosen[ep]] if chosen and ep in chosen else [] if chosen else args.cam.split(",")):
            if not os.path.isdir(os.path.join(args.data, ep, cam)):
                print(f"video {ep}/{cam}: missing, skipped", flush=True); continue
            track_video(args, ep, cam, model, get_front, preprocess_image)
    print(f"done -> {args.out}")


if __name__ == "__main__":
    main()
