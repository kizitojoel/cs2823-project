"""Monocular depth for rendered videos from several models, cached once per (model, video).

Models (--models):
  front : the VGGT front end of SpatialTrackerV2 (what the RGB-only tracker uses); also stores its intrinsics
  dav2  : Depth Anything V2, metric indoor checkpoint (Hugging Face transformers), frame by frame
  dpro  : Depth Pro (Hugging Face transformers), frame by frame; also stores its focal-length estimate
Output: <out>/<model>/<ep>/<cam>.npz  with depth (T,h,w) float16 in the model's own units and resolution.
No evaluation here (exp/diagnose_depthmaps.py). Finished videos are skipped.

  sbatch exp/run_depth.sbatch --views results/labels-rgb_<stamp>/metrics.json --models front,dav2,dpro --ep-range 600 625
  DEPTH_ENV=depthx sbatch exp/run_depth.sbatch --images data/real_photos --out data/real_photos_depth --models dav2,dpro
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

HF = {"dav2": "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf", "dpro": "apple/DepthPro-hf"}


def load_frames(cam_dir):
    return np.stack([cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p in sorted(glob.glob(f"{cam_dir}/rgb/*.png"))])


class Front:
    def __init__(self):
        repo = os.environ["SPATRACK_REPO"]; sys.path.insert(0, repo); os.chdir(repo)
        from models.SpaTrackV2.models.vggt4track.models.vggt_moe import VGGT4Track
        from models.SpaTrackV2.models.vggt4track.utils.load_fn import preprocess_image
        self.model = VGGT4Track.from_pretrained("Yuxihenry/SpatialTrackerV2_Front").eval().to("cuda"); self.pre = preprocess_image

    @torch.no_grad()
    def __call__(self, frames):
        vid = self.pre(torch.from_numpy(frames).permute(0, 3, 1, 2).float())[None]
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            pred = self.model(vid.cuda() / 255)
        return dict(depth=pred["points_map"][..., 2].squeeze().float().cpu().numpy().astype(np.float16),
                    intrs=pred["intrs"].squeeze().float().cpu().numpy(), unc=pred["unc_metric"].squeeze().float().cpu().numpy() > 0.5,
                    input_hw=np.array(vid.shape[-2:]))


class HFDepth:
    def __init__(self, name, batch):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.proc = AutoImageProcessor.from_pretrained(HF[name]); self.batch = batch
        self.model = AutoModelForDepthEstimation.from_pretrained(HF[name]).eval().to("cuda")

    @torch.no_grad()
    def __call__(self, frames):
        from PIL import Image
        H, W = frames.shape[1:3]; depth, focal = [], []
        for i in range(0, len(frames), self.batch):
            ims = [Image.fromarray(f) for f in frames[i:i + self.batch]]
            inputs = self.proc(images=ims, return_tensors="pt").to("cuda")
            post = self.proc.post_process_depth_estimation(self.model(**inputs), target_sizes=[(H, W)] * len(ims))
            for p in post:
                depth.append(p["predicted_depth"].float().cpu().numpy())
                if p.get("focal_length") is not None:
                    focal.append(float(p["focal_length"]))
        out = dict(depth=np.stack(depth).astype(np.float16), input_hw=np.array([H, W]))
        if focal:
            out["focal_px"] = np.array(focal)        # per frame, in pixels of the original image
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/recon_train"); ap.add_argument("--out", default="data/depth_cache")
    ap.add_argument("--views", default=None, help="labels metrics.json: run only each demo's selected camera")
    ap.add_argument("--ep-range", type=int, nargs=2, default=None, help="episode ids [a, b)")
    ap.add_argument("--images", default=None, help="a folder of photos instead of rendered videos (dav2 / dpro only); one npz per photo")
    ap.add_argument("--cam", default="cam_0,cam_1,cam_2"); ap.add_argument("--models", default="front,dav2,dpro")
    args = ap.parse_args()
    args.data, args.out = os.path.abspath(args.data), os.path.abspath(args.out)
    chosen = {int(k): v["camera"] for k, v in json.load(open(args.views))["per_demo"].items()} if args.views else None
    for name in args.models.split(","):
        try:
            model = Front() if name == "front" else HFDepth(name, 16 if name == "dav2" else 4)
        except Exception:
            print(f"[{name}] could not be loaded, skipped", flush=True); traceback.print_exc(); continue
        if args.images:   # stand-alone photos, e.g. for exp/real_photos.py
            for f in sorted(glob.glob(f"{os.path.abspath(args.images)}/*")):
                im = cv2.imread(f); dst = f"{args.out}/{name}/{os.path.splitext(os.path.basename(f))[0]}.npz"
                if im is None or os.path.exists(dst) or name == "front":
                    continue
                res = model(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)[None]); os.makedirs(os.path.dirname(dst), exist_ok=True)
                np.savez_compressed(dst, orig_hw=np.array(im.shape[:2]), **res); print(f"[{name}] {os.path.basename(f)}: depth {res['depth'].shape}", flush=True)
            del model; torch.cuda.empty_cache(); continue
        for eid in range(*args.ep_range):
            ep = f"ep_{eid:03d}"
            for cam in ([chosen[eid]] if chosen and eid in chosen else [] if chosen else args.cam.split(",")):
                cam_dir = f"{args.data}/{ep}/{cam}"; dst = f"{args.out}/{name}/{ep}/{cam}.npz"
                if not os.path.isdir(cam_dir) or os.path.exists(dst):
                    continue
                try:
                    t0 = time.time(); res = model(load_frames(cam_dir))
                    os.makedirs(os.path.dirname(dst), exist_ok=True); np.savez_compressed(dst, **res)
                    print(f"[{name}] {ep}/{cam}: depth {res['depth'].shape} in {time.time() - t0:.0f}s", flush=True)
                except Exception:
                    print(f"[{name}] {ep}/{cam} FAILED", flush=True); traceback.print_exc()
        del model; torch.cuda.empty_cache()
    print(f"done -> {args.out}")


if __name__ == "__main__":
    main()
