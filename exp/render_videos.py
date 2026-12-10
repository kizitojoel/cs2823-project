"""Render action-free RGB videos of PushCube-v1 or PickCube-v1 demos (--env) from random external cameras, with ground truth.

Replays recorded simulator states (no actions needed), so every frame matches the demo exactly.
Run inside a GPU job (needs the GPU renderer), e.g.  sbatch exp/render_videos.sbatch --n-episodes 10 --n-cams 3

Output layout (one folder per episode):
  <out>/CONVENTIONS.md
  <out>/ep_000/meta.json            episode id/seed, frame count, segmentation ids, sanity numbers
  <out>/ep_000/states.npz           per-frame cube pose, TCP pose, gripper state (world frame)
  <out>/ep_000/cam_0/camera.json    intrinsics + extrinsics (see CONVENTIONS below)
  <out>/ep_000/cam_0/rgb/0000.png   RGB frames (lossless)
  <out>/ep_000/cam_0/rgb.mp4        same frames as a video
  <out>/ep_000/cam_0/depth.npz      depth_m (N,H,W) float32, cube_mask (N,H,W) bool, seg (N,H,W) int16
  <out>/ep_000/cam_0/overlay.mp4    RGB with the true cube centre projected as a red dot
"""
import argparse
import json
import os

import cv2
import gymnasium as gym
import h5py
import imageio.v2 as imageio
import numpy as np
import torch

from mani_skill.envs.tasks.tabletop.pick_cube import PickCubeEnv
from mani_skill.envs.tasks.tabletop.push_cube import PushCubeEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.trajectory import utils as trajectory_utils
from mani_skill.utils import sapien_utils
from mani_skill.utils.registration import register_env

CONVENTIONS = """# Conventions for data/recon_check

World frame: ManiSkill/SAPIEN world. z is up, the table top is z = 0, the robot base is at x = -0.615
and faces +x. Units are metres.

Poses (states.npz: cube_pose_world, tcp_pose_world): 7 numbers [x, y, z, qw, qx, qy, qz],
quaternion scalar-first, mapping the object's local frame into the world frame.
The cube is 0.04 m on a side (half size 0.02); its pose is the pose of its centre.

Gripper (states.npz): gripper_qpos = the two Panda finger joint positions in metres (0 closed, 0.04 open each);
gripper_width = their sum (0 to 0.08); gripper_open = gripper_width > 0.04.

Camera intrinsics (camera.json: K): 3x3 pinhole matrix in pixels,
  [[fx, 0, cx], [0, fy, cy], [0, 0, 1]], pixel (u, v) = (column, row), origin at the top-left.

Camera extrinsics (camera.json):
  cam_from_world_cv : 4x4, CAMERA-FROM-WORLD, OpenCV camera axes (x right, y down, z forward).
                      p_cam = cam_from_world_cv @ [p_world, 1].  Projection: [u, v, 1] ~ K @ p_cam[:3].
  world_from_cam_cv : 4x4, WORLD-FROM-CAMERA, same OpenCV axes (the inverse of the above).
  world_from_cam_gl : 4x4, WORLD-FROM-CAMERA, OpenGL camera axes (x right, y up, z backward).
                      Provided for renderers; it equals world_from_cam_cv @ diag(1, -1, -1, 1).
Cameras are static within an episode.

Depth (depth.npz: depth_m): z-depth in metres along the OpenCV camera z axis (NOT distance along the ray).
0 means no surface. The simulator returns depth as integer millimetres, so values are quantised to 1 mm.
Lift a pixel to 3D:  p_cam = depth * inv(K) @ [u, v, 1];  p_world = world_from_cam_cv @ [p_cam, 1].

Masks (depth.npz): cube_mask is True on cube pixels. seg holds the simulator's per-pixel object ids;
meta.json "segmentation_ids" maps id -> object name.

Frames: frame t shows the simulator state before action t. An episode with T actions has T + 1 frames.
states.npz "actions" holds the T demo actions (pd_ee_delta_pos: dx, dy, dz, gripper) for reference only.
"""


def multicam(base):
    """The task with a caller-supplied list of static external cameras."""
    class MultiCam(base):
        def __init__(self, *args, cam_eyes=None, cam_targets=None, cam_width=512, cam_height=512, cam_fov=1.0, **kwargs):
            self._cam_eyes, self._cam_targets = cam_eyes, cam_targets
            self._cam_wh, self._cam_fov = (cam_width, cam_height), cam_fov
            super().__init__(*args, **kwargs)

        @property
        def _default_sensor_configs(self):
            return [
                CameraConfig(f"cam_{i}", pose=sapien_utils.look_at(eye=list(eye), target=list(tgt)),
                             width=self._cam_wh[0], height=self._cam_wh[1], fov=self._cam_fov, near=0.01, far=100)
                for i, (eye, tgt) in enumerate(zip(self._cam_eyes, self._cam_targets))
            ]
    return MultiCam


register_env("PushCubeMultiCam-v1", max_episode_steps=1000)(multicam(PushCubeEnv))
register_env("PickCubeMultiCam-v1", max_episode_steps=1000)(multicam(PickCubeEnv))


def sample_cameras(rng, n):
    """Random eyes on a partial sphere in front of / beside the robot, all aimed at the workspace."""
    eyes, targets = [], []
    for _ in range(n):
        target = np.array([0.05, 0.0, 0.05]) + np.append(rng.uniform(-0.05, 0.05, 2), 0.0)
        radius = rng.uniform(0.7, 1.1)
        azim = np.deg2rad(rng.uniform(-110, 110))  # 0 = on the +x side, looking back at the robot
        elev = np.deg2rad(rng.uniform(20, 60))
        eye = target + radius * np.array([np.cos(elev) * np.cos(azim), np.cos(elev) * np.sin(azim), np.sin(elev)])
        eyes.append(eye.tolist()); targets.append(target.tolist())
    return eyes, targets


def to_batched_tensors(x):
    """Recorded per-step state dict (numpy leaves) -> torch leaves with a leading batch dim of 1."""
    if isinstance(x, dict):
        return {k: to_batched_tensors(v) for k, v in x.items()}
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)[None]


def npy(x):
    return x.detach().cpu().numpy()


def render_episode(traj, ep_meta, out_dir, n_cams, cam_seed, size, fps, env_id="PushCube-v1"):
    rng = np.random.default_rng(cam_seed)
    eyes, targets = sample_cameras(rng, n_cams)
    env = gym.make(env_id.replace("-v1", "MultiCam-v1"), obs_mode="rgb+depth+segmentation", control_mode="pd_ee_delta_pos",
                   sim_backend="physx_cpu", num_envs=1, cam_eyes=eyes, cam_targets=targets,
                   cam_width=size, cam_height=size)
    env.reset(seed=ep_meta["episode_seed"])
    base = env.unwrapped
    cube = base.obj if hasattr(base, "obj") else base.cube                  # PushCube calls it obj, PickCube cube
    goal = base.goal_region if hasattr(base, "goal_region") else base.goal_site
    cube_id = int(cube._objs[0].per_scene_id)
    seg_ids = {int(k): v.name for k, v in base.segmentation_id_map.items()}

    states = trajectory_utils.dict_to_list_of_dicts(traj["env_states"])
    cams = [f"cam_{i}" for i in range(n_cams)]
    rgb = {c: [] for c in cams}; depth = {c: [] for c in cams}; seg = {c: [] for c in cams}
    cube_pose, tcp_pose, grip_qpos, robot_qpos = [], [], [], []
    params = None
    for state in states:
        base.set_state_dict(to_batched_tensors(state))
        obs = base.get_obs()
        if params is None:
            params = {c: {k: npy(v)[0] for k, v in obs["sensor_param"][c].items()} for c in cams}
        for c in cams:
            d = obs["sensor_data"][c]
            rgb[c].append(npy(d["rgb"])[0])
            depth[c].append(npy(d["depth"])[0, ..., 0].astype(np.float32) / 1000.0)  # int16 mm -> m
            seg[c].append(npy(d["segmentation"])[0, ..., 0])
        cube_pose.append(npy(cube.pose.raw_pose)[0])
        tcp_pose.append(npy(base.agent.tcp.pose.raw_pose)[0])
        q = npy(base.agent.robot.get_qpos())[0]
        robot_qpos.append(q); grip_qpos.append(q[-2:])
    goal_pos = npy(goal.pose.p)[0]
    env.close()

    cube_pose, tcp_pose = np.stack(cube_pose), np.stack(tcp_pose)
    grip_qpos = np.stack(grip_qpos); width = grip_qpos.sum(1)
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(f"{out_dir}/states.npz", cube_pose_world=cube_pose, tcp_pose_world=tcp_pose,
                        gripper_qpos=grip_qpos, gripper_width=width, gripper_open=width > 0.04,
                        robot_qpos=np.stack(robot_qpos), goal_pos_world=goal_pos, actions=traj["actions"][:])

    sanity = {}
    for i, c in enumerate(cams):
        cdir = f"{out_dir}/{c}"
        os.makedirs(f"{cdir}/rgb", exist_ok=True)
        K = params[c]["intrinsic_cv"].astype(np.float64)
        E = np.eye(4); E[:3] = params[c]["extrinsic_cv"]            # camera-from-world, OpenCV axes
        E_inv = np.linalg.inv(E)                                      # world-from-camera, OpenCV axes
        frames, d, s = np.stack(rgb[c]), np.stack(depth[c]), np.stack(seg[c])
        mask = s == cube_id
        with open(f"{cdir}/camera.json", "w") as f:
            json.dump(dict(width=size, height=size, fov_rad=1.0, K=K.tolist(), cam_from_world_cv=E.tolist(),
                           world_from_cam_cv=E_inv.tolist(), world_from_cam_gl=params[c]["cam2world_gl"].tolist(),
                           eye_world=eyes[i], target_world=targets[i],
                           convention="See ../../CONVENTIONS.md. cam_from_world_cv: p_cam = M @ p_world, OpenCV axes "
                                      "(x right, y down, z forward). world_from_cam_gl uses OpenGL axes."), f, indent=1)
        np.savez_compressed(f"{cdir}/depth.npz", depth_m=d, cube_mask=mask, seg=s.astype(np.int16))
        for t, fr in enumerate(frames):
            imageio.imwrite(f"{cdir}/rgb/{t:04d}.png", fr)
        imageio.mimsave(f"{cdir}/rgb.mp4", list(frames), fps=fps)

        # overlay: project the true cube centre into every frame
        p_cam = (E[:3, :3] @ cube_pose[:, :3].T).T + E[:3, 3]
        uv = (K @ p_cam.T).T; uv = uv[:, :2] / uv[:, 2:3]
        over = []
        for t, fr in enumerate(frames):
            im = np.ascontiguousarray(fr)
            cv2.circle(im, (int(round(uv[t, 0])), int(round(uv[t, 1]))), 4, (255, 0, 0), -1)
            cv2.circle(im, (int(round(uv[t, 0])), int(round(uv[t, 1]))), 5, (255, 255, 255), 1)
            over.append(im)
        imageio.mimsave(f"{cdir}/overlay.mp4", over, fps=fps)

        # sanity: lift cube-mask pixels with depth, compare their centroid with the true centre
        errs, in_mask = [], 0
        for t in range(len(frames)):
            v, u = np.nonzero(mask[t] & (d[t] > 0))
            ui, vi = int(round(uv[t, 0])), int(round(uv[t, 1]))
            in_mask += int(0 <= ui < size and 0 <= vi < size and mask[t, vi, ui])
            if len(u) < 20:
                continue
            pc = (np.linalg.inv(K) @ np.stack([u, v, np.ones_like(u)]).astype(np.float64)) * d[t, v, u]
            pw = (E_inv[:3, :3] @ pc).T + E_inv[:3, 3]
            errs.append(np.linalg.norm(pw.mean(0) - cube_pose[t, :3]))
        sanity[c] = dict(frames=len(frames), frames_cube_visible=len(errs), frames_dot_on_cube=in_mask,
                         lifted_centroid_err_cm_mean=float(np.mean(errs) * 100) if errs else None,
                         lifted_centroid_err_cm_max=float(np.max(errs) * 100) if errs else None)
        print(f"  {c}: {sanity[c]}", flush=True)

    with open(f"{out_dir}/meta.json", "w") as f:
        json.dump(dict(env_id=env_id, episode_id=ep_meta["episode_id"], episode_seed=ep_meta["episode_seed"],
                       n_frames=len(states), fps=fps, image_size=size, cube_half_size=0.02, cam_seed=cam_seed,
                       cube_segmentation_id=cube_id, segmentation_ids=seg_ids, sanity=sanity), f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=["PushCube-v1", "PickCube-v1"], default="PushCube-v1")
    ap.add_argument("--demo", default=None, help="demo file (default: the task's converted motion-planning demos)")
    ap.add_argument("--out", default="data/recon_check")
    ap.add_argument("--n-episodes", type=int, default=10)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n-cams", type=int, default=3)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0, help="base seed for camera sampling")
    args = ap.parse_args()
    args.demo = args.demo or os.path.expanduser(f"~/.maniskill/demos/{args.env}/motionplanning/trajectory.state.pd_ee_delta_pos.physx_cpu.h5")

    with open(args.demo.replace(".h5", ".json")) as f:
        episodes = json.load(f)["episodes"]
    os.makedirs(args.out, exist_ok=True)
    with open(f"{args.out}/CONVENTIONS.md", "w") as f:
        f.write(CONVENTIONS)
    with h5py.File(args.demo, "r") as h5:
        for ep in episodes[args.start:args.start + args.n_episodes]:
            eid = ep["episode_id"]
            print(f"episode {eid} (seed {ep['episode_seed']}, {ep['elapsed_steps']} steps)", flush=True)
            render_episode(h5[f"traj_{eid}"], ep, f"{args.out}/ep_{eid:03d}", args.n_cams,
                           cam_seed=args.seed * 100000 + eid, size=args.size, fps=args.fps, env_id=args.env)
    print(f"done -> {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
