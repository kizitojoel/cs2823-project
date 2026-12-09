"""Small trunk + heads policy for PushCube-v1 or PickCube-v1 (state inputs, --env): train, then evaluate in simulation.

Inputs (14 numbers, all recoverable from a video in principle): gripper-tip position, cube position relative to the
gripper tip, cube quaternion, goal position relative to the cube, gripper width.  Robot joint angles/velocities are deliberately NOT used.

  trunk (MLP) --> action head     : next 8 robot actions            (trained on robot demos only)
              +-> trajectory head : next 8 steps of gripper-tip position change, gripper width and the 3D motion
                                    of 32 cube keypoints            (trained on action-free "video" demos)
Test time uses the action head only.

Conditions (--cond):
  robot : robot demos only (trajectory head off)                       -> baseline
  gt    : robot demos + true 3D labels from 300 action-free demos       -> upper bound
          (--label-noise-cm / --label-scale-sd / --label-bias-cm add synthetic error, for the noise curve;
           --label-rot-deg / --label-motion-scale imitate the two errors seen in RGB-only labels)
  recon : robot demos + labels reconstructed from rendered videos (--video-labels, see exp/build_labels.py)
Head designs (--design): B = trajectory head sees video demos only; C = it also sees the robot demos' states.

Each run writes results/<run_id>/{config.yaml,metrics.json}.  Run under SLURM: sbatch exp/train_policy.sbatch ...
"""
import argparse
import json
import os
import time

import h5py
import numpy as np
import torch
import torch.nn as nn
import yaml

H = 8                        # prediction horizon (steps)
N_KP = 32                    # cube keypoints
CUBE_HALF = 0.02
POS_SCALE, DELTA_SCALE, WIDTH_SCALE = 10.0, 20.0, 25.0   # fixed input/target scaling (no data-dependent statistics)
ROBOT_POOL = np.arange(0, 500)       # demo ids robot demos are drawn from
VIDEO_POOL = np.arange(600, 900)     # 300 disjoint demo ids used as action-free "videos"
EVAL_SEED0 = 100000                  # evaluation episodes use env seeds EVAL_SEED0 + i (demos use seeds < 1000)
# layout of ManiSkill's state observation.  PushCube-v1 (35-d): qpos 0:9, qvel 9:18, tcp_pose 18:25, goal 25:28, cube 28:35
QPOS, TCP, GOAL, CUBE = slice(0, 9), slice(18, 25), slice(25, 28), slice(28, 35)
GOAL_ACTOR, DIST_DIMS = "goal_region", 2     # distance to the goal is measured in the table plane for pushing
# PickCube-v1 (42-d): qpos 0:9, qvel 9:18, is_grasped 18, tcp_pose 19:26, goal 26:29, cube 29:36, two relative vectors 36:42
LAYOUTS = {"PushCube-v1": (slice(18, 25), slice(25, 28), slice(28, 35), "goal_region", 2),
           "PickCube-v1": (slice(19, 26), slice(26, 29), slice(29, 36), "goal_site", 3)}


def set_env(env_id):
    global TCP, GOAL, CUBE, GOAL_ACTOR, DIST_DIMS
    TCP, GOAL, CUBE, GOAL_ACTOR, DIST_DIMS = LAYOUTS[env_id]


def keypoints_local():
    """32 fixed points on the cube surface (cube frame): the 8 corners + 24 random face points."""
    rng = np.random.default_rng(0)
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)
    pts = rng.uniform(-1, 1, (N_KP - 8, 3)); ax = rng.integers(0, 3, N_KP - 8)
    pts[np.arange(N_KP - 8), ax] = rng.choice([-1, 1], N_KP - 8)
    return np.concatenate([corners, pts]) * CUBE_HALF


def quat_rotate(q, p):
    """Rotate points p (K,3) by quaternions q (T,4, scalar first) -> (T,K,3)."""
    w, v = q[:, None, :1], q[:, None, 1:]
    p = np.broadcast_to(p[None], (len(q),) + p.shape)
    t = 2 * np.cross(v, p)
    return p + w * t + np.cross(v, t)


def quat_mul(a, b):
    """Hamilton product of quaternions (T,4), scalar first: rotation b followed by rotation a."""
    aw, av, bw, bv = a[:, :1], a[:, 1:], b[:, :1], b[:, 1:]
    return np.concatenate([aw * bw - (av * bv).sum(1, keepdims=True), aw * bv + bw * av + np.cross(av, bv)], 1)


def features(tcp_pos, cube_pose, goal, width):
    """Policy input from raw quantities (numpy or torch, last dim = feature).

    Positions are given relative to each other (cube w.r.t. gripper tip, goal w.r.t. cube) so the policy does not have
    to memorise absolute table locations; the gripper tip's absolute position is kept for height and workspace limits.
    """
    cat = torch.cat if isinstance(tcp_pos, torch.Tensor) else np.concatenate
    cube_pos, quat = cube_pose[..., :3], cube_pose[..., 3:]
    sign = (quat[..., :1] >= 0) * 2.0 - 1.0                     # q and -q are the same rotation: keep w >= 0
    return cat([tcp_pos * POS_SCALE, (cube_pos - tcp_pos) * POS_SCALE, quat * sign, (goal - cube_pos) * POS_SCALE,
                width * WIDTH_SCALE], -1)


def load_demo(h5, eid, check=False):
    g = h5[f"traj_{eid}"]; obs = g["obs"][:].astype(np.float64)
    if check:  # make sure the observation layout assumed above is right
        es = g["env_states"]
        assert np.allclose(obs[:, CUBE], es["actors/cube"][:, :7], atol=1e-4), "cube pose slice is wrong"
        assert np.allclose(obs[:, GOAL], es[f"actors/{GOAL_ACTOR}"][:, :3], atol=1e-4), "goal slice is wrong"
        dq = np.abs(obs[:, QPOS] - es["articulations/panda"][:, 13:22]).max()   # joint angles: recorded obs vs saved sim state
        print(f"    layout check ok (cube, goal exact; joint angles differ by at most {dq:.4f} rad)", flush=True)
        assert dq < 0.05, "qpos slice is wrong"
    return dict(tcp=obs[:, TCP][:, :3], cube=obs[:, CUBE], goal=obs[:, GOAL], width=obs[:, QPOS][:, 7:9].sum(1, keepdims=True),
                actions=g["actions"][:].astype(np.float64))


def sample_camera_eye(rng):
    """A camera position like the ones exp/render_videos.py samples (used to model depth-scale error)."""
    r, az, el = rng.uniform(0.7, 1.1), np.deg2rad(rng.uniform(-110, 110)), np.deg2rad(rng.uniform(20, 60))
    return np.array([0.05, 0.0, 0.05]) + r * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])


def look_at_camera(eye, target=(0.05, 0.0, 0.05)):
    """(eye, R) for a camera at eye looking at the workspace; rows of R are the camera's right, down and forward axes."""
    f = np.asarray(target) - eye; f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r)
    return eye, np.stack([r, np.cross(f, r), f])


def project(p, cam):
    """World points (...,3) -> normalised image coordinates (...,2) (focal length 1)."""
    q = (p - cam[0]) @ cam[1].T
    return q[..., :2] / q[..., 2:]


def corrupt(demo, args, rng, diag=None):
    """Synthetic reconstruction error on one action-free demo (a "video"). The kinds can be combined.

    diag: this demo's row from exp/diagnose_labels.py (travel_ratio, side_drift_cm, up_drift_cm), for --label-diag.
    """
    d = dict(demo, tcp=demo["tcp"].copy(), cube=demo["cube"].copy(), goal=demo["goal"].copy())
    c = demo["cube"][:, :3]; dt = c[-1] - c[0]; total = max(float(np.linalg.norm(dt[:2])), 1e-9)
    u = np.array([dt[0], dt[1], 0.0]) / total; side = np.array([-u[1], u[0], 0.0])
    along = (c - c[0]) @ u                                   # true progress of the cube along its push (m), per frame
    if diag is not None and np.isfinite(diag["travel_ratio"]):
        # the measured error of this video's RGB-only cube path, as a linear function of the true progress:
        # travel along the push shrunk to travel_ratio, plus the measured sideways and upward drift at the end
        drift = diag["side_drift_cm"] / 100 * side + diag["up_drift_cm"] / 100 * np.array([0, 0, 1.0])
        d["cube"][:, :3] = c + (diag["travel_ratio"] - 1) * along[:, None] * u + np.clip(along / total, 0, 1)[:, None] * drift
    if args.label_motion_scale != 1:   # travel shrunk/stretched about the first frame (RGB-only labels underestimate cube travel)
        for k in (("cube", "tcp") if args.label_motion_target == "both" else ("cube",)):
            d[k][:, :3] = d[k][:1, :3] + args.label_motion_scale * (d[k][:, :3] - d[k][:1, :3])
    if args.label_lift_frac != 0:      # the cube rises off the table in proportion to how far it has really been pushed
        d["cube"][:, 2] += args.label_lift_frac * along
    if args.label_rot_deg > 0:         # cube orientation error with a mean angle of label_rot_deg over the video
        T = len(d["cube"]); sd = np.deg2rad(args.label_rot_deg) / np.sqrt(2 / np.pi)       # half-normal with that mean
        if args.label_rot_mode == "frame":   # independent random rotation in every frame
            axis, ang = rng.normal(size=(T, 3)), np.abs(rng.normal(0, sd, T))
        else:                                # drift: zero in the first frame, growing linearly about one axis per video
            axis, ang = np.tile(rng.normal(size=3), (T, 1)), 2 * np.abs(rng.normal(0, sd)) * np.linspace(0, 1, T)
        axis /= np.linalg.norm(axis, axis=1, keepdims=True)
        err = np.concatenate([np.cos(ang / 2)[:, None], np.sin(ang / 2)[:, None] * axis], 1)
        d["cube"][:, 3:] = quat_mul(err, d["cube"][:, 3:])
    if args.label_scale_sd > 0:   # per-video depth-scale error: the whole scene is stretched along rays from the camera
        eye, sc = sample_camera_eye(rng), 1 + rng.normal(0, args.label_scale_sd)
        d["tcp"] = eye + sc * (d["tcp"] - eye); d["goal"] = eye + sc * (d["goal"] - eye)
        d["cube"][:, :3] = eye + sc * (d["cube"][:, :3] - eye)
    if args.label_bias_cm > 0:    # per-video constant offsets, independent for the gripper and the cube
        d["tcp"] += rng.normal(0, args.label_bias_cm / 100, 3); d["cube"][:, :3] += rng.normal(0, args.label_bias_cm / 100, 3)
    if args.label_noise_cm > 0:   # independent Gaussian position error on every frame
        d["tcp"] += rng.normal(0, args.label_noise_cm / 100, d["tcp"].shape)
        d["cube"][:, :3] += rng.normal(0, args.label_noise_cm / 100, (len(d["cube"]), 3))
    return d


def make_samples(demo, kp_local, cam=None, label_dim="3d"):
    """One demo -> (inputs (T,14), action chunks (T,H*4), trajectory targets (T,H*(3+1+N_KP*3))).

    2D baselines (cam given): the targets are image-plane quantities seen from that camera instead of 3D motion.
    "2dtrack": 2D motion of the gripper tip and of the 32 keypoints (ATM-style);  "2dbox": 2D motion of the gripper tip
    and the change of the cube's bounding box (HPT-style).  The inputs are unchanged.

    If the demo has a per-frame "valid" mask (reconstructed labels), samples whose 8-step window touches an
    invalid frame are dropped.
    """
    tcp, cube, width, act = demo["tcp"], demo["cube"], demo["width"], demo["actions"]
    T = len(act)
    x = features(tcp[:T], cube[:T], demo["goal"][:T], width[:T])
    kp = quat_rotate(cube[:, 3:], kp_local) + cube[:, None, :3]                       # (T+1,K,3) world
    idx = np.minimum(np.arange(T)[:, None] + np.arange(1, H + 1)[None], T)            # future frames, clamped at the end
    ee = (tcp[idx] - tcp[:T, None]) * DELTA_SCALE                                     # (T,H,3)
    wd = width[idx] * WIDTH_SCALE                                                     # (T,H,1)
    km = (kp[idx] - kp[:T, None]).reshape(T, H, -1) * DELTA_SCALE                     # (T,H,K*3)
    if cam is not None:
        tcp2, kp2 = project(tcp, cam), project(kp, cam)                               # (T+1,2), (T+1,K,2)
        ee = (tcp2[idx] - tcp2[:T, None]) * DELTA_SCALE
        if label_dim == "2dbox":
            kp2 = np.concatenate([kp2.min(1), kp2.max(1)], -1)                        # (T+1,4) box corners
        km = (kp2[idx] - kp2[:T, None]).reshape(T, H, -1) * DELTA_SCALE
    pad = np.concatenate([act, np.tile(np.array([[0, 0, 0, act[-1, 3]]]), (H, 1))])   # after the demo ends: stay still
    a = pad[np.arange(T)[:, None] + np.arange(H)[None]]                               # (T,H,4)
    keep = np.ones(T, bool) if demo.get("valid") is None else demo["valid"][:T] & demo["valid"][idx].all(1)
    return x[keep], a.reshape(T, -1)[keep], np.concatenate([ee, wd, km], -1).reshape(T, -1)[keep]


def idm_features(tcp):
    """Per step: gripper-tip displacement over the next step and over the previous one (T,6), plus a constant."""
    nxt = tcp[1:] - tcp[:-1]; prv = np.concatenate([np.zeros((1, 3)), nxt[:-1]])
    return np.concatenate([nxt, prv, np.ones((len(nxt), 1))], 1) * np.array([DELTA_SCALE] * 6 + [1.0])


def fit_idm(robot_demos):
    """Linear inverse dynamics from the robot demos only: gripper-tip motion -> the xyz action that caused it.

    Used to turn action-free gripper trajectories into pseudo-actions. The gripper command is not observable from
    motion; it is set to the robot demos' mean command."""
    F = np.concatenate([idm_features(d["tcp"]) for d in robot_demos]); A = np.concatenate([d["actions"] for d in robot_demos])
    W = np.linalg.lstsq(F, A[:, :3], rcond=None)[0]
    r2 = 1 - ((F @ W - A[:, :3]) ** 2).sum() / ((A[:, :3] - A[:, :3].mean(0)) ** 2).sum()
    return W, float(A[:, 3].mean()), float(r2)


def pseudo_actions(tcp, W, grip):
    a = np.clip(idm_features(tcp) @ W, -1, 1)
    return np.concatenate([a, np.full((len(a), 1), grip)], 1)


def mlp(d_in, d_out, hidden, n_hidden):
    layers, d = [], d_in
    for _ in range(n_hidden):
        layers += [nn.Linear(d, hidden), nn.ReLU()]; d = hidden
    return nn.Sequential(*layers, nn.Linear(d, d_out))


class Policy(nn.Module):
    def __init__(self, d_in=14, hidden=256, traj_dim=H * (3 + 1 + N_KP * 3)):
        super().__init__()
        self.trunk = nn.Sequential(mlp(d_in, hidden, hidden, 2), nn.ReLU())           # 3 layers, 256 features out
        self.action_head = mlp(hidden, H * 4, hidden, 1)
        self.traj_head = mlp(hidden, traj_dim, hidden, 1)


def train(args, n_demos, h5, device):
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    kp_local = keypoints_local()
    robot_ids = np.random.default_rng(args.seed).permutation(ROBOT_POOL)[:n_demos]   # nested: N=5 contains N=2
    cat = lambda parts: [torch.tensor(np.concatenate(p), dtype=torch.float32, device=device) for p in zip(*parts)]
    robot_demos = [load_demo(h5, i, check=(k == 0)) for k, i in enumerate(robot_ids)]
    xr, ar, yr = cat([make_samples(d, kp_local) for d in robot_demos])
    use_video = args.cond != "robot"; use_traj = use_video and args.video_use != "pseudo"
    use_pseudo = use_video and args.video_use != "traj"; idm_r2 = None
    if use_video:
        video_ids = np.arange(args.video_range[0], args.video_range[1]); parts = []
        labels = np.load(args.video_labels) if args.cond == "recon" else None
        diag = json.load(open(args.label_diag))["sets"][args.label_diag_set]["per_demo"] if args.label_diag else {}
        if use_pseudo:
            W_idm, grip, idm_r2 = fit_idm(robot_demos); print(f"    inverse dynamics fit on robot demos: R2 {idm_r2:.3f}", flush=True)
        for i in video_ids:
            demo = load_demo(h5, i)
            if labels is None:
                assert not args.label_diag or str(i) in diag, f"no diagnosis row for demo {i}"
                demo = corrupt(demo, args, rng, diag.get(str(i)))
            elif f"tcp_{i}" in labels:   # reconstructed gripper-tip and cube trajectories replace the true ones
                assert len(labels[f"tcp_{i}"]) == len(demo["tcp"]), f"label length mismatch for demo {i}"
                true = dict(tcp=demo["tcp"], cube=demo["cube"])
                demo.update(tcp=labels[f"tcp_{i}"].astype(np.float64), cube=labels[f"cube_{i}"].astype(np.float64),
                            valid=labels[f"valid_{i}"].astype(bool))
                if "tcp" in args.label_true:       # diagnostic: put the true value back for one component at a time
                    demo["tcp"] = true["tcp"]
                if "cubepos" in args.label_true:
                    demo["cube"][:, :3] = true["cube"][:, :3]
                if "rot" in args.label_true:
                    demo["cube"][:, 3:] = true["cube"][:, 3:]
            else:
                continue
            if use_pseudo:   # actions inferred from the (labelled) gripper-tip path; the true actions are never used
                demo["actions"] = pseudo_actions(demo["tcp"], W_idm, grip)
            cam = None if args.label_dim == "3d" else look_at_camera(sample_camera_eye(np.random.default_rng([args.seed, int(i)])))
            parts.append(make_samples(demo, kp_local, cam, args.label_dim))
        n_videos = len(parts); xv, av, yv = cat(parts)
        if args.shuffle_labels:  # control: targets no longer correspond to their inputs (no usable information)
            yv = yv[torch.randperm(len(yv), device=device)]
        if args.design == "C":
            xv, yv = torch.cat([xv, xr]), torch.cat([yv, yr])
    model = Policy(traj_dim=yv.shape[1]).to(device) if use_video else Policy().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    log = {}
    for step in range(args.steps):
        i = torch.randint(len(xr), (args.batch,), device=device)
        la = nn.functional.mse_loss(model.action_head(model.trunk(xr[i])), ar[i]); loss = la; lt = torch.zeros(())
        if use_video:
            j = torch.randint(len(xv), (args.batch,), device=device); fv = model.trunk(xv[j])
            if use_traj:
                lt = nn.functional.mse_loss(model.traj_head(fv), yv[j]); loss = loss + args.traj_weight * lt
            if use_pseudo:   # the action head also learns from the videos' pseudo-actions
                loss = loss + nn.functional.mse_loss(model.action_head(fv), av[j])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % max(1, args.steps // 5) == 0 or step == args.steps - 1:
            log[step] = dict(action_loss=la.item(), traj_loss=lt.item())
            print(f"    step {step:6d}  action loss {la.item():.5f}  traj loss {lt.item():.5f}", flush=True)
    return model, dict(robot_demo_ids=robot_ids.tolist(), n_robot_samples=len(xr), n_video_samples=len(xv) if use_video else 0,
                       n_videos=n_videos if use_video else 0, idm_r2=idm_r2,
                       train_log=log)


@torch.no_grad()
def evaluate(model, env, args, device):
    model.eval(); eps, traces = [], []
    for i in range(args.n_eval):
        obs, _ = env.reset(seed=args.eval_seed0 + i)
        plan, once, min_d, tr = [], False, np.inf, []
        for _ in range(args.eval_steps):
            if not plan:
                o = torch.as_tensor(obs, dtype=torch.float32, device=device).reshape(-1)
                x = features(o[TCP][:3], o[CUBE], o[GOAL], o[QPOS][7:9].sum(0, keepdim=True))
                plan = list(model.action_head(model.trunk(x[None]))[0].reshape(H, 4)[:args.exec_horizon].clamp(-1, 1).cpu().numpy())
            act = plan.pop(0)
            if i < args.trace:  # state before the action, and the action taken
                o = torch.as_tensor(obs).reshape(-1).cpu().numpy(); tr.append(np.concatenate([o[TCP][:3], o[CUBE][:3], o[GOAL], o[QPOS][7:9], act]))
            obs, _, _, _, info = env.step(act)
            o = torch.as_tensor(obs).reshape(-1).cpu().numpy()
            d = float(np.linalg.norm(o[CUBE][:DIST_DIMS] - o[GOAL][:DIST_DIMS])); min_d = min(min_d, d)
            once = once or bool(torch.as_tensor(info["success"]).reshape(-1)[0])
        if tr:
            traces.append(np.stack(tr))
        eps.append(dict(success_once=once, success_at_end=bool(torch.as_tensor(info["success"]).reshape(-1)[0]),
                        final_dist_cm=d * 100, min_dist_cm=min_d * 100))
    agg = lambda k: float(np.mean([e[k] for e in eps]))
    return dict(success_once=agg("success_once"), success_at_end=agg("success_at_end"), final_dist_cm_mean=agg("final_dist_cm"),
                final_dist_cm_median=float(np.median([e["final_dist_cm"] for e in eps])), min_dist_cm_mean=agg("min_dist_cm"),
                n_eval=len(eps), episodes=eps), traces


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=sorted(LAYOUTS), default="PushCube-v1")
    ap.add_argument("--demo", default=None, help="demo file (default: the task's converted motion-planning demos)")
    ap.add_argument("--exp", default="pilot"); ap.add_argument("--stamp", default=time.strftime("%Y%m%d-%H%M"))
    ap.add_argument("--cond", choices=["robot", "gt", "recon"], default="robot")
    ap.add_argument("--video-range", type=int, nargs=2, default=[int(VIDEO_POOL[0]), int(VIDEO_POOL[-1]) + 1], help="demo ids [a, b) used as videos")
    ap.add_argument("--video-labels", default=None, help="npz of reconstructed labels (cond recon), from exp/build_labels.py")
    ap.add_argument("--label-name", default="", help="short name of the reconstructed label set, used in the run id")
    ap.add_argument("--label-scale-sd", type=float, default=0.0, help="per-video depth-scale error (sd of the scale factor)")
    ap.add_argument("--label-bias-cm", type=float, default=0.0, help="per-video constant offset (sd, cm), separate for gripper and cube")
    ap.add_argument("--label-rot-deg", type=float, default=0.0, help="cube orientation error, mean angle in degrees")
    ap.add_argument("--label-rot-mode", choices=["frame", "drift"], default="frame", help="independent per frame, or growing from 0 over the video")
    ap.add_argument("--label-motion-scale", type=float, default=1.0, help="scale travel about the first frame (0.68 = shrunk to 68%%)")
    ap.add_argument("--label-motion-target", choices=["cube", "both"], default="cube", help="shrink the cube's travel only, or the gripper's too")
    ap.add_argument("--label-lift-frac", type=float, default=0.0, help="cube height error: rises by this fraction of its true travel")
    ap.add_argument("--label-diag", default=None, help="metrics.json of exp/diagnose_labels.py: give every video its measured cube-path error")
    ap.add_argument("--label-diag-set", default="rgb", help="which label set of --label-diag to imitate")
    ap.add_argument("--video-use", choices=["traj", "pseudo", "both"], default="traj",
                    help="what the videos train: the trajectory head, the action head through pseudo-actions (inverse dynamics), or both")
    ap.add_argument("--label-true", nargs="*", default=[], choices=["rot", "tcp", "cubepos"],
                    help="cond recon: replace these components of the reconstructed labels by the true values")
    ap.add_argument("--label-dim", choices=["3d", "2dtrack", "2dbox"], default="3d",
                    help="2D baselines: trajectory targets are image-plane tracks / boxes from one random camera per video")
    ap.add_argument("--design", choices=["B", "C"], default="B")
    ap.add_argument("--n-demos", type=int, nargs="+", default=[25])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--label-noise-cm", type=float, default=0.0)
    ap.add_argument("--shuffle-labels", action="store_true", help="control: randomly permute the video targets across samples")
    ap.add_argument("--steps", type=int, default=1000); ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--traj-weight", type=float, default=1.0)
    ap.add_argument("--n-eval", type=int, default=100); ap.add_argument("--eval-steps", type=int, default=100)
    ap.add_argument("--exec-horizon", type=int, default=4, help="actions executed from each predicted chunk of 8")
    ap.add_argument("--eval-seed0", type=int, default=EVAL_SEED0, help="first env seed of the evaluation episodes (use 200000 for validation)")
    ap.add_argument("--trace", type=int, default=0, help="save gripper/cube/action traces for the first N evaluation episodes")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    assert args.label_dim == "3d" or args.design == "B", "2D labels are implemented for design B only"
    assert args.video_use == "traj" or (args.design == "B" and args.label_dim == "3d"), "pseudo-actions: design B, 3D labels only"

    set_env(args.env)
    args.demo = args.demo or os.path.expanduser(f"~/.maniskill/demos/{args.env}/motionplanning/trajectory.state.pd_ee_delta_pos.physx_cpu.h5")
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401  (registers the tasks)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    env = gym.make(args.env, obs_mode="state", control_mode="pd_ee_delta_pos", sim_backend="physx_cpu",
                   num_envs=1, max_episode_steps=args.eval_steps)  # building the scene needs a GPU render device
    with h5py.File(args.demo, "r") as h5:
        for n in args.n_demos:
            tag = "robot"
            if args.cond != "robot":
                tag = (f"gt{args.design}" if args.cond == "gt" else f"recon{args.design}-{args.label_name}")
                tag += f"-noise{args.label_noise_cm:g}cm" if args.label_noise_cm else ""
                tag += f"-{args.label_dim}" if args.label_dim != "3d" else ""
                tag += "-true" + "".join(k.capitalize() for k in ("rot", "tcp", "cubepos") if k in args.label_true) if args.label_true else ""
                tag += f"-rot{args.label_rot_deg:g}{args.label_rot_mode}" if args.label_rot_deg else ""
                tag += f"-motion{args.label_motion_scale:g}{args.label_motion_target}" if args.label_motion_scale != 1 else ""
                tag += f"-lift{args.label_lift_frac:g}" if args.label_lift_frac else ""
                tag += f"-diag{args.label_diag_set}" if args.label_diag else ""
                tag += f"-scale{args.label_scale_sd:g}" if args.label_scale_sd else ""
                tag += f"-bias{args.label_bias_cm:g}cm" if args.label_bias_cm else ""
                tag += "-shuffled" if args.shuffle_labels else ""
                tag += {"traj": "", "pseudo": "-pa", "both": "-patraj"}[args.video_use]
                tag += f"-v{args.video_range[1] - args.video_range[0]}" if args.video_range != [600, 900] else ""
            tag += f"-steps{args.steps}" if args.steps != 1000 else ""
            run_id = f"{args.exp}-{tag}-N{n}-s{args.seed}_{args.stamp}"
            print(f"== {run_id} (device {device})", flush=True); t0 = time.time()
            model, info = train(args, n, h5, device); t1 = time.time()
            m, traces = evaluate(model, env, args, device)
            out = os.path.join(args.results, run_id); os.makedirs(out, exist_ok=True)
            if traces:  # columns: tcp xyz, cube xyz, goal xyz, finger qpos (2), action (4)
                np.savez_compressed(f"{out}/trace.npz", **{f"ep{k}": t for k, t in enumerate(traces)})
            cfg = dict(vars(args), n_demos=n, run_id=run_id, env_id=args.env, horizon=H, n_keypoints=N_KP,
                       slurm_job=os.environ.get("SLURM_JOB_ID"))
            yaml.safe_dump(cfg, open(f"{out}/config.yaml", "w"))
            json.dump(dict(method=tag, n_demos=n, seed=args.seed, **m, **info, train_seconds=t1 - t0, eval_seconds=time.time() - t1),
                      open(f"{out}/metrics.json", "w"), indent=1)
            print(f"   RESULT {tag} N={n}: success once {m['success_once']:.2f}, at end {m['success_at_end']:.2f}, "
                  f"final dist {m['final_dist_cm_mean']:.1f} cm (median {m['final_dist_cm_median']:.1f}), min dist {m['min_dist_cm_mean']:.1f} cm; "
                  f"train {t1 - t0:.0f}s eval {time.time() - t1:.0f}s", flush=True)
    env.close()


if __name__ == "__main__":
    main()
