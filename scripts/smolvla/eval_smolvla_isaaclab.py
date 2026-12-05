#!/usr/bin/env python3
"""Lebai LM3 + SmolVLA 25Hz Isaac Lab closed-loop evaluation (31D, no object position).

Clean, standalone dual-process evaluator aligned 1-to-1 with ACT Experiment 5
(`scripts/act/eval_act_isaaclab_25hz_noobject_position.py`):
  - Main process (`env_isaaclab`, Python 3.11): runs Isaac Lab `Isaac-Lift-Cube-Lebai-IK-Abs-v0`,
    reads 31D proprioception + 25Hz wrist/front RGB, applies identical safety filtering and
    geometric success evaluation, writes `summary.csv` & `steps.csv`.
  - Worker process (`.conda/smolvla_lebai`, Python 3.12): loads SmolVLA checkpoint and saved
    LeRobot pre/post-processors, manages action queue (`--action-steps`), returns 8D actions.

Usage (run under `env_isaaclab`):
    python scripts/smolvla/eval_smolvla_isaaclab.py \
        --checkpoint outputs/train/smolvla_lebai_25hz_31d/checkpoints/020000/pretrained_model \
        --action-steps 40 \
        --num-episodes 100 \
        --output-dir outputs/eval/smolvla_25hz_31d_n40 \
        --headless
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import socket
import struct
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SMOLVLA_PYTHON = ROOT / ".conda/smolvla_lebai/bin/python"

ENV_ID = "Isaac-Lift-Cube-Lebai-IK-Abs-v0"
DEFAULT_TASK = "Pick up the cube and place it into the tray."

JOINT_NAMES = [
    "joint_1",
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "joint_6",
    "gripper_l_joint1",
    "gripper_l_joint2",
    "gripper_r_joint1",
    "gripper_r_joint2",
    "gripper_l_joint_finger",
    "gripper_r_joint_finger",
]

STATE_NAMES = (
    [f"qpos_{name}" for name in JOINT_NAMES]
    + [f"qvel_{name}" for name in JOINT_NAMES]
    + ["ee_x", "ee_y", "ee_z", "ee_qw", "ee_qx", "ee_qy", "ee_qz"]
)

ACTION_NAMES = ["x", "y", "z", "qw", "qx", "qy", "qz", "gripper"]

DATASET_FEATURES = {
    "observation.state": {"dtype": "float32", "shape": (31,), "names": STATE_NAMES},
    "observation.images.wrist": {
        "dtype": "video",
        "shape": (180, 320, 3),
        "names": ["height", "width", "channels"],
    },
    "observation.images.front": {
        "dtype": "video",
        "shape": (180, 320, 3),
        "names": ["height", "width", "channels"],
    },
    "action": {"dtype": "float32", "shape": (8,), "names": ACTION_NAMES},
}


# ============================================================
# Local TCP framing (localhost only)
# ============================================================


def send_packet(sock: socket.socket, obj: dict) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack("!Q", len(payload)))
    sock.sendall(payload)


def recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("SmolVLA inference worker disconnected")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_packet(sock: socket.socket) -> dict:
    size = struct.unpack("!Q", recv_exact(sock, 8))[0]
    if size > 20 * 1024 * 1024:
        raise ValueError(f"Invalid packet size: {size}")
    return pickle.loads(recv_exact(sock, size))


# ============================================================
# Inference worker (runs in SmolVLA Python 3.12 env)
# ============================================================


def run_inference_worker(args: argparse.Namespace) -> None:
    import numpy as np
    import torch
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.utils import build_inference_frame

    checkpoint = args.checkpoint.expanduser().resolve()
    if not (checkpoint / "model.safetensors").is_file():
        raise FileNotFoundError(f"SmolVLA weights not found: {checkpoint}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmolVLAPolicy.from_pretrained(str(checkpoint), local_files_only=True).to(device).eval()

    state_feat = model.config.input_features.get("observation.state")
    if state_feat is None or tuple(state_feat.shape) != (31,):
        raise ValueError(f"Expected 31D state feature, got {state_feat}")
    action_feat = model.config.output_features.get("action")
    if action_feat is None or tuple(action_feat.shape) != (8,):
        raise ValueError(f"Expected 8D action feature, got {action_feat}")

    if args.action_steps is not None:
        if not (1 <= args.action_steps <= model.config.chunk_size):
            raise ValueError(
                f"--action-steps ({args.action_steps}) must be in [1, {model.config.chunk_size}]"
            )
        model.config.n_action_steps = args.action_steps
        model.reset()
        if model._queues["action"].maxlen != args.action_steps:
            raise RuntimeError(
                f"Action queue maxlen mismatch: {model._queues['action'].maxlen} vs {args.action_steps}"
            )

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=model.config,
        pretrained_path=str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )

    use_bf16 = (not args.no_bf16) and (device.type == "cuda")
    print(
        f"[SMOLVLA WORKER] Loaded {checkpoint.name} | device={device} | bf16={use_bf16} | "
        f"chunk_size={model.config.chunk_size} | n_action_steps={model.config.n_action_steps}",
        flush=True,
    )

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", args.port))
    server.listen(1)

    try:
        conn, _ = server.accept()
        with conn:
            conn.settimeout(120)
            send_packet(
                conn,
                {
                    "status": "ready",
                    "device": str(device),
                    "bf16": use_bf16,
                    "chunk_size": model.config.chunk_size,
                    "n_action_steps": model.config.n_action_steps,
                },
            )
            while True:
                req = recv_packet(conn)
                cmd = req["cmd"]
                if cmd == "close":
                    send_packet(conn, {"status": "closed"})
                    break
                if cmd == "reset":
                    ep_seed = req.get("seed")
                    if ep_seed is not None:
                        torch.manual_seed(int(ep_seed))
                        torch.cuda.manual_seed_all(int(ep_seed))
                        np.random.seed(int(ep_seed))
                    model.reset()
                    preprocessor.reset()
                    postprocessor.reset()
                    send_packet(conn, {"status": "reset_ok"})
                    continue
                if cmd != "infer":
                    raise ValueError(f"Unknown command: {cmd}")

                try:
                    raw = req["observation"]
                    state = np.asarray(raw["state"], dtype=np.float32)
                    wrist = np.frombuffer(raw["wrist"], dtype=np.uint8).reshape(180, 320, 3)
                    front = np.frombuffer(raw["front"], dtype=np.uint8).reshape(180, 320, 3)
                    if state.shape != (31,) or not np.isfinite(state).all():
                        raise ValueError(f"Invalid 31D state: shape={state.shape}")
                    if wrist.shape != (180, 320, 3) or front.shape != (180, 320, 3):
                        raise ValueError(f"Invalid camera shapes: wrist={wrist.shape}, front={front.shape}")

                    values = {name: float(state[i]) for i, name in enumerate(STATE_NAMES)}
                    values["wrist"] = wrist
                    values["front"] = front

                    frame = build_inference_frame(
                        observation=values,
                        device=device,
                        ds_features=DATASET_FEATURES,
                        task=args.task,
                    )
                    t0 = time.perf_counter()
                    with torch.inference_mode():
                        processed = preprocessor(frame)
                        if use_bf16:
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                action = model.select_action(processed)
                        else:
                            action = model.select_action(processed)
                        action = postprocessor(action)
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                    infer_s = time.perf_counter() - t0

                    if isinstance(action, dict):
                        action = action["action"]
                    action_np = action.reshape(-1).detach().float().cpu().numpy()
                    if action_np.shape != (8,) or not np.isfinite(action_np).all():
                        raise ValueError(f"Malformed action output: {action_np}")

                    send_packet(
                        conn,
                        {"status": "ok", "action": action_np.tolist(), "inference_s": infer_s},
                    )
                except Exception:
                    err = traceback.format_exc()
                    print(f"\n[SMOLVLA WORKER][ERROR]\n{err}", file=sys.stderr, flush=True)
                    send_packet(conn, {"status": "error", "error": err})
    finally:
        server.close()


# ============================================================
# Client used inside Isaac Lab process
# ============================================================


class SmolVLAInferenceClient:
    def __init__(
        self,
        checkpoint: Path,
        smolvla_python: Path,
        port: int,
        action_steps: int | None,
        task: str,
        no_bf16: bool,
    ) -> None:
        self.checkpoint = str(checkpoint.expanduser().resolve())
        self.port = port
        self.sock: socket.socket | None = None
        self.info: dict = {}

        if not smolvla_python.is_file():
            raise FileNotFoundError(f"SmolVLA Python not found: {smolvla_python}")

        cmd = [
            str(smolvla_python),
            str(Path(__file__).resolve()),
            "--inference-worker",
            "--checkpoint",
            self.checkpoint,
            "--port",
            str(port),
            "--task",
            task,
        ]
        if action_steps is not None:
            cmd.extend(["--action-steps", str(action_steps)])
        if no_bf16:
            cmd.append("--no-bf16")

        env = dict(os.environ)
        hf_home = env.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
        if (Path(hf_home) / "hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct").is_dir():
            env.setdefault("HF_HUB_OFFLINE", "1")
            env.setdefault("TRANSFORMERS_OFFLINE", "1")

        print("[MAIN] Starting SmolVLA worker:", " ".join(cmd), flush=True)
        self.process = subprocess.Popen(cmd, cwd=str(ROOT), env=env)
        self._connect()

    def _connect(self) -> None:
        for _ in range(360):
            if self.process.poll() is not None:
                raise RuntimeError("SmolVLA inference worker exited before connecting.")
            try:
                sock = socket.create_connection(("127.0.0.1", self.port), timeout=2)
                sock.settimeout(120)
                resp = recv_packet(sock)
                if resp.get("status") != "ready":
                    sock.close()
                    raise RuntimeError(f"Worker startup failed: {resp}")
                self.sock = sock
                self.info = resp
                print("[MAIN] SmolVLA worker ready:", resp, flush=True)
                return
            except (ConnectionRefusedError, OSError):
                time.sleep(0.5)
        raise TimeoutError("Timed out waiting for SmolVLA inference worker.")

    def reset(self, seed: int | None = None) -> None:
        send_packet(self.sock, {"cmd": "reset", "seed": seed})
        resp = recv_packet(self.sock)
        if resp.get("status") != "reset_ok":
            raise RuntimeError(resp)

    def infer(self, state, wrist, front) -> tuple[list[float], float]:
        send_packet(
            self.sock,
            {
                "cmd": "infer",
                "observation": {
                    "state": state.tolist(),
                    "wrist": wrist.tobytes(),
                    "front": front.tobytes(),
                },
            },
        )
        resp = recv_packet(self.sock)
        if resp.get("status") != "ok":
            raise RuntimeError(resp.get("error", str(resp)))
        return resp["action"], float(resp.get("inference_s", 0.0))

    def close(self) -> None:
        if self.sock is not None:
            try:
                send_packet(self.sock, {"cmd": "close"})
                recv_packet(self.sock)
            except Exception:
                pass
            self.sock.close()
            self.sock = None
        if self.process is not None:
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.terminate()


# ============================================================
# Isaac Lab helpers (identical semantics to ACT 25Hz 31D eval)
# ============================================================


def get_camera_rgb(camera):
    import numpy as np

    rgb = camera.data.output["rgb"][0]
    if hasattr(rgb, "detach"):
        rgb = rgb.detach().cpu().numpy()
    rgb = np.asarray(rgb)
    if rgb.shape != (180, 320, 3):
        raise ValueError(f"Unexpected camera shape: {rgb.shape}")
    if rgb.dtype != np.uint8:
        if np.issubdtype(rgb.dtype, np.floating):
            rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
        else:
            raise TypeError(f"Unexpected camera dtype: {rgb.dtype}")
    return np.ascontiguousarray(rgb)


def get_ee_pose(env):
    import numpy as np

    ee_sensor = env.unwrapped.scene["ee_frame"]
    env_origin = env.unwrapped.scene.env_origins[0]
    pos = (ee_sensor.data.target_pos_w[0, 0] - env_origin).detach().cpu().numpy().astype(np.float32)
    quat = ee_sensor.data.target_quat_w[0, 0].detach().cpu().numpy().astype(np.float32)
    return pos, quat


def get_tcp_hold_action(env):
    import torch

    ee_sensor = env.unwrapped.scene["ee_frame"]
    pos = ee_sensor.data.target_pos_w[..., 0, :].clone() - env.unwrapped.scene.env_origins
    quat = ee_sensor.data.target_quat_w[..., 0, :].clone()
    gripper = torch.ones((env.unwrapped.num_envs, 1), device=env.unwrapped.device)
    return torch.cat([pos, quat, gripper], dim=-1)


def get_observation(env):
    import numpy as np

    scene = env.unwrapped.scene
    robot = scene["robot"]
    qpos = robot.data.joint_pos[0].detach().cpu().numpy().astype(np.float32)
    qvel = robot.data.joint_vel[0].detach().cpu().numpy().astype(np.float32)
    ee_pos, ee_quat = get_ee_pose(env)
    state = np.concatenate([qpos, qvel, ee_pos, ee_quat]).astype(np.float32)
    if state.shape != (31,) or not np.isfinite(state).all():
        raise ValueError(f"Invalid 31D state: {state.shape}")
    wrist = get_camera_rgb(scene["wrist_camera"])
    front = get_camera_rgb(scene["front_camera"])
    return state, wrist, front


def get_object_state(env):
    import numpy as np

    obj = env.unwrapped.scene["object"]
    origin = env.unwrapped.scene.env_origins[0]
    pos = (obj.data.root_pos_w[0] - origin).detach().cpu().numpy().astype(np.float32)
    vel = None
    if hasattr(obj.data, "root_lin_vel_w"):
        vel = obj.data.root_lin_vel_w[0].detach().cpu().numpy()
    elif hasattr(obj.data, "root_vel_w"):
        vel = obj.data.root_vel_w[0, :3].detach().cpu().numpy()
    return pos, vel


def sanitize_action(
    raw_action,
    previous_position,
    previous_quaternion,
    policy_dt: float,
    max_ee_speed: float = 0.5,
    workspace_x_max: float = 0.52,
):
    import numpy as np

    action = np.asarray(raw_action, dtype=np.float32).reshape(-1).copy()
    if action.shape != (8,) or not np.isfinite(action).all():
        raise ValueError(f"Invalid action: {action}")

    workspace_min = np.array([-0.02, -0.35, 0.005], dtype=np.float32)
    workspace_max = np.array([workspace_x_max, 0.30, 0.32], dtype=np.float32)

    raw_pos = action[:3].copy()
    pos = np.clip(raw_pos, workspace_min, workspace_max)
    workspace_clipped = not np.allclose(raw_pos, pos, atol=1e-6)

    prev_pos = np.asarray(previous_position, dtype=np.float32)
    delta = pos - prev_pos
    dist = float(np.linalg.norm(delta))
    max_step = float(max_ee_speed) * float(policy_dt)
    speed_limited = False
    if dist > max_step and dist > 1e-8:
        pos = prev_pos + delta * (max_step / dist)
        speed_limited = True

    quat = action[3:7].copy()
    q_norm = float(np.linalg.norm(quat))
    quat_adjusted = False
    if q_norm < 1e-6:
        quat = np.asarray(previous_quaternion, dtype=np.float32).copy()
        quat_adjusted = True
    else:
        quat = quat / q_norm
    if np.dot(quat, previous_quaternion) < 0:
        quat = -quat
        quat_adjusted = True

    gripper = 1.0 if action[7] >= 0.0 else -1.0
    executed = np.concatenate([pos, quat, np.array([gripper], dtype=np.float32)]).astype(np.float32)
    flags = {
        "workspace_clipped": bool(workspace_clipped),
        "speed_limited": bool(speed_limited),
        "quaternion_adjusted": bool(quat_adjusted),
        "action_clipped": bool(workspace_clipped or speed_limited or quat_adjusted),
    }
    return executed, flags


def check_done(terminated, time_outs) -> tuple[bool, bool]:
    def _any(v) -> bool:
        if hasattr(v, "any"):
            v = v.any()
            return bool(v.item()) if hasattr(v, "item") else bool(v)
        return bool(v)

    return _any(terminated), _any(time_outs)


# ============================================================
# Main Isaac Lab evaluation loop
# ============================================================


def run_isaaclab(args: argparse.Namespace, simulation_app) -> None:
    import gymnasium as gym
    import numpy as np
    import torch
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    import act_manipulation.tasks.manager_based.lift.config.lebai_lm3  # noqa: F401

    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)

    env_cfg = parse_env_cfg(
        ENV_ID, device=args.device, num_envs=1, use_fabric=not args.disable_fabric
    )
    env_cfg.rerender_on_reset = True

    expected_period = 1.0 / args.policy_fps
    for cam in ("wrist_camera", "front_camera"):
        period = getattr(env_cfg.scene, cam).update_period
        if not np.isclose(period, expected_period, atol=1e-5):
            raise RuntimeError(
                f"{cam} update_period={period}s != policy period {expected_period}s"
            )

    control_dt = env_cfg.sim.dt * env_cfg.decimation
    policy_dt = 1.0 / args.policy_fps
    sim_steps_per_action = round(policy_dt / control_dt)
    if not np.isclose(sim_steps_per_action * control_dt, policy_dt, atol=1e-5):
        raise RuntimeError("Policy FPS is not an integer divisor of env control rate.")

    env = gym.make(ENV_ID, cfg=env_cfg)
    client = None
    try:
        env.reset()
        unwrapped = env.unwrapped
        actual_joints = list(unwrapped.scene["robot"].joint_names)
        if actual_joints != JOINT_NAMES:
            raise RuntimeError(f"Joint mismatch: {actual_joints} != {JOINT_NAMES}")

        client = SmolVLAInferenceClient(
            checkpoint=checkpoint,
            smolvla_python=args.smolvla_python,
            port=args.port,
            action_steps=args.action_steps,
            task=args.task,
            no_bf16=args.no_bf16,
        )

        if args.dry_run:
            if args.seed is not None:
                env.reset(seed=args.seed)
            client.reset(seed=args.seed)
            state, wrist, front = get_observation(env)
            raw, infer_s = client.infer(state, wrist, front)
            ee_pos, ee_quat = get_ee_pose(env)
            safe, flags = sanitize_action(
                raw, ee_pos, ee_quat, policy_dt, args.max_ee_speed, args.workspace_x_max
            )
            print(
                json.dumps(
                    {
                        "status": "dry_run_ok",
                        "worker": client.info,
                        "raw_action": raw,
                        "safe_action": safe.tolist(),
                        "flags": flags,
                        "inference_s": round(infer_s, 4),
                    },
                    indent=2,
                ),
                flush=True,
            )
            return

        output_dir = args.output_dir.expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        summary_path = output_dir / "summary.csv"
        steps_path = output_dir / "steps.csv"

        summary_fields = [
            "episode",
            "success",
            "termination_reason",
            "policy_steps",
            "sim_steps",
            "stable_steps",
            "initial_object_position",
            "final_object_position",
            "final_ee_position",
            "minimum_ee_object_center_distance",
            "max_object_z",
        ]
        step_fields = [
            "episode",
            "policy_step",
            "raw_action",
            "executed_action",
            "raw_target_position",
            "executed_target_position",
            "actual_ee_position",
            "actual_ee_quaternion_wxyz",
            "ee_object_center_distance",
            "ee_raw_target_distance",
            "ee_executed_target_distance",
            "workspace_clipped",
            "speed_limited",
            "quaternion_adjusted",
            "action_clipped",
            "object_position",
            "object_speed_displacement",
            "object_speed_physx",
            "gripper",
            "inside_tray",
            "inference_s",
        ]

        tray_center = np.array([args.tray_center_x, args.tray_center_y], dtype=np.float32)
        max_steps = min(
            args.max_policy_steps,
            int(max(0.0, env_cfg.episode_length_s - policy_dt - 0.2) * args.policy_fps),
        )

        total_success = 0
        total_episodes = 0
        all_infer_times = []

        with summary_path.open("w", newline="") as sf, steps_path.open("w", newline="") as stf:
            summary_writer = csv.DictWriter(sf, fieldnames=summary_fields)
            steps_writer = csv.DictWriter(stf, fieldnames=step_fields)
            summary_writer.writeheader()
            steps_writer.writeheader()

            for episode in range(args.num_episodes):
                if not simulation_app.is_running():
                    break

                ep_seed = None if args.seed is None else (args.seed + episode)
                if ep_seed is not None:
                    env.reset(seed=ep_seed)
                elif episode > 0:
                    env.reset()
                client.reset(seed=ep_seed)

                # Warm up cameras for 1 policy period
                hold_action = get_tcp_hold_action(env)
                for _ in range(sim_steps_per_action):
                    env.step(hold_action)

                prev_pos, prev_quat = get_ee_pose(env)
                init_obj_pos, _ = get_object_state(env)
                last_obj_pos = init_obj_pos.copy()

                stable_count = 0
                success = False
                reason = "max_policy_steps"
                min_ee_obj_dist = float("inf")
                max_obj_z = float(init_obj_pos[2])
                policy_steps = 0
                sim_steps = sim_steps_per_action

                for step_idx in range(max_steps):
                    if not simulation_app.is_running():
                        reason = "simulation_closed"
                        break

                    state, wrist, front = get_observation(env)
                    raw_action, infer_s = client.infer(state, wrist, front)
                    all_infer_times.append(infer_s)

                    raw_arr = np.asarray(raw_action, dtype=np.float32).reshape(8)
                    exec_arr, flags = sanitize_action(
                        raw_arr, prev_pos, prev_quat, policy_dt, args.max_ee_speed, args.workspace_x_max
                    )
                    prev_pos = exec_arr[:3].copy()
                    prev_quat = exec_arr[3:7].copy()

                    action_t = torch.as_tensor(exec_arr, dtype=torch.float32, device=unwrapped.device).view(1, 8)
                    term_flag = False
                    timeout_flag = False
                    for _ in range(sim_steps_per_action):
                        _, _, terminated, time_outs, _ = env.step(action_t)
                        sim_steps += 1
                        term_flag, timeout_flag = check_done(terminated, time_outs)
                        if term_flag or timeout_flag:
                            break

                    policy_steps += 1
                    if term_flag:
                        reason = "environment_terminated"
                        break
                    if timeout_flag:
                        reason = "environment_timeout"
                        break

                    obj_pos, obj_vel = get_object_state(env)
                    obj_speed_disp = float(np.linalg.norm(obj_pos - last_obj_pos) / policy_dt)
                    obj_speed_physx = float(np.linalg.norm(obj_vel)) if obj_vel is not None else float("nan")
                    last_obj_pos = obj_pos.copy()
                    max_obj_z = max(max_obj_z, float(obj_pos[2]))

                    ee_pos, ee_quat = get_ee_pose(env)
                    ee_obj_dist = float(np.linalg.norm(ee_pos - obj_pos))
                    ee_raw_dist = float(np.linalg.norm(ee_pos - raw_arr[:3]))
                    ee_exec_dist = float(np.linalg.norm(ee_pos - exec_arr[:3]))
                    min_ee_obj_dist = min(min_ee_obj_dist, ee_obj_dist)

                    inside_tray = (
                        abs(obj_pos[0] - tray_center[0]) <= args.tray_half_x
                        and abs(obj_pos[1] - tray_center[1]) <= args.tray_half_y
                        and args.object_z_min <= obj_pos[2] <= args.object_z_max
                    )
                    settled = (
                        inside_tray
                        and (exec_arr[7] > 0.0)
                        and (obj_speed_disp < args.object_speed_threshold)
                    )
                    stable_count = (stable_count + 1) if settled else 0

                    steps_writer.writerow(
                        {
                            "episode": episode + 1,
                            "policy_step": step_idx + 1,
                            "raw_action": json.dumps(raw_arr.tolist()),
                            "executed_action": json.dumps(exec_arr.tolist()),
                            "raw_target_position": json.dumps(raw_arr[:3].tolist()),
                            "executed_target_position": json.dumps(exec_arr[:3].tolist()),
                            "actual_ee_position": json.dumps(ee_pos.tolist()),
                            "actual_ee_quaternion_wxyz": json.dumps(ee_quat.tolist()),
                            "ee_object_center_distance": ee_obj_dist,
                            "ee_raw_target_distance": ee_raw_dist,
                            "ee_executed_target_distance": ee_exec_dist,
                            "workspace_clipped": flags["workspace_clipped"],
                            "speed_limited": flags["speed_limited"],
                            "quaternion_adjusted": flags["quaternion_adjusted"],
                            "action_clipped": flags["action_clipped"],
                            "object_position": json.dumps(obj_pos.tolist()),
                            "object_speed_displacement": obj_speed_disp,
                            "object_speed_physx": obj_speed_physx,
                            "gripper": float(exec_arr[7]),
                            "inside_tray": inside_tray,
                            "inference_s": infer_s,
                        }
                    )
                    stf.flush()

                    if args.debug and step_idx % 20 == 0:
                        print(
                            f"[EP {episode+1}] step={step_idx+1:03d} obj={np.round(obj_pos, 3)} "
                            f"ee={np.round(ee_pos, 3)} dist={ee_obj_dist:.3f}m "
                            f"grip={exec_arr[7]:+.0f} stable={stable_count}",
                            flush=True,
                        )

                    if stable_count >= args.success_stable_steps:
                        success = True
                        reason = "object_settled_in_tray"
                        break

                final_obj_pos, _ = get_object_state(env)
                final_ee_pos, _ = get_ee_pose(env)
                total_episodes += 1
                total_success += int(success)

                summary_writer.writerow(
                    {
                        "episode": episode + 1,
                        "success": int(success),
                        "termination_reason": reason,
                        "policy_steps": policy_steps,
                        "sim_steps": sim_steps,
                        "stable_steps": stable_count,
                        "initial_object_position": json.dumps(init_obj_pos.tolist()),
                        "final_object_position": json.dumps(final_obj_pos.tolist()),
                        "final_ee_position": json.dumps(final_ee_pos.tolist()),
                        "minimum_ee_object_center_distance": min_ee_obj_dist,
                        "max_object_z": max_obj_z,
                    }
                )
                sf.flush()
                print(
                    f"[EP {episode+1:03d}/{args.num_episodes}] success={int(success)} "
                    f"reason={reason} steps={policy_steps} min_dist={min_ee_obj_dist:.3f}m "
                    f"max_z={max_obj_z:.3f}m | running={total_success}/{total_episodes} "
                    f"({100.0 * total_success / total_episodes:.1f}%)",
                    flush=True,
                )

        meta = {
            "checkpoint": str(checkpoint),
            "worker": client.info,
            "episodes": total_episodes,
            "successes": total_success,
            "success_rate": (total_success / total_episodes) if total_episodes else 0.0,
            "policy_fps": args.policy_fps,
            "max_policy_steps": args.max_policy_steps,
            "success_stable_steps": args.success_stable_steps,
            "seed": args.seed,
            "mean_infer_ms": round(1000.0 * float(np.mean(all_infer_times)), 2) if all_infer_times else 0.0,
        }
        (output_dir / "eval_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(
            f"\n========== SMOLVLA EVALUATION COMPLETE ==========\n"
            f"Success: {total_success}/{total_episodes} ({100.0 * meta['success_rate']:.1f}%)\n"
            f"Summary: {summary_path}\n",
            flush=True,
        )
    finally:
        if client is not None:
            client.close()
        env.close()


def main() -> None:
    if "--inference-worker" in sys.argv:
        parser = argparse.ArgumentParser()
        parser.add_argument("--inference-worker", action="store_true")
        parser.add_argument("--checkpoint", type=Path, required=True)
        parser.add_argument("--port", type=int, default=18775)
        parser.add_argument("--action-steps", type=int, default=None)
        parser.add_argument("--task", type=str, default=DEFAULT_TASK)
        parser.add_argument("--no-bf16", action="store_true")
        run_inference_worker(parser.parse_args())
        return

    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description="Evaluate SmolVLA on Lebai LM3 in Isaac Lab.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--smolvla-python", type=Path, default=DEFAULT_SMOLVLA_PYTHON)
    parser.add_argument("--action-steps", type=int, default=None, help="Override n_action_steps (<= chunk_size).")
    parser.add_argument("--task", type=str, default=DEFAULT_TASK)
    parser.add_argument("--num-episodes", type=int, default=100)
    parser.add_argument("--max-policy-steps", type=int, default=240)
    parser.add_argument("--policy-fps", type=int, default=25)
    parser.add_argument("--max-ee-speed", type=float, default=0.5)
    parser.add_argument("--workspace-x-max", type=float, default=0.52)
    parser.add_argument("--port", type=int, default=18775)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Run 1 observation + 1 prediction without env.step().")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/eval/smolvla_25hz_31d"))
    parser.add_argument("--disable-fabric", action="store_true")

    # Geometric success region (identical to ACT 25Hz eval)
    parser.add_argument("--tray-center-x", type=float, default=0.0)
    parser.add_argument("--tray-center-y", type=float, default=-0.3)
    parser.add_argument("--tray-half-x", type=float, default=0.12)
    parser.add_argument("--tray-half-y", type=float, default=0.12)
    parser.add_argument("--object-z-min", type=float, default=0.025)
    parser.add_argument("--object-z-max", type=float, default=0.20)
    parser.add_argument("--object-speed-threshold", type=float, default=0.04)
    parser.add_argument("--success-stable-steps", type=int, default=13)
    AppLauncher.add_app_launcher_args(parser)

    args = parser.parse_args()
    args.enable_cameras = True
    app_launcher = AppLauncher(args)
    try:
        run_isaaclab(args, app_launcher.app)
    finally:
        app_launcher.app.close()


if __name__ == "__main__":
    main()
