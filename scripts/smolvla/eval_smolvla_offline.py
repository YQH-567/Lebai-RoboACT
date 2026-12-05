#!/usr/bin/env python3
"""Offline validation for SmolVLA checkpoints on the held-out 25Hz 31D val split.

Evaluates phase-balanced windows across all 9 FSM stages plus grasp/release gripper
transition windows, without simulator feedback. Useful for comparing checkpoints
before launching full Isaac Lab rollouts.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
if (Path(os.environ["HF_HOME"]) / "hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct").is_dir():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

DEFAULT_DATASET_ROOT = ROOT / "datasets/lerobot/lebai_lm3_pick_place_25hz_noobject_position"
DEFAULT_RAW_DIR = ROOT / "datasets/raw_25hz"

FSM_NAMES = {
    0: "REST",
    1: "ABOVE",
    2: "APPROACH",
    3: "GRASP",
    4: "LIFT",
    5: "PLACE",
    6: "RELEASE",
    7: "RETREAT",
    8: "DONE",
}


def locate_checkpoint(path: Path) -> Path:
    if (path / "model.safetensors").is_file():
        return path
    candidates = sorted(path.glob("checkpoints/*/pretrained_model"))
    if not candidates:
        raise FileNotFoundError(f"No pretrained_model found under {path}")
    return candidates[-1]


def quat_angle_deg(q_pred: np.ndarray, q_true: np.ndarray) -> float:
    n_pred = float(np.linalg.norm(q_pred))
    n_true = float(np.linalg.norm(q_true))
    qp = q_pred / max(n_pred, 1e-8)
    qt = q_true / max(n_true, 1e-8)
    dot = float(np.clip(abs(np.dot(qp, qt)), 0.0, 1.0))
    return float(2.0 * np.degrees(np.arccos(dot)))


def eval_windows(
    policy: SmolVLAPolicy,
    preprocessor,
    postprocessor,
    dataset: LeRobotDataset,
    windows: list[tuple[int, int, list[int]]],
    use_bf16: bool,
) -> dict:
    xyz_errs, rot_errs, grip_ok, latencies = [], [], [], []
    by_stage: dict[int, dict[str, list[float]]] = {}

    for ep_idx, stage, frame_indices in windows:
        policy.reset()
        preprocessor.reset()
        postprocessor.reset()
        for ds_idx in frame_indices:
            sample = dataset[ds_idx]
            obs = {
                "observation.state": sample["observation.state"],
                "observation.images.front": sample["observation.images.front"],
                "observation.images.wrist": sample["observation.images.wrist"],
                "task": sample["task"],
            }
            t0 = time.perf_counter()
            with torch.inference_mode():
                batch = preprocessor(obs)
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pred_t = policy.select_action(batch)
                else:
                    pred_t = policy.select_action(batch)
                pred_t = postprocessor(pred_t)
                torch.cuda.synchronize()
            latencies.append(time.perf_counter() - t0)

            pred = pred_t.detach().float().cpu().numpy().reshape(-1)
            gt = sample["action"].numpy().reshape(-1)
            xyz_mae = float(np.mean(np.abs(pred[:3] - gt[:3])))
            ang = quat_angle_deg(pred[3:7], gt[3:7])
            g_ok = float((pred[7] >= 0.0) == (gt[7] >= 0.0))

            xyz_errs.append(xyz_mae)
            rot_errs.append(ang)
            grip_ok.append(g_ok)
            bucket = by_stage.setdefault(stage, {"xyz": [], "rot": [], "grip": []})
            bucket["xyz"].append(xyz_mae)
            bucket["rot"].append(ang)
            bucket["grip"].append(g_ok)

    stage_summary = {
        FSM_NAMES.get(stage, str(stage)): {
            "frames": len(v["xyz"]),
            "xyz_mae_mm": round(1000.0 * float(np.mean(v["xyz"])), 2),
            "rot_deg": round(float(np.mean(v["rot"])), 2),
            "gripper_acc": round(100.0 * float(np.mean(v["grip"])), 2),
        }
        for stage, v in sorted(by_stage.items())
    }
    return {
        "frames": len(xyz_errs),
        "xyz_mae_mm": round(1000.0 * float(np.mean(xyz_errs)), 2),
        "rot_deg": round(float(np.mean(rot_errs)), 2),
        "gripper_acc": round(100.0 * float(np.mean(grip_ok)), 2),
        "latency_mean_ms": round(1000.0 * float(np.mean(latencies)), 2),
        "latency_p95_ms": round(1000.0 * float(np.quantile(latencies, 0.95)), 2),
        "by_stage": stage_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--frames-per-stage", type=int, default=10)
    parser.add_argument("--action-steps", type=int, default=None)
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)

    ckpt = locate_checkpoint(args.checkpoint)
    dataset = LeRobotDataset(
        repo_id=f"local/lebai_lm3_pick_place_25hz_noobject_position_{args.split}",
        root=args.dataset_root / args.split,
        video_backend="torchcodec",
    )
    policy = SmolVLAPolicy.from_pretrained(ckpt).to("cuda").eval()
    if args.action_steps is not None:
        if not (1 <= args.action_steps <= policy.config.chunk_size):
            raise ValueError(f"--action-steps must be in [1, {policy.config.chunk_size}]")
        policy.config.n_action_steps = args.action_steps
        policy.reset()
    pre, post = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=ckpt,
        preprocessor_overrides={"device_processor": {"device": "cuda"}},
    )

    manifest = json.loads((args.dataset_root / "split_manifest.json").read_text(encoding="utf-8"))
    source_ids = manifest[f"{args.split}_dataset_episode_to_source"]
    ep_col = np.asarray(dataset.hf_dataset["episode_index"])
    n_eps = min(args.episodes, dataset.meta.total_episodes)

    fsm_windows: list[tuple[int, int, list[int]]] = []
    trans_windows: list[tuple[int, int, list[int]]] = []
    for ep in range(n_eps):
        ep_indices = np.flatnonzero(ep_col == ep)
        with h5py.File(DEFAULT_RAW_DIR / f"episode_{source_ids[ep]:06d}.hdf5", "r") as h5:
            fsm = h5["fsm_state"][:].astype(int)
        for stage in range(9):
            s_idx = np.flatnonzero(fsm == stage)
            if len(s_idx) == 0:
                continue
            w = min(args.frames_per_stage, len(s_idx))
            start = max(int(s_idx[0]), min(int(s_idx[len(s_idx) // 2]) - w // 2, int(s_idx[-1]) - w + 1))
            fsm_windows.append((ep, stage, ep_indices[start : start + w].tolist()))
        for stage in (3, 6):  # GRASP, RELEASE
            hits = np.flatnonzero(fsm == stage)
            if len(hits) == 0:
                continue
            start = max(0, int(hits[0]) - 10)
            end = min(len(ep_indices), start + 20)
            trans_windows.append((ep, stage, ep_indices[start:end].tolist()))

    use_bf16 = not args.no_bf16
    fsm_res = eval_windows(policy, pre, post, dataset, fsm_windows, use_bf16)
    trans_res = eval_windows(policy, pre, post, dataset, trans_windows, use_bf16)

    report = {
        "checkpoint": str(ckpt.resolve()),
        "split": args.split,
        "episodes": n_eps,
        "chunk_size": policy.config.chunk_size,
        "n_action_steps": policy.config.n_action_steps,
        "bf16": use_bf16,
        "fsm_balanced": fsm_res,
        "gripper_transitions": trans_res,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
