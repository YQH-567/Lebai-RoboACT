#!/usr/bin/env python3
"""Prepare a 31D-state, 2-camera, 8D-action SmolVLA base checkpoint view for Lebai LM3.

Reuses the local official `lerobot/smolvla_base` weights via hard links (no weight edits,
no extra disk usage) and writes an adapted `config.json` so `lerobot-train` binds cleanly
to the 31D Lebai dataset without re-downloading SmolVLM2 weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "smolvla_lebai/pretrained/smolvla_base"
DEFAULT_TARGET = ROOT / "outputs/pretrained/smolvla_base_lebai_31d"

BASE_FILES = (
    "model.safetensors",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
    "policy_preprocessor_step_5_normalizer_processor.safetensors",
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
)


def ensure_base_downloaded(source: Path) -> None:
    weights = source / "model.safetensors"
    if weights.is_file() and weights.stat().st_size >= 900_000_000:
        return
    print(f"[INFO] Downloading lerobot/smolvla_base into {source} ...")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import snapshot_download

    source.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        "lerobot/smolvla_base",
        local_dir=str(source),
        allow_patterns=["config.json", "policy_preprocessor.json", "policy_postprocessor.json", "*.safetensors"],
    )
    if not weights.is_file() or weights.stat().st_size < 900_000_000:
        raise FileNotFoundError(f"Incomplete download: {weights}")


def build_adapted_config(source_cfg: dict, chunk_size: int, n_action_steps: int) -> dict:
    if source_cfg.get("type") != "smolvla":
        raise ValueError(f"Expected smolvla config, got {source_cfg.get('type')!r}")
    if source_cfg.get("max_state_dim") != 32 or source_cfg.get("max_action_dim") != 32:
        raise ValueError("Expected max_state_dim == 32 and max_action_dim == 32 in smolvla_base")

    cfg = dict(source_cfg)
    cfg["input_features"] = {
        "observation.state": {"type": "STATE", "shape": [31]},
        "observation.images.camera1": {"type": "VISUAL", "shape": [3, 180, 320]},
        "observation.images.camera2": {"type": "VISUAL", "shape": [3, 180, 320]},
    }
    cfg["output_features"] = {
        "action": {"type": "ACTION", "shape": [8]},
    }
    cfg["chunk_size"] = int(chunk_size)
    cfg["n_action_steps"] = int(n_action_steps)
    cfg["push_to_hub"] = False
    # All VLM + expert weights are loaded directly from model.safetensors.
    cfg["load_vlm_weights"] = False
    return cfg


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--n-action-steps", type=int, default=40)
    parser.add_argument("--force", action="store_true", help="Recreate target directory if it exists.")
    args = parser.parse_args()

    ensure_base_downloaded(args.source)
    source_cfg = json.loads((args.source / "config.json").read_text(encoding="utf-8"))
    desired_cfg = build_adapted_config(source_cfg, args.chunk_size, args.n_action_steps)

    if args.target.exists() and not args.force:
        existing_cfg_path = args.target / "config.json"
        if existing_cfg_path.is_file() and (args.target / "model.safetensors").is_file():
            existing_cfg = json.loads(existing_cfg_path.read_text(encoding="utf-8"))
            if existing_cfg == desired_cfg:
                print(f"[OK] Adapted SmolVLA base already ready: {args.target}")
                return
        raise FileExistsError(
            f"Target already exists with different contents: {args.target} (pass --force to rebuild)"
        )

    args.target.mkdir(parents=True, exist_ok=True)
    for name in BASE_FILES:
        dst = args.target / name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.link(args.source / name, dst)

    (args.target / "config.json").write_text(
        json.dumps(desired_cfg, indent=2) + "\n", encoding="utf-8"
    )
    provenance = {
        "source_dir": str(args.source.resolve()),
        "weights_sha256": sha256_file(args.source / "model.safetensors"),
        "state_dim": 31,
        "action_dim": 8,
        "cameras": ["camera1 (front)", "camera2 (wrist)"],
        "chunk_size": args.chunk_size,
        "n_action_steps": args.n_action_steps,
    }
    (args.target / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[DONE] Prepared {args.target} (weights unchanged, sha256={provenance['weights_sha256'][:12]}...)")


if __name__ == "__main__":
    main()
