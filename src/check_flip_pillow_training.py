#!/usr/bin/env python3
"""Check local inputs and read one real training sample without loading the VLA model."""

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

from lingbotvla.utils.arguments import ModelArguments, parse_args
from lingbotvla.utils.vla_arguments import MyDataArguments, MyTrainingArguments


@dataclass
class Arguments:
    model: ModelArguments = field(default_factory=ModelArguments)
    data: MyDataArguments = field(default_factory=MyDataArguments)
    train: MyTrainingArguments = field(default_factory=MyTrainingArguments)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def check_files(paths):
    missing = []
    for path in paths:
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(path)
        elif path.stat().st_size < 1024 and path.read_bytes().startswith(b"version https://git-lfs.github.com/spec/v1"):
            missing.append(path)
    require(not missing, "Missing, empty or Git LFS pointer:\n  " + "\n  ".join(map(str, missing)))


def check_norm(path, expected_count):
    check_files([path])
    stats = read_json(path)
    require(stats.get("count") == expected_count,
            f"{path}: count={stats.get('count')}, expected {expected_count} training frames")
    for prefix in ("observation.state", "action"):
        for name, size in (("arm.position", 12), ("effector.position", 2)):
            key = f"{prefix}.{name}"
            values = stats.get("norm_stats", {}).get(key, {})
            for stat in ("mean", "std"):
                vector = values.get(stat, [])
                require(isinstance(vector, list) and len(vector) == size
                        and all(isinstance(x, (int, float)) and math.isfinite(x) for x in vector)
                        and (stat != "std" or all(x >= 0 for x in vector)),
                        f"{path}: invalid {key}.{stat}; expected {size} finite values")


def main():
    for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ[key] = "1"
    for key, value in (("LOCAL_RANK", "0"), ("RANK", "0"), ("WORLD_SIZE", "1")):
        os.environ.setdefault(key, value)

    args = parse_args(Arguments)
    root = Path(args.data.train_path)
    require(root.is_absolute(), "Pass an absolute local path as --data.train_path")
    info = read_json(root / "meta/info.json")
    require(info["codebase_version"] == "v3.0", f"Expected LeRobot v3.0 at {root}")
    require(args.data.norm_stats_file, "Specify --data.norm_stats_file for this training dataset")
    check_norm(Path(args.data.norm_stats_file), info["total_frames"])

    weights = Path(args.model.model_path)
    qwen = Path(args.model.tokenizer_path)
    require("qwen3" in str(qwen).lower() and "vl" in str(qwen).lower(),
            "Keep Qwen3-VL in --model.tokenizer_path so the trainer selects its Qwen3 backend")
    require(not args.model.vlm_repo_id and args.train.init_device == "cuda" and args.model.post_training,
            "Use post-training with the VLA checkpoint and CUDA init; do not set --model.vlm_repo_id")
    index = weights / "model.safetensors.index.json"
    depth, video = args.train.align_params["depth"], args.train.align_params["video"]
    check_files([index, qwen / "config.json", Path(depth["moge_path"]), Path(depth["morgbd_path"]),
                 Path(video["ckpt_path"]), Path(video["config_path"])])
    shards = set(read_json(index)["weight_map"].values())
    require(len(shards) == 6, f"Expected six published 6B shards, got {len(shards)} in {index}")
    check_files([weights / name for name in sorted(shards)])
    print("OK: six checkpoint files, depth/video assets and matching mean/std statistics present", flush=True)

    from transformers import AutoConfig, AutoProcessor

    from lingbotvla.data import build_vla_dataset

    require(AutoConfig.from_pretrained(qwen, local_files_only=True).model_type == "qwen3_vl",
            f"{qwen}: expected the Qwen3-VL-4B-Instruct base config")
    processor = AutoProcessor.from_pretrained(qwen, padding_side="right", local_files_only=True)
    data_config = args.data
    data_config.chunk_size = args.train.chunk_size
    # Only the fields read by the data transforms; importing the model can initialize CUDA.
    config = SimpleNamespace(
        max_state_dim=args.train.max_state_dim,
        max_action_dim=args.train.max_action_dim,
        tokenizer_max_length=args.train.tokenizer_max_length,
        return_image_grid_thw=True,
        use_qwen3_chat_template=True,
        qwen3vl_use_vision_boundaries=True,
    )
    dataset = build_vla_dataset(data_config, args.model, config, processor, use_depth_align=True)
    meta = dataset.dataset_meta
    require(meta.tasks.index.tolist() == ["flip_the_pillow"], f"Unexpected tasks: {meta.tasks.index.tolist()}")
    require(len(dataset) == info["total_frames"], f"Read {len(dataset)} frames; metadata disagrees")
    sample = dataset[0]
    require(sample["img_masks"].tolist() == [True, True, True] and sample["image_grid_thw"].shape == (3, 3),
            "Expected three valid Qwen3-VL image inputs")
    require(sample["future_pil_images"] is not None and sample["future_pil_images"].shape[0] == 3,
            "Expected future frames for all three cameras")
    require(sample["actions"].shape == (50, 55) and sample["state"].shape == (55,),
            "Expected a 50 x 55 action chunk and a 55D state after padding")
    require(sample["action_joint_mask"].sum().item() == sample["state_joint_mask"].sum().item() == 14,
            "Expected 14 active joints in both masks")
    require(sample["actions"].isfinite().all().item() and sample["state"].isfinite().all().item(),
            "Non-finite normalized state or action")
    print(f"OK: {root} | {meta.total_episodes} episodes | {len(dataset)} frames | {meta.fps} Hz")
    print("OK: flip_the_pillow, 3 current/future cameras, actions (50, 55), 14 active joints")


if __name__ == "__main__":
    main()
