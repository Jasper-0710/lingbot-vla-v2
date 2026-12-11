#!/usr/bin/env python3
"""Prepare the small Qwen3-VL files needed by LingBot-VLA fine-tuning."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


MODEL_NAME = "Qwen3-VL-4B-Instruct"
DEFAULT_SOURCE_DIR = Path("/mnt/data1/gzb/vla/lingbot-vla-v2/models") / MODEL_NAME
DEFAULT_DEST_DIR = Path(__file__).resolve().parents[1] / "weights" / MODEL_NAME
MODELSCOPE_URL = f"https://www.modelscope.cn/models/Qwen/{MODEL_NAME}/resolve/master"
ASSETS = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "chat_template.json",
)


def asset_errors(directory: Path) -> list[str]:
    errors = []
    for name in ASSETS:
        try:
            with (directory / name).open("rb") as stream:
                head = stream.read(80).strip()
                if not head or head.startswith(b"version https://git-lfs.github.com/spec/v1"):
                    raise ValueError("empty file or Git LFS pointer")
                if name.endswith(".json"):
                    stream.seek(0)
                    data = json.load(stream)
                    if not isinstance(data, dict) or not data:
                        raise ValueError("expected a non-empty JSON object")
                    if name == "config.json":
                        text = data.get("text_config")
                        if (data.get("model_type") != "qwen3_vl" or not isinstance(text, dict)
                                or text.get("hidden_size") != 2560):
                            raise ValueError(f"expected {MODEL_NAME} config")
        except (OSError, ValueError) as exc:
            errors.append(f"{name}: {exc}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("auto", "local", "modelscope"), default="auto",
                        help="auto: prefer a complete local copy, otherwise use ModelScope (default)")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR,
                        help=f"local source directory (default: {DEFAULT_SOURCE_DIR})")
    parser.add_argument("--local-dir", type=Path, default=DEFAULT_DEST_DIR,
                        help=f"destination directory (default: {DEFAULT_DEST_DIR})")
    parser.add_argument("--force", action="store_true", help="replace assets even if already present")
    args = parser.parse_args()
    destination = args.local_dir.expanduser().resolve()
    if not args.force and not asset_errors(destination):
        print(f"Qwen3-VL assets are already complete: {destination}")
        return

    source_dir = args.source_dir.expanduser()
    copy_local = False
    if args.source != "modelscope":
        errors = asset_errors(source_dir)
        copy_local = not errors
        if errors and args.source == "local":
            parser.exit(1, f"Incomplete local source {source_dir}:\n  " + "\n  ".join(errors) + "\n")
        if errors:
            print(f"Local source unavailable or incomplete ({source_dir}); using ModelScope.", flush=True)

    curl = None if copy_local else shutil.which("curl")
    if not copy_local and curl is None:
        parser.exit(1, "ModelScope downloads require curl.\n")
    try:
        destination.mkdir(parents=True, exist_ok=True)
        # Validate a complete set before replacing anything in the destination.
        with tempfile.TemporaryDirectory(dir=destination, prefix=".qwen-assets-") as tmp:
            staging = Path(tmp)
            for name in ASSETS:
                print(f"{'Copying' if copy_local else 'Downloading'} {name}", flush=True)
                target = staging / name
                if copy_local:
                    shutil.copyfile(source_dir / name, target)
                else:
                    subprocess.run([
                        curl, "-fsSL", "--connect-timeout", "10", "--max-time", "120",
                        "--retry", "2", "--output", str(target), f"{MODELSCOPE_URL}/{name}",
                    ], check=True)
            errors = asset_errors(staging)
            if errors:
                raise ValueError("Invalid assets:\n  " + "\n  ".join(errors))
            for name in ASSETS:
                (staging / name).replace(destination / name)
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        parser.exit(1, f"Could not prepare Qwen3-VL assets: {exc}\n")

    print(f"Qwen3-VL assets ready: {destination} (no model weight shards copied)")


if __name__ == "__main__":
    main()
