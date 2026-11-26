"""Download the official LingBot-VLA 2.0 pretrained model snapshot."""

import argparse
from pathlib import Path


MODEL_ID = "robbyant/lingbot-vla-v2-6b"
DEFAULT_LOCAL_DIR = Path(__file__).resolve().parents[1] / "weights" / "lingbot-vla-v2-6b"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=DEFAULT_LOCAL_DIR,
        help="Directory to save the model snapshot (default: %(default)s).",
    )
    parser.add_argument(
        "--revision", default="main", help="Hugging Face branch, tag, or commit (default: %(default)s)."
    )
    args = parser.parse_args()

    # Keep --help usable without importing the Hub client.
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        repo_id=MODEL_ID,
        revision=args.revision,
        local_dir=args.local_dir.expanduser().resolve(),
    )
    print(f"LingBot-VLA 2.0 snapshot saved to {path}")


if __name__ == "__main__":
    main()
