"""Keep single-robot preprocessing together with each Hugging Face export."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml


@dataclass(frozen=True)
class InferenceAssets:
    """Immutable inputs shared by all rank-zero checkpoint saves in a run."""

    data_name: str
    training_config: bytes
    robot_config: bytes
    norm_stats: bytes
    manifest: Optional[bytes]

    @classmethod
    def from_run(cls, output_dir) -> Optional["InferenceAssets"]:
        # save_args has applied the launcher's dataset and training overrides.
        training = (Path(output_dir) / "lingbotvla_cli.yaml").read_bytes()
        config = yaml.safe_load(training)
        data = config["data"]
        if data["datasets_type"] != "vla" or data["data_name"] == "multi":
            return None

        name = data["data_name"]
        if not name or Path(name).name != name or name == "..":
            raise ValueError(f"Invalid robot profile name {name!r}")
        robot = (Path(data["robot_config_root"]) / f"{name}.yaml").read_bytes()
        # Match VLADataset / FeatureTransform, including a CLI override of the
        # path embedded in an exported (possibly relocated) robot YAML.
        stats_path = data.get("norm_stats_file")
        if stats_path is None:
            stats_path = yaml.safe_load(robot)["norm_stats"]
        stats = Path(stats_path).read_bytes()

        train_path = Path(data["train_path"])
        source = train_path.parent / "export_manifest.json"
        manifest = None
        if train_path.name == "train" and source.is_file():
            manifest = source.read_bytes()
            settings = json.loads(manifest)["settings"]
            if settings.get("profile", name) != name:
                raise ValueError(f"{source} profile does not match data.data_name={name!r}")

        return cls(name, training, robot, stats, manifest)

    def save_pretrained(self, output_dir) -> None:
        """Called by save_model_weights inside the unpublished HF staging directory."""
        root = Path(output_dir)
        assets = root / "inference_assets"
        stats = root / "norm_stats"
        assets.mkdir(parents=True, exist_ok=True)
        stats.mkdir(exist_ok=True)
        (assets / "training_config.yaml").write_bytes(self.training_config)
        (assets / "robot_config.yaml").write_bytes(self.robot_config)
        # Keep both small JSON files portable across exFAT and archive tools.
        (stats / f"{self.data_name}.json").write_bytes(self.norm_stats)
        (assets / "norm_stats.json").write_bytes(self.norm_stats)
        if self.manifest is not None:
            (assets / "export_manifest.json").write_bytes(self.manifest)
