"""Verify that copying only a saved hf_ckpt preserves the selected dataset's assets."""

import json
import shutil
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import yaml

from lingbotvla.utils.inference_assets import InferenceAssets


class InferenceAssetTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run = self.root / "run"
        self.run.mkdir()
        self.dataset = self.root / "release data"
        robots = self.dataset / "configs/robot_configs"
        robots.mkdir(parents=True)
        self.robot = robots / "aloha_release_rgb3.yaml"
        self.robot.write_text("norm_stats: /old/export/not_used.json\n")
        self.stats = self.dataset / "chosen_stats.json"
        self.stats.write_bytes(b'{"norm_stats": {}, "horizon": 50}\n')
        self.manifest = self.dataset / "export_manifest.json"
        self.manifest.write_text(
            json.dumps(
                {
                    "settings": {
                        "profile": "aloha_release_rgb3",
                        "hint_layout": "native",
                        "release_point_mode": "persistent",
                    }
                }
            )
        )
        self.config = self.run / "lingbotvla_cli.yaml"
        self.data = dict(
            datasets_type="vla",
            data_name="aloha_release_rgb3",
            train_path=str(self.dataset / "train"),
            robot_config_root=str(robots),
            norm_stats_file=str(self.stats),
        )
        self.write_config()

    def write_config(self):
        self.config.write_text(yaml.safe_dump({"data": self.data, "train": {"chunk_size": 50, "max_steps": 4000}}))

    def test_snapshot_survives_source_changes_and_exfat_copy(self):
        assets = InferenceAssets.from_run(self.run)
        expected = {
            "training_config.yaml": self.config.read_bytes(),
            "robot_config.yaml": self.robot.read_bytes(),
            "norm_stats.json": self.stats.read_bytes(),
            "export_manifest.json": self.manifest.read_bytes(),
        }
        shutil.rmtree(self.dataset)
        self.config.unlink()
        for step in (2000, 4000):
            src = self.run / f"global_step_{step}/hf_ckpt"
            assets.save_pretrained(src)
            dest = self.root / f"hf_ckpt_{step}_native"
            shutil.copytree(src, dest, symlinks=True)
            shutil.rmtree(src)
            for name, content in expected.items():
                path = dest / "inference_assets" / name
                self.assertFalse(path.is_symlink())
                self.assertEqual(path.read_bytes(), content)
            self.assertEqual((dest / "norm_stats/aloha_release_rgb3.json").read_bytes(), expected["norm_stats.json"])

    def test_robot_stats_fallback_without_export_manifest(self):
        self.data.update(data_name="flip_pillow_aloha", norm_stats_file=None)
        self.write_config()
        self.manifest.unlink()
        self.robot.with_name("flip_pillow_aloha.yaml").write_text(yaml.safe_dump({"norm_stats": str(self.stats)}))
        dest = self.root / "hf_ckpt"
        InferenceAssets.from_run(self.run).save_pretrained(dest)
        self.assertEqual((dest / "norm_stats/flip_pillow_aloha.json").read_bytes(), self.stats.read_bytes())
        self.assertFalse((dest / "inference_assets/export_manifest.json").exists())

    def test_multi_does_not_package_a_single_robots_stats(self):
        self.data = {"datasets_type": "vla", "data_name": "multi"}
        self.write_config()
        self.assertIsNone(InferenceAssets.from_run(self.run))

    def test_missing_override_or_wrong_profile_fails_before_training(self):
        self.manifest.write_text('{"settings":{"profile":"aloha_pickup_rgb3"}}')
        with self.assertRaisesRegex(ValueError, "profile"):
            InferenceAssets.from_run(self.run)
        self.stats.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "chosen_stats"):
            InferenceAssets.from_run(self.run)

    @unittest.skipUnless(find_spec("torch"), "requires the training environment")
    def test_real_sync_and_async_hf_export(self):
        import torch

        from lingbotvla.utils.async_hf_checkpoint import AsyncHFCheckpointSaver

        assets = InferenceAssets.from_run(self.run)
        # Only stub DCP reconstruction. Run the real shard writer and directory publication.
        with patch("lingbotvla.utils.async_hf_checkpoint.ckpt_to_state_dict", return_value={"w": torch.ones(3)}):
            for step, async_mode in [(2000, False), (4000, True)]:
                checkpoint = self.run / f"global_step_{step}"
                checkpoint.mkdir()
                saver = AsyncHFCheckpointSaver(enabled=async_mode)
                saver.submit(step, str(checkpoint), str(self.run), "dcp", False, False, [assets])
                result = saver.wait_all_best_effort()
                self.assertEqual(result["hf_success"], 1, result)
                hf = checkpoint / "hf_ckpt"
                self.assertTrue((hf / "model.safetensors").is_file())
                self.assertEqual((hf / "inference_assets/norm_stats.json").read_bytes(), self.stats.read_bytes())
                self.assertFalse((checkpoint / "inference_assets").exists())
                self.assertEqual(list(checkpoint.glob(".hf_ckpt.tmp.*")), [])
