"""Exercise the Bash entry points without GPUs, a model, a key, or cloud traffic."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
import venv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SMOKE = 'sh/03_smoke_train.sh'
FULL = 'sh/04_train_full.sh'


class TrainingLauncherTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dataset = self.root / 'one box'
        for d in ('train/meta', 'train/data', 'assets/norm_stats', 'configs/robot_configs'):
            (self.dataset / d).mkdir(parents=True)
        features = {f'observation.images.{cam}': {} for cam in ('cam_high', 'cam_left_wrist', 'cam_right_wrist')}
        (self.dataset / 'train/meta/info.json').write_text(json.dumps(dict(features=features, total_episodes=1, total_frames=2, fps=50)))
        (self.dataset / 'train/meta/source_manifest.json').write_text('[{"data_path":"data/episode.parquet"}]')
        (self.dataset / 'train/data/episode.parquet').write_bytes(b'test fixture')
        (self.dataset / 'assets/norm_stats/pickup.json').write_text('{"count":2}')
        (self.dataset / 'configs/robot_configs/pickup.yaml').write_text('{}')
        (self.dataset / 'configs/train.yaml').write_text('train: {micro_batch_size: 2, gradient_accumulation_steps: 1}')
        (self.dataset / 'export_manifest.json').write_text('{"settings":{"hint_layout":"native","box_frames":1}}')
        self.args = ['--dataset', str(self.dataset), '--gpus', '1,2,3,4,5,6', '--fsdp-layout', '3x2', '--global-batch-size', '24']
        self.run_dir = self.root / 'run'
        self.calls = self.root / 'torchrun.json'
        # Use the real Bash/Python paths; only replace the GPU runtime and trainer.
        (self.root / 'torch/distributed').mkdir(parents=True)
        (self.root / 'torch/__init__.py').write_text(
            "from types import SimpleNamespace\nimport os\n__version__ = 'test'\n"
            "cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: int(os.getenv('TEST_DEVICES','6')))\n"
        )
        (self.root / 'torch/distributed/run.py').write_text(
            "import json, os, sys\nfrom pathlib import Path\n"
            "Path(os.environ['TEST_CALLS']).write_text(json.dumps([os.environ['CUDA_VISIBLE_DEVICES'], sys.argv[1:]]))\n"
            "for step in (1, 2): print(f\"Step {step}/100, Epoch 1, Loss {os.getenv('TEST_LOSS', '0.5')}, VLA_Loss 0.2\")\n"
        )
        self.env = {**os.environ, 'PYTHONPATH': str(self.root), 'TEST_CALLS': str(self.calls)}
        self.env['PATH'] = os.path.dirname(sys.executable) + os.pathsep + self.env['PATH']
        self.env.pop('SWANLAB_API_KEY', None)
        self.env.pop('SWANLAB_MODE', None)

    def launch(self, script, *extra, success=True):
        result = subprocess.run(['bash', script, *self.args, '--output-dir', self.run_dir, *extra], cwd=ROOT,
                                env=self.env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, timeout=30)
        self.assertEqual(result.returncode == 0, success, result.stdout)
        return result.stdout

    def sdk(self, version):
        # A real symlinked venv catches accidental .resolve()/readlink -f and -I issues.
        viz = self.root / 'swan venv'
        # The standalone SDK must not inherit packaging from the training environment.
        venv.EnvBuilder(symlinks=True).create(viz)
        python = viz / 'bin/python'
        lib = Path(subprocess.check_output([python, '-I', '-c', "import sysconfig;print(sysconfig.get_path('purelib'))"], text=True).strip())
        dist = lib / f'swanlab-{version}.dist-info'
        dist.mkdir()
        (dist / 'METADATA').write_text(f'Metadata-Version: 2.1\nName: swanlab\nVersion: {version}\n')
        (lib / 'swanlab.py').write_text('''
import os
from types import SimpleNamespace
Settings = dict

def init(**kwargs):
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert kwargs['experiment_name'].startswith('vla-preflight-') and kwargs['mode'] == 'cloud'
    failure = os.environ.get('TEST_PROBE_FAILURE')
    if failure == 'init':
        raise ValueError('cloud rejected project')
    os.write(1, b'SDK banner\\n')
    def log(scalars, step):
        assert scalars == {'probe/ok': 1} and step == 1
        if failure == 'log':
            raise ValueError('metric upload failed')
        print('recorded probe/ok')
    return SimpleNamespace(url=None if failure == 'offline' else 'probe-url', log=log, finish=lambda: None)
''')
        return str(python)

    def test_six_gpu_full_and_smoke_use_same_plan(self):
        for script in (SMOKE, FULL):
            with self.subTest(script=script):
                self.run_dir = self.root / Path(script).stem
                extra = ['--steps', '4000', '--save-steps', '2000'] if script == FULL else []
                out = self.launch(script, *extra)
                gpus, args = json.loads(self.calls.read_text())
                self.assertEqual(gpus, '1,2,3,4,5,6')
                self.assertIn('--nproc-per-node=6', args)
                expected = {'--data.train_path': str(self.dataset / 'train'), '--train.data_parallel_replicate_size': '3',
                            '--train.data_parallel_shard_size': '2', '--train.global_batch_size': '24',
                            '--train.gradient_accumulation_steps': '2', '--train.use_swanlab': 'false',
                            '--train.max_steps': '4000' if script == FULL else '2', '--train.save_steps': '2000' if script == FULL else '0'}
                for flag, value in expected.items():
                    self.assertEqual(args[args.index(flag) + 1], value)
                self.assertIn('hint_layout=native', (self.run_dir / 'launch.txt').read_text())
                if script == SMOKE:
                    self.assertIn('短跑通过', out)

    def test_fail_before_launch_or_pid(self):
        for flag, value, cause in [('--fsdp-layout', '2x2', 'FSDP'), ('--gpus', '1,2,2', '重复'),
                                   ('--global-batch-size', '23', 'divisible')]:
            with self.subTest(flag=flag):
                self.assertIn(cause, self.launch(FULL, flag, value, '--background', success=False))
        self.env['TEST_DEVICES'] = '4'
        self.assertIn('visible GPUs=4', self.launch(FULL, '--background', success=False))
        self.assertFalse(self.calls.exists())
        self.assertFalse(self.run_dir.exists())

    def test_short_run_rejects_nonfinite_loss(self):
        self.env['TEST_LOSS'] = 'nan'
        self.assertIn('Loss 为 nan', self.launch(SMOKE, success=False))

    def test_short_run_requires_requested_steps(self):
        self.assertIn('期望 3', self.launch(SMOKE, '--steps', '3', success=False))

    def test_four_gpu_default_layout_with_custom_config(self):
        self.args = ['--dataset', str(self.dataset), '--gpus', '1,2,3,4', '--global-batch-size', '16']
        self.env['TEST_DEVICES'] = '4'
        cfg = self.root / 'custom.yaml'
        cfg.write_text('train: {micro_batch_size: 2}')
        output = self.launch(FULL, '--train-config', str(cfg))
        self.assertIn('replicate=1 × shard=4', output)
        self.assertIn('micro=2 × DP=4 × grad_accum=2 = global=16', output)
        self.assertIn(str(cfg), json.loads(self.calls.read_text())[1])

    def test_missing_parquet_fails_before_launch(self):
        (self.dataset / 'train/data/episode.parquet').unlink()
        self.assertIn('Parquet 缺失', self.launch(FULL, '--background', success=False))
        self.assertFalse(self.calls.exists())
        self.assertFalse(self.run_dir.exists())

    def test_old_sdk_only_blocked_for_cloud(self):
        viz = self.sdk('0.7.20')
        for flags in ([], ['--skip-swanlab-probe']):
            self.assertIn('>= 0.9.0', self.launch(FULL, '--swanlab-python', viz, '--swanlab-mode', 'cloud',
                                                 '--background', *flags, success=False))
        self.assertIn('mode=local', self.launch(FULL, '--swanlab-python', viz, '--check-only'))
        self.assertFalse(self.calls.exists())
        self.assertFalse(self.run_dir.exists())

    def test_skip_cloud_probe_after_previous_success(self):
        viz = self.sdk('0.10.7')
        self.env['TEST_PROBE_FAILURE'] = 'init'
        output = self.launch(FULL, '--swanlab-python', viz, '--swanlab-mode', 'cloud', '--skip-swanlab-probe')
        self.assertIn('跳过云端写入测试', output)
        self.assertTrue(self.calls.exists())

    def test_cloud_probe_precedes_launch(self):
        viz = self.sdk('0.10.7')
        options = ['--swanlab-python', viz, '--swanlab-mode', 'cloud']
        for failure, cause in [('init', 'cloud rejected project'), ('offline', 'run URL'), ('log', 'metric upload failed')]:
            with self.subTest(failure=failure):
                self.env['TEST_PROBE_FAILURE'] = failure
                self.assertIn(cause, self.launch(FULL, *options, '--background', success=False))
                self.assertFalse(self.run_dir.exists())
                self.assertFalse(self.calls.exists())
        del self.env['TEST_PROBE_FAILURE']
        self.env['SWANLAB_API_KEY'] = 'test-only-sentinel'
        self.assertIn('recorded probe/ok', self.launch(FULL, *options, '--check-only'))
        self.assertFalse(self.calls.exists())
        self.assertFalse(self.run_dir.exists())
        output = self.launch(FULL, *options)
        args = json.loads(self.calls.read_text())[1]
        self.assertEqual(args[args.index('--train.swanlab_python') + 1], viz)
        self.assertNotIn('test-only-sentinel', output + (self.run_dir / 'launch.txt').read_text() + (self.run_dir / 'train.log').read_text())
