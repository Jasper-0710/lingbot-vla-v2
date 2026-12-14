"""Exercise the writer subprocess with both SwanLab run APIs and no network."""

import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WORKER = '''
import os, sys
from types import SimpleNamespace
from lingbotvla.utils.swanlab_logger import _write_run

class Run:
    def log(self, scalars, step):
        print('step', step, scalars['loss'], file=sys.stderr)

    def finish(self, state='success', error=None):
        print('finish', state, file=sys.stderr)

run = Run()
if sys.argv[1] == 'legacy':
    run.public = SimpleNamespace(cloud=SimpleNamespace(experiment_url='legacy-link'))
elif sys.argv[1] == 'current':
    run.url = 'current-link'

def init(**kwargs):
    os.write(1, b'SDK greeting\\n')
    return run

sys.modules['swanlab'] = SimpleNamespace(init=init, Settings=dict)
os.environ['SWANLAB_MODE'] = 'cloud'
_write_run('.')
'''


class SwanLabLoggerTests(unittest.TestCase):
    def worker(self, api, end='null\n'):
        result = subprocess.run(
            [sys.executable, '-c', WORKER, api], cwd=ROOT, capture_output=True, text=True,
            input='{"step": 1, "scalars": {"loss": 0.25}}\n' + end, timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, '1')
        self.assertIn('SDK greeting', result.stderr)
        self.assertIn('step 1 0.25', result.stderr)
        return result.stderr

    def test_cloud_url_and_ready_signal(self):
        for api in ('legacy', 'current'):
            with self.subTest(api=api):
                output = self.worker(api)
                self.assertIn(f'SwanLab run: {api}-link', output)
                self.assertIn('finish success', output)

    def test_missing_url_does_not_prevent_writing(self):
        self.assertIn('finish success', self.worker('offline'))

    def test_unexpected_eof_without_state_enum(self):
        self.assertIn('finish crashed', self.worker('current', end=''))
