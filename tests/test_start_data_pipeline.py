"""Test the launcher with a fake pipeline, without processing data or network calls.

Run: python -m unittest discover -s tests -p 'test_start_data_pipeline.py' -v
"""
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest


LAUNCHER = Path(__file__).resolve().parents[1] / "start_data_pipeline.sh"
FAKE_PIPELINE = '''\
import argparse
import json
import os
import signal
import sys
import time
from launcher_fixture_helper import VALUE

parser = argparse.ArgumentParser()
parser.add_argument("--episode")
parser.add_argument("--input")
parser.add_argument("--exit-code", type=int)
args = parser.parse_args()
print("FIXTURE " + json.dumps({
    "cwd": os.getcwd(), "argv": sys.argv[1:], "pid": os.getpid(),
    "python": sys.executable, "helper": VALUE,
    "sighup_ignored": signal.getsignal(signal.SIGHUP) == signal.SIG_IGN,
}))
print("STDERR fixture", file=sys.stderr)
if args.exit_code is not None:
    raise SystemExit(args.exit_code)
try:
    while True:
        time.sleep(0.1)
except KeyboardInterrupt:
    print("INTERRUPTED fixture")
    raise SystemExit(130)
'''


class PipelineLauncherTest(unittest.TestCase):
    def setUp(self):
        # Include spaces to catch broken shell quoting and cwd assumptions.
        self.tmp = tempfile.TemporaryDirectory(prefix="pipeline launcher test ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "repo with spaces"
        entry_dir = self.root / "src/vla_data_process"
        entry_dir.mkdir(parents=True)
        (entry_dir / "run_pipeline.py").write_text(FAKE_PIPELINE)
        (entry_dir / "launcher_fixture_helper.py").write_text('VALUE = "import OK"\n')
        self.script = self.root / LAUNCHER.name
        shutil.copy2(LAUNCHER, self.script)
        self.logs = self.root / "logs"
        self.pid_file = self.logs / "data_pipeline.pid"
        self.latest = self.logs / "data_pipeline.latest.log"
        self.env = dict(os.environ, PYTHON=sys.executable)
        self.addCleanup(self.stop_if_running)

    def launch(self, *args, env=None):
        return subprocess.run(
            ["bash", str(self.script), *args], cwd=self.tmp.name,
            env=self.env if env is None else env, capture_output=True,
            text=True, timeout=10,
        )

    def locked(self):
        path = self.logs / ".data_pipeline.lock"
        if not path.exists():
            return False
        with path.open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
        return False

    def stop_if_running(self):
        if not self.locked() or not self.pid_file.exists():
            return
        pid = int(self.pid_file.read_text())
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        until = time.monotonic() + 5
        while self.locked() and time.monotonic() < until:
            time.sleep(0.05)
        if self.locked():
            os.kill(pid, signal.SIGKILL)
            self.fail("Fixture pipeline did not stop gracefully")

    def test_help_does_not_launch_or_require_python(self):
        result = self.launch("--help", env=dict(self.env, PYTHON="/no/python"))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("用法", result.stdout)
        self.assertFalse(self.logs.exists())

    def test_root_arguments_logging_and_signal_cleanup(self):
        args = ["--episode", "PICKPLACE_023/take-01", "--input", "a dataset/raw"]
        result = self.launch(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(self.locked())
        self.assertTrue(self.latest.is_symlink())
        text = self.latest.read_text()
        self.assertIn("启动时间", text)
        self.assertIn("STDERR fixture", text)
        fixture = json.loads(next(line[8:] for line in text.splitlines() if line.startswith("FIXTURE ")))
        self.assertEqual(fixture["cwd"], str(self.root))
        self.assertEqual(fixture["argv"], args)
        self.assertEqual(fixture["python"], sys.executable)
        self.assertEqual(fixture["helper"], "import OK")
        self.assertTrue(fixture["sighup_ignored"])
        self.assertEqual(fixture["pid"], int(self.pid_file.read_text()))
        self.stop_if_running()
        self.assertFalse(self.pid_file.exists())
        self.assertIn("INTERRUPTED fixture", self.latest.read_text())

    def test_duplicate_rejected_and_restart_allowed(self):
        self.assertEqual(self.launch().returncode, 0)
        original_pid = self.pid_file.read_text()
        original_log = self.latest.resolve()
        duplicate = self.launch()
        self.assertNotEqual(duplicate.returncode, 0)
        self.assertIn("未重复启动", duplicate.stderr)
        self.assertEqual(self.pid_file.read_text(), original_pid)
        self.assertEqual(self.latest.resolve(), original_log)
        self.stop_if_running()
        self.assertEqual(self.launch().returncode, 0)
        self.assertNotEqual(self.latest.resolve(), original_log)
        self.assertEqual(len(list(self.logs.glob("data_pipeline_*.log"))), 2)

    def test_stale_pid_does_not_block_launch(self):
        self.logs.mkdir()
        self.pid_file.write_text("999999999\n")
        self.assertEqual(self.launch().returncode, 0)
        self.assertNotEqual(self.pid_file.read_text().strip(), "999999999")
        self.assertTrue(self.locked())

    def test_fast_success_removes_pid_and_releases_lock(self):
        result = self.launch("--exit-code", "0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("退出码：0", result.stdout)
        self.assertFalse(self.pid_file.exists())
        self.assertFalse(self.locked())

    def test_failure_reports_exit_code_and_log(self):
        result = self.launch("--exit-code", "7")
        self.assertEqual(result.returncode, 7, result.stderr)
        self.assertIn("退出码：7", result.stdout)
        self.assertIn("STDERR fixture", result.stdout)
        self.assertFalse(self.pid_file.exists())
        self.assertFalse(self.locked())

    def test_missing_python_fails_before_creating_log(self):
        result = self.launch(env=dict(self.env, PYTHON="/no/python"))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("找不到 Python", result.stderr)
        self.assertFalse(self.logs.exists())


if __name__ == "__main__":
    unittest.main()
