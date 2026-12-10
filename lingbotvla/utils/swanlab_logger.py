"""Write SwanLab metrics in a separate Python environment, locally by default."""

import json
import logging
import os
import select
import subprocess
import sys
from contextlib import redirect_stdout, suppress
from pathlib import Path
from typing import Optional


logger = logging.getLogger(__name__)


class SwanLabLogger:
    def __init__(self, python_path: str, output_dir: str):
        # Keep the venv's python symlink intact; resolving it would bypass the venv.
        python = Path(python_path).expanduser().absolute()
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        try:
            self._process = subprocess.Popen(
                [str(python), "-I", str(Path(__file__).resolve()), output_dir],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
                env=env,
            )
        except OSError as exc:
            raise RuntimeError(f"Cannot start the SwanLab Python interpreter: {python}") from exc

        # Wait for one readiness byte before loading the model. SDK output goes to stderr.
        stdout = self._process.stdout
        try:
            if not select.select([stdout], [], [], 30)[0] or stdout.read(1) != "1":
                raise RuntimeError(
                    f"SwanLab startup failed. Check the error above and install "
                    f"'swanlab[dashboard]==0.7.20' in the environment at {python}."
                )
        except BaseException:
            self._process.kill()
            self._process.wait()
            self._process.stdin.close()
            raise
        finally:
            stdout.close()

    def _send(self, message):
        stdin = self._process.stdin
        if stdin.closed:
            return
        try:
            stdin.write(json.dumps(message) + "\n")
        except BrokenPipeError:
            logger.warning("SwanLab worker stopped; training can continue with TensorBoard. Check its stderr.")
            with suppress(BrokenPipeError):
                stdin.close()

    def log(self, scalars, *, step: int):
        self._send({"step": step, "scalars": {tag: float(value) for tag, value in scalars.items()}})

    def finish(self):
        try:
            self._send(None)
        finally:
            with suppress(BrokenPipeError):
                self._process.stdin.close()
            try:
                returncode = self._process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
                logger.warning("SwanLab worker timed out while finishing; some metrics may not have been written.")
                return
        if returncode != 0:
            logger.warning("SwanLab worker exited with status %s; check its stderr.", returncode)


def start_swanlab(*, enabled: bool, global_rank: int, output_dir: str, python_path: Optional[str]):
    """Start a CPU-only writer only on the main training process and when requested."""
    if not enabled or global_rank != 0:
        return None
    if not python_path:
        raise ValueError("Set --train.swanlab_python to the Python executable in the SwanLab dashboard environment.")
    return SwanLabLogger(python_path, output_dir)


def _write_run(output_dir: str):
    ready = sys.stdout
    with redirect_stdout(sys.stderr):
        import swanlab

        run_dir = Path(output_dir).resolve()
        mode = os.environ.get("SWANLAB_MODE", "local")
        run = swanlab.init(
            project="lingbot-vla-v2",
            experiment_name=run_dir.name,
            logdir=str(run_dir / "swanlab"),
            mode=mode,
            public=False,
            parallel="none",
            settings=swanlab.Settings(
                metadata_collect=False,
                requirements_collect=False,
                log_proxy_type="none",
            ),
        )
        if mode == "cloud":
            print(f"SwanLab run: {run.public.cloud.experiment_url}", file=sys.stderr, flush=True)
        ready.write("1")
        ready.flush()
        for line in sys.stdin:
            message = json.loads(line)
            if message is None:
                run.finish()
                return
            run.log(message["scalars"], step=message["step"])
        # EOF without the finish marker means the training process stopped early.
        run.finish(swanlab.State.CRASHED, error="Training stopped before closing the SwanLab logger.")


if __name__ == "__main__":
    _write_run(sys.argv[1])
