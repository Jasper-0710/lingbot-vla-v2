"""Write SwanLab metrics in a separate Python environment, locally by default."""

import json
import logging
import os
import select
import subprocess
import sys
from contextlib import suppress
from pathlib import Path
from typing import Optional


logger = logging.getLogger(__name__)


class SwanLabLogger:
    def __init__(self, python_path: str, output_dir: str, *, require_cloud_url: bool = False):
        # Keep the venv's python symlink intact; resolving it would bypass the venv.
        python = Path(python_path).expanduser().absolute()
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        command = [str(python), "-I", str(Path(__file__).resolve()), output_dir]
        if require_cloud_url:
            command.append("--require-cloud-url")
        try:
            self._process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
                env=env,
            )
        except OSError as exc:
            raise RuntimeError(f"Cannot start the SwanLab Python interpreter: {python}") from exc

        # Only the worker's ready signal goes through this pipe, including for SDKs
        # which write directly to the stdout file descriptor.
        stdout = self._process.stdout
        try:
            if not select.select([stdout], [], [], 30)[0]:
                raise RuntimeError(f"SwanLab startup timed out after 30s using {python}. Check the worker log.")
            if stdout.read(1) != "1":
                # On a failed init the ready fd closes before Python prints the
                # worker traceback. Give it time to report the original error.
                with suppress(subprocess.TimeoutExpired):
                    self._process.wait(timeout=5)
                raise RuntimeError(
                    f"SwanLab worker exited before becoming ready using {python}. "
                    "Check the worker traceback above and --train.swanlab_python."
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
            return False
        try:
            stdin.write(json.dumps(message) + "\n")
            return True
        except BrokenPipeError:
            logger.warning("SwanLab worker stopped; training can continue with TensorBoard. Check its stderr.")
            with suppress(BrokenPipeError):
                stdin.close()
            return False

    def log(self, scalars, *, step: int):
        self._send({"step": step, "scalars": {tag: float(value) for tag, value in scalars.items()}})

    def finish(self) -> bool:
        try:
            sent = self._send(None)
        finally:
            with suppress(BrokenPipeError):
                self._process.stdin.close()
            try:
                returncode = self._process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
                logger.warning("SwanLab worker timed out while finishing; some metrics may not have been written.")
                return False
        if returncode != 0:
            logger.warning("SwanLab worker exited with status %s; check its stderr.", returncode)
        return sent and returncode == 0


def start_swanlab(*, enabled: bool, global_rank: int, output_dir: str, python_path: Optional[str]):
    """Start a CPU-only writer only on the main training process and when requested."""
    if not enabled or global_rank != 0:
        return None
    if not python_path:
        raise ValueError("Set --train.swanlab_python to the Python executable in the SwanLab dashboard environment.")
    return SwanLabLogger(python_path, output_dir)


def _print_run_url(run):
    # 0.10.x uses run.url. 0.7.20 exposes the URL through the public config.
    # An optional link can be unavailable after an SDK fallback to offline mode.
    try:
        url = getattr(run, "url", None)
        if not url:
            url = run.public.cloud.experiment_url
    except Exception as exc:
        logger.warning("SwanLab run URL unavailable (%s). Check the SDK log for sync status.", exc)
        return
    if url:
        print(f"SwanLab run: {url}", file=sys.stderr, flush=True)
    return url


def _write_run(output_dir: str, *, require_cloud_url: bool = False):
    # Keep a private copy before importing the SDK or its terminal hooks.
    with os.fdopen(os.dup(sys.stdout.fileno()), "wb") as ready:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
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
        if mode in ("cloud", "online"):
            url = _print_run_url(run)
            if require_cloud_url and not url:
                run.finish()
                raise RuntimeError("Cloud preflight did not receive a SwanLab run URL. Check SDK fallback and network.")
        ready.write(b"1")
    for line in sys.stdin:
        message = json.loads(line)
        if message is None:
            run.finish()
            return
        run.log(message["scalars"], step=message["step"])
    # EOF without the finish marker means the training process stopped early.
    crashed = swanlab.State.CRASHED if hasattr(swanlab, "State") else "crashed"
    run.finish(crashed, error="Training stopped before closing the SwanLab logger.")


if __name__ == "__main__":
    if sys.argv[1] == "--probe-cloud":
        from tempfile import TemporaryDirectory

        # Exercise the same parent/isolated worker handshake as rank 0. Never attach
        # a probe to the user's training run, even when SDK resume variables are set.
        for key in ("SWANLAB_RUN_ID", "SWANLAB_RESUME", "SWANLAB_RUN_DIR", "SWANLAB_EXP_NAME"):
            os.environ.pop(key, None)
        os.environ["SWANLAB_MODE"] = "cloud"
        with TemporaryDirectory(prefix="vla-preflight-") as output_dir:
            writer = SwanLabLogger(sys.argv[2], output_dir, require_cloud_url=True)
            writer.log({"probe/ok": 1}, step=1)
            if not writer.finish():
                raise SystemExit("Cloud preflight failed while writing or finishing the test experiment.")
    else:
        _write_run(sys.argv[1], require_cloud_url="--require-cloud-url" in sys.argv[2:])
