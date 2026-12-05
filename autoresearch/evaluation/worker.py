"""One fresh interpreter per run. The controller supplies clean Git checkouts.

The examples repository owns autoresearch/gaussian.py. Its prepare(config) returns
a case exposing benchmark_digest, inputs (ready-able pytree), n_total, n_active,
n_prior, n_max_steps, metric, sample(inputs, key), and diagnose(output, key, folder, status).
prepare constructs shared inputs only. sample includes all candidate-specific fits
and returns RunOutputJAX. Warm calls must start from the same immutable case.
For a capped run diagnose writes applicable sampler diagnostics only. For a
completed run it writes the per-seed plots and returns a JSON dict with mean_error and
second_moment_error (signed standardized vectors), mode_mass_error (percentage
points), and sliced_w2. The adapter validates the posterior before scoring.
"""

from __future__ import annotations

from dataclasses import asdict
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

from ..config import load_config
from ..contracts import RunRequest, RunResult, RunStatus, fingerprint


def environment_digest(device):
    """Call in the designated worker environment when constructing its request."""
    import jax
    import jaxlib
    import platform

    return fingerprint(dict(device=device.device_kind, backend=device.platform,
                            runtime=device.client.platform_version, jax=jax.__version__,
                            jaxlib=jaxlib.__version__, python=platform.python_version(),
                            host_machine=platform.machine(), x64=jax.config.x64_enabled,
                            flags=os.environ.get("XLA_FLAGS", "")))


def _checkout(root, revision, *, examples=False):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()
    if Path(git("rev-parse", "--show-toplevel")).resolve() != root:
        raise ValueError(f"expected a repository root: {root}")
    # An examples checkout may contain generated campaign reports and plots.
    dirty = git("status", "--porcelain", "--untracked-files=no")
    untracked = git("ls-files", "--others", "--exclude-standard", "--",
                    *(["*.py", "*.pyd", "*.so"] if examples else ["."]))
    if git("rev-parse", "HEAD") != revision or dirty or untracked:
        raise ValueError(f"expected clean revision {revision} in {root}")


def run_worker(request: RunRequest, config_path: Path, candidate_root: Path,
               examples_root: Path, candidate_folder: Path, *, timeout: float) -> RunResult:
    """Return one terminal result. The runner owns scheduling and per-device exclusivity."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    paths = [str(Path(p).resolve()) for p in (config_path, candidate_root, examples_root, candidate_folder)]
    cfg = load_config(paths[0])
    if cfg.digest != request.config_digest or request.seed not in cfg.sampler_seeds:
        raise ValueError("request does not match the campaign or seed schedule")
    # Import the controller's worker before adding the candidate to sys.path.
    bootstrap = ("import sys; sys.path.insert(0,sys.argv[1]); "
                 "from autoresearch.evaluation.worker import _child; _child()")
    env = os.environ.copy()
    # GPU selects the installed GPU plugin (CUDA or ROCm); _child rejects CPU fallback.
    if cfg.device == "cpu":
        env["JAX_PLATFORMS"] = "cpu"
    env.update(JAX_ENABLE_X64="true", JAX_ENABLE_COMPILATION_CACHE="false")
    with tempfile.TemporaryDirectory() as tmp:
        reply = Path(tmp) / "reply.json"
        command = [sys.executable, "-I", "-B", "-c", bootstrap, str(Path(__file__).resolve().parents[2])]
        payload = json.dumps([asdict(request), paths, str(reply)])
        try:
            proc = subprocess.run(command, input=payload, text=True, cwd=tmp, env=env,
                                  stderr=subprocess.PIPE, timeout=timeout)
        except subprocess.TimeoutExpired:
            return RunResult(request, RunStatus.TIMEOUT, None, None, None, "worker deadline exceeded")
        if proc.returncode:
            detail = proc.stderr.strip()[-3000:] or f"worker exited with {proc.returncode}"
            return RunResult(request, RunStatus.FAILED, None, None, None, detail)
        fields = json.loads(reply.read_text(encoding="utf-8"))
        return RunResult(request, RunStatus(fields["status"]), fields["seconds"], fields["beta"],
                         fields["digest"], fields["detail"])


def _child():
    request, paths, reply = json.load(sys.stdin)
    req = RunRequest(**request)
    config_path, core, examples, folder = map(Path, paths)
    cfg = load_config(config_path)
    if cfg.digest != req.config_digest:
        raise ValueError("configuration changed")
    _checkout(core, req.revision)
    _checkout(examples, req.examples_revision, examples=True)
    sys.path.insert(0, str(core))
    import jax
    import jaxpsmc
    from jaxpsmc.sampler.termination_jax import not_termination_jax

    if not Path(jaxpsmc.__file__).resolve().is_relative_to(core):
        raise ImportError("jaxpsmc was loaded outside the candidate checkout")
    device = jax.devices()[0]
    if device.platform != cfg.device or environment_digest(device) != req.environment_digest:
        raise ValueError("worker device or environment does not match the request")
    spec = importlib.util.spec_from_file_location("campaign_gaussian", examples / "autoresearch/gaussian.py")
    adapter = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = adapter
    sys.path.insert(1, str(examples / "numerical_experiments"))
    spec.loader.exec_module(adapter)
    seconds = beta = digest = None
    status, detail = RunStatus.FAILED, ""
    try:
        with jax.default_device(device):
            case = adapter.prepare(cfg)
            if case.benchmark_digest != req.benchmark_digest:
                raise ValueError("target or reference does not match the request")
            key = jax.random.PRNGKey(req.seed)
            jax.block_until_ready((case.inputs, key))
            setup_seconds = 0.0
            if hasattr(case, "build_sampler"):
                start = perf_counter()
                sample = case.build_sampler(key, req.seed)
                jax.effects_barrier()
                setup_seconds = perf_counter() - start
            else:
                sample = case.sample
            if cfg.timing == "warm":
                warm_key = jax.random.fold_in(key, 0x5741524D)
                jax.block_until_ready(sample(case.inputs, warm_key))
            jax.effects_barrier()
            start = perf_counter()
            out = jax.block_until_ready(sample(case.inputs, key))
            jax.effects_barrier()
            seconds = setup_seconds + (perf_counter() - start)
            state = out.state
            count = int(state.t)
            if not 0 < count <= len(state.beta):
                raise ValueError("invalid particle history length")
            current = state.beta[count - 1]
            value = float(current)
            if not 0 <= value <= 1 or not math.isfinite(float(out.logz)):
                raise ValueError("invalid final temperature or log evidence")
            beta = value
            pending = bool(not_termination_jax(state, current, case.n_total,
                                               {"ess": 0, "uss": 1}[case.metric], case.n_active))
            if pending:
                if count != case.n_prior // case.n_active + case.n_max_steps:
                    raise ValueError("terminated before meeting the sampler stop rule or stage cap")
                status, detail = RunStatus.CAP_REACHED, "stage cap reached before sampler termination"
                try:
                    case.diagnose(out, key, folder, status)
                except Exception as exc:
                    detail += f"; diagnostic export failed: {exc}"
            else:
                metrics = case.diagnose(out, key, folder, RunStatus.COMPLETED)
                from .comparison import validate_metrics
                validate_metrics(metrics)
                record = {"run_id": req.run_id, "metrics": metrics}
                digest_value = fingerprint(record)
                directory = folder / "sampler_diagnostics" / f"seed_{req.seed}"
                directory.mkdir(parents=True, exist_ok=True)
                final = directory / f"{digest_value}.json"
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory,
                                                 delete=False) as stream:
                    json.dump(record, stream, allow_nan=False)
                os.replace(stream.name, final)
                digest, status = digest_value, RunStatus.COMPLETED
    except Exception as exc:
        status, detail = RunStatus.FAILED, f"{type(exc).__name__}: {exc}"
    Path(reply).write_text(json.dumps(dict(status=status.value, seconds=seconds, beta=beta,
                                          digest=digest, detail=detail)), encoding="utf-8")
