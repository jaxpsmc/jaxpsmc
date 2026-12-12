"""Worker transport, Git isolation, timing, and terminal artifact tests."""

import io
import json
import shutil
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from autoresearch.contracts import RunRequest, RunStatus, fingerprint
from autoresearch.evaluation import worker
from autoresearch.evaluation.comparison import read_metrics

COMMIT = "a" * 40
EXAMPLES = "b" * 40
DIGEST = "c" * 64
REQUEST = RunRequest("candidate", COMMIT, EXAMPLES, DIGEST, DIGEST, DIGEST, 7)
METRICS = {
    "mean_error": [-0.1, 0.2],
    "second_moment_error": [0.2, -0.3],
    "mode_mass_error": 1.0,
    "sliced_w2": 0.1,
}


@pytest.fixture
def transport(tmp_path, monkeypatch):
    cfg = SimpleNamespace(digest=DIGEST, sampler_seeds=(7, 11), device="cpu")
    paths = [tmp_path / name for name in ("config.toml", "core", "examples", "output")]
    monkeypatch.setattr(worker, "load_config", lambda _: cfg)
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    monkeypatch.setenv("JAX_ENABLE_X64", "false")
    monkeypatch.setenv("JAX_ENABLE_COMPILATION_CACHE", "true")
    state = SimpleNamespace(cfg=cfg, paths=paths, calls=0)

    def invoke(request=REQUEST, timeout=9):
        return worker.run_worker(request, *paths, timeout=timeout)

    def process(command, *, input, text, cwd, env, stderr, timeout):
        state.calls += 1
        assert command[:4] == [sys.executable, "-I", "-B", "-c"]
        assert "from autoresearch.evaluation.worker import _child" in command[4]
        assert Path(command[5]).is_absolute()
        assert text and stderr == subprocess.PIPE and timeout == 9
        payload, actual_paths, reply = json.loads(input)
        assert payload == asdict(REQUEST)
        assert actual_paths == [str(path.resolve()) for path in paths]
        assert Path(reply).parent == Path(cwd)
        assert env["JAX_ENABLE_X64"] == "true"
        assert env["JAX_ENABLE_COMPILATION_CACHE"] == "false"
        assert env.get("JAX_PLATFORMS") == ("cpu" if cfg.device == "cpu" else None)
        state.reply = Path(reply)
        return state.outcome(command, Path(reply))

    monkeypatch.setattr(worker.subprocess, "run", process)
    state.invoke = invoke
    return state


@pytest.mark.parametrize("device", ["cpu", "gpu"])
@pytest.mark.parametrize(
    "status", [RunStatus.COMPLETED, RunStatus.CAP_REACHED, RunStatus.FAILED]
)
def test_parent_deserializes_child_response_and_cleans_temp_directory(
    transport, device, status
):
    transport.cfg.device = device
    detail = "" if status is RunStatus.COMPLETED else "terminal explanation"

    def outcome(command, reply):
        reply.write_text(
            json.dumps(
                {
                    "status": status.value,
                    "seconds": 2.5,
                    "beta": 0.75,
                    "digest": DIGEST if status is RunStatus.COMPLETED else None,
                    "detail": detail,
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(command, 0, stderr="")

    transport.outcome = outcome
    result = transport.invoke()
    assert result.request == REQUEST and result.status is status
    assert (result.sampling_seconds, result.final_beta, result.detail) == (
        2.5,
        0.75,
        detail,
    )
    assert result.output_digest == (DIGEST if status is RunStatus.COMPLETED else None)
    assert not transport.reply.parent.exists()


def test_parent_timeout_is_terminal(transport):
    def outcome(command, reply):
        raise subprocess.TimeoutExpired(command, timeout=9)

    transport.outcome = outcome
    result = transport.invoke()
    assert result.status is RunStatus.TIMEOUT
    assert (result.sampling_seconds, result.final_beta, result.output_digest) == (
        None,
        None,
        None,
    )
    assert "deadline exceeded" in result.detail
    assert not transport.reply.parent.exists()


@pytest.mark.parametrize(
    ("stderr", "expected"),
    [
        ("  ", "worker exited with 3"),
        ("  beginning" + "x" * 3000 + "\n", "x" * 3000),
    ],
)
def test_parent_nonzero_exit_reports_bounded_stderr(transport, stderr, expected):
    transport.outcome = lambda command, reply: subprocess.CompletedProcess(
        command, 3, stderr=stderr
    )
    result = transport.invoke()
    assert result.status is RunStatus.FAILED and result.detail == expected
    assert (result.sampling_seconds, result.final_beta, result.output_digest) == (
        None,
        None,
        None,
    )


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_parent_validates_timeout_before_launch(transport, timeout):
    with pytest.raises(ValueError, match="timeout must be positive"):
        transport.invoke(timeout=timeout)
    assert transport.calls == 0


@pytest.mark.parametrize("change", [{"seed": 99}, {"config_digest": "e" * 64}])
def test_parent_rejects_unscheduled_or_stale_request(transport, change):
    with pytest.raises(ValueError, match="campaign or seed schedule"):
        transport.invoke(replace(REQUEST, **change))
    assert transport.calls == 0


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


@pytest.fixture
def checkout(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("Git required for checkout validation")
    repo = tmp_path.resolve()
    git(repo, "init", "-q")
    git(repo, "config", "user.name", "Test Author")
    git(repo, "config", "user.email", "test@example.invalid")
    git(repo, "config", "commit.gpgsign", "false")
    (repo / ".gitignore").write_text("ignored.py\n", encoding="utf-8")
    (repo / "tracked.txt").write_text("original\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "fixture")
    return repo, git(repo, "rev-parse", "HEAD")


def test_checkout_checks_repo_root_revision_and_tracked_changes(checkout):
    repo, revision = checkout
    worker._checkout(repo, revision)
    (repo / "nested").mkdir()
    with pytest.raises(ValueError, match="repository root"):
        worker._checkout(repo / "nested", revision)
    with pytest.raises(ValueError, match="expected clean revision"):
        worker._checkout(repo, "f" * 40)
    (repo / "tracked.txt").write_text("dirty\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected clean revision"):
        worker._checkout(repo, revision, examples=True)


@pytest.mark.parametrize("source", ["new.py", "new.pyd", "new.so", "nested/new.py"])
def test_checkout_examples_permits_reports_but_rejects_untracked_code(checkout, source):
    repo, revision = checkout
    (repo / "report.html").touch()
    (repo / "ignored.py").touch()
    worker._checkout(repo, revision, examples=True)
    with pytest.raises(ValueError, match="expected clean revision"):
        worker._checkout(repo, revision)
    path = repo / source
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    with pytest.raises(ValueError, match="expected clean revision"):
        worker._checkout(repo, revision, examples=True)


@pytest.fixture
def child(tmp_path, monkeypatch):
    core, examples, folder = (
        tmp_path / name for name in ("core", "examples", "output")
    )
    adapter_path = examples / "autoresearch" / "gaussian.py"
    adapter_path.parent.mkdir(parents=True)
    adapter_path.write_text(
        "from worker_test_adapter import prepare\n", encoding="utf-8"
    )
    events = []
    cfg = SimpleNamespace(timing="cold", digest=DIGEST, device="cpu")
    state = SimpleNamespace(
        cfg=cfg,
        events=events,
        pending=False,
        metrics=METRICS,
        diagnose_error=None,
        device=SimpleNamespace(
            device_kind="test CPU",
            platform="cpu",
            client=SimpleNamespace(platform_version="test runtime"),
        ),
        output=SimpleNamespace(
            state=SimpleNamespace(t=2, beta=[0.0, 1.0, 999.0]), logz=-3.0
        ),
    )

    @contextmanager
    def device_context(device):
        assert device is state.device
        events.append("enter_device")
        try:
            yield
        finally:
            events.append("exit_device")

    def ready(value):
        if value is state.output:
            events.append("output_ready")
        else:
            assert value == ("inputs", ("seed", 7))
            events.append("inputs_ready")
        return value

    def fold_in(key, salt):
        assert key == ("seed", 7) and salt == 0x5741524D
        return ("warmup", 7)

    jax = ModuleType("jax")
    jax.__version__ = "test-jax"
    jax.config = SimpleNamespace(x64_enabled=True)
    jax.devices = lambda: [state.device]
    jax.default_device = device_context
    jax.random = SimpleNamespace(PRNGKey=lambda seed: ("seed", seed), fold_in=fold_in)
    jax.block_until_ready = ready
    jax.effects_barrier = lambda: events.append("barrier")
    jaxlib = ModuleType("jaxlib")
    jaxlib.__version__ = "test-jaxlib"

    package = ModuleType("jaxpsmc")
    package.__file__ = str(core / "jaxpsmc" / "__init__.py")
    sampler = ModuleType("jaxpsmc.sampler")
    termination = ModuleType("jaxpsmc.sampler.termination_jax")

    def pending(sampler_state, beta, total, metric, active):
        assert sampler_state is state.output.state
        assert beta == sampler_state.beta[sampler_state.t - 1]
        assert (total, metric, active) == (
            32,
            {"ess": 0, "uss": 1}[state.case.metric],
            4,
        )
        events.append("stop_rule")
        return state.pending

    termination.not_termination_jax = pending

    def sample(inputs, key):
        assert inputs == "inputs"
        events.append(("sample", key))
        return state.output

    def diagnose(output, key, destination, status):
        assert output is state.output and key == ("seed", 7) and destination == folder
        events.append(("diagnose", status))
        if state.diagnose_error is not None:
            raise RuntimeError(state.diagnose_error)
        return state.metrics

    case = SimpleNamespace(
        benchmark_digest=DIGEST,
        inputs="inputs",
        sample=sample,
        diagnose=diagnose,
        n_total=32,
        n_active=4,
        n_prior=4,
        n_max_steps=1,
        metric="ess",
    )
    state.case = case

    def prepare(config):
        assert config is cfg
        events.append("prepare")
        return case

    adapter = ModuleType("worker_test_adapter")
    adapter.prepare = prepare
    for module in (jax, jaxlib, package, sampler, termination, adapter):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.delitem(sys.modules, "campaign_gaussian", raising=False)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(worker, "load_config", lambda _: cfg)
    monkeypatch.setattr(
        worker,
        "_checkout",
        lambda root, rev, *, examples=False: events.append((root, rev, examples)),
    )

    def clock():
        events.append("clock")
        return next(state.clock)

    monkeypatch.setattr(worker, "perf_counter", clock)
    state.clock = iter((1.0, 3.0))
    monkeypatch.setenv("XLA_FLAGS", "--test-flag")
    state.request = replace(
        REQUEST, environment_digest=worker.environment_digest(state.device)
    )
    state.folder = folder
    state.package = package
    state.reply = tmp_path / "reply.json"

    def invoke():
        payload = [
            asdict(state.request),
            [str(p) for p in (tmp_path / "config.toml", core, examples, folder)],
            str(state.reply),
        ]
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
        worker._child()
        return json.loads(state.reply.read_text(encoding="utf-8"))

    state.invoke = invoke
    return state


@pytest.mark.parametrize(
    ("warm", "build"), [(False, False), (True, False), (False, True), (True, True)]
)
def test_child_timing_synchronizes_and_excludes_warmup_and_diagnostics(
    child, warm, build
):
    if warm:
        child.cfg.timing = "warm"
        child.case.metric = "uss"
    if build:
        child.clock = iter((1.0, 2.0, 50.0, 52.0))
        original_sampler = child.case.sample

        def build_sampler(key, seed):
            assert (key, seed) == (("seed", 7), 7)
            child.events.append("build")
            return original_sampler

        child.case.build_sampler = build_sampler

    result = child.invoke()
    expected = ["enter_device", "prepare", "inputs_ready"]
    if build:
        expected += ["clock", "build", "barrier", "clock"]
    if warm:
        expected += [("sample", ("warmup", 7)), "output_ready"]
    expected += [
        "barrier",
        "clock",
        ("sample", ("seed", 7)),
        "output_ready",
        "barrier",
        "clock",
        "stop_rule",
        ("diagnose", RunStatus.COMPLETED),
        "exit_device",
    ]
    assert child.events[:2] == [
        (child.reply.parent / "core", COMMIT, False),
        (child.reply.parent / "examples", EXAMPLES, True),
    ]
    assert child.events[2:] == expected
    assert result == {
        "status": "completed",
        "seconds": 3.0 if build else 2.0,
        "beta": 1.0,
        "digest": fingerprint({"run_id": child.request.run_id, "metrics": METRICS}),
        "detail": "",
    }
    diagnostics = child.folder / "sampler_diagnostics" / "seed_7"
    assert [p.name for p in diagnostics.iterdir()] == [f"{result['digest']}.json"]
    from autoresearch.contracts import RunResult

    run = RunResult(
        child.request,
        RunStatus.COMPLETED,
        result["seconds"],
        result["beta"],
        result["digest"],
    )
    assert read_metrics(run, child.folder) == METRICS


@pytest.mark.parametrize("export_fails", [False, True])
def test_child_preserves_stage_cap_status_even_if_export_fails(child, export_fails):
    child.pending = True
    child.output.state.beta[1] = 0.8
    child.diagnose_error = "export unavailable" if export_fails else None
    result = child.invoke()
    assert (result["status"], result["seconds"], result["beta"], result["digest"]) == (
        "cap_reached",
        2.0,
        0.8,
        None,
    )
    assert ("diagnose", RunStatus.CAP_REACHED) in child.events
    assert (
        "diagnostic export failed: export unavailable" in result["detail"]
    ) is export_fails
    assert not child.folder.exists()


@pytest.mark.parametrize(
    ("scenario", "message", "beta"),
    [
        ("benchmark", "target or reference does not match", None),
        ("zero_stage", "invalid particle history length", None),
        ("overrun", "invalid particle history length", None),
        ("invalid_beta", "invalid final temperature", None),
        ("invalid_logz", "invalid final temperature or log evidence", None),
        ("early_stop", "terminated before meeting", 1.0),
        ("invalid_metrics", "nonnegative scalar", 1.0),
        ("diagnose_error", "export unavailable", 1.0),
    ],
)
def test_child_does_not_publish_failed_results(child, scenario, message, beta):
    if scenario == "benchmark":
        child.case.benchmark_digest = "d" * 64
    elif scenario == "zero_stage":
        child.output.state.t = 0
    elif scenario == "overrun":
        child.output.state.t = 4
    elif scenario == "invalid_beta":
        child.output.state.beta[1] = float("nan")
    elif scenario == "invalid_logz":
        child.output.logz = float("inf")
    elif scenario == "early_stop":
        child.pending = True
        child.case.n_max_steps = 10
    elif scenario == "invalid_metrics":
        child.metrics = {**METRICS, "sliced_w2": -1.0}
    elif scenario == "diagnose_error":
        child.diagnose_error = "export unavailable"
    result = child.invoke()
    assert (result["status"], result["beta"], result["digest"]) == (
        "failed",
        beta,
        None,
    )
    assert result["seconds"] == (None if scenario == "benchmark" else 2.0)
    assert message in result["detail"]
    assert not child.folder.exists()


@pytest.mark.parametrize(
    ("scenario", "error", "message"),
    [
        ("config", ValueError, "configuration changed"),
        ("device", ValueError, "device or environment"),
        ("environment", ValueError, "device or environment"),
        ("import", ImportError, "outside the candidate checkout"),
    ],
)
def test_child_rejects_stale_config_wrong_backend_and_import_leakage(
    child, scenario, error, message
):
    if scenario == "config":
        child.cfg.digest = "d" * 64
    elif scenario == "device":
        child.cfg.device = "gpu"
    elif scenario == "environment":
        child.request = replace(child.request, environment_digest="d" * 64)
    elif scenario == "import":
        child.package.__file__ = str(
            child.reply.parent / "external" / "jaxpsmc" / "__init__.py"
        )
    with pytest.raises(error, match=message):
        child.invoke()
    assert "prepare" not in child.events
    assert not child.reply.exists()


def test_environment_digest_binds_versions_backend_precision_and_flags(
    child, monkeypatch
):
    import platform

    import jax

    expected = fingerprint(
        {
            "device": child.device.device_kind,
            "backend": child.device.platform,
            "runtime": child.device.client.platform_version,
            "jax": "test-jax",
            "jaxlib": "test-jaxlib",
            "python": platform.python_version(),
            "host_machine": platform.machine(),
            "x64": True,
            "flags": "--test-flag",
        }
    )
    assert worker.environment_digest(child.device) == expected
    monkeypatch.delenv("XLA_FLAGS")
    without_flags = worker.environment_digest(child.device)
    assert without_flags != expected
    jax.config.x64_enabled = False
    assert worker.environment_digest(child.device) != without_flags


def test_real_isolated_interpreter_reaches_checkout_guard(checkout, monkeypatch):
    core, revision = checkout
    paper = core / "paper.pdf"
    config_path = core / "config.toml"
    paper.write_bytes(b"fixture")
    config_path.write_text(
        """
[experiment]
device = "cpu"
timing = "cold"
results_dir = "results"
literature = ["paper.pdf"]
target_seed = 0
reference_seed = 1
sampler_seeds = [7, 11]
[agents]
planner = "chatgpt"
coder = "chatgpt"
reviewer = "chatgpt"
[search]
max_candidates = 1
children_per_parent = 1
max_review_repairs = 0
[evaluation]
alpha = 0.05
min_pairs = 2
min_speedup = 1
min_completion_rate = 1
[quality.mean_error]
absolute_limit = 1
max_degradation = 0
[gaussian]
[sampler]
""",
        encoding="utf-8",
    )
    cfg = worker.load_config(config_path)
    assert cfg.sampler_seeds == (7, 11)
    nested = core / "not-the-root"
    nested.mkdir()
    monkeypatch.setenv("PYTHONPATH", str(nested))
    output = core / "output"
    req = replace(REQUEST, config_digest=cfg.digest, revision=revision)
    result = worker.run_worker(req, config_path, nested, core, output, timeout=30)
    assert result.request == req
    assert result.status is RunStatus.FAILED
    assert "expected a repository root" in result.detail
    assert (result.sampling_seconds, result.final_beta, result.output_digest) == (
        None,
        None,
        None,
    )
    assert not output.exists()
