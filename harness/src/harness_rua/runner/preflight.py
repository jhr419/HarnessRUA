"""Offline identity and error-handling checks, before any rollout starts."""

import hashlib
import json
import resource
from pathlib import Path

import harness_rua
from harness_rua.settings import setting

FILES = (
    "prompts/libero_tools.md",
    "llm/cli_backends.py",
    "llm/cli_diagnostics.py",
    "core/engine.py",
    "runner/parallel_runner.py",
    "runner/episode_runner.py",
)


def worker_limit(value=None):
    if value is None:
        value = int(setting("MAX_EPISODES_PER_WORKER", "5"))
    if type(value) is not int or value < 0:
        raise ValueError("max_episodes_per_worker must be nonnegative")
    return value


def _check_diagnostics(module):
    samples = {
        "2026-12-23T12:41:49.404502Z": None,
        "2026-12-23T12:59:51.205024Z": None,
        "pid 502": None,
        "502 ms": None,
        "partialInvalid prompt: flagged by usage policy": "policy_rejection",
        "ERROR responses_websocket: failed to connect to Responses WebSocket": "websocket_error",
        "ERROR failed to refresh available models: request timed out": "model_list_refresh_timeout",
    }
    for text, kind in samples.items():
        if module.classify(text) != kind:
            raise ValueError(f"unexpected classification for {text}")
    for name in ("turn.failed", "error"):
        trace = module.diagnostics(json.dumps({"type": name}), "", True)
        if not trace["stdout"]:
            raise ValueError(f"failed to detect {name}")
    if not module.diagnostics("", "ERROR transport", True)["stderr_error"]:
        raise ValueError("stderr error not detected")


def run_preflight(
    expected_package_root=None, max_episodes_per_worker=None, check_libero_prompt=True
):
    package_file = Path(harness_rua.__file__).resolve()
    root = package_file.parent
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    failures = []
    hashes = {}
    result = dict(
        package_file=str(package_file),
        package_root=str(root),
        version=harness_rua.__version__,
        cli_diagnostics_loaded=False,
        libero_prompt_guard=None,
        cli_guard_self_check=False,
        runtime_limits=dict(
            nofile_soft=soft,
            nofile_hard=hard,
            max_episodes_per_worker=worker_limit(max_episodes_per_worker),
        ),
        failures=failures,
    )
    expected = expected_package_root or setting("EXPECT_PACKAGE_ROOT")
    if expected and Path(expected).resolve() != root:
        failures.append(f"package_root mismatch: expected {expected}, imported {root}")
    for name in FILES:
        try:
            hashes[name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
        except OSError as exc:
            failures.append(f"{name}: {exc}")
    result["file_hashes"] = hashes
    result["hash_prefixes"] = {k: v[:16] for k, v in hashes.items()}
    try:
        from harness_rua.llm import cli_diagnostics as module

        if not all(
            callable(getattr(module, k, None)) for k in ("classify", "diagnostics", "failure_kind")
        ):
            raise ImportError("missing CLI diagnostics functions")
        result["cli_diagnostics_loaded"] = True
        _check_diagnostics(module)
        result["cli_guard_self_check"] = True
    except Exception as exc:
        failures.append(f"cli_guard_self_check: {exc}")
    if check_libero_prompt:
        result["libero_prompt_guard"] = False
        try:
            from harness_rua.adapters.libero_adapter import LiberoEnvAdapter
            from harness_rua.llm.prompt_loader import render

            declaration = "This episode runs in the LIBERO robot simulation."
            guide = render("libero_tools")
            if (
                render(LiberoEnvAdapter.agent_guide) != guide
                or declaration not in guide
                or "The Harness validates" not in guide
                or any(declaration in render(name) for name in ("agent", "execution"))
            ):
                raise ValueError("missing or misplaced simulation declaration")
            result["libero_prompt_guard"] = True
        except Exception as exc:
            failures.append(f"libero_prompt_guard: {exc}")
    result["ok"] = not failures
    return result


def require_preflight(output_dir, expected_package_root, limit):
    result = run_preflight(expected_package_root, limit)
    (output_dir / "preflight.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    if not result["ok"]:
        raise RuntimeError("Preflight failed: " + " | ".join(result["failures"]))
    return {k: result[k] for k in ("ok", "package_root", "file_hashes", "version")} | result[
        "runtime_limits"
    ]
