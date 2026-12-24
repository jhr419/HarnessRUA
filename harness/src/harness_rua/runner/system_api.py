"""Machine-readable discovery and batch entry points. No simulator imports at module load."""

import importlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from harness_rua import __version__
from harness_rua.llm.redaction import redact
from harness_rua.llm.spec import EFFORTS, resolve_job_spec
from harness_rua.settings import setting

SUITES = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
    "libero_90",
    "libero_plus",
    "libero_pro",
)
HEADER = dict(schema_version=1, harness_version=__version__)


def configure_libero():
    root = Path(__file__).resolve().parents[3]
    if not (root / "vendor/LIBERO").is_dir():
        root = Path(sys.prefix).parent
    if (root / ".libero/config.yaml").exists():
        os.environ.setdefault("LIBERO_CONFIG_PATH", str(root / ".libero"))
    vendor = root / "vendor/LIBERO"
    if vendor.is_dir() and str(vendor) not in sys.path:
        sys.path.append(str(vendor))


def catalog(env, module=None):
    result = []
    if env != "libero":
        result.append(
            dict(
                env="mujoco_stub",
                available=True,
                suites=[
                    dict(
                        benchmark="mujoco_stub",
                        available=True,
                        tasks=[
                            dict(
                                task_id=0,
                                name="pick_place",
                                instruction="Pick up the red cube and place it in the green goal zone.",
                                num_init_states=1,
                            )
                        ],
                    )
                ],
            )
        )
    if env != "mujoco_stub":
        configure_libero()
        try:
            from libero.libero import benchmark

            if module:
                importlib.import_module(module)
            registry = benchmark.get_benchmark_dict()
        except (Exception, SystemExit):
            registry = {}
        entries = []
        for name in SUITES:
            entry = dict(benchmark=name, available=False, tasks=[])
            try:
                suite = registry[name]()
                tasks = []
                for i in range(suite.get_num_tasks()):
                    task = suite.get_task(i)
                    tasks.append(
                        dict(
                            task_id=i,
                            name=task.name,
                            instruction=task.language,
                            num_init_states=len(suite.get_task_init_states(i)),
                        )
                    )
                entry.update(available=True, tasks=tasks)
            except Exception as exc:
                entry["reason"] = "Not registered" if name not in registry else type(exc).__name__
            entries.append(entry)
        result.append(
            dict(env="libero", available=any(e["available"] for e in entries), suites=entries)
        )
    return dict(**HEADER, supported_perception_modes=["gt", "obs"], environments=result)


def _run(binary, *args):
    try:
        p = subprocess.run(
            [binary, *args],
            timeout=1.65,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        return p.returncode, p.stdout
    except (OSError, subprocess.TimeoutExpired, UnicodeError):
        return None, ""


def probe(custom=None):
    from harness_rua.llm.cli_backends import find_binary

    sandbox = bool(shutil.which("sandbox-exec" if sys.platform == "darwin" else "bwrap"))
    choices = {
        "api": [],
        "codex-cli": ["gpt-6.3-astra"],
        "claude-cli": ["sonnet", "opus"],
        "gemini-cli": ["auto"],
        "custom-cli": [],
        "scripted": ["scripted"],
    }

    def inspect(backend):
        kind = "builtin" if backend == "scripted" else "cli" if backend.endswith("-cli") else "api"
        binary = version = hint = None
        state = "unknown"
        if kind == "api":
            state = (
                "configured"
                if os.getenv("OPENAI_API_KEY") and os.getenv("OPENAI_BASE_URL")
                else "unconfigured"
            )
        elif kind == "builtin":
            state = "not_applicable"
        else:
            try:
                command = (
                    shlex.split(custom or setting("LLM_CLI_CMD", ""))
                    if backend == "custom-cli"
                    else []
                )
                if backend != "custom-cli" or command:
                    binary = find_binary(backend, command[0] if command else None)
            except (ValueError, RuntimeError, OSError):
                pass
            if binary:
                code, out = _run(binary, "--version")
                match = re.search(r"\b\d+\.\d+(?:\.\d+)?\b", out)
                if code == 0 and match:
                    version = match.group()
                if backend == "codex-cli":
                    code, out = _run(binary, "login", "status")
                    if "not logged in" in out.lower():
                        state = "logged_out"
                    elif code == 0 and "logged in" in out.lower():
                        state = "logged_in"
                elif backend == "claude-cli":
                    code, out = _run(binary, "auth", "status", "--json")
                    try:
                        state = "logged_in" if json.loads(out)["loggedIn"] else "logged_out"
                    except (ValueError, TypeError, KeyError):
                        if (Path.home() / ".claude/.credentials.json").is_file():
                            state = "configured"
                elif backend == "gemini-cli":
                    state = (
                        "configured"
                        if (Path.home() / ".gemini/oauth_creds.json").is_file()
                        or os.getenv("GEMINI_API_KEY")
                        else "unknown"
                    )
                else:
                    state = "configured"
            if state not in ("logged_in", "configured"):
                hint = {
                    "codex-cli": "codex login",
                    "claude-cli": "claude auth login",
                    "gemini-cli": "gemini",
                }.get(backend)
        return dict(
            backend=backend,
            kind=kind,
            installed=kind != "cli" or bool(binary),
            binary=binary,
            version=version,
            auth_state=state,
            auth_detail=state.replace("_", " "),
            login_hint=hint,
            sandbox_available=sandbox,
            supports_reasoning_effort=backend in ("api", "codex-cli", "claude-cli"),
            reasoning_efforts=list(EFFORTS),
            recommended_models=choices[backend],
        )

    with ThreadPoolExecutor(6) as pool:
        return redact(dict(**HEADER, backends=list(pool.map(inspect, choices))))


FIELDS = set(
    "experiment completion video_policy save_video perception_mode foresight dynamic_review skills_enabled reasoning_skills_enabled autonomous_tools_enabled llm_backend model reasoning_effort base_url llm_cli_bin llm_cli_cmd llm_cli_extra_args timeout_s llm_timeout_s max_turns horizon seed episode_idx suite_module max_completion_tokens".split()
)


def prepare(spec):
    from .preflight import worker_limit

    if "max_episodes_per_worker" in spec:
        if spec["max_episodes_per_worker"] is None:
            raise ValueError("max_episodes_per_worker must be nonnegative")
        worker_limit(spec["max_episodes_per_worker"])
    for k in ("num_workers", "num_gpus"):
        if spec.get(k) is not None and (
            type(spec[k]) is not int or spec[k] < int(k == "num_workers")
        ):
            raise ValueError(f"Invalid {k}")
    for k in ("resume", "retry_crashes"):
        if k in spec and type(spec[k]) is not bool:
            raise ValueError(f"Invalid {k}")
    jobs = []
    ids = set()
    for row in spec["jobs"]:
        if not {"env", "benchmark", "task_id"} <= row.keys():
            raise ValueError("Missing job fields")
        job = {
            k: v
            for k, v in {**spec, **row}.items()
            if k in FIELDS | {"env", "benchmark", "task_id"}
        }
        mode = job.get("experiment")
        if mode is not None:
            if mode not in ("M00", "M01", "M10", "M11"):
                raise ValueError("Invalid experiment")
            for k, flag in zip(("reasoning_skills_enabled", "autonomous_tools_enabled"), mode[1:]):
                if job.setdefault(k, flag == "1") != (flag == "1"):
                    raise ValueError("Conflicting experiment flags")
        if job.get("completion", "agent") != "agent":
            raise ValueError("Only agent completion is available")
        job.setdefault("video_policy", "all" if job.get("save_video", True) else "none")
        if job["video_policy"] not in ("all", "failures_or_recovery", "none"):
            raise ValueError("Invalid video_policy")
        if job["env"] not in ("libero", "mujoco_stub") or job.get("perception_mode", "gt") not in (
            "gt",
            "obs",
        ):
            raise ValueError("Invalid environment or perception mode")
        for k in ("episode_idx", "seed"):
            job.setdefault(k, 0)
        for k in ("seed", "task_id", "episode_idx", "max_turns", "horizon"):
            if k in job and (
                type(job[k]) is not int or job[k] < int(k in ("max_turns", "horizon"))
            ):
                raise ValueError(f"Invalid {k}")
        for k in ("timeout_s", "llm_timeout_s"):
            if k in job and not 0 < job[k] < float("inf"):
                raise ValueError(f"Invalid {k}")
        for k in (
            "foresight",
            "dynamic_review",
            "skills_enabled",
            "reasoning_skills_enabled",
            "autonomous_tools_enabled",
            "save_video",
        ):
            if k in job and not isinstance(job[k], bool):
                raise ValueError(f"Invalid {k}")
        key = (
            row.get("job_id") or f"{job['benchmark']}__task{job['task_id']}__ep{job['episode_idx']}"
        )
        if key in ids and not row.get("job_id"):
            key += f"__seed{job['seed']}"
        if key in ids or not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", key):
            raise ValueError("Invalid or duplicate job_id")
        ids.add(key)
        if (
            job["env"] == "mujoco_stub"
            and not job.get("model")
            and job.get("llm_backend", "auto") == "auto"
        ):
            job["model"] = "scripted"
        llm = resolve_job_spec(job)
        if job["env"] == "libero" and llm.backend == "scripted":
            raise ValueError("LIBERO requires a real backend")
        job.setdefault("timeout_s", 240 if llm.backend.endswith("-cli") else 60)
        job.update(job_id=key, worker_grace_s=30)
        jobs.append(job)
    if not jobs:
        raise ValueError("Empty batch")
    return jobs


class Progress:
    """Workers append to private journals. Only the parent emits public JSONL."""

    def __init__(self, args, output, spec):
        self.batch = spec.get("batch_id") or uuid.uuid4().hex
        self.output = output if args.progress_jsonl else None
        self.file = None
        if args.progress_file:
            path = Path(args.progress_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            self.file = path.open("a", buffering=1)
        self.offsets = {}
        self.cancelled = 0

    def emit(self, event, **fields):
        text = json.dumps(
            redact(dict(event=event, batch_id=self.batch, timestamp=time.time(), **fields)),
            ensure_ascii=False,
            allow_nan=False,
        )
        for sink in [self.file, self.output]:
            if sink:
                print(text, file=sink, flush=True)

    def poll(self, job):
        path = Path(job["_journal"])
        if not path.exists():
            return
        with path.open("rb") as f:
            f.seek(self.offsets.get(path, 0))
            for line in f:
                if not line.endswith(b"\n"):
                    break
                self.emit(**json.loads(line))
                self.offsets[path] = f.tell()

    def finished(self, job, row):
        self.poll(job)
        row.setdefault("decision_metrics", {})
        self.emit(
            "job_finished",
            job_id=job["job_id"],
            episode_uid=row.get("episode_uid"),
            bundle_path=row.get("bundle_path"),
            metrics=row,
        )


def run_batch(args, output, spec):
    from .parallel_runner import ParallelRolloutRunner

    jobs = prepare(spec)
    if any(j["env"] == "libero" for j in jobs):
        configure_libero()
    root = Path(spec.get("output_dir", args.output_dir)).resolve()
    workers = min(spec.get("num_workers", 1), len(jobs))
    progress = Progress(args, output, spec)
    runner = ParallelRolloutRunner(
        root,
        workers,
        spec.get("num_gpus"),
        spec.get("resume", False),
        retry_crashes=spec.get("retry_crashes", False),
        progress=progress,
        max_episodes_per_worker=spec.get(
            "max_episodes_per_worker", getattr(args, "max_episodes_per_worker", None)
        ),
        expected_package_root=getattr(args, "expect_package_root", None)
        or spec.get("expect_package_root"),
    )

    def stop(sig, frame):
        progress.cancelled = sig

    old = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        progress.emit(
            "batch_started", total_jobs=len(jobs), num_workers=workers, output_dir=str(root)
        )
        for job in jobs:
            job["_journal"] = str(
                root / "runtime" / job["job_id"] / f"progress-{uuid.uuid4().hex}.jsonl"
            )
            progress.emit(
                "job_queued",
                **{k: job[k] for k in ("env", "job_id", "benchmark", "task_id", "episode_idx")},
            )
        summary = runner.run(jobs)
        if progress.cancelled:
            progress.emit("batch_cancelled", signal=progress.cancelled)
            return 128 + progress.cancelled
        progress.emit("batch_finished", summary=summary)
        if not args.progress_jsonl:
            print(json.dumps(redact(summary)), file=output, flush=True)
        return 0
    finally:
        for s, handler in old.items():
            signal.signal(s, handler)
        if progress.file:
            progress.file.close()
