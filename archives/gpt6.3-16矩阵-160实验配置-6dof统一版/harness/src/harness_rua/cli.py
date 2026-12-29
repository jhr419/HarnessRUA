import argparse
import json
import os
import sys
from contextlib import contextmanager, redirect_stdout
from pathlib import Path

from harness_rua.runner.parallel_runner import ParallelRolloutRunner
from harness_rua.settings import setting


@contextmanager
def clean_output():
    # Include native banners and inherited worker stdout, not just Python print().
    sys.stdout.flush()
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as output:
        stream = output if sys.stdout is sys.__stdout__ else sys.stdout
        os.dup2(2, 1)
        try:
            with redirect_stdout(sys.stderr):
                yield stream
        finally:
            if os.name == "posix":
                import ctypes

                ctypes.CDLL(None).fflush(None)
            os.dup2(output.fileno(), 1)


def main(argv=None, *, plan_only=False):
    parser = argparse.ArgumentParser(description="RUA Harness parallel rollout")
    group = parser.add_mutually_exclusive_group()
    for flag in ("--list-tasks-json", "--probe-backends-json", "--live-debug-ipc", "--check-llm"):
        group.add_argument(flag, action="store_true")
    group.add_argument("--jobs-file")
    parser.add_argument("--progress-file")
    parser.add_argument("--progress-jsonl", action="store_true")
    parser.add_argument(
        "--skills",
        dest="skills_enabled",
        action=argparse.BooleanOptionalAction,
        default=setting("SKILLS", "1") != "0",
    )
    parser.add_argument(
        "--reasoning-skills",
        action=argparse.BooleanOptionalAction,
        dest="reasoning_skills_enabled",
        default=setting("REASONING_SKILLS", "0") == "1",
    )
    parser.add_argument(
        "--autonomous-tools",
        action=argparse.BooleanOptionalAction,
        dest="autonomous_tools_enabled",
        default=setting("AUTONOMOUS_TOOLS", "0") == "1",
    )
    parser.add_argument("--ipc-port", default="0")
    parser.add_argument("--env", choices=("mujoco_stub", "libero", "robodojo", "all"))
    parser.add_argument(
        "--benchmark",
        choices=(
            "libero_spatial",
            "libero_object",
            "libero_goal",
            "libero_10",
            "libero_90",
            "libero_plus",
            "libero_pro",
            "robodojo",
        ),
        default="libero_spatial",
    )
    parser.add_argument("--geometry-tool", choices=("off", "triangulate"), default="off")
    parser.add_argument("--macro-dof", type=int, choices=(4, 6), default=4)
    parser.add_argument("--robodojo-tasks", help="Comma-separated RoboDojo task names or all")
    parser.add_argument("--task-ids", "--task-id", default="0", help="Comma separated task IDs")
    parser.add_argument("--episodes-per-task", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--num-gpus", type=int, default=None)
    parser.add_argument(
        "--perception-mode", choices=("gt", "obs"), default=setting("PERCEPTION_MODE", "gt")
    )
    parser.add_argument("--model")
    parser.add_argument("--foresight", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dynamic-review", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--reasoning-effort", choices=("off", "low", "medium", "high", "xhigh"))
    parser.add_argument(
        "--llm-backend",
        default=setting("LLM_BACKEND", "auto"),
        choices=("auto", "api", "scripted", "codex-cli", "claude-cli", "gemini-cli", "custom-cli"),
    )
    parser.add_argument("--llm-cli-bin", default=setting("LLM_CLI_BIN"))
    parser.add_argument("--llm-cli-cmd", default=setting("LLM_CLI_CMD"))
    parser.add_argument("--llm-cli-extra-args", default=setting("LLM_CLI_EXTRA_ARGS", ""))
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"))
    parser.add_argument("--output-dir", default="outputs/mvp")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--retry-crashes",
        action="store_true",
        help="With --resume, re-run infrastructure crashes only",
    )
    parser.add_argument("--max-completion-tokens", type=int, default=2048)
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Record all LIBERO cameras every control step to H.264 MP4 (including stub)",
    )
    parser.add_argument("--timeout-s", type=float, default=None)
    parser.add_argument("--llm-timeout-s", type=float, default=None)
    parser.add_argument("--tool-level", type=int, choices=(0, 1, 2, 3), default=3)
    parser.add_argument("--max-turns", type=int)
    parser.add_argument("--scaffolding-level", type=int, choices=range(4))
    parser.add_argument(
        "--max-episodes-per-worker", type=int, default=setting("MAX_EPISODES_PER_WORKER", "5")
    )
    parser.add_argument("--horizon", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--suite-module", help="Import extension module registering a LIBERO suite")
    parser.add_argument(
        "--video-policy",
        choices=("all", "failures_or_recovery", "none"),
        help="Retention policy (default: all)",
    )
    args = parser.parse_args(argv)
    robo = args.env == "robodojo" or args.benchmark == "robodojo"
    if robo:
        import re

        if args.env not in (None, "robodojo") or args.jobs_file or args.live_debug_ipc:
            parser.error("Use direct rollout for RoboDojo")
        args.env = args.benchmark = "robodojo"
        args.perception_mode = "obs"
        if args.scaffolding_level is None:
            args.scaffolding_level = 3
        names = [v.strip() for v in (args.robodojo_tasks or "general_pickup").split(",")]
        if names == ["all"]:
            if not os.environ.get("ROBODOJO_ROOT"):
                parser.error("RoboDojo task discovery requires ROBODOJO_ROOT")
            folder = Path(os.environ["ROBODOJO_ROOT"]) / "task/RoboDojo"
            names = sorted(
                p.stem
                for p in (folder / "config").glob("[A-Za-z]*.yml")
                if (folder / "tasks" / (p.stem + ".py")).is_file()
            )
            if not names:
                parser.error("No RoboDojo task configs with matching implementations")
        if len(set(names)) != len(names) or any(
            not re.fullmatch("[A-Za-z][A-Za-z0-9_]*", name) for name in names
        ):
            parser.error("Expected distinct RoboDojo task names")
        if os.environ.get("EVAL_ENV_TYPE") == "debug" and args.llm_backend == "auto":
            args.llm_backend = "scripted"
    elif args.robodojo_tasks:
        parser.error("--robodojo-tasks requires RoboDojo")
    if not robo or args.tool_level == 0 or args.geometry_tool == "off":
        del args.geometry_tool  # Preserve the original job schema when no tool is available.
    if not robo or args.tool_level < 2 or args.macro_dof == 4:
        del args.macro_dof
    if args.max_episodes_per_worker < 0:
        parser.error("--max-episodes-per-worker must be nonnegative")
    if args.max_turns is None or (robo and args.timeout_s is None):
        from harness_rua.core.engine import ROBODOJO_TIMEOUT_S, default_turns

        if args.max_turns is None:
            args.max_turns = default_turns(args.tool_level, args.scaffolding_level, robodojo=robo)
        if robo and args.timeout_s is None:
            args.timeout_s = ROBODOJO_TIMEOUT_S[args.tool_level]
    if (args.tool_level != 3 or args.scaffolding_level is not None) and (
        args.jobs_file or args.progress_file or args.progress_jsonl
    ):
        parser.error("Experimental tool levels require direct rollout, not System API")
    if args.list_tasks_json or args.probe_backends_json or args.jobs_file:
        from .runner.system_api import catalog, probe, run_batch

        with clean_output() as output:
            if args.jobs_file:
                spec = json.loads(Path(args.jobs_file).read_text())
                # An explicit ablation must override even a previously exported job manifest.
                flags = set(sys.argv[1:] if argv is None else argv)
                if flags.intersection({"--skills", "--no-skills"}) or not args.skills_enabled:
                    spec["skills_enabled"] = args.skills_enabled
                    for row in spec.get("jobs", []):
                        row["skills_enabled"] = args.skills_enabled
                else:
                    spec.setdefault("skills_enabled", args.skills_enabled)
                key = "reasoning_skills_enabled"
                if flags.intersection({"--reasoning-skills", "--no-reasoning-skills"}):
                    spec[key] = args.reasoning_skills_enabled
                    for row in spec.get("jobs", []):
                        row[key] = args.reasoning_skills_enabled
                else:
                    spec.setdefault(key, args.reasoning_skills_enabled)
                key = "autonomous_tools_enabled"
                if flags.intersection({"--autonomous-tools", "--no-autonomous-tools"}):
                    spec[key] = args.autonomous_tools_enabled
                    for row in spec.get("jobs", []):
                        row[key] = args.autonomous_tools_enabled
                else:
                    spec.setdefault(key, args.autonomous_tools_enabled)
                if args.video_policy:
                    spec.setdefault("video_policy", args.video_policy)
                if args.resume or args.retry_crashes:
                    spec["resume"] = True
                if args.retry_crashes:
                    spec["retry_crashes"] = True
                return run_batch(args, output, spec)
            data = (
                catalog(args.env or "all", args.suite_module)
                if args.list_tasks_json
                else probe(args.llm_cli_cmd)
            )
            print(json.dumps(data, ensure_ascii=False), file=output, flush=True)
            return 0
    args.video_policy = args.video_policy or "all"
    args.env = args.env or "mujoco_stub"
    if args.env == "libero":
        from harness_rua.runner.system_api import configure_libero

        configure_libero()
    if args.env == "all":
        parser.error("all requires --list-tasks-json")
    if args.perception_mode not in ("gt", "obs"):
        parser.error("Invalid HARNESS_RUA_PERCEPTION_MODE")
    from harness_rua.llm.spec import resolve_llm_spec

    if args.env in ("robodojo", "libero") and args.llm_backend == "auto" and not args.model:
        args.llm_backend = "codex-cli"
        args.model = "gpt-6.3-astra"
        args.reasoning_effort = args.reasoning_effort or setting("REASONING_EFFORT", "high")
    if args.model is None and args.llm_backend in {"auto", "api"}:
        args.model = os.getenv("MODEL_NAME")
    if (
        not args.model
        and args.llm_backend == "auto"
        and args.env == "mujoco_stub"
        and not args.check_llm
    ):
        args.model = "scripted"
    try:
        spec = resolve_llm_spec(args.llm_backend, args.model, args.reasoning_effort)
    except ValueError as exc:
        parser.error(str(exc))
    args.reasoning_effort = spec.reasoning_effort
    args.llm_backend, args.model = spec.backend, spec.model
    args.timeout_s = (
        args.timeout_s
        if args.timeout_s is not None
        else (
            240.0 if spec.backend.endswith("-cli") else float(setting("LAUNCHER_API_TIMEOUT", "60"))
        )
    )
    args.llm_timeout_s = (
        args.llm_timeout_s
        if args.llm_timeout_s is not None
        else (120.0 if spec.backend.endswith("-cli") else 75.0)
    )
    if args.check_llm:
        with clean_output() as output:
            return check_llm(vars(args), output)
    if args.retry_crashes and not args.resume:
        parser.error("--retry-crashes requires --resume")
    if args.horizon < 1:
        parser.error("--horizon must be positive")
    if args.llm_timeout_s <= 0:
        parser.error("--llm-timeout-s must be positive")
    if args.max_completion_tokens < 1:
        parser.error("--max-completion-tokens must be positive")
    try:
        task_ids = [int(value) for value in args.task_ids.split(",")]
    except ValueError:
        parser.error("--task-ids must contain integers separated by commas")
    if len(set(task_ids)) != len(task_ids) or any(t < 0 for t in task_ids):
        parser.error("Task IDs must be distinct nonnegative integers")
    if min(args.episodes_per_task, args.num_workers, args.max_turns) < 1 or args.timeout_s <= 0:
        parser.error("Episode, worker, turn counts and timeout must be positive")
    if args.num_gpus is not None and args.num_gpus < 0:
        parser.error("--num-gpus must be nonnegative")
    if args.llm_backend == "api" and not args.model:
        parser.error("API backend requires --model or MODEL_NAME")
    if args.env == "libero" and args.llm_backend == "scripted":
        parser.error("LIBERO requires a real multimodal backend")
    runner_options = {}
    if robo:
        from harness_rua.runner.robodojo import run_robodojo_episode

        if (args.llm_backend == "scripted") != (os.environ.get("EVAL_ENV_TYPE") == "debug"):
            parser.error("RoboDojo scripted runs require EVAL_ENV_TYPE=debug and vice versa")
        if not plan_only and not os.environ.get("ROBODOJO_ROOT"):
            parser.error("Set ROBODOJO_ROOT to the official checkout with HarnessRUA_ST linked")
        task_ids = names
        runner_options["episode_fn"] = run_robodojo_episode
    suite = args.benchmark if args.env in ("libero", "robodojo") else "mujoco_stub"
    jobs = []
    for task_id in task_ids:
        for episode in range(args.episodes_per_task):
            job = vars(args).copy()
            job.update(
                job_id=f"{suite}__task{task_id}__ep{episode}",
                task_id=task_id,
                episode_idx=episode,
                seed=args.seed + episode,
                benchmark=suite,
            )
            if robo:
                job["worker_grace_s"] = 300  # Isaac Sim startup and MP4 finalization
            jobs.append(job)
    if plan_only:
        return jobs
    if args.live_debug_ipc:
        if len(jobs) != 1 or args.num_workers != 1:
            parser.error("Live IPC requires one episode and one worker")
        from .runner.live_ipc import serve

        with clean_output() as output:
            return serve(jobs[0], args.ipc_port, output)
    if args.progress_file or args.progress_jsonl:
        from .runner.system_api import run_batch

        with clean_output() as output:
            return run_batch(args, output, dict(vars(args), jobs=jobs))
    summary = ParallelRolloutRunner(
        args.output_dir,
        args.num_workers,
        args.num_gpus,
        args.resume,
        retry_crashes=args.retry_crashes,
        max_episodes_per_worker=args.max_episodes_per_worker,
        **runner_options,
    ).run(jobs)
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    return 0


def check_llm(cfg, output=None):
    import time

    import numpy as np

    from harness_rua.llm.client import create_llm_client, image_part
    from harness_rua.llm.redaction import redact

    start = time.monotonic()
    cfg = dict(cfg, timeout_s=cfg["llm_timeout_s"] + 2)
    image = np.full((64, 64, 3), 128, np.uint8)
    image[16:48, 16:48] = (255, 0, 0)
    client = None
    result = {
        "reasoning_effort": cfg.get("reasoning_effort"),
        "llm_backend": cfg["llm_backend"],
        "model": cfg.get("model") or "default",
    }
    try:
        client = create_llm_client(cfg, start_monotonic=start)
        if cfg["llm_backend"].endswith("-cli"):
            from harness_rua.llm.cli_backends import find_binary

            result["binary"] = (
                find_binary(cfg["llm_backend"], cfg.get("llm_cli_bin"))
                if cfg["llm_backend"] != "custom-cli"
                else "custom command"
            )
        parsed = client.complete(
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": 'Locate the red square. Return ONLY {"ok":true,"bbox_1000":[x1,y1,x2,y2]}.',
                        },
                        image_part(image),
                    ],
                }
            ],
            purpose="check_llm",
        )
        box = parsed.get("bbox_1000", [])
        if (
            parsed.get("ok") is not True
            or len(box) != 4
            or not all(isinstance(x, (int, float)) and 0 <= x <= 1000 for x in box)
            or not (box[0] < box[2] and box[1] < box[3])
        ):
            raise ValueError("Invalid multimodal detection response")
        result.update(ok=True, parsed=parsed)
        code = 0
    except Exception as exc:
        result.update(
            ok=False,
            error=redact(str(exc)),
            advice="Check CLI version/login and isolation support; use --llm-timeout-s to adjust the request budget.",
        )
        code = 1
    finally:
        if client is not None and hasattr(client, "client"):
            client.client.close()
    result["elapsed_s"] = time.monotonic() - start
    print(json.dumps(redact(result), ensure_ascii=False, indent=2), file=output)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
