"""One v0.5 direct rollout per cell. Scripted runs use the synthetic MuJoCo scene."""

import argparse
import csv
import json
import sys
from itertools import product
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from harness_rua.cli import main as rollout
from harness_rua.core.engine import ROBODOJO_TIMEOUT_S, default_turns
from harness_rua.settings import setting


def levels(text):
    values = list(map(int, text.split(",")))
    if len(set(values)) != len(values) or not set(values) <= set(range(4)):
        raise argparse.ArgumentTypeError("Use distinct levels 0..3")
    return values


def metrics(results):
    def avg(key):
        return mean(r.get(key, 0) for r in results) if results else ""

    return dict(
        episodes=len(results),
        objective_success=avg("objective_success"),
        mean_llm_calls=avg("llm_calls"),
        mean_control_steps=avg("control_steps"),
        mean_tokens=avg("prompt_tokens") + avg("completion_tokens"),
        mean_wall_clock_s=avg("wall_clock_s"),
        budget_exhausted_rate=avg("budget_exhausted"),
        infra_crash_rate=avg("infra_crash"),
    )


def write(root, rows, title):
    with (root / "matrix_summary.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with (root / "matrix_summary.md").open("w") as out:
        print("#", title, file=out)
        print("\n|objective_success|T0|T1|T2|T3|\n|---|---|---|---|---|", file=out)
        rates = {r["cell"]: r["objective_success"] for r in rows}
        for s in range(4):
            print(
                f"|S{s}|" + "|".join(str(rates.get(f"S{s}_T{t}", "—")) for t in range(4)) + "|",
                file=out,
            )
        print("\n|" + "|".join(rows[0]) + "|\n|" + "---|" * len(rows[0]), file=out)
        for r in rows:
            print(
                "|"
                + "|".join(str(round(v, 5)) if isinstance(v, float) else str(v) for v in r.values())
                + "|",
                file=out,
            )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for axis in "st":
        p.add_argument(f"--{axis}-levels", type=levels, default="0,1,2,3")
    for flag in ("include-legacy-fsm", "resume", "retry-crashes", "dry-run"):
        p.add_argument("--" + flag, action="store_true")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--llm-backend",
        default="scripted",
        choices=["scripted", "api", "codex-cli", "claude-cli", "gemini-cli"],
    )
    p.add_argument("--env", choices=("libero", "mujoco_stub", "robodojo"))
    p.add_argument("--robodojo-tasks")
    p.add_argument("--geometry-tool", choices=("off", "triangulate"), default="off")
    p.add_argument("--macro-dof", type=int, choices=(4, 6), default=4)
    p.add_argument("--benchmark", default="libero_spatial")
    p.add_argument("--task-ids", default="0")
    for key, value in (
        ("episodes-per-task", 1),
        ("num-workers", 1),
        ("seed", 0),
        ("max-episodes-per-worker", setting("MAX_EPISODES_PER_WORKER", "5")),
        ("max-turns", None),
        ("max-completion-tokens", None),
        ("timeout-s", None),
        ("llm-timeout-s", 120),
    ):
        p.add_argument("--" + key, type=int, default=value)
    for key in ("model", "base-url", "reasoning-effort"):
        p.add_argument("--" + key)
    a = p.parse_args(argv)
    if a.retry_crashes and not a.resume:
        p.error("--retry-crashes requires --resume")
    if (
        a.max_episodes_per_worker < 0
        or min(a.episodes_per_task, a.num_workers, a.llm_timeout_s) < 1
        or (a.timeout_s is not None and a.timeout_s < 1)
        or (a.max_turns is not None and a.max_turns < 1)
    ):
        p.error("Invalid worker or episode budget")
    stub = a.llm_backend == "scripted"
    env = a.env or (
        "robodojo" if a.benchmark == "robodojo" else "mujoco_stub" if stub else "libero"
    )
    if env == "robodojo":
        if a.include_legacy_fsm:
            p.error("RoboDojo supports the S/T matrix only")
        a.benchmark = "robodojo"
    elif a.benchmark == "robodojo" or a.robodojo_tasks:
        p.error("Conflicting environment and RoboDojo options")
    flags = [
        "--env",
        env,
        "--perception-mode",
        "obs" if env == "robodojo" else "gt",
        "--horizon",
        "3000",
        "--video-policy",
        "none" if stub else "all",
    ]
    for k, v in vars(a).items():
        if (
            k
            in (
                "env",
                "output_dir",
                "s_levels",
                "t_levels",
                "include_legacy_fsm",
                "dry_run",
                "max_turns",
                "timeout_s",
            )
            or v is None
            or v is False
        ):
            continue
        flags.append("--" + k.replace("_", "-"))
        if v is not True:
            flags.append(str(v))
    if (
        a.dry_run
        and (a.output_dir / "matrix_summary.csv").exists()
        and any(a.output_dir.glob("*/summary.json"))
    ):
        p.error("Use a separate dry-run directory to preserve completed results")
    rows = []
    cells = list(product(a.s_levels, a.t_levels))
    if a.include_legacy_fsm:
        cells.append((None, 3))
    for s, t in cells:
        cell = "legacy_S3_T3" if s is None else f"S{s}_T{t}"
        directory = a.output_dir / cell
        directory.mkdir(parents=True, exist_ok=True)
        turns = a.max_turns or default_turns(t, s, robodojo=env == "robodojo")
        timeout = a.timeout_s or (ROBODOJO_TIMEOUT_S[t] if env == "robodojo" else 600)
        args = flags + [
            "--output-dir",
            str(directory),
            "--tool-level",
            str(t),
            "--max-turns",
            str(turns),
            "--timeout-s",
            str(timeout),
        ]
        if s is not None:
            args += ["--scaffolding-level", str(s)]
        results = []
        if a.dry_run and env == "robodojo" and (a.geometry_tool != "off" or a.macro_dof == 6):
            jobs = rollout(args, plan_only=True)
            fields = (
                "job_id",
                "task_id",
                "env",
                "benchmark",
                "seed",
                "episode_idx",
                "num_workers",
                "perception_mode",
                "scaffolding_level",
                "tool_level",
                "max_turns",
                "timeout_s",
                "horizon",
                "llm_timeout_s",
                "llm_backend",
                "model",
                "reasoning_effort",
                "video_policy",
            )
            plan = [
                {k: job[k] for k in fields} | {"geometry_tool": job.get("geometry_tool", "off")}
                | ({"macro_dof": job["macro_dof"]} if "macro_dof" in job else {})
                for job in jobs
            ]
            (directory / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        elif not a.dry_run:
            if rollout(args):
                raise RuntimeError(cell)
            results = json.loads((directory / "summary.json").read_text())["results"]
        rows.append(
            dict(cell=cell, environment=env, max_turns=turns, timeout_s=timeout, **metrics(results))
        )
        write(
            a.output_dir,
            rows,
            ("DRY RUN " if a.dry_run else "") + f"{env} · {a.llm_backend} · {a.model or 'default'}",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
