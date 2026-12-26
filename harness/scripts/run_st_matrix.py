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
from harness_rua.core.engine import default_turns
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
    p.add_argument("--benchmark", default="libero_spatial")
    p.add_argument("--task-ids", default="0")
    for key, value in (
        ("episodes-per-task", 1),
        ("num-workers", 1),
        ("seed", 0),
        ("max-episodes-per-worker", setting("MAX_EPISODES_PER_WORKER", "5")),
        ("max-turns", None),
        ("timeout-s", 600),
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
        or min(a.episodes_per_task, a.num_workers, a.timeout_s, a.llm_timeout_s) < 1
        or (a.max_turns is not None and a.max_turns < 1)
    ):
        p.error("Invalid worker or episode budget")
    stub = a.llm_backend == "scripted"
    env = "mujoco_stub" if stub else "libero"
    flags = [
        "--env",
        env,
        "--perception-mode",
        "gt",
        "--horizon",
        "3000",
        "--video-policy",
        "none" if stub else "all",
    ]
    for k, v in vars(a).items():
        if (
            k
            in ("output_dir", "s_levels", "t_levels", "include_legacy_fsm", "dry_run", "max_turns")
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
        turns = a.max_turns or default_turns(t, s)
        args = flags + [
            "--output-dir",
            str(directory),
            "--tool-level",
            str(t),
            "--max-turns",
            str(turns),
        ]
        if s is not None:
            args += ["--scaffolding-level", str(s)]
        results = []
        if not a.dry_run:
            if rollout(args):
                raise RuntimeError(cell)
            results = json.loads((directory / "summary.json").read_text())["results"]
        rows.append(dict(cell=cell, environment=env, max_turns=turns, **metrics(results)))
        write(
            a.output_dir,
            rows,
            ("DRY RUN " if a.dry_run else "") + f"{env} · {a.llm_backend} · {a.model or 'default'}",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
