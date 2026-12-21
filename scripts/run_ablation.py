"""Print a paired 2x2 LIBERO experiment manifest. Only --execute starts paid model calls."""

import argparse
import json
import os
from pathlib import Path

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def matrix(tasks, effort, mode):
    for suite, idx in tasks:
        for foresight, review in ((False, False), (True, False), (False, True), (True, True)):
            yield dict(
                job_id=f"{suite}__task{idx}__ep0__a{int(foresight)}b{int(review)}",
                benchmark=suite,
                task_id=idx,
                env="libero",
                perception_mode=mode,
                seed=0,
                episode_idx=0,
                llm_backend="codex-cli",
                model=os.getenv("MODEL_NAME"),
                reasoning_effort=effort,
                foresight=foresight,
                dynamic_review=review,
                timeout_s=420,
                llm_timeout_s=120,
                worker_grace_s=30,
                max_turns=40,
                horizon=3000,
                save_video=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--full", action="store_true", help="All four suites, otherwise only Goal 3"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ablation"))
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--effort", choices=["medium", "high", "xhigh"], default="high")
    parser.add_argument("--mode", choices=["gt", "obs"], default="gt")
    args = parser.parse_args()
    if args.num_workers < 1:
        parser.error("num-workers must be positive")
    tasks = [(s, i) for s in SUITES for i in range(10)] if args.full else [("libero_goal", 3)]
    jobs = list(matrix(tasks, args.effort, args.mode))
    payload = json.dumps(jobs, indent=2)
    if not args.execute:
        print(payload)
        return
    from harness_rua.runner.parallel_runner import ParallelRolloutRunner

    os.environ.setdefault("LIBERO_CONFIG_PATH", str(Path(__file__).resolve().parents[1] / "harness/.libero"))
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=False)
    (root / "jobs.json").write_text(payload)
    results = ParallelRolloutRunner(root, num_workers=args.num_workers).run(jobs)["results"]
    by_id = {r["job_id"]: r for r in results}
    records = []
    for job in jobs:
        row = by_id[job["job_id"]]
        record = {
            k: job[k] for k in ("job_id", "benchmark", "task_id", "foresight", "dynamic_review")
        }
        record.update(
            {
                k: row.get(k)
                for k in (
                    "episode_uid",
                    "objective_success",
                    "harness_done",
                    "infra_crash",
                    "llm_calls",
                    "recovery_triggers",
                    "completion_tokens",
                    "wall_clock_s",
                )
            }
        )
        if row.get("episode_uid"):
            manifest = root / "episodes" / row["episode_uid"] / "manifest.json"
            if manifest.exists():
                record.update(json.loads(manifest.read_text()).get("decision_metrics", {}))
        records.append(record)
    (root / "paired.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
