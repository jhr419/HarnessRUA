"""Construct, reset and close real LIBERO environments without creating an LLM."""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

from harness_rua.runner.parallel_runner import ParallelRolloutRunner, fd_snapshot
from harness_rua.runner.system_api import configure_libero


def measure(job):
    from harness_rua.adapters.libero_adapter import LiberoEnvAdapter

    samples = {"before": fd_snapshot()}
    adapter = LiberoEnvAdapter(
        benchmark_name=job["benchmark"],
        task_id=job["task_id"],
        worker_rank=job["worker_rank"],
        num_gpus=job["num_gpus"],
    )
    try:
        samples["created"] = fd_snapshot()
        adapter.reset(seed=0)
        samples["reset"] = fd_snapshot()
    finally:
        adapter.close()
    samples["closed"] = fd_snapshot()
    return dict(job_id=job["job_id"], pid=os.getpid(), rank=job["worker_rank"], samples=samples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--num-workers", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    if args.episodes < 15:
        parser.error("at least 15 environments are required")
    configure_libero()
    runner = ParallelRolloutRunner(
        args.output_dir,
        num_workers=args.num_workers,
        num_gpus=1,
        max_episodes_per_worker=5,
        episode_fn=measure,
        expected_package_root=Path(__file__).resolve().parents[1] / "src" / "harness_rua",
    )
    jobs = [
        dict(job_id=f"fd_{i:03}", env="libero", benchmark="libero_object", task_id=9, timeout_s=90)
        for i in range(args.episodes)
    ]
    summary = runner.run(jobs)
    groups = defaultdict(list)
    errors = []
    peak = 0
    for row in summary["results"]:
        if row.get("infra_crash"):
            errors.append(row["error"])
            continue
        groups[row["rank"]].append(row)
        peak = max(peak, *(s["total"] or 0 for s in row["samples"].values()))
        if any(s["total"] is None for s in row["samples"].values()):
            errors.append(f"{row['job_id']} missing FD measurements")
    expected = 0
    for rank, rows in groups.items():
        expected += (len(rows) - 1) // 5
        baseline = rows[0]["samples"]["closed"]
        for i, row in enumerate(rows):
            if i and (row["pid"] != rows[i - 1]["pid"]) != (i % 5 == 0):
                errors.append(f"unexpected PID at {rank}/{i + 1}")
            if i % 5 == 0:
                sample = row["samples"]["closed"]
                if any(abs((sample[k] or 0) - (baseline[k] or 0)) > 10 for k in ("total", "obj")):
                    errors.append(f"FD baseline drift at {rank}/{i + 1}")
    soft = summary["preflight"]["nofile_soft"]
    if not expected or summary["worker_recycles"] != expected:
        errors.append("worker recycle count mismatch")
    if peak >= 0.75 * min(1024, soft if soft > 0 else 1024):
        errors.append("FD peak too high")
    result = dict(
        ok=not errors,
        errors=errors,
        episodes=len(jobs),
        peak=peak,
        worker_recycles=summary["worker_recycles"],
        nofile_soft=soft,
    )
    (args.output_dir / "fd_check.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
