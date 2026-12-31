import json
import multiprocessing as mp
import os
import signal
import subprocess
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

from harness_rua.core.event_log import EpisodeEndEvent, EpisodeStartEvent, EventLogger
from harness_rua.llm.spec import resolve_job_spec
from harness_rua.runner.episode_runner import run_single_episode, trajectory_path
from harness_rua.settings import setting


def completed_metrics(path):
    try:
        lines = Path(path).read_text().splitlines()
        last = EpisodeEndEvent.model_validate(json.loads(lines[-1]))
        metrics = dict(last.metrics)
        metrics["infra_crash"] = bool(
            last.infra_crash
            or metrics.get("infra_crash", False)
            or metrics.get("error", "").startswith("WORKER_CRASH")
        )
        return metrics
    except (OSError, ValueError, IndexError):
        return None


SWITCHES = ("reasoning_skills_enabled", "autonomous_tools_enabled")


def aggregate(results):
    def mean(field):
        return float(np.mean([r.get(field, 0) for r in results])) if results else 0.0

    def task_group(field):
        groups = {}
        for row in results:
            key = f"{row.get('benchmark', 'unknown')}__task{row.get('task_id', 0)}"
            groups.setdefault(key, []).append(float(row.get(field, 0)))
        return {
            key: {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "episodes": len(values),
            }
            for key, values in groups.items()
        }

    recovery_count = sum(r.get("recovery_triggers", 0) for r in results)
    per_task = task_group("objective_success")
    task_means = [row["mean"] for row in per_task.values()]
    return {
        "episodes": len(results),
        "objective_success_rate": mean("objective_success"),
        "objective_success_std": float(
            np.std([float(r.get("objective_success", 0)) for r in results])
        )
        if results
        else 0.0,
        "task_sr_mean": float(np.mean(task_means)) if task_means else 0.0,
        "task_sr_std": float(np.std(task_means)) if task_means else 0.0,
        "per_task": per_task,
        "harness_completion_rate": mean("harness_done"),
        "false_positive_rate": mean("false_positive"),
        "judge_disagreements": sum(r.get("judge_disagreement") is True for r in results),
        "judge_comparisons": sum(r.get("judge_disagreement") is not None for r in results),
        "mean_llm_calls": mean("llm_calls"),
        "mean_tool_calls": mean("tool_calls"),
        "collision_stall_rate": mean("collision_stall"),
        "recovery_trigger_rate": (
            sum(bool(r.get("recovery_triggers", 0)) for r in results) / len(results)
            if results
            else 0.0
        ),
        "mean_recovery_triggers": mean("recovery_triggers"),
        "recovery_success_rate": sum(r.get("recovery_successes", 0) for r in results)
        / recovery_count
        if recovery_count
        else 0.0,
        "mean_wall_clock_s": mean("wall_clock_s"),
        "prompt_tokens": sum(r.get("prompt_tokens", 0) for r in results),
        "completion_tokens": sum(r.get("completion_tokens", 0) for r in results),
        "worker_crashes": sum(r.get("error", "").startswith("WORKER_CRASH") for r in results),
        "infra_crash": any(r.get("infra_crash", False) for r in results),
        "infra_crashes": sum(bool(r.get("infra_crash", False)) for r in results),
        "infra_crash_rate": mean("infra_crash"),
    }


def terminate_tree(pid):
    # CLI clients start new sessions. Stop descendant groups before terminating the worker.
    try:
        rows = subprocess.check_output(["ps", "-axo", "pid=,ppid=,pgid="], text=True, timeout=1)
        table = [tuple(map(int, line.split())) for line in rows.splitlines()]
    except (OSError, ValueError, subprocess.SubprocessError):
        return
    children = {pid}
    while True:
        extra = {child for child, parent, _ in table if parent in children} - children
        if not extra:
            break
        children.update(extra)
    for child, _, group in reversed(table):
        if child in children and child != pid:
            try:
                if group in children and group != pid and group != os.getpgrp():
                    os.killpg(group, signal.SIGKILL)
                else:
                    os.kill(child, signal.SIGKILL)
            except ProcessLookupError:
                pass


class ParallelRolloutRunner:
    def __init__(
        self,
        output_dir,
        num_workers=1,
        num_gpus=None,
        resume=False,
        episode_fn=run_single_episode,
        retry_crashes=False,
        progress=None,
        max_episodes_per_worker=None,
    ):
        if max_episodes_per_worker is None:
            max_episodes_per_worker = int(setting("MAX_EPISODES_PER_WORKER", "5"))
        if type(max_episodes_per_worker) is not int or max_episodes_per_worker < 0:
            raise ValueError("max_episodes_per_worker must be nonnegative")
        self.max_episodes_per_worker = max_episodes_per_worker
        if num_workers < 1:
            raise ValueError("num_workers must be positive")
        if retry_crashes and not resume:
            raise ValueError("retry_crashes requires resume=True")
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.num_workers, self.num_gpus, self.resume = num_workers, num_gpus, resume
        self.progress = progress
        self.episode_fn = episode_fn
        self.retry_crashes = retry_crashes

    @staticmethod
    def _kill_pool(pool):
        # Python 3.10-3.13 lack terminate_workers(). Each pool owns exactly one process.
        processes = list((getattr(pool, "_processes", None) or {}).values())
        for process in processes:
            if process.is_alive():
                terminate_tree(process.pid)
                process.terminate()
        for process in processes:
            process.join(timeout=1)
            if process.is_alive():
                process.kill()
                process.join(timeout=1)
        pool.shutdown(wait=False, cancel_futures=True)

    def _crash(self, job, reason, elapsed):
        t = job.get("tool_level", 3)
        s = job.get("scaffolding_level")
        if s is None and t < 3:
            s = 3
        metrics = {
            "tool_level": t,
            "scaffolding_level": s,
            "engine_mode": "legacy_fsm" if s is None else "decide",
            "budget_exhausted": reason == "hard episode timeout",
            "job_id": job["job_id"],
            "perception_mode": job.get("perception_mode"),
            **{key: job.get(key, False) for key in SWITCHES},
            "benchmark": job.get("benchmark", "mujoco_stub"),
            "task_id": job.get("task_id", 0),
            "episode_idx": job.get("episode_idx", 0),
            "harness_done": False,
            "objective_success": False,
            "false_positive": False,
            "decision_metrics": {},
            "error": "WORKER_CRASH: " + reason,
            "wall_clock_s": elapsed,
            "infra_crash": True,
        }
        if "macro_dof" in job:
            metrics.update(macro_dof=job["macro_dof"], geometry_tool=job.get("geometry_tool", "off"))
        path = trajectory_path(job)
        was_empty = not path.exists() or path.stat().st_size == 0
        logger = EventLogger(path)
        if was_empty:
            logger.append(EpisodeStartEvent(job_id=job["job_id"]))
        logger.append(
            EpisodeEndEvent(
                harness_done=False, objective_success=False, metrics=metrics, infra_crash=True
            )
        )
        logger.close()
        return metrics

    def run(self, jobs):
        # A managed batch has its own cooperative signal handler and terminal event.
        if self.progress or threading.current_thread() is not threading.main_thread():
            return self._run(jobs)

        def stop(sig, frame):
            raise SystemExit(128 + sig)

        old = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGINT)}
        try:
            return self._run(jobs)
        finally:
            for sig, handler in old.items():
                signal.signal(sig, handler)

    def _run(self, jobs):
        pending, results = [], []
        ids = set()
        skipped = 0
        for original in jobs:
            job = dict(original, output_dir=str(self.output_dir), num_gpus=self.num_gpus)
            job.setdefault("perception_mode", setting("PERCEPTION_MODE", "gt"))
            if job["job_id"] in ids or Path(job["job_id"]).name != job["job_id"]:
                raise ValueError("Job IDs must be distinct safe filenames")
            ids.add(job["job_id"])
            previous = completed_metrics(trajectory_path(job)) if self.resume else None
            if (
                previous
                and previous.get("perception_mode")
                and previous["perception_mode"] != job["perception_mode"]
            ):
                raise ValueError(
                    "Cannot resume a different perception mode. Use separate output directories."
                )
            if previous and previous.get("geometry_tool", "off") != job.get("geometry_tool", "off"):
                raise ValueError("Cannot resume a different geometry tool. Use separate directories.")
            if previous and previous.get("macro_dof", 4) != job.get("macro_dof", 4):
                raise ValueError("Cannot resume a different macro DoF. Use separate directories.")
            if (
                previous
                and previous.get("engine_mode")
                and (job.get("scaffolding_level") is not None or job.get("tool_level", 3) < 3)
            ):
                expected_s = job.get("scaffolding_level")
                if (previous.get("scaffolding_level"), previous.get("tool_level")) != (
                    3 if expected_s is None else expected_s,
                    job.get("tool_level", 3),
                ):
                    raise ValueError("Cannot resume a different matrix cell")
            for key in SWITCHES:
                job.setdefault(key, setting(key.removesuffix("_enabled").upper(), "0") == "1")
                if previous and previous.get(key, False) != job[key]:
                    raise ValueError(f"Cannot resume with different {key}")
            if previous is not None and not (self.retry_crashes and previous["infra_crash"]):
                if previous.get("seed") is not None and previous["seed"] != job.get("seed", 0):
                    raise ValueError(
                        f"Cannot resume {job['job_id']} with a different seed."
                        " Use a separate output directory."
                    )
                if previous.get("llm_backend") or previous.get("model"):
                    spec = resolve_job_spec(job)
                    if previous.get("llm_backend") and previous["llm_backend"] != spec.backend:
                        raise ValueError(
                            f"Cannot resume {job['job_id']} with a different llm_backend."
                            " Use a separate output directory."
                        )
                    if previous.get("model") and previous["model"] != (spec.model or "default"):
                        raise ValueError(
                            f"Cannot resume {job['job_id']} with a different model."
                            " Use a separate output directory."
                        )
                results.append(previous)
                if self.progress:
                    self.progress.finished(job, previous)
                skipped += 1
            else:
                pending.append(job)
        executed = len(pending)
        recycles = 0
        limit = self.max_episodes_per_worker
        isolate = (
            limit
            and self.episode_fn is run_single_episode
            and len(pending) > 1
            and any(j.get("env") == "libero" for j in pending)
        )
        if self.num_workers == 1 and not self.progress and not isolate:
            for job in pending:
                job["worker_rank"] = 0
                try:
                    results.append(self.episode_fn(job))
                except Exception as exc:
                    results.append(self._crash(job, str(exc), 0))
        else:
            # One spawn executor per active slot avoids BrokenProcessPool cascading to healthy jobs.
            # At most N jobs are in flight. Kill/restart only the hung/crashed slot.
            slots = {}
            completed = [0] * self.num_workers
            queue = iter(pending)
            try:
                for rank in range(min(self.num_workers, len(pending))):
                    job = next(queue)
                    job["worker_rank"] = rank
                    pool = ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))
                    future = pool.submit(self.episode_fn, job)
                    slots[future] = (pool, job, time.monotonic(), rank)
                while slots:
                    if self.progress:
                        if self.progress.cancelled:
                            return {}
                        for _, active, _, _ in slots.values():
                            self.progress.poll(active)
                    ready, _ = wait(slots, timeout=0.05, return_when=FIRST_COMPLETED)
                    now = time.monotonic()
                    for future, (pool, job, start, rank) in list(slots.items()):
                        timed_out = now - start > job.get("timeout_s", 60) + job.get(
                            "worker_grace_s", 0
                        )
                        if future not in ready and not timed_out:
                            continue
                        healthy = False
                        if timed_out and not future.done():
                            self._kill_pool(pool)
                            results.append(self._crash(job, "hard episode timeout", now - start))
                        else:
                            try:
                                results.append(future.result())
                                healthy = True
                            except Exception as exc:
                                self._kill_pool(pool)
                                results.append(self._crash(job, str(exc), now - start))
                        if self.progress:
                            self.progress.finished(job, results[-1])
                        del slots[future]
                        following = next(queue, None)
                        completed[rank] += 1
                        if healthy and (following is None or (limit and completed[rank] >= limit)):
                            try:
                                pool.shutdown(wait=True)
                            except Exception:
                                self._kill_pool(pool)
                            healthy = False
                            recycles += int(following is not None)
                        if following is None:
                            continue
                        if not healthy:
                            completed[rank] = 0
                            pool = ProcessPoolExecutor(
                                max_workers=1, mp_context=mp.get_context("spawn")
                            )
                        following["worker_rank"] = rank
                        nxt = pool.submit(self.episode_fn, following)
                        slots[nxt] = (pool, following, time.monotonic(), rank)
            finally:
                for pool, _, _, _ in slots.values():
                    self._kill_pool(pool)
        for row in results:
            row.setdefault("infra_crash", False)
        from harness_rua.llm.redaction import redact

        results = redact(results)
        results.sort(key=lambda row: row["job_id"])
        summary = aggregate(results)
        for key in SWITCHES:
            values = {r.get(key, False) for r in results}
            if len(values) == 1:
                summary[key] = values.pop()
        modes = {r.get("perception_mode") for r in results}
        if len(modes) == 1:
            summary["perception_mode"] = modes.pop()
        levels = {r.get("reasoning_effort") for r in results}
        if len(levels) == 1:
            summary["reasoning_effort"] = levels.pop()
        summary.update(
            worker_recycles=recycles, executed_jobs=executed, skipped_jobs=skipped, results=results
        )
        (self.output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        report = [
            "# RUA Harness rollout report",
            "",
            f"Episodes: {len(results)}; executed: {executed}; resumed: {skipped}",
            "",
            "Rates below describe these episodes only; scripted runs are simulator tests.",
            "",
            "| Metric | Value |",
            "|---|---:|",
        ]
        for key, value in summary.items():
            if key in SWITCHES:
                report.append(f"| {key} | {value} |")
            elif key in ("reasoning_effort", "perception_mode"):
                report.append(f"| {key} | {value or 'default'} |")
            elif key not in {"results", "per_task"}:
                report.append(f"| {key} | {value:.4f} |")
        report += [
            "",
            "| Task | Episodes | Objective SR | Std across episodes |",
            "|---|---:|---:|---:|",
        ]
        for task, row in summary["per_task"].items():
            report.append(f"| {task} | {row['episodes']} | {row['mean']:.4f} | {row['std']:.4f} |")
        (self.output_dir / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
        return summary
