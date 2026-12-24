import json
import multiprocessing as mp
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

from harness_rua.core.event_log import EpisodeEndEvent, EpisodeStartEvent, EventLogger
from harness_rua.runner.episode_runner import run_single_episode, trajectory_path
from harness_rua.runner.preflight import require_preflight, worker_limit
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


def fd_snapshot():
    linux = Path("/proc/self/fd").is_dir()
    directory = Path("/proc/self/fd" if linux else "/dev/fd")
    try:
        entries = list(directory.iterdir())
    except OSError as exc:
        return {"total": None, "obj": None, "error": str(exc)}
    count = objects = 0
    for entry in entries:
        try:
            os.fstat(int(entry.name))  # skip the now-closed descriptor from listdir
            count += 1
            if linux:
                objects += os.readlink(entry).lower().endswith(".obj")
            elif sys.platform == "darwin":
                import fcntl

                path = fcntl.fcntl(int(entry.name), fcntl.F_GETPATH, bytes(1024))
                objects += path.rstrip(b"\0").lower().endswith(b".obj")
        except (OSError, ValueError):
            continue
    return {"total": count, "obj": objects}


def _in_worker(fn, job):
    runtime = dict(rank=job["worker_rank"], pid=os.getpid(), fd_before=fd_snapshot())
    result = fn(job)
    runtime["fd_after"] = fd_snapshot()
    result["worker_runtime"] = runtime
    return result


def _new_pool():
    return ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))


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
        expected_package_root=None,
    ):
        if num_workers < 1:
            raise ValueError("num_workers must be positive")
        if retry_crashes and not resume:
            raise ValueError("retry_crashes requires resume=True")
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.num_workers, self.num_gpus, self.resume = num_workers, num_gpus, resume
        self.max_episodes_per_worker = worker_limit(max_episodes_per_worker)
        self.expected_package_root = expected_package_root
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
        metrics = {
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
        preflight = require_preflight(
            self.output_dir, self.expected_package_root, self.max_episodes_per_worker
        )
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
            for key in SWITCHES:
                job.setdefault(key, setting(key.removesuffix("_enabled").upper(), "0") == "1")
                if previous and previous.get(key, False) != job[key]:
                    raise ValueError(f"Cannot resume with different {key}")
            if previous is not None and not (self.retry_crashes and previous["infra_crash"]):
                results.append(previous)
                if self.progress:
                    self.progress.finished(job, previous)
                skipped += 1
            else:
                pending.append(job)
        executed = len(pending)
        worker_recycles = 0
        # Keep serial stubs and unpicklable local test closures in process.
        needs_pool = (
            self.max_episodes_per_worker > 0
            and len(pending) > 1
            and any(job.get("env") == "libero" for job in pending)
            and "<locals>" not in getattr(self.episode_fn, "__qualname__", "")
        )
        if self.num_workers == 1 and not self.progress and not needs_pool:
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
            completed_in_pool = [0] * self.num_workers
            queue = iter(pending)
            try:
                for rank in range(min(self.num_workers, len(pending))):
                    job = next(queue)
                    job["worker_rank"] = rank
                    pool = _new_pool()
                    future = pool.submit(_in_worker, self.episode_fn, job)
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
                        completed_in_pool[rank] += 1
                        if self.progress:
                            self.progress.finished(job, results[-1])
                        del slots[future]
                        following = next(queue, None)
                        if following is None:
                            if healthy:
                                pool.shutdown(wait=True)
                            continue
                        if (
                            healthy
                            and self.max_episodes_per_worker
                            and completed_in_pool[rank] >= self.max_episodes_per_worker
                        ):
                            try:
                                pool.shutdown(wait=True)
                            except Exception:
                                self._kill_pool(pool)
                            worker_recycles += 1
                            healthy = False
                        if not healthy:
                            pool = _new_pool()
                            completed_in_pool[rank] = 0
                        following["worker_rank"] = rank
                        nxt = pool.submit(_in_worker, self.episode_fn, following)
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
            preflight=preflight,
            worker_recycles=worker_recycles,
            executed_jobs=executed,
            skipped_jobs=skipped,
            results=results,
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
            elif key not in {"results", "per_task", "preflight"}:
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
