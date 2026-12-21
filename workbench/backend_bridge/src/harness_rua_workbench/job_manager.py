"""Batch state is reconstructed from immutable launch specs and append-only events."""

from __future__ import annotations

import asyncio
import copy
import json
import re
import subprocess
import time
from collections import deque
from pathlib import Path
from threading import RLock, Thread
from typing import Literal
from uuid import uuid4

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt

from .harness_locator import terminate
from .provider_hub import Backend, Effort, clean


class Job(BaseModel):
    env: Literal["libero", "mujoco_stub"]
    benchmark: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    task_id: NonNegativeInt
    seed: NonNegativeInt = 0
    episode_idx: NonNegativeInt = 0
    episodes_per_task: int = Field(default=1, ge=1, le=1000)
    episode_indices: list[NonNegativeInt] | None = Field(
        default=None, min_length=1, max_length=1000
    )


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")
    profile_id: str | None = None
    llm_backend: Backend | None = None
    model: str | None = None
    reasoning_effort: Effort | None = None
    perception_mode: Literal["gt", "obs"] = "gt"
    foresight: bool = True
    dynamic_review: bool = True
    skills_enabled: bool = True
    save_video: bool = True
    video_policy: Literal["all", "failures_or_recovery", "none"] = "all"
    max_turns: int = Field(default=40, ge=1)
    horizon: int = Field(default=3000, ge=1)

    def profile(self, hub):
        p = hub.get(self.profile_id)
        return hub.resolve(
            self.model_dump(
                include={"llm_backend", "model", "reasoning_effort"}, exclude_unset=True
            ),
            p,
        )

    def strategy(self):
        policy = (
            self.video_policy
            if self.save_video or "video_policy" in self.model_fields_set
            else "none"
        )
        return dict(
            video_policy=policy,
            save_video=policy != "none",
            **self.model_dump(
                include={
                    "perception_mode",
                    "foresight",
                    "dynamic_review",
                    "skills_enabled",
                    "max_turns",
                    "horizon",
                }
            ),
        )


class LaunchRunRequest(Options):
    jobs: list[Job] = Field(min_length=1, max_length=1000)
    num_workers: int = Field(default=1, ge=1)
    num_gpus: NonNegativeInt | None = None
    resume: bool = False
    retry_crashes: bool = False
    run_name: str = Field(default="", max_length=100)
    resume_run_id: str | None = None


class JobManager:
    def __init__(self, hub, repo):
        self.hub, self.repo, self.harness = hub, repo, hub.harness
        self.lock = RLock()
        self.runs = {}
        self.active = {}
        self.listeners = set()
        self.tasks = None
        if self.harness:
            for path in sorted(self.harness.output.glob("*/jobs_spec.json")):
                try:
                    if path.is_symlink() or path.parent.is_symlink():
                        continue
                    spec = clean(json.loads(path.read_text()))
                    if (
                        not spec.get("workbench")
                        or spec["batch_id"] != path.parent.name
                    ):
                        continue
                    run = self.initial(spec)
                    for line in (
                        path.with_name("progress.jsonl").read_text().splitlines()
                    ):
                        self.apply(run, clean(json.loads(line)), False)
                    if run["status"] == "running":
                        run["status"] = "interrupted"
                        run["workers"].clear()
                        for j in run["jobs"].values():
                            if j["status"] != "finished":
                                j["status"] = "interrupted"
                    self.runs[path.parent.name] = run
                except (OSError, ValueError, TypeError, KeyError):
                    continue

    def catalog(self):
        if not self.harness:
            return {"environments": []}
        if self.tasks is None:
            self.tasks = self.harness.query(["--list-tasks-json"])
        result = copy.deepcopy(self.tasks)
        latest = {}
        for s in self.repo.list_episodes():
            latest.setdefault((s.benchmark, str(s.task_id)), s.model_dump())
        for env in result["environments"]:
            for suite in env["suites"]:
                for task in suite["tasks"]:
                    task["latest"] = latest.get(
                        (suite["benchmark"], str(task["task_id"]))
                    )
        return result

    @staticmethod
    def initial(spec):
        return {
            "run_id": spec["batch_id"],
            "run_name": spec["run_name"],
            "output_dir": spec["output_dir"],
            "status": "running",
            "started_at": spec["started_at"],
            "num_workers": spec["num_workers"],
            "jobs": {j["job_id"]: dict(**j, status="queued") for j in spec["jobs"]},
            "workers": {},
            "stderr_tail": [],
            "summary": {},
        }

    def apply(self, run, event, index=True):
        kind = event["event"]
        if kind == "batch_started":
            run.update(status="running", summary={}, workers={})
        elif kind == "batch_finished":
            run.update(
                status="finished",
                summary={k: v for k, v in event["summary"].items() if k != "results"},
            )
        elif kind == "batch_cancelled":
            run["status"] = "cancelled"
        elif kind.startswith("job_"):
            j = run["jobs"][event["job_id"]]
            if kind == "job_queued":
                for k in (
                    "metrics",
                    "episode_uid",
                    "worker_rank",
                    "state_id",
                    "tool_calls",
                    "llm_calls",
                    "wall_clock_s",
                    "sim_time_s",
                    "bundle_path",
                ):
                    j.pop(k, None)
                j["status"] = "queued"
            if kind == "job_finished":
                # A worker crash may lose its final return value, despite an existing bundle.
                event = {
                    k: v
                    for k, v in event.items()
                    if v is not None or k not in ("bundle_path", "episode_uid")
                }
            j.update(event)
            if kind == "job_started":
                j["status"] = "running"
                run["workers"][str(j["worker_rank"])] = j["job_id"]
            if kind == "job_finished":
                j["status"] = "finished"
                for k in (
                    "llm_calls",
                    "tool_calls",
                    "wall_clock_s",
                    "recovery_triggers",
                ):
                    if k in j["metrics"]:
                        j[k] = j["metrics"][k]
                run["workers"].pop(str(j.get("worker_rank")), None)
                if index and j.get("bundle_path"):
                    path = Path(j["bundle_path"]).resolve()
                    if path.is_relative_to(Path(run["output_dir"])):
                        try:
                            j["episode_uid"] = self.repo.add_bundle(path)
                        except (OSError, ValueError, TypeError, KeyError):
                            j["index_error"] = True
        if run["status"] in ("cancelled", "failed"):
            run["workers"].clear()
            for j in run["jobs"].values():
                if j["status"] != "finished":
                    j["status"] = run["status"]

    def get(self, rid):
        with self.lock:
            if rid not in self.runs:
                raise HTTPException(404, "批次不存在")
            r = self.runs[rid]
            return copy.deepcopy(dict(r, jobs=list(r["jobs"].values())))

    def all(self):
        with self.lock:
            return [self.get(k) for k in reversed(self.runs)]

    def notify(self, rid):
        with self.lock:
            for loop, q in list(self.listeners):
                if not loop.is_closed():
                    loop.call_soon_threadsafe(q.put_nowait, rid)

    @staticmethod
    def compact(run):
        for job in run["jobs"]:
            for field in ("instruction", "bundle_path", "event", "batch_id"):
                job.pop(field, None)
            if "metrics" in job:
                m = job["metrics"]
                job["metrics"] = {
                    k: m.get(k)
                    for k in (
                        "objective_success",
                        "harness_done",
                        "false_positive",
                        "infra_crash",
                        "reason",
                    )
                }
                job["metrics"]["lift_contact_steps"] = (
                    m.get("decision_metrics") or {}
                ).get("lift_contact_steps")
        return run

    async def subscribe(self, ws):
        await ws.accept()
        q = asyncio.Queue()
        key = (asyncio.get_running_loop(), q)
        with self.lock:
            self.listeners.add(key)
        disconnect = asyncio.create_task(ws.receive())
        item = None
        try:
            await ws.send_json({"runs": [self.compact(r) for r in self.all()]})
            while True:
                item = asyncio.create_task(q.get())
                await asyncio.wait(
                    [item, disconnect], return_when=asyncio.FIRST_COMPLETED
                )
                if disconnect.done():
                    if disconnect.result()["type"] == "websocket.disconnect":
                        break
                    disconnect = asyncio.create_task(ws.receive())
                if item.done():
                    await asyncio.sleep(0.12)
                    if (
                        disconnect.done()
                        and disconnect.result()["type"] == "websocket.disconnect"
                    ):
                        break
                    ids = {item.result()}
                    while not q.empty():
                        ids.add(q.get_nowait())
                    for rid in ids:
                        await ws.send_json({"run": self.compact(self.get(rid))})
                else:
                    item.cancel()
        finally:
            with self.lock:
                self.listeners.discard(key)
            disconnect.cancel()
            if item:
                item.cancel()

    def launch(self, req):
        if not self.harness:
            raise HTTPException(503, "未连接 Harness")
        p = req.profile(self.hub)
        if not self.tasks:
            self.tasks = self.harness.query(["--list-tasks-json"])
        counts = {
            (e["env"], s["benchmark"], t["task_id"]): t["num_init_states"]
            for e in self.tasks["environments"]
            for s in e["suites"]
            for t in s["tasks"]
        }
        jobs = []
        ids = set()
        for j in req.jobs:
            n = counts.get((j.env, j.benchmark, j.task_id))
            if n is None:
                raise HTTPException(422, "任务不在当前目录")
            if j.env == "libero" and p.llm_backend == "scripted":
                raise HTTPException(422, "LIBERO 需要真实模型")
            for i, idx in enumerate(
                j.episode_indices
                or range(j.episode_idx, j.episode_idx + j.episodes_per_task)
            ):
                if j.env == "libero" and idx >= n:
                    raise HTTPException(422, "初态编号越界")
                jid = f"{j.benchmark}__task{j.task_id}__ep{idx}"
                if jid in ids:
                    jid += f"__seed{j.seed + i}"
                if jid in ids:
                    raise HTTPException(422, "任务、初态和种子重复")
                ids.add(jid)
                jobs.append(
                    {
                        "job_id": jid,
                        "env": j.env,
                        "benchmark": j.benchmark,
                        "task_id": j.task_id,
                        "episode_idx": idx,
                        "seed": j.seed + i,
                    }
                )
        label = clean(req.run_name, p.api_key)
        slug = re.sub(r"[^\w-]+", "-", label).strip("-") or "run"
        rid = time.strftime("%Y%m%d_%H%M%S_") + slug + "_" + uuid4().hex[:6]
        with self.lock:
            resume = req.resume or req.retry_crashes
            root = self.harness.output / rid
            if resume:
                for k, r in reversed(self.runs.items()):
                    if k in self.active or (
                        req.resume_run_id and k != req.resume_run_id
                    ):
                        continue
                    if not req.resume_run_id and r["run_name"] != label:
                        continue
                    prev = json.loads(
                        (self.harness.output / k / "jobs_spec.json").read_text()
                    )
                    prev.setdefault(
                        "video_policy",
                        "all" if prev.get("save_video", True) else "none",
                    )
                    if (
                        prev["jobs"] == jobs
                        and all(
                            prev.get(a) == b
                            for a, b in {
                                **req.strategy(),
                                **p.options(),
                                "profile_id": p.profile_id,
                            }.items()
                        )
                        and prev.get("reasoning_effort") == p.reasoning_effort
                    ):
                        rid, root = k, self.harness.output / k
                        break
                else:
                    if req.resume_run_id:
                        raise HTTPException(409, "批次配置不匹配或正在运行")
            spec = dict(
                workbench=True,
                batch_id=rid,
                started_at=time.time(),
                run_name=label,
                output_dir=str(root),
                profile_id=p.profile_id,
                num_workers=min(req.num_workers, len(jobs)),
                num_gpus=req.num_gpus,
                resume=resume,
                retry_crashes=req.retry_crashes,
                jobs=jobs,
                **p.options(),
                **req.strategy(),
            )
            if root.is_symlink() or any(
                (root / name).is_symlink()
                for name in ("jobs_spec.json", "progress.jsonl")
            ):
                raise HTTPException(403, "批次路径不能是符号链接")
            root.mkdir(parents=True, exist_ok=True)
            path = root / "jobs_spec.json"
            path.write_text(json.dumps(spec, ensure_ascii=False, indent=2))
            progress = root / "progress.jsonl"
            offset = progress.stat().st_size if progress.exists() else 0
            proc = self.harness.spawn(
                ["--jobs-file", str(path), "--progress-file", str(progress)],
                p.environment(),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            run = self.runs[rid] = self.initial(spec)
            self.repo.register(root)
            thread = Thread(
                target=self.tail,
                args=(run, proc, progress, offset, p.api_key),
                daemon=True,
            )
            self.active[rid] = (proc, thread)
            thread.start()
            self.notify(rid)
            return self.get(rid)

    def tail(self, run, proc, path, offset, secret):
        rid = run["run_id"]
        lines = deque(maxlen=35)

        def drain():
            for line in proc.stderr:
                lines.append(clean(line.decode(errors="replace").strip(), secret)[:500])
                with self.lock:
                    run["stderr_tail"] = list(lines)

        reader = Thread(target=drain, daemon=True)
        reader.start()
        try:
            while True:
                done = proc.poll() is not None
                if path.exists():
                    with path.open("rb") as f:
                        f.seek(offset)
                        for line in f:
                            if not line.endswith(b"\n"):
                                break
                            event = clean(json.loads(line), secret)
                            offset = f.tell()
                            with self.lock:
                                self.apply(run, event)
                            self.notify(rid)
                if done:
                    break
                time.sleep(0.035)
        except (OSError, ValueError, KeyError, TypeError):
            terminate(proc)
        finally:
            reader.join(timeout=1)
            with self.lock:
                if run["status"] in ("running", "cancelling"):
                    run["status"] = (
                        "cancelled" if run["status"] == "cancelling" else "failed"
                    )
                    self.apply(run, {"event": "exit"})
                self.active.pop(rid, None)
            self.notify(rid)

    def cancel(self, rid):
        with self.lock:
            if rid not in self.active or self.runs[rid]["status"] != "running":
                return self.get(rid)
            proc, thread = self.active[rid]
            self.runs[rid]["status"] = "cancelling"
        terminate(proc)
        thread.join(timeout=4)
        return self.get(rid)

    def close(self):
        for rid in list(self.active):
            self.cancel(rid)
