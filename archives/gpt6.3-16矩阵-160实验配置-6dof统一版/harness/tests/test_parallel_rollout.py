import os
import time

from harness_rua.core.event_log import EventLogger
from harness_rua.runner.parallel_runner import ParallelRolloutRunner, completed_metrics


def jobs(count):
    return [
        {
            "job_id": f"mujoco_stub__task0__ep{i}",
            "env": "mujoco_stub",
            "model": "scripted",
            "episode_idx": i,
            "timeout_s": 15,
        }
        for i in range(count)
    ]


def crashing_episode(job):
    if job["episode_idx"] == 0:
        os._exit(7)
    if job["episode_idx"] == 1:
        time.sleep(20)
    return {"job_id": job["job_id"], "objective_success": True, "harness_done": True}


def test_spawn_and_resume(tmp_path):
    runner = ParallelRolloutRunner(tmp_path, num_workers=2)
    first = runner.run(jobs(8))
    assert first["executed_jobs"] == 8
    assert first["objective_success_rate"] == 1
    files = sorted((tmp_path / "trajectories").glob("*.jsonl"))
    assert len(files) == 8
    before = {p.name: p.read_bytes() for p in files}
    for p in files:
        e = EventLogger.read(p)
        assert e[0]["config"]["job_id"] == p.stem
        assert e[-1]["type"] == "EpisodeEndEvent"
    second = ParallelRolloutRunner(tmp_path, num_workers=2, resume=True).run(jobs(10))
    assert second["skipped_jobs"] == 8 and second["executed_jobs"] == 2
    assert second["episodes"] == 10 and second["false_positive_rate"] == 0
    assert len(list((tmp_path / "trajectories").glob("*.jsonl"))) == 10
    assert all(
        (tmp_path / "trajectories" / name).read_bytes() == data for name, data in before.items()
    )


def test_crash_and_hang_isolation(tmp_path):
    cfg = jobs(4)
    cfg[1]["timeout_s"] = 1.5
    runner = ParallelRolloutRunner(tmp_path, num_workers=2, episode_fn=crashing_episode)
    summary = runner.run(cfg)
    assert summary["worker_crashes"] == 2
    assert summary["objective_success_rate"] == 0.5
    assert completed_metrics(tmp_path / "trajectories" / (cfg[0]["job_id"] + ".jsonl"))[
        "error"
    ].startswith("WORKER_CRASH")


def test_partial_log_not_resumed(tmp_path):
    path = tmp_path / "partial.jsonl"
    path.write_text('{"type":"EpisodeEndEvent"}\n{')
    assert completed_metrics(path) is None


def test_episode_restores_working_directory(tmp_path):
    from pathlib import Path

    from harness_rua.runner.episode_runner import run_single_episode

    before = Path.cwd()
    cfg = jobs(1)[0] | {"output_dir": str(tmp_path)}
    result = run_single_episode(cfg)
    assert result["objective_success"]
    assert Path.cwd() == before
    assert (tmp_path / "runtime" / cfg["job_id"]).is_dir()
    assert completed_metrics(tmp_path / "trajectories" / (cfg["job_id"] + ".jsonl"))["harness_done"]
