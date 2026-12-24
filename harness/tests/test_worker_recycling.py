import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pytest

from harness_rua.runner.parallel_runner import ParallelRolloutRunner
from harness_rua.runner.preflight import run_preflight
from harness_rua.runner.system_api import prepare


def process_identity(job):
    return dict(job_id=job["job_id"], rank=job["worker_rank"], pid=os.getpid())


@pytest.mark.parametrize("workers,limit", [(1, 2), (2, 2), (1, 0), (2, 0)])
def test_slot_lifetime(tmp_path, workers, limit):
    jobs = [dict(job_id=f"test_{i}", env="libero") for i in range(6)]
    summary = ParallelRolloutRunner(
        tmp_path, workers, episode_fn=process_identity, max_episodes_per_worker=limit
    ).run(jobs)
    ranks = defaultdict(list)
    for result in summary["results"]:
        ranks[result["rank"]].append(result["pid"])
        if limit:
            assert result["pid"] != os.getpid()
            assert result["worker_runtime"]["fd_after"]["total"] > 0
    assert len(ranks) == workers
    for pids in ranks.values():
        for i in range(1, len(pids)):
            assert (pids[i] != pids[i - 1]) == bool(limit and i % limit == 0)
    assert summary["worker_recycles"] == sum(
        (len(p) - 1) // limit if limit else 0 for p in ranks.values()
    )
    assert summary["preflight"]["max_episodes_per_worker"] == limit
    assert json.loads((tmp_path / "preflight.json").read_text())["ok"]


@pytest.mark.parametrize("bad", [-1, False, 2.1, "5", None])
def test_invalid_limit(bad):
    with pytest.raises(ValueError, match="max_episodes_per_worker"):
        prepare(dict(max_episodes_per_worker=bad, jobs=[]))


def test_preflight_cli_and_runner(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_RUA_MAX_EPISODES_PER_WORKER", "3")
    result = run_preflight()
    assert result["ok"] and result["runtime_limits"]["max_episodes_per_worker"] == 3
    assert result["libero_prompt_guard"] and result["cli_guard_self_check"]
    assert result["cli_diagnostics_loaded"] and len(result["file_hashes"]) == 6
    assert all(
        len(h) == 64 and h.startswith(result["hash_prefixes"][k])
        for k, h in result["file_hashes"].items()
    )
    assert Path(result["package_file"]).parent == Path(result["package_root"])
    cmd = [sys.executable, "-m", "harness_rua.cli", "--preflight-json"]
    result = json.loads(subprocess.check_output([*cmd, "--max-episodes-per-worker", "0"]))
    assert result["ok"] and result["runtime_limits"]["max_episodes_per_worker"] == 0
    proc = subprocess.run([*cmd, "--expect-package-root", str(tmp_path)], capture_output=True)
    assert proc.returncode == 1 and "package_root" in json.loads(proc.stdout)["failures"][0]
    assert subprocess.run([*cmd, "--max-episodes-per-worker", "-1"]).returncode != 0
    with pytest.raises(RuntimeError, match="package_root"):
        ParallelRolloutRunner(tmp_path, expected_package_root=tmp_path).run([])
    assert not json.loads((tmp_path / "preflight.json").read_text())["ok"]


def test_cleanup_keeps_primary_failure(tmp_path, monkeypatch):
    from harness_rua.adapters import libero_adapter
    from harness_rua.core.event_log import EventLogger
    from harness_rua.runner import episode_runner

    def fail(**kwargs):
        raise ValueError("link7_vis_0.obj not found")

    def no_fd(root, events):
        assert events[0]["type"] == "EpisodeStartEvent"
        raise OSError(24, "Too many open files")

    closed = []
    original = EventLogger.close

    def close(logger):
        original(logger)
        closed.append(logger._file.closed)

    monkeypatch.setattr(EventLogger, "close", close)
    monkeypatch.setattr(libero_adapter, "LiberoEnvAdapter", fail)
    monkeypatch.setattr(episode_runner.decision_audit, "write_audit", no_fd)
    job = dict(
        job_id="emfile", env="libero", llm_backend="codex-cli", model="unit", output_dir=tmp_path
    )
    result = episode_runner.run_single_episode(job)
    assert result["error"] == "ValueError: link7_vis_0.obj not found"
    assert "Too many open files" in result["audit_error"] and result["decision_metrics"] == {}
    assert closed == [True]
    assert (
        json.loads((Path(result["bundle_path"]) / "summary.json").read_text())["error"]
        == result["error"]
    )


def test_verified_launch_rejects_other_checkout(tmp_path):
    fake = tmp_path / "harness_rua"
    fake.mkdir()
    (fake / "__init__.py").write_text("raise AssertionError('must not import')\n")
    command = [
        sys.executable,
        str(Path(__file__).resolve().parents[1] / "scripts/run_verified.py"),
        "--preflight-json",
    ]
    child = subprocess.run(
        command, env=dict(os.environ, PYTHONPATH=str(tmp_path)), capture_output=True, text=True
    )
    assert child.returncode != 0 and "Refusing unexpected import" in child.stderr


def test_audit_preserves_receipts_and_bundle_paths(tmp_path):
    from harness_rua.runner.decision_audit import write_audit

    base = dict(event_index=1, sim_time_s=0, wall_clock_s=1, video_frame_idx=0)
    events = [
        dict(base, type="ActionEvent", action="receipt", details={"status": "executed"}),
        dict(
            base,
            type="LLMCallEvent",
            purpose="agent_decision",
            latency_ms=15,
            image_refs=["sft_frames/id/view.png"],
        ),
    ]
    metrics = write_audit(tmp_path, events=events)
    assert metrics["receipts"]["executed"] == 1
    assert "(llm_frames/view.png)" in (tmp_path / "decisions.md").read_text()
