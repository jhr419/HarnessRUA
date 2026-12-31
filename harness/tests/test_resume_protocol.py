"""Resume only compatible completed runs while keeping older event logs readable."""

import pytest

from harness_rua.core.event_log import EpisodeEndEvent, EventLogger
from harness_rua.runner.parallel_runner import ParallelRolloutRunner


def cached(folder, **fields):
    path = folder / "trajectories/job.jsonl"
    metrics = {"job_id": "job", "harness_done": True, "objective_success": True, **fields}
    logger = EventLogger(path)
    logger.append(EpisodeEndEvent(harness_done=True, objective_success=True, metrics=metrics))
    logger.close()
    return path


@pytest.mark.parametrize(
    ("field", "value"), [("seed", 17), ("model", "B"), ("llm_backend", "custom-cli")]
)
def test_conflicting_resume_preserves_cache(tmp_path, field, value):
    fields = {"seed": 7, "llm_backend": "api", "model": "A"}
    path = cached(tmp_path, **fields)
    before = path.read_bytes()
    job = {"job_id": "job", **fields, field: value}
    with pytest.raises(ValueError, match=rf"{field}.*separate output directory"):
        ParallelRolloutRunner(tmp_path, resume=True).run([job])
    assert path.read_bytes() == before
    assert not (tmp_path / "summary.json").exists()


@pytest.mark.parametrize(
    ("prior", "job"),
    [
        ({}, {"seed": 10, "llm_backend": "api", "model": "B"}),
        (
            {"model": "scripted", "llm_backend": "scripted"},
            {"model": "ignored", "llm_backend": "scripted"},
        ),
        (
            {"model": "gpt-6.3-astra", "llm_backend": "codex-cli"},
            {"model": "codex-cli:gpt-6.3@high"},
        ),
        ({"seed": 0}, {"model": "scripted"}),
        ({"seed": None}, {"seed": 7, "model": "scripted"}),
        ({"model": "A", "llm_backend": "api"}, {"model": "A@low", "llm_backend": "api"}),
    ],
)
def test_compatible_or_incomplete_resume(tmp_path, prior, job):
    cached(tmp_path, **prior)
    assert (
        ParallelRolloutRunner(tmp_path, resume=True).run([{"job_id": "job", **job}])["skipped_jobs"]
        == 1
    )
