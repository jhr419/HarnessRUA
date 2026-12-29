import csv
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "merge", Path(__file__).parents[1] / "scripts" / "merge_st_shards.py"
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def paired(values):
    return [
        dict(
            task=f"task{i}",
            cell=c,
            dimension="Precision" if i < 5 else "Generalization",
            native_score_percent=v,
            infra_crash=False,
        )
        for i, v in enumerate(values)
        for c in m.PHASE1
    ]


def classify(rows):
    for row in rows:
        for k in (
            "full_score",
            "objective_success",
            "llm_calls",
            "control_steps",
            "tokens",
            "prompt_tokens",
            "completion_tokens",
            "wall_clock_s",
            "budget_exhausted",
        ):
            row.setdefault(k, 0)
    return m.gate(rows)["decision"]


@pytest.mark.parametrize(
    "scores,expected",
    [
        ([30, 20, 0, 0, 0, 50, 50, 0, 0, 0], "GO"),  # exactly 15
        ([30, 20, 0, 0, 0, 50, 49.99, 0, 0, 0], "STOP"),
        ([100, 0, 0, 0, 0, 100, 100, 100, 100, 100], "STOP"),
        ([100, 100, 100, 0, 0, 0, 0, 0, 0, 0], "HOLD"),
    ],
)
def test_gate(scores, expected):
    assert classify(paired(scores)) == expected


@pytest.mark.parametrize("count,expected", [(2, "GO"), (3, "HOLD"), (4, "HOLD"), (5, "STOP")])
def test_gate_crashes(count, expected):
    rows = paired([100] * 10)
    for row in rows[:count]:
        row.update(infra_crash=True, native_score_percent=None)
    assert classify(rows) == expected


def test_pair_required():
    rows = paired([90] * 10)
    rows[1] = rows[0]
    with pytest.raises(ValueError):
        classify(rows)


def test_canonical_only(tmp_path):
    names = [f"task{i}" for i in range(10)]
    manifest = dict(
        shards={"shard_a": names[:5], "shard_b": names[5:]},
        dimensions={"Precision": names[:5], "Generalization": names[5:]},
    )
    (tmp_path / "FROZEN_MANIFEST.json").write_text(json.dumps(manifest))
    for cell in m.PHASE1:
        for shard, tasks in manifest["shards"].items():
            parent = tmp_path / shard / cell
            results = []
            for task in tasks:
                uid = task + "_" + cell
                path = parent / "episodes" / uid
                path.mkdir(parents=True)
                row = dict(
                    task_id=task,
                    episode_idx=0,
                    episode_uid=uid,
                    infra_crash=False,
                    seed=0,
                    benchmark="robodojo",
                    model="gpt-6.3-astra",
                    llm_backend="codex-cli",
                    reasoning_effort="medium",
                    scaffolding_level=3,
                    tool_level=int(cell[-1]),
                    layout_id=0,
                    perception_mode="obs",
                    debug=False,
                    wall_clock_s=6.5,
                    prompt_tokens=5,
                    completion_tokens=4,
                    control_steps=4,
                    llm_calls=1,
                    native_score=1,
                    native_score_percent=100,
                    objective_success=True,
                    budget_exhausted=False,
                    reason="simulator_end",
                    bundle_path="/remote/" + uid,
                    video={"frames": 5},
                    videos={"head": "head.mp4"},
                )
                results.append(row)
                state = dict.fromkeys(m.F4)
                state.update(suspected_slip=False, planner_mode="joint", fallback_used=True)
                receipt = dict(
                    args=["left"],
                    action="home",
                    code="SIMULATOR_END",
                    truncated_by_sim_end=True,
                    arms=dict(left=state, right={"suspected_slip": True}),
                )
                event = dict(type="DecisionEvent", details=dict(receipt=receipt))
                (path / "events.jsonl").write_text(json.dumps(event) + "\n")
            (parent / "summary.json").write_text(json.dumps({"results": results}))
            (parent / "episodes" / "orphan").mkdir()
            (parent / "episodes" / "orphan" / "summary.json").write_text("{}")

    def inputs():
        return {p: p.read_bytes() for p in tmp_path.glob("shard_*/**/*") if p.is_file()}

    before = inputs()
    assert m.merge(tmp_path, "phase1")["decision"] == "GO"
    assert inputs() == before
    with (tmp_path / "episodes.csv").open() as f:
        eps = list(csv.DictReader(f))
    assert len(eps) == 20
    assert all(
        r["tokens"] == "9"
        and r["home_errors"] == "0"
        and r["incomplete_f4"] == "0"
        and r["truncated_by_sim_end"] == "1"
        and r["suspected_slip"] == "False"
        and r["fallback_used"] == "True"
        and r["head"].startswith("/remote/")
        for r in eps
    )
    with (tmp_path / "matrix_summary.csv").open() as f:
        cells = list(csv.DictReader(f))
    assert len(cells) == 16 and cells[0]["mean_native_percent"] == ""
    assert cells[13]["episodes"] == "10" and float(cells[13]["full_score_rate"]) == 1
    results.append(results[0])
    (parent / "summary.json").write_text(json.dumps({"results": results}))
    with pytest.raises(ValueError, match="Duplicate"):
        m.merge(tmp_path, "phase1")


def test_crash_without_bundle(tmp_path):
    row = dict(task_id="t", episode_idx=0, infra_crash=True, scaffolding_level=1, tool_level=2)
    r = m.episode(tmp_path, row, "S1_T2", "Precision")
    assert r["native_score_percent"] is None and r["reason"] == "infra_crash"
    assert m.metrics([r])["valid_mean_percent"] is None
    with pytest.raises(ValueError):
        m.episode(tmp_path, row, "S0_T2", "Precision")
