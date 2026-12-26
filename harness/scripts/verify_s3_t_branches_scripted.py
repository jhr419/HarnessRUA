"""Offline actuator reachability. No model provider or benchmark overrides."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from harness_rua.adapters.libero_adapter import LiberoEnvAdapter
from harness_rua.core.engine import HarnessEngine
from harness_rua.core.event_log import EventLogger
from harness_rua.core.transform import TransformManager
from harness_rua.core.world_state import WorldState
from harness_rua.llm.client import ScriptedMockLLMClient

SRC, DST = "akita_black_bowl_1", "plate_1"


# Fixed seed-0 test targets only. Never included in observations.
def poses():
    grip = (0.9867, 0.1625, 0, 0)
    release = (0.9936, 0, 0.1106, -0.0241)
    return [
        ("open",),
        ("pose", -0.2112, -0.0111, 1.262, *grip),
        ("pose", -0.0484, 0.1574, 1.262, *grip),
        ("pose", -0.0484, 0.1574, 0.9425, *grip),
        ("close",),
        ("pose", -0.0489, 0.1594, 1.262, *grip),
        ("pose", -0.0487, 0.1591, 1.262, *release),
        ("pose", 0.0500, 0.1548, 1.262, *release),
        ("pose", 0.0500, 0.1548, 0.9845, *release),
        ("open",),
        ("pose", 0.0513, 0.1571, 1.262, *release),
    ]


def steps():
    # Expand in the test only. Each item still costs one DECIDE turn.
    def move(axis, n):
        return [("step", axis, 1 if n > 0 else -1)] * abs(n)

    return [
        ("open",),
        *move("x", 9),
        *move("y", 9),
        *move("yaw", 2),
        *move("z", -13),
        ("close",),
        *move("z", 6),
        *move("x", 5),
        *move("z", -4),
        ("open",),
        *move("z", 4),
    ]


def run(env, root, level, name, actions=()):
    env.reset(seed=0)
    reset_steps = env._step_count
    p = env.get_arm_state().tcp_pose_world
    if name == "down":
        actions = (
            [("step", "z", -1)]
            if level == 0
            else [("pose", *p.xyz[:2], p.xyz[2] - 0.02, *p.quat_xyzw)]
        )
    script = [dict(action=a, args=list(args)) for a, *args in [*actions, ("stop",)]]
    legacy = level == 3 and not actions
    if legacy:
        script = [dict(task_plan=[dict(step_id="0", target_name=SRC, dest_name=DST)])]
    mode = "legacy_fsm" if legacy else "decide"
    log = EventLogger(root / f"{mode}_t{level}_{name}.jsonl")
    try:
        e = HarnessEngine(
            env,
            TransformManager(),
            WorldState(instruction=env.instruction),
            log,
            ScriptedMockLLMClient(script),
            None,
            tool_level=level,
            scaffolding_level=None if legacy else 3,
            timeout_s=600,
        )
        if name == "empty":
            # Close 10 cm above the nominal rim and let the unmodified verifier measure the miss.
            from functools import partial

            e.core.plan_motion = partial(e.core.plan_motion, offset_xyz=[0, 0, 0.1])
        result = e.run()
        end = env.get_arm_state()
        row = dict(
            level=level,
            engine_mode=mode,
            fixture=name,
            turns=e.turn,
            calls=e.llm.calls,
            steps=env._step_count,
            objective=env.evaluate_objective_success(),
            held=e.held_object_id,
            reason=result["reason"],
            xyz=end.tcp_pose_world.xyz,
            width=end.gripper_width_m,
            down_mm=1000 * (p.xyz[2] - end.tcp_pose_world.xyz[2]),
        )
        if level == 0 and name == "transfer":
            for v in log.events:
                if v["type"] == "StateEnterEvent" and v["state_id"] == "DECIDE":
                    obs = v["snapshot"]
                    if (obs["previous"] or {}).get("action") in ("close", "open"):
                        print(
                            json.dumps(dict(grip=obs["previous"], bowl=obs["objects"][SRC]["xyz"]))
                        )
        print(json.dumps(row), flush=True)
        if legacy:
            assert result["harness_done"], result
        else:
            receipts = [v["details"]["receipt"] for v in log.events if v["type"] == "DecisionEvent"]
            assert len(receipts) == e.turn == len(actions) + 1
            assert result["reason"] == "stop" and receipts[-1]["control_steps"] == 0, result
            if name in ("invalid", "empty"):
                assert receipts[0]["code"] == (
                    "EXC_INVALID_ARGS" if name == "invalid" else "EXC_EMPTY_GRASP"
                )
                assert (
                    row["held"] is None
                    and not e.world.cached_plans
                    and not e.world.grasp_offsets_tcp
                )
                assert len(e.core.dispatched_segments) == (0 if name == "invalid" else 1)
                assert not row["objective"]
                return row
            assert all(r["status"] == "success" for r in receipts), [
                r for r in receipts if r["status"] != "success"
            ]
            assert sum(r["control_steps"] for r in receipts) + reset_steps == row["steps"]
        if name == "pick":
            assert not row["objective"]
            assert row["held"] == SRC and e.state_id == "DECIDE" and e.turn == 2
        if name == "transfer":
            assert row["objective"] and row["steps"] < 3000
        return row
    finally:
        log.close()


def main():
    env = LiberoEnvAdapter(width=128, height=128, horizon=3000)
    env.perception_mode = "gt"
    try:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            run(env, root, 3, "transfer")
            run(env, root, 2, "pick", [("pick", SRC)])
            combined = run(env, root, 3, "transfer", [("pick_place", SRC, DST)])
            split = run(env, root, 2, "transfer", [("pick", SRC), ("place", DST)])
            assert combined["steps"] == split["steps"] == 264
            run(env, root, 3, "invalid", [("pick_place", SRC, SRC)])
            run(env, root, 3, "empty", [("pick_place", SRC, DST)])
            run(env, root, 1, "transfer", poses())
            a, b = [run(env, root, i, "down") for i in (1, 0)]
            assert a["steps"] == b["steps"] and abs(a["down_mm"] - 20) < 3
            np.testing.assert_allclose(
                [*a["xyz"], a["width"]], [*b["xyz"], b["width"]], atol=1e-6, rtol=0
            )
            run(env, root, 0, "transfer", steps())
    finally:
        env.close()


if __name__ == "__main__":
    main()
