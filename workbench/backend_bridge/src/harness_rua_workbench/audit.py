"""Replay-time contact attribution, using the producer's grasp-to-lift window."""

import json
from bisect import bisect_left


def audit(root, events, frames, metrics):
    result = dict(metrics or {})
    decisions = [e for e in events if e.type == "DecisionEvent"]
    result.setdefault(
        "replans", sum(getattr(e, "action", None) == "replan" for e in decisions)
    )
    path = root / "physics.jsonl"
    hits = []
    windows = []
    entity = start = None
    for event in events:
        if event.type != "ToolEvent":
            continue
        call = getattr(event, "call", {})
        state = getattr(event, "state_id", "")
        res = getattr(event, "result", {})
        if state == "FIND_OBJECT" and call.get("name") == "perc_project_3d":
            entity = (res.get("data") or {}).get("gt_entity_id")
        if state != "GRASP_EXECUTE":
            start = None
        elif (
            call.get("name") == "exec_gripper"
            and call.get("arguments", {}).get("action") == "close"
            and res.get("ok")
        ):
            start = event.sim_time_s
        elif call.get("name") == "exec_motion" and start is not None:
            if entity:
                windows.append((entity, start, event.sim_time_s, event.event_index))
            start = None
    if windows and path.is_file() and not path.is_symlink():
        times = [f.simulation_time for f in frames]
        prev = set()
        try:
            with path.open() as stream:
                for line in stream:
                    row = json.loads(line)
                    t = row["sim_time_s"]
                    pairs = {tuple(sorted(c[:2])) for c in row["contacts"]}
                    for obj, lo, hi, event_index in windows:
                        if lo < t <= hi:
                            for pair in sorted(pairs - prev):
                                for a, b in (pair, pair[::-1]):
                                    if (a == obj or a.startswith(obj + "_")) and not (
                                        b.startswith(obj + "_")
                                        or "gripper" in b
                                        or "finger" in b
                                        or b == "table"
                                    ):
                                        i = min(bisect_left(times, t), len(times) - 1)
                                        hits.append(
                                            {
                                                "step": row["step"],
                                                "entity": obj,
                                                "contact": b,
                                                "event_index": event_index,
                                                "video_frame_idx": frames[i].frame_index
                                                if frames
                                                else 0,
                                                "sim_time_s": t,
                                            }
                                        )
                            break
                    else:
                        prev = pairs
            result.setdefault("lift_contact_steps", len({h["step"] for h in hits}))
        except (ValueError, TypeError, KeyError):
            result["physics_incomplete"] = True
    doc = root / "decisions.md"
    return {
        "decisions_md": doc.read_text(errors="replace")
        if doc.is_file() and not doc.is_symlink()
        else "",
        "decision_events": decisions,
        "decision_metrics": result,
        "lift_contacts": hits,
    }
