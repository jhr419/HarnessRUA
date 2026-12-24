"""Build a human-readable view of redacted episode events, without another model call."""

import json
from pathlib import Path


def lift_windows(events):
    entity = start = None
    for e in events:
        if e["type"] != "ToolEvent":
            continue
        call = e["call"]
        if e["state_id"] == "FIND_OBJECT" and call["name"] == "perc_project_3d":
            entity = e["result"].get("data", {}).get("gt_entity_id")
        if e["state_id"] != "GRASP_EXECUTE":
            start = None
            continue
        if (
            call["name"] == "exec_gripper"
            and call["arguments"]["action"] == "close"
            and e["result"]["ok"]
        ):
            start = e["sim_time_s"]
        elif call["name"] == "exec_motion" and start is not None:
            if entity:
                yield entity, start, e["sim_time_s"]
            start = None


def lift_contacts(events, path):
    """Flag payload contact with new bodies during extraction, excluding initial support and fingers."""
    windows = list(lift_windows(events))
    if not windows or not path.exists():
        return None
    hits = []
    previous = set()
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            pairs = {tuple(sorted(c[:2])) for c in row["contacts"]}
            for entity, start, end in windows:
                if row["sim_time_s"] <= start:
                    continue
                if row["sim_time_s"] <= end:
                    for pair in sorted(pairs - previous):
                        for a, b in (pair, pair[::-1]):
                            if (a == entity or a.startswith(entity + "_")) and not (
                                b.startswith(entity + "_")
                                or "gripper" in b
                                or "finger" in b
                                or b == "table"
                            ):
                                hits.append(dict(step=row["step"], entity=entity, contact=b))
                    break
            else:
                previous = pairs
    return hits


def write_audit(root, events=None):
    root = Path(root)
    if events is None:
        with (root / "events.jsonl").open() as stream:
            events = [json.loads(line) for line in stream]
    hits = lift_contacts(events, root / "physics.jsonl")
    metrics = dict(
        receipts=dict(executed=0, blocked=0, stopped=0, unknown=0),
        model_calls=0,
        summaries_available=0,
        assessments=0,
        adopted_plans=0,
        replans=0,
        lift_contact_steps=None if hits is None else len({x["step"] for x in hits}),
    )
    lines = ["# Episode 决策记录", "[原始事件](events.jsonl)", ""]

    def block(data):
        lines.extend(["", "~~~~json", json.dumps(data, ensure_ascii=False, indent=2), "~~~~", ""])

    for e in events:
        tag = f"E{e['event_index']} · {e['sim_time_s']:.2f} s"
        if e["type"] == "LLMCallEvent":
            metrics["model_calls"] += 1
            raw = e.get("raw_response") or {}
            if not isinstance(raw, dict):
                raw = dict(output=raw)
            answer = raw.get("parsed", raw)
            metrics["assessments"] += int(
                isinstance(answer, dict) and bool(answer.get("assessment"))
            )
            summaries = raw.get("reasoning_summary")
            metrics["summaries_available"] += int(bool(summaries))
            lines.append(f"## {tag} · {e['purpose']}")
            lines.append(
                " · ".join(
                    f"[输入图 {i}](llm_frames/{Path(ref).name})"
                    for i, ref in enumerate(e["image_refs"])
                )
            )
            block(
                dict(
                    effort=raw.get("reasoning_effort"),
                    summary_mode=raw.get("summary_mode"),
                    public_summary=summaries or None,
                    usage=raw.get("usage"),
                    latency_ms=e["latency_ms"],
                    response=answer,
                )
            )
        elif e["type"] == "ActionEvent":
            if e["action"] == "receipt":
                metrics["receipts"][e["details"]["status"]] += 1
            lines.append(
                f"### {tag} · {e['action']} · wall {e['wall_clock_s']:.2f} s · frame {e['video_frame_idx']}"
            )
            block(e["details"])
        elif e["type"] == "DecisionEvent":
            metrics["adopted_plans"] += int(e["action"] == "adopt_plan")
            metrics["replans"] += int(e["action"] == "replan")
            if e["action"] != "proposal":
                lines.append(f"### {tag} · {e['action']} · 场景版本 {e['scene_version']}")
                block(e["details"])
        elif e["type"] == "ToolEvent" and (
            not e["result"]["ok"]
            or e["call"]["name"] in {"exec_motion", "plan_motion", "verify_physical_state"}
        ):
            lines.append(f"### {tag} · {e['state_id']} · {e['call']['name']}")
            block(dict(call=e["call"], result=e["result"]))
    lines.append("## 提升阶段接触筛查")
    lines.append(
        "仅筛查 GT 抓取闭爪后至提起结束时相对起点新增的物体接触。空值表示缺少可审计窗口，不能据此推断全程无碰撞。"
    )
    block(hits)
    (root / "decisions.md").write_text("\n".join(lines), encoding="utf-8")
    return metrics
