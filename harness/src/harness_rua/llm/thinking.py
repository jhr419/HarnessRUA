"""Public decision telemetry. Never request or inspect private reasoning payloads."""

import json


def answer(raw):
    if not isinstance(raw, dict):
        return {}
    if "parsed" in raw:
        return raw["parsed"]
    if "choices" in raw:
        from harness_rua.llm.client import parse_json_response

        try:
            message = raw["choices"][0]["message"]
            result = (
                {"tool_calls": message["tool_calls"]}
                if message.get("tool_calls")
                else parse_json_response(message.get("content") or "")
            )
            if message.get("reasoning_summary"):
                result.setdefault("reasoning_summary", message["reasoning_summary"])
            return result
        except (IndexError, KeyError, TypeError, ValueError, AttributeError):
            return {}
    return raw


def decision(raw, purpose):
    if raw.get("error_type"):
        return "request_failed", f"{purpose} · {raw['error_type']} {raw.get('message', '')}"
    result = answer(raw)
    if not result:
        return "request_failed", f"{purpose} · No valid decision JSON"
    parts = [result["thought"]] if isinstance(result.get("thought"), str) else []
    summary = raw.get("reasoning_summary") or result.get("reasoning_summary")
    if summary:
        parts.extend(str(x) for x in (summary if isinstance(summary, list) else [summary]))
    assessment = result.get("assessment")
    if isinstance(assessment, dict):
        for key in (
            "choice",
            "reason",
            "risks",
            "alternatives",
            "evidence",
            "expected_progress",
            "replan_if",
        ):
            if assessment.get(key):
                value = assessment[key]
                if isinstance(value, list):
                    value = " ".join(map(str, value))
                parts.append(f"{key}: {value}")
    elif assessment:
        parts.append(str(assessment))
    plan = result.get("task_plan")
    if isinstance(plan, list):
        for n, step in enumerate(plan, 1):
            if isinstance(step, dict):
                dest = step.get("dest_name") or step.get("direction")
                parts.append(
                    f"{n}. {step.get('action_desc', 'pick_place')} {step.get('target_name', '')}"
                    + (f" → {dest}" if dest else "")
                )
    for key in (
        "entity_id",
        "selected_id",
        "found",
        "bbox_1000",
        "label_check",
        "confidence",
        "diagnosis",
        "reason",
        "transition",
        "action",
        "tool_calls",
        "note",
        "ok",
        "success",
    ):
        if key in result and result[key] is not None:
            value = result[key]
            parts.append(
                f"{key}: "
                + (value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))
            )
    return "decision_summary", purpose + " · " + (
        " | ".join(parts) or "Structured response received"
    )
