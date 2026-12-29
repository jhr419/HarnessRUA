"""Read only canonical RoboDojo cell summaries and their selected event bundles."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

CELLS = [f"S{s}_T{t}" for s in range(4) for t in range(4)]
PHASE1 = ["S3_T1", "S3_T2"]
F4 = (
    "holding_phase",
    "gripper_width_before_lift",
    "gripper_width_after_lift",
    "suspected_slip",
    "planner_mode",
    "fallback_used",
    "home_position_error_m",
    "home_orientation_error_deg",
)
BLOCKS = {"TIMEOUT", "UNREACHABLE", "LIFT_BLOCKED", "TRANSFER_FAILED", "SAFE_RETURN_FAILED"}
FIELDS = (
    "episode_uid",
    "job_id",
    "seed",
    "layout_id",
    "native_score",
    "native_score_percent",
    "objective_success",
    "infra_crash",
    "reason",
    "budget_exhausted",
    "llm_calls",
    "control_steps",
    "prompt_tokens",
    "completion_tokens",
    "wall_clock_s",
    "policy_wall_clock_s",
    "bundle_path",
    "native_dir",
)


def diagnostic(path):
    """Use the active arm only. Inactive arms retain old diagnostics across actions."""
    data = {k: [] for k in F4}
    errors = Counter()
    n = incomplete = sim_end = home = 0
    if path.is_file():
        with path.open() as f:
            for e in map(json.loads, f):
                if e["type"] != "DecisionEvent":
                    continue
                r = (e.get("details") or {}).get("receipt") or {}
                code = r.get("code")
                if code and code != "SIMULATOR_END":
                    errors[code] += 1
                    home += int(r.get("action") == "home")
                sim_end += int(bool(r.get("truncated_by_sim_end")))
                arm = (r.get("args") or [None])[0]
                if arm not in ("left", "right"):
                    continue
                state = (r.get("arms") or {}).get(arm, {})
                n += 1
                incomplete += int(not all(k in state for k in F4))
                for k in data:
                    if state.get(k) is not None:
                        data[k].append(state[k])
    result = {
        "active_receipts": n,
        "incomplete_f4": incomplete,
        "truncated_by_sim_end": sim_end,
        "home_errors": home,
        "motion_errors": sum(errors[k] for k in BLOCKS),
        "error_counts": json.dumps(errors, sort_keys=True),
    }
    for k, v in data.items():
        if k in ("suspected_slip", "fallback_used"):
            result[k] = any(v) if v else None
        elif k in ("planner_mode", "holding_phase"):
            result[k] = "|".join(dict.fromkeys(v))
        else:
            result[k] = v[-1] if v else None
    return result


def episode(parent, row, cell, dimension):
    task = row["task_id"]
    s, t = row["scaffolding_level"], row["tool_level"]
    crash = row["infra_crash"]
    if type(crash) is not bool or f"S{s}_T{t}" != cell or row.get("episode_idx") != 0:
        raise ValueError(f"Invalid episode identity: {cell}/{task}")
    d = dict(shard=parent.parent.name, cell=cell, dimension=dimension, task=task)
    d.update({k: row.get(k) for k in FIELDS})
    d.update(video_path=None, head=None, left_wrist=None, right_wrist=None)
    if not crash:
        if (row["benchmark"], row["llm_backend"], row["model"], row["reasoning_effort"]) != (
            "robodojo",
            "codex-cli",
            "gpt-6.3-astra",
            "medium",
        ):
            raise ValueError(f"Unexpected model: {cell}/{task}")
        score = row["native_score_percent"]
        if not 0 <= score <= 100 or not 0 <= row["native_score"] <= 1:
            raise ValueError(f"Invalid score: {cell}/{task}")
        if (row["seed"], row["layout_id"], row["perception_mode"], row.get("debug")) != (
            0,
            0,
            "obs",
            False,
        ):
            raise ValueError(f"Unexpected conditions: {cell}/{task}")
        if type(row["objective_success"]) is not bool or type(row["budget_exhausted"]) is not bool:
            raise ValueError(f"Invalid verdict: {cell}/{task}")
        for k in (
            "llm_calls",
            "control_steps",
            "wall_clock_s",
            "prompt_tokens",
            "completion_tokens",
            "reason",
        ):
            if row.get(k) is None:
                raise ValueError(f"Missing {k}: {cell}/{task}")
    if d["episode_uid"] and Path(d["episode_uid"]).name != d["episode_uid"]:
        raise ValueError("Invalid uid")
    bundle = parent / "episodes" / (d["episode_uid"] or "_missing")
    if not crash and not (bundle / "events.jsonl").is_file():
        raise ValueError(f"Missing events: {bundle}")
    if d["bundle_path"]:
        original = Path(d["bundle_path"])
        if original.name != d["episode_uid"]:
            raise ValueError("Bundle mismatch")
        if row.get("video"):
            d["video_path"] = str(original / "video.mp4")
        for name in ("head", "left_wrist", "right_wrist"):
            if name in row.get("videos", {}):
                d[name] = str(original / row["videos"][name])
    d.update(diagnostic(bundle / "events.jsonl"))
    d["tokens"] = sum((d[k] or 0) for k in ("prompt_tokens", "completion_tokens"))
    d["full_score"] = not crash and row["native_score_percent"] == 100
    if crash:
        d["native_score"] = d["native_score_percent"] = None
        d["reason"] = "infra_crash"
    return d


def collect(root, manifest, cells):
    dims = {task: group for group, tasks in manifest["dimensions"].items() for task in tasks}
    shards = manifest["shards"]
    if sum(map(len, manifest["dimensions"].values())) != len(dims) or sorted(
        t for tasks in shards.values() for t in tasks
    ) != sorted(dims):
        raise ValueError("Shards must be disjoint and exhaustive")
    rows = []
    for cell in cells:
        for shard, tasks in shards.items():
            parent = root / shard / cell
            results = json.loads((parent / "summary.json").read_text())["results"]
            if sorted(r["task_id"] for r in results) != sorted(tasks):
                raise ValueError(f"Duplicate, missing or unexpected results: {parent}")
            for r in results:
                rows.append(episode(parent, r, cell, dims[r["task_id"]]))
    return rows


def metrics(rows):
    def avg(k):
        return mean(r[k] or 0 for r in rows) if rows else None

    valid = [r["native_score_percent"] for r in rows if not r["infra_crash"]]
    return dict(
        episodes=len(rows),
        valid=len(valid),
        mean_native_percent=avg("native_score_percent"),
        valid_mean_percent=mean(valid) if valid else None,
        full_score_rate=avg("full_score"),
        objective_success_rate=avg("objective_success"),
        mean_llm_calls=avg("llm_calls"),
        mean_control_steps=avg("control_steps"),
        mean_tokens=avg("tokens"),
        mean_prompt_tokens=avg("prompt_tokens"),
        mean_completion_tokens=avg("completion_tokens"),
        mean_wall_clock_s=avg("wall_clock_s"),
        budget_exhausted_rate=avg("budget_exhausted"),
        infra_crash_rate=avg("infra_crash"),
    )


def gate(rows):
    tasks = {r["task"] for r in rows}
    precise = {r["task"] for r in rows if r["dimension"] == "Precision"}
    if (
        len(rows) != 20
        or len(tasks) != 10
        or len(precise) != 5
        or {(r["task"], r["cell"]) for r in rows} != {(t, c) for t in tasks for c in PHASE1}
    ):
        raise ValueError("Gate requires ten paired tasks including five Precision tasks")
    positive = {r["task"] for r in rows if (r["native_score_percent"] or 0) > 0}
    zeros = sum(
        all(r["native_score_percent"] == 0 for r in rows if r["task"] == t) for t in precise
    )
    crashes = sum(r["infra_crash"] for r in rows)
    score = metrics(rows)["mean_native_percent"]
    state = "HOLD"
    if zeros >= 4 or score < 15 or crashes > 4:
        state = "STOP"
    elif crashes <= 2 and len(positive) >= 4 and len(positive & precise) >= 2:
        state = "GO"
    return dict(
        decision=state,
        positive_tasks=len(positive),
        positive_precision=len(positive & precise),
        precision_both_zero=zeros,
        crashes=crashes,
        mean_native_percent=score,
    )


def fmt(x):
    if x is None:
        return "—"
    return f"{x:.2f}" if isinstance(x, float) else str(x)


def table(header, lines):
    def line(r):
        return "|" + "|".join(fmt(x).replace("|", "/") for x in r) + "|"

    return "\n".join([line(header), line(["---"] * len(header)), *map(line, lines)])


def summary(rows):
    return [dict(cell=c, **metrics([r for r in rows if r["cell"] == c])) for c in CELLS]


def grid(data, key):
    return table(
        [key, "T0", "T1", "T2", "T3"],
        [[f"S{s}"] + [d[key] for d in data[4 * s : 4 * s + 4]] for s in range(4)],
    )


def detail(data):
    keys = list(data[0])
    return table(keys, [[d[k] for k in keys] for d in data])


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def merge(root, phase):
    manifest = json.loads((root / "FROZEN_MANIFEST.json").read_text())
    cells = (
        PHASE1
        if phase == "phase1"
        else [c for c in CELLS if phase == "full" or not c.endswith("T0")]
    )
    rows = collect(root, manifest, cells)
    decision = gate(rows) if phase == "phase1" else None
    data = summary(rows)
    note = (
        "原生分为百分制。未运行的格用 — 表示。崩溃的原生分留空，主均值按计划集数计，"
        "另列有效集均分。比率为 0–1，满分按 100 分计，原生 success 单列。"
        "统计只使用各分片当前 summary.json 指向的结果。"
    )
    main = [
        "# RoboDojo · GPT-6.3-Astra medium",
        note,
        grid(data, "mean_native_percent"),
        grid(data, "full_score_rate"),
        detail(data),
    ]
    by = ["# 分维度与逐任务原生分", note]
    lookup = {
        (r["task"], r["cell"]): "infra" if r["infra_crash"] else r["native_score_percent"]
        for r in rows
    }
    tasks = []
    for dim, names in manifest["dimensions"].items():
        sub = summary([r for r in rows if r["dimension"] == dim])
        by.extend([f"## {dim} ({len(names)})", grid(sub, "mean_native_percent"), detail(sub)])
        tasks.extend([[t] + [lookup.get((t, c)) for c in CELLS] for t in names])
    by.extend(["## 逐任务", table(["任务"] + CELLS, tasks)])
    write_csv(root / "matrix_summary.csv", data)
    write_csv(root / "episodes.csv", rows)
    for filename, parts in (("matrix_summary", main), ("by_dimension", by)):
        (root / (filename + ".md")).write_text("\n\n".join(parts) + "\n")
    return decision or metrics(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--phase", choices=["phase1", "phase2a", "full"], required=True)
    args = parser.parse_args()
    print(json.dumps(merge(args.root, args.phase), ensure_ascii=False, indent=2))
