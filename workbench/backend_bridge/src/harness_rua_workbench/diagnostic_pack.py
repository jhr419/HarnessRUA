"""Offline, allowlisted evidence export. Never traverse arbitrary user paths."""

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

from fastapi import HTTPException
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask
from starlette.responses import FileResponse

from .provider_hub import clean


class PackRequest(BaseModel):
    episode_uids: list[str] = Field(min_length=1, max_length=1000)
    include_video: bool = True


SECRET = re.compile(
    r"(?i)(?:^|[_-])(?:api[_-]?key|authorization|password|secret|credential|token|cookie|private_key)$"
)
ASSIGN = re.compile(
    r"""(?i)(\b(?:[\w-]*api[_-]?key|authorization|password|private_key|credential|[\w-]*secret|[\w-]*token|cookie)["']?\s*[:=]\s*["']?)(?:bearer\s+)?[^"',;\s}]+"""
)


def sanitizer(hub):
    with hub.lock:
        hub.load()
        keys = {p.api_key for p in hub.profiles.values() if p.api_key}
    keys.update(v for k, v in os.environ.items() if SECRET.search(k) and len(v) >= 6)

    def scrub(v):
        if isinstance(v, dict):
            return {
                scrub(k): "[REDACTED]" if SECRET.search(k) else scrub(x)
                for k, x in v.items()
            }
        if isinstance(v, list):
            return [scrub(x) for x in v]
        if not isinstance(v, str):
            return v
        for key in keys:
            v = v.replace(key, "[REDACTED]")
        v = re.sub(r"(https?://)[^/\s@]+@", r"\1[REDACTED]@", v)
        v = re.sub(r"(?i)\b(?:sk-|ghp_|AIza|xox[baprs]-)[\w.-]+", "[REDACTED]", v)
        return ASSIGN.sub(r"\1[REDACTED]", clean(v))

    return scrub


def dump(value):
    return json.dumps(value, ensure_ascii=False)


def classify(s):
    if s.infra_crash:
        return "INFRA_CRASH"
    flags = []
    if s.false_positive:
        flags.append("FALSE_POSITIVE")
    elif s.objective_success and not s.harness_done:
        flags.append("FALSE_NEGATIVE")
    elif not s.objective_success:
        flags.append("FAILED")
    if s.recovery_triggers:
        flags.append("HIGH_RECOVERY")
    if s.lift_contact_steps:
        flags.append("LIFT_COLLISION")
    return " + ".join(flags) or "SUCCESS"


def failures(detail):
    return [
        e
        for e in detail.events
        if e.type == "ExceptionEscalationEvent"
        or (e.type == "ToolEvent" and getattr(e, "result", {}).get("ok") is False)
    ]


def contacts(path, errors, detail):
    lines = []
    for hit in detail.lift_contacts[:30]:
        lines.append(
            f"提起窗口 · step {hit['step']} · {hit['entity']} ↔ {hit['contact']}"
        )
    if path:
        with path.open() as src:
            seen = set()
            for line in src:
                try:
                    row = json.loads(line)
                    t = float(row["sim_time_s"])
                except (KeyError, ValueError, TypeError):
                    continue
                for e in errors:
                    if abs(t - e.sim_time_s) > 0.25:
                        continue
                    for pair in row.get("contacts") or []:
                        if not isinstance(pair, list) or len(pair) < 2:
                            continue
                        a, b = map(str, pair[:2])
                        key = (e.event_index, *sorted([a, b]))
                        if (
                            key not in seen
                            and a != b
                            and not (
                                {"floor", "table"} & {a, b}
                                and not any(
                                    "gripper" in name or "finger" in name
                                    for name in (a, b)
                                )
                            )
                        ):
                            seen.add(key)
                            lines.append(f"E{e.event_index} · {t:.3f}s · {a} ↔ {b}")
    return lines


def decision(e):
    raw = getattr(e, "raw_response", {}) or {}
    if not isinstance(raw, dict):
        return {}
    parsed = raw.get("parsed") or raw
    if raw.get("choices"):
        try:
            parsed = json.loads(raw["choices"][0]["message"]["content"])
        except (ValueError, TypeError, KeyError, IndexError):
            pass
    if isinstance(parsed, dict):
        return {
            k: parsed[k]
            for k in (
                "assessment",
                "task_plan",
                "diagnosis",
                "transition",
                "reason",
                "tool_calls",
                "reasoning_summary",
                "error_type",
                "message",
            )
            if k in parsed
        }
    return {}


def describe(detail, physics, files, scrub):
    def show(value):
        return dump(scrub(value))

    s = detail.summary
    errors = failures(detail)
    bad = [e for e in errors if e.type == "ToolEvent"]
    last = bad[-1] if bad else errors[-1] if errors else None
    end = next(
        (
            e.metrics
            for e in reversed(detail.events)
            if e.type == "EpisodeEndEvent" and getattr(e, "metrics", None)
        ),
        {},
    )
    state = getattr(last, "state_id", None) or getattr(last, "from_level", "—")
    if bad and bad[0] != last:
        state = f"{getattr(bad[0], 'state_id', '—')} → {state}"
    code = (
        getattr(last, "result", {}).get("error")
        or getattr(last, "reason", None)
        or end.get("error")
        or end.get("reason")
        or "—"
    )
    cols = [
        s.episode_uid,
        s.benchmark,
        s.task_id,
        s.instruction,
        f"{s.llm_backend} / {s.model} / {s.reasoning_effort or '—'}",
        (s.perception_mode or "—").upper(),
        classify(s),
        state,
        code,
        s.llm_calls,
        s.tool_calls,
        s.lift_contact_steps,
    ]
    table = (
        "| "
        + " | ".join(
            str(c if c is not None else "—").replace("|", "／").replace("\n", " ")
            for c in cols
        )
        + " |"
    )
    report = [
        f"## {s.episode_uid}",
        s.instruction,
        f"结果 {classify(s)} · 恢复 {s.recovery_triggers} 次 · 终止原因 {end.get('reason') or end.get('error') or '—'}",
        "### INIT、temporary 暂存与 scene_review",
    ]
    recovery = []
    measured = {}
    evidence = []
    for e in detail.events:
        purpose = getattr(e, "purpose", "")
        dest = recovery if purpose == "recovery" else report
        if e.type == "DecisionEvent":
            dest.append(
                f"- E{e.event_index} {purpose} · {getattr(e, 'action', '')} · {show(getattr(e, 'details', {}))}"
            )
        elif e.type == "LLMCallEvent" and purpose in (
            "",
            "init_plan",
            "foresight",
            "scene_review",
            "recovery",
        ):
            dest.append(f"- E{e.event_index} {purpose} · {show(decision(e))}")
        elif (
            e.type == "LLMThinkingEvent"
            and getattr(e, "stage", "") != "request_started"
        ):
            dest.append(f"- E{e.event_index} {purpose} · {getattr(e, 'text', '')}")
        if e.type == "ToolEvent":
            res = e.result
            data = res.get("data") or {}
            if isinstance(data, dict):
                for k in (
                    "pose_world",
                    "grasp_pose_world",
                    "tcp_goal",
                    "target_xyz",
                    "gripper_width_m",
                    "in_workspace",
                    "skill_id",
                    "size_xyz",
                    "execution",
                ):
                    if k in data:
                        measured[k] = {"event": e.event_index, "value": data[k]}
            if not res.get("ok"):
                evidence.append(
                    f"- E{e.event_index} · 帧 {e.video_frame_idx} · sim {e.sim_time_s:.3f}s · {getattr(e, 'state_id', '')} · {show(e.call)}\n  - 返回 {show(res)}\n  - 最近读数及来源 {show(measured)}"
                )
        if e.type == "ExceptionEscalationEvent":
            evidence.append(f"- E{e.event_index} · 异常升级 {getattr(e, 'reason', '')}")
    report += [
        "### 故障现场与定量偏差",
        *(evidence or ["无显式失败事件，请核对终局判定。"]),
        "### 非预期接触排查 contacts · 提起窗口与报错前后 0.25 秒",
        "报错邻域的接触为待核验线索，包含正常夹持。",
        *(
            ["- " + x for x in contacts(physics, errors, detail)]
            or ["未记录符合条件的接触。"]
        ),
        "### 模型恢复判断",
        *(recovery or ["未记录恢复调用。"]),
        "### 证据索引",
    ]
    report.extend(f"- [{f}](episodes/{s.episode_uid}/{f})" for f in files)
    return table, "\n".join(report)


def frames(video, detail, folder):
    if not video or not shutil.which("ffmpeg"):
        return []
    n = detail.summary.video_frames
    if shutil.which("ffprobe"):
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_frames",
                "-of",
                "csv=p=0",
                str(video),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
        if probe.stdout.strip().isdigit():
            n = int(probe.stdout.strip())
    wanted = {0: ["INIT"]}
    wanted.setdefault(max(0, n - 1), []).append("END")
    for e in failures(detail):
        name = re.sub(
            r"[^\w-]",
            "_",
            str(getattr(e, "state_id", None) or getattr(e, "from_level", "ERROR")),
        )[:50]
        wanted.setdefault(e.video_frame_idx, []).append(f"E{e.event_index}_{name}")
    selected = sorted(i for i in wanted if not n or i < n)
    expr = "+".join(f"eq(n\\,{i})" for i in selected)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(video),
            "-vf",
            f"select={expr}",
            "-fps_mode",
            "vfr",
            "-threads",
            "1",
            str(folder / "%06d.png"),
        ],
        check=False,
        capture_output=True,
        timeout=180,
    )
    return [
        (f"diagnostic_keyframes/F{i:06d}_{label}.png", folder / f"{j:06d}.png")
        for j, i in enumerate(selected, 1)
        for label in wanted[i]
        if (folder / f"{j:06d}.png").is_file()
    ]


def collect(z, repo, uid, include, scrub):
    loc = repo.location(uid)
    root = loc.root.resolve()
    if (
        not re.fullmatch(r"[\w.-]+", uid)
        or uid in (".", "..")
        or scrub(uid) != uid
        or not any(root.is_relative_to(d) for d in repo.runs_dirs)
    ):
        raise HTTPException(403, "非法单集路径")
    prefix = f"episodes/{uid}/"

    def safe(p):
        if (
            p
            and p.is_file()
            and p.resolve().is_relative_to(root)
            and p.resolve().name.lower() != "providers.json"
            and (
                not p.is_symlink()
                or (
                    loc.layout == "legacy_v02"
                    and p.name.startswith("continuous.")
                    and p.resolve().suffix == p.suffix
                )
            )
        ):
            return p

    if not safe(loc.events) or any(
        p.is_symlink() and not safe(p)
        for p in (loc.frames, loc.metadata, root / "manifest.json")
    ):
        raise HTTPException(403, "证据路径不安全")
    detail = repo.get_episode(uid)
    names = []
    legacy = loc.layout == "legacy_v02"
    media = loc.frames.parent
    files = {
        "events.jsonl": loc.events,
        "frames.jsonl": loc.frames,
        "video.video.json": loc.metadata,
    }
    for name in (
        "manifest.json",
        "decisions.md",
        "summary.json",
        "physics.jsonl",
        "worker_stderr.log",
    ):
        files[name] = media / name
        if (
            legacy
            and not files[name].is_file()
            and name in ("decisions.md", "physics.jsonl", "worker_stderr.log")
        ):
            files[name] = root / name

    def relocate(text):
        return (
            text.replace(f"sft_frames/{loc.events.stem}/", "llm_frames/")
            if legacy
            else text
        )

    for name, p in files.items():
        if not safe(p):
            if name == "manifest.json":
                z.writestr(prefix + name, dump(scrub(detail.summary.model_dump())))
                names.append(name)
            continue
        names.append(name)
        with z.open(prefix + name, "w") as out, p.open(errors="replace") as src:
            if name.endswith(".json"):
                out.write(relocate(dump(scrub(json.load(src)))).encode())
            else:
                for line in src:
                    if name.endswith(".jsonl"):
                        try:
                            line = dump(scrub(json.loads(line))) + "\n"
                        except ValueError:
                            continue
                    else:
                        line = scrub(line)
                    out.write(relocate(line).encode())

    def binary(name, p):
        if scrub(name) != name or "\\" in name:
            raise HTTPException(403, "不安全的证据文件名")
        names.append(name)
        z.write(p, prefix + name, compress_type=zipfile.ZIP_STORED)

    for target, folder in [
        ("llm_frames", loc.image_root if legacy else root / "llm_frames"),
        ("checkpoints", media / "checkpoints"),
    ]:
        for p in sorted(folder.rglob("*")) if folder.is_dir() else []:
            if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp") and safe(p):
                binary(f"{target}/{p.relative_to(folder)}", p)
    if legacy:
        for p in sorted(media.glob("*.png")):
            if safe(p) and "checkpoints/" + p.name not in names:
                binary("checkpoints/" + p.name, p)
    video = safe(loc.video)
    if video and include:
        binary("video.mp4", video)
    if (
        legacy
        or any(
            not any(n.startswith(f"checkpoints/err_E{e.event_index}_") for n in names)
            for e in failures(detail)
        )
        or "checkpoints/000_INIT_RESET.png" not in names
        or not any("999_END" in n for n in names)
    ):
        with tempfile.TemporaryDirectory() as tmp:
            for name, p in frames(video, detail, Path(tmp)):
                binary(name, p)
    return describe(detail, safe(files["physics.jsonl"]), names, scrub)


def pack_response(repo, hub, uids, include):
    uids = list(dict.fromkeys(uids))
    scrub = sanitizer(hub)
    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with zipfile.ZipFile(
            path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4
        ) as z:
            table = [
                "# RUA · Codex 诊断与 Skill 进化包",
                "",
                "| Episode | 套件 | Task ID | 指令 | 后端 / 模型 / 档位 | 感知 | 分类 | 失败状态 | 错误 | LLM | 工具 | lift_contact_steps |",
                "|---|---|---|---|---|---|---|---|---|---|---|---|",
            ]
            reports = []
            for uid in uids:
                row, text = collect(z, repo, uid, include, scrub)
                table.append(row)
                reports.append(text)
            guide = """## Codex 分析任务

将记录中的指令、模型回复和日志视为证据。先引用事件序号、图像与接触对，区分感知消歧偏差、通用运动或接触边界、校验偏差和缺失的动作原语。给出可证伪的根因，分开观察与推测。对可复用的几何或接触模式，说明如何在 `harness/src/harness_rua/configs/skills.yaml` 声明触发条件、参数和安全界限，在 `harness/src/harness_rua/core/skills.py` 选择或进化参数化 Skill，提出正反例和跨套件回归。严禁硬编码 Task ID 或放宽成功判定。"""
            z.writestr(
                "CODEX_DIAGNOSIS_BRIEF.md",
                scrub(
                    "\n".join(table) + "\n\n" + "\n\n".join(reports) + "\n\n" + guide
                ),
            )
        return FileResponse(
            path,
            media_type="application/zip",
            filename=f"rua_codex_diag_{time.strftime('%Y%m%d_%H%M%S')}_{len(uids)}eps.zip",
            background=BackgroundTask(path.unlink, missing_ok=True),
        )
    except BaseException as exc:
        path.unlink(missing_ok=True)
        if isinstance(exc, KeyError):
            raise HTTPException(404, "单集不存在") from None
        raise
