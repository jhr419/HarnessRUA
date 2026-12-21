"""Read-only, database-free replay repository for bundle v1 and legacy v0.2."""

from __future__ import annotations

import json
import logging
import math
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from urllib.parse import quote
from uuid import NAMESPACE_URL, uuid5

from fastapi import HTTPException

from .audit import audit
from .manifest import normalize_manifest
from .protocol import (
    EpisodeBundleDetail,
    EpisodeListItem,
    StateSegment,
    SyncedEventRecord,
    VideoFrameMeta,
)
from .range_stream import safe_asset_path

log = logging.getLogger(__name__)


def read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict]:
    """A killed writer may leave a partial last row, never discard corrupt interior rows."""
    if not path.is_file():
        return []
    rows = path.read_text(encoding="utf-8").splitlines()
    records = []
    for index, line in enumerate(rows):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            if index == len(rows) - 1:
                log.warning("Ignoring incomplete final JSONL row: %s", path)
                continue
            raise
        if not isinstance(value, dict):
            raise TypeError(f"Expected JSON object at {path}:{index + 1}")
        records.append(value)
    return records


def number(value, default=0.0) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class EpisodeLocation:
    events: Path
    root: Path
    layout: str
    uid: str
    video: Path | None
    frames: Path
    metadata: Path
    image_root: Path


class EpisodeRepository:
    def __init__(self, runs_dirs: list[Path], *, defer=False):
        self.runs_dirs = list(
            dict.fromkeys(Path(p).expanduser().resolve() for p in runs_dirs)
        )
        self._lock = RLock()
        self._locations: dict[str, EpisodeLocation] = {}
        self._details: dict[str, tuple[tuple, EpisodeBundleDetail]] = {}
        self.scan_errors: dict[str, str] = {}
        if not defer:
            self.rescan()

    def rescan(self) -> list[EpisodeListItem]:
        """Discover additions/removals; unchanged artifacts retain their parsed cache."""
        with self._lock:
            candidates = {}
            for root in self.runs_dirs:
                if not root.is_dir():
                    continue
                for path in root.rglob("events.jsonl"):
                    if path.parent.parent.name == "episodes" or path.parent == root:
                        candidates[path.resolve()] = (path, "bundle_v1")
                for path in root.rglob("*.jsonl"):
                    if path.parent.name == "trajectories":
                        candidates[path.resolve()] = (path, "legacy_v02")
            entries = {}
            # Bundle UIDs take precedence over coincidentally identical legacy job names.
            ordered = sorted(
                candidates.values(),
                key=lambda item: (item[1] != "bundle_v1", str(item[0])),
            )
            self.scan_errors = {}
            for event_path, layout in ordered:
                try:
                    loc = self._locate(event_path, layout, entries)
                    entries[loc.uid] = loc
                except (OSError, ValueError, TypeError) as exc:
                    self.scan_errors[str(event_path)] = str(exc)
                    log.warning("Cannot index %s: %s", event_path, exc)
            self._locations = entries
            self._details = {
                uid: value for uid, value in self._details.items() if uid in entries
            }
            return self.list_episodes()

    def register(self, root):
        with self._lock:
            root = Path(root).resolve()
            if root not in self.runs_dirs:
                self.runs_dirs.append(root)

    def add_bundle(self, root):
        with self._lock:
            path = Path(root).resolve() / "events.jsonl"
            if not path.is_file():
                raise FileNotFoundError(path)
            old = next(
                (loc for loc in self._locations.values() if loc.events == path), None
            )
            loc = self._locate(path, "bundle_v1", {} if old else self._locations)
            if old:
                from dataclasses import replace

                loc = replace(loc, uid=old.uid)
            self._locations[loc.uid] = loc
            self._cached_detail(loc)
            return loc.uid

    def _locate(self, path: Path, layout: str, entries: dict) -> EpisodeLocation:
        root = path.parent if layout == "bundle_v1" else path.parent.parent
        name = path.parent.name if layout == "bundle_v1" else path.stem
        uid = name
        if uid in entries:
            uid = f"{name}--{uuid5(NAMESPACE_URL, str(path.resolve())).hex[:12]}"
        if layout == "bundle_v1":
            media = root
            video = root / "video.mp4"
            frames = root / "frames.jsonl"
            metadata = root / "video.video.json"
            images = root
        else:
            media = root / "media" / name
            video = next(
                (
                    media / name
                    for name in ("continuous.mp4", "keyframes.mp4")
                    if (media / name).is_file()
                ),
                media / "continuous.mp4",
            )
            frames = media / "continuous.frames.jsonl"
            metadata = media / "continuous.video.json"
            images = root / "sft_frames" / name
        # Producer legacy videos may be symlinks into sibling episodes under the run root.
        if (
            video.is_file()
            and not video.resolve().is_relative_to(root.resolve())
            or not video.is_file()
        ):
            video = None
        return EpisodeLocation(path, root, layout, uid, video, frames, metadata, images)

    def _signature(self, loc: EpisodeLocation) -> tuple:
        files = [
            loc.root / "decisions.md",
            loc.root / "physics.jsonl",
            loc.events,
            loc.frames,
            loc.metadata,
            loc.root / "manifest.json",
        ]
        if loc.video:
            files.append(loc.video)
        image_root = (
            loc.root / "llm_frames" if loc.layout == "bundle_v1" else loc.image_root
        )
        if image_root.is_dir():
            files.extend(sorted(image_root.rglob("*")))
        return (
            loc,
            tuple(
                (str(p), p.stat().st_mtime_ns, p.stat().st_size)
                for p in files
                if p.is_file()
            ),
        )

    def get_episode(self, episode_uid: str) -> EpisodeBundleDetail:
        with self._lock:
            loc = self.location(episode_uid)
            # Callers cannot mutate shared cached state.
            return self._cached_detail(loc).model_copy(deep=True)

    def _cached_detail(self, loc: EpisodeLocation) -> EpisodeBundleDetail:
        signature = self._signature(loc)
        cached = self._details.get(loc.uid)
        if cached is None or cached[0] != signature:
            self._details[loc.uid] = (signature, self._load(loc))
        return self._details[loc.uid][1]

    def location(self, episode_uid: str) -> EpisodeLocation:
        with self._lock:
            if episode_uid not in self._locations:
                raise KeyError(episode_uid)
            return self._locations[episode_uid]

    def list_episodes(
        self,
        *,
        benchmark: str | None = None,
        model: str | None = None,
        llm_backend: str | None = None,
        status: str | None = None,
    ) -> list[EpisodeListItem]:
        with self._lock:
            result = []
            for loc in self._locations.values():
                try:
                    summary = self._cached_detail(loc).summary.model_copy(deep=True)
                except (OSError, ValueError, TypeError) as exc:
                    self.scan_errors[str(loc.events)] = str(exc)
                    log.warning("Cannot load %s: %s", loc.events, exc)
                    continue
                if benchmark is not None and summary.benchmark != benchmark:
                    continue
                if llm_backend is not None and summary.llm_backend != llm_backend:
                    continue
                if model is not None and summary.model != model:
                    continue
                state = (
                    "infra_crash"
                    if summary.infra_crash
                    else "false_positive"
                    if summary.false_positive
                    else "success"
                    if summary.objective_success
                    else "failed"
                )
                if status is not None and status != state:
                    continue
                result.append(summary)

            def stamp(item):
                from datetime import datetime

                if isinstance(item.started_at, str):
                    try:
                        return datetime.fromisoformat(item.started_at).timestamp()
                    except ValueError:
                        pass
                return number(item.started_at)

            return sorted(result, key=stamp, reverse=True)

    def asset_path(self, uid: str, relative: str) -> Path:
        loc = self.location(uid)
        if loc.layout == "legacy_v02":
            if not loc.image_root.resolve().is_relative_to(loc.root.resolve()):
                raise HTTPException(404, "Asset not found")
            prefix = "llm_frames/"
            if not relative.startswith(prefix):
                raise HTTPException(404, "Asset not found")
            return safe_asset_path(loc.image_root, relative[len(prefix) :])
        return safe_asset_path(loc.root, relative)

    def _image_urls(self, loc: EpisodeLocation, event: dict) -> list[str]:
        urls = []
        for ref in event.get("image_refs", []):
            if not isinstance(ref, str):
                continue
            relative = ref
            if loc.layout == "legacy_v02":
                prefix = f"sft_frames/{loc.events.stem}/"
                if not ref.startswith(prefix):
                    continue
                relative = "llm_frames/" + ref[len(prefix) :]
            try:
                self.asset_path(loc.uid, relative)
            except HTTPException:
                continue
            urls.append(
                f"/api/v2/episodes/{quote(loc.uid, safe='')}/assets/{quote(relative, safe='/')}"
            )
        return urls

    def _load(self, loc: EpisodeLocation) -> EpisodeBundleDetail:
        raw = read_jsonl(loc.events)
        manifest_raw = (
            read_json(loc.root / "manifest.json") if loc.layout == "bundle_v1" else {}
        )
        frame_rows = read_jsonl(loc.frames)
        frames = sorted(
            (VideoFrameMeta.model_validate(row) for row in frame_rows),
            key=lambda f: f.frame_index,
        )
        if len({f.frame_index for f in frames}) != len(frames):
            raise ValueError("Duplicate video frame indexes")
        wall_times = [frame.wall_clock_elapsed_s for frame in frames]
        if wall_times != sorted(wall_times):
            raise ValueError("Frame wall clock must be monotonic in video order")
        by_index = {frame.frame_index: frame for frame in frames}
        start = next(
            (e for e in raw if e.get("type") == "EpisodeStartEvent"),
            raw[0] if raw else {},
        )
        end = next((e for e in reversed(raw) if e.get("type") == "EpisodeEndEvent"), {})
        config = start.get("config", {})
        metrics = {**end.get("metrics", {}), **manifest_raw.get("summary_metrics", {})}
        video_meta = {**(metrics.get("video") or {}), **read_json(loc.metadata)}
        fps = number(video_meta.get("fps", manifest_raw.get("video_fps")), 20)
        if fps <= 0:
            fps = 20
        events = []
        resolved_at = {}
        for index, event in enumerate(raw):
            if (
                event.get("type") == "ToolEvent"
                and event.get("resolved")
                and event.get("retry_group")
            ):
                resolved_at[event["retry_group"]] = index
        zero = number(start.get("timestamp"))
        for index, event in enumerate(raw):
            elapsed = (
                number(event["timestamp"], zero) - zero
                if "timestamp" in event and "wall_clock_elapsed_s" not in event
                else number(
                    event.get("wall_clock_elapsed_s", event.get("wall_clock_s"))
                )
            )
            explicit = event.get("video_frame_idx")
            valid_frame = (
                isinstance(explicit, int)
                and not isinstance(explicit, bool)
                and explicit >= 0
            )
            frame = (
                by_index.get(explicit)
                if valid_frame
                else frames[max(0, bisect_right(wall_times, max(0, elapsed)) - 1)]
                if frames
                else None
            )
            frame_idx = explicit if valid_frame else frame.frame_index if frame else 0
            if (
                not frames
                and not loc.video
                and manifest_raw.get("video_policy") == "none"
            ):
                frame_idx = index
            # Missing video index means legacy sim_time_s may just be a model default (0).
            sim_time = (
                number(event.get("sim_time_s"), frame.simulation_time if frame else 0)
                if valid_frame
                else frame.simulation_time
                if frame
                else number(event.get("sim_time_s"))
            )
            wall = max(
                0,
                number(event.get("wall_clock_s"), elapsed) if valid_frame else elapsed,
            )
            event_index = event.get("event_index")
            if (
                not isinstance(event_index, int)
                or isinstance(event_index, bool)
                or event_index < 0
            ):
                event_index = index
            failed = event.get("result", {}).get("ok", event.get("ok")) is False
            pruned = (
                event.get("type") == "ToolEvent"
                and failed
                and index < resolved_at.get(event.get("retry_group"), -1)
            )
            events.append(
                SyncedEventRecord.model_validate(
                    {
                        **event,
                        "event_index": event_index,
                        "wall_clock_s": wall,
                        "sim_time_s": sim_time,
                        "video_frame_idx": frame_idx,
                        "resolved_image_urls": self._image_urls(loc, event),
                        "pruned_from_llm_context": bool(
                            event.get("pruned_from_llm_context")
                        )
                        or pruned,
                    }
                )
            )
        cameras = video_meta.get("cameras", [])
        if not cameras and frame_rows:
            cameras = frame_rows[0].get("cameras", [])
        if not cameras:
            cameras = [
                c if isinstance(c, str) else c["camera_id"]
                for c in manifest_raw.get("cameras", [])
            ]
        if (
            loc.layout == "bundle_v1"
            and not loc.video
            and (loc.root / "checkpoints").is_dir()
        ):
            stills = {}
            error_frames = {e.event_index: e.video_frame_idx for e in events}
            opening = iter(
                e.video_frame_idx
                for e in events
                if e.type == "ToolCallEvent"
                and e.call.get("name") == "exec_gripper"
                and e.call.get("arguments", {}).get("action") == "open"
            )
            for file in sorted((loc.root / "checkpoints").glob("*.png")):
                if file.is_symlink():
                    continue
                stem = file.stem
                index = 0
                if stem.startswith("err_E"):
                    key = stem[5:].split("_")[0]
                    index = error_frames.get(int(key), 0) if key.isdigit() else 0
                elif stem.startswith("release_"):
                    index = next(opening, 0)
                elif stem.startswith("999_END"):
                    index = events[-1].video_frame_idx if events else 0
                stills["checkpoints/" + file.name] = index
            if stills:
                manifest_raw.update(keyframes=list(stills), checkpoint_frames=stills)
                video_meta.setdefault("header_height", 40)
        manifest = normalize_manifest(manifest_raw, loc.uid, raw, frames, cameras)
        llm = [e for e in raw if e.get("type") == "LLMCallEvent"]
        snapshot_instruction = next(
            (
                e.get("snapshot", {}).get("instruction")
                for e in raw
                if e.get("snapshot", {}).get("instruction")
            ),
            "",
        )
        metadata = {
            **config,
            **metrics,
            **{k: v for k, v in manifest_raw.items() if v is not None},
        }
        done = bool(end.get("harness_done", metrics.get("harness_done", False)))
        success = bool(
            end.get("objective_success", metrics.get("objective_success", False))
        )
        count = max(
            (f.frame_index + 1 for f in frames),
            default=int(number(video_meta.get("frames"))),
        )
        info = (
            audit(
                loc.root,
                events,
                frames,
                manifest_raw.get("decision_metrics") or metrics.get("decision_metrics"),
            )
            if loc.layout == "bundle_v1"
            else {"decision_metrics": metrics.get("decision_metrics") or {}}
        )
        dm = info.get("decision_metrics", {})
        summary = EpisodeListItem(
            reasoning_effort=metadata.get("reasoning_effort"),
            perception_mode=metadata.get("perception_mode"),
            foresight=metadata.get("foresight"),
            dynamic_review=metadata.get("dynamic_review"),
            replans=dm.get("replans") or 0,
            lift_contact_steps=dm.get("lift_contact_steps"),
            episode_uid=loc.uid,
            layout_kind=loc.layout,
            job_id=metadata.get("job_id", start.get("job_id", loc.events.stem)),
            benchmark=metadata.get("benchmark") or "",
            task_id=metadata.get("task_id"),
            episode_idx=metadata.get("episode_idx"),
            seed=metadata.get("seed"),
            instruction=metadata.get("instruction") or snapshot_instruction,
            model=metadata.get("model") or "",
            llm_backend=metadata.get("llm_backend")
            or ("scripted" if metadata.get("model") == "scripted" else ""),
            harness_done=done,
            objective_success=success,
            false_positive=bool(metrics.get("false_positive", done and not success)),
            infra_crash=bool(end.get("infra_crash", metrics.get("infra_crash", False))),
            llm_calls=len(llm),
            tool_calls=sum(e.get("type") == "ToolEvent" for e in raw),
            recovery_triggers=int(
                metrics.get(
                    "recovery_triggers",
                    sum(e.get("type") == "ExceptionEscalationEvent" for e in raw),
                )
            ),
            prompt_tokens=sum(e.get("prompt_tokens", 0) for e in llm),
            completion_tokens=sum(e.get("completion_tokens", 0) for e in llm),
            wall_clock_s=max(
                number(metrics.get("wall_clock_s")),
                max((e.wall_clock_s for e in events), default=0),
            ),
            sim_duration_s=max(
                0, frames[-1].simulation_time - frames[0].simulation_time
            )
            if frames
            else max((e.sim_time_s for e in events), default=0),
            video_fps=fps,
            video_frames=count,
            has_video=loc.video is not None,
            started_at=manifest_raw.get("started_at", start.get("timestamp")),
        )
        return EpisodeBundleDetail(
            summary=summary,
            manifest=manifest,
            **info,
            video_url=f"/api/v2/episodes/{quote(loc.uid, safe='')}/video"
            if loc.video
            else None,
            video_cameras=cameras,
            camera_width=video_meta.get("camera_width", 512),
            camera_height=video_meta.get("camera_height", 512),
            header_height=video_meta.get(
                "header_height",
                max(
                    0,
                    int(video_meta.get("height", 512))
                    - int(video_meta.get("camera_height", 512)),
                ),
            ),
            frames=frames,
            state_segments=self._segments(events, frames, manifest, count),
            events=events,
        )

    @staticmethod
    def _segments(events, frames, manifest, frame_count):
        """Frame-state runs remain authoritative; preserve instantaneous event-only states.

        Frame bounds are inclusive. Static thinking states overlap the recorded frame
        instead of being silently lost or given a fictitious duration.
        """
        specs = {state.state_id: state for state in manifest.states}
        result = []
        for frame in frames:
            if not frame.state_id:
                continue
            if (
                result
                and result[-1].state_id == frame.state_id
                and result[-1].end_frame + 1 == frame.frame_index
            ):
                result[-1].end_frame = frame.frame_index
            else:
                spec = specs[frame.state_id]
                result.append(
                    StateSegment(
                        state_id=frame.state_id,
                        start_frame=frame.frame_index,
                        end_frame=frame.frame_index,
                        is_recovery=spec.is_recovery,
                        is_terminal=spec.is_terminal,
                    )
                )
        enters = [
            (i, e)
            for i, e in enumerate(events)
            if e.type == "StateEnterEvent" and e.model_extra.get("state_id")
        ]
        for position, (index, event) in enumerate(enters):
            state = event.model_extra["state_id"]
            next_index, following = (
                enters[position + 1]
                if position + 1 < len(enters)
                else (len(events), None)
            )
            start = event.video_frame_idx
            end = max(
                start,
                following.video_frame_idx - 1
                if following
                else max(frame_count - 1, start),
            )
            matching = next(
                (
                    seg
                    for seg in result
                    if seg.state_id == state
                    and seg.start_frame <= start <= seg.end_frame
                ),
                None,
            )
            last_event = (
                events[next_index - 1].event_index
                if next_index > index
                else event.event_index
            )
            if matching:
                if matching.start_event_idx is None:
                    matching.start_event_idx = event.event_index
                matching.end_event_idx = last_event
            else:
                spec = specs[state]
                result.append(
                    StateSegment(
                        state_id=state,
                        start_frame=start,
                        end_frame=end,
                        start_event_idx=event.event_index,
                        end_event_idx=last_event,
                        is_recovery=spec.is_recovery,
                        is_terminal=spec.is_terminal,
                    )
                )
        return sorted(
            result,
            key=lambda seg: (
                seg.start_frame,
                seg.start_event_idx if seg.start_event_idx is not None else -1,
            ),
        )
