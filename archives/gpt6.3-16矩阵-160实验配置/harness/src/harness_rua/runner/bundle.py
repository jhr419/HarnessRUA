"""Portable episode artifacts; the legacy event/SFT layout remains available."""

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from harness_rua.llm.redaction import redact


class EpisodeBundle:
    def __init__(self, output_dir, job):
        uid = (
            job.get("episode_uid")
            or f"{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{job['job_id']}_{uuid.uuid4().hex[:4]}"
        )
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", uid) or uid in {".", ".."}:
            raise ValueError("Invalid episode_uid")
        self.root = Path(output_dir) / "episodes" / uid
        self.root.mkdir(parents=True, exist_ok=False)
        (self.root / "llm_frames").mkdir()
        self.manifest = {
            "perception_mode": job.get("perception_mode", "gt"),
            "bundle_version": 1,
            "action_protocol": "controller-0.5-b2",
            "geometry_queries": None,
            "receipt_events": "events.jsonl",
            "status": "running",
            "episode_uid": uid,
            "job_id": job["job_id"],
            "benchmark": job.get("benchmark"),
            "task_id": job.get("task_id", 0),
            "reasoning_effort": job.get("reasoning_effort"),
            "model": job.get("model") or "default",
            "llm_backend": job.get("llm_backend", "api"),
            "started_at": datetime.now(timezone.utc).isoformat(),
            "events": "events.jsonl",
            "video": "video.mp4",
            "frames": "frames.jsonl",
            "instruction": None,
            "embodiment": None,
            "cameras": [],
            "states": [],
            "tools_schema": [],
        }
        self.save()

    def save(self):
        (self.root / "manifest.json").write_text(
            json.dumps(
                redact(self.manifest),
                ensure_ascii=False,
                indent=2,
            )
        )

    def finish(self, summary, events):
        from harness_rua.runner.decision_audit import write_audit

        summary = dict(summary, perception_mode=self.manifest["perception_mode"])
        if (self.root / "events.jsonl").exists():
            self.manifest.update(
                decision_metrics=summary.get("decision_metrics") or write_audit(self.root),
                decisions="decisions.md",
            )
        self.manifest.update(
            status="complete",
            geometry_queries="geometry_queries.jsonl"
            if (self.root / "geometry_queries.jsonl").is_file()
            else None,
            ended_at=datetime.now(timezone.utc).isoformat(),
            summary_metrics=summary,
            states=list(
                dict.fromkeys(e["state_id"] for e in events if e["type"] == "StateEnterEvent")
            ),
        )
        if isinstance(self.manifest["summary_metrics"].get("video"), dict):
            self.manifest["summary_metrics"] = dict(
                summary,
                bundle_path=".",
                video=dict(summary["video"], path="video.mp4", frame_manifest="frames.jsonl"),
            )
        self.save()
        (self.root / "summary.json").write_text(
            json.dumps(redact(self.manifest["summary_metrics"]), indent=2), encoding="utf-8"
        )
