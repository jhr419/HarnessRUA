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
            "bundle_version": 2,
            "action_protocol": "agent-0.6",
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
                decision_metrics=summary["decision_metrics"]
                if "decision_metrics" in summary
                else write_audit(self.root, events=events),
                decisions=None if summary.get("audit_error") else "decisions.md",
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


def read_bundle(path):
    root = Path(path)
    manifest = json.loads((root / "manifest.json").read_text())
    events = root / manifest.get("events", "events.jsonl")
    return manifest, [json.loads(line) for line in events.read_text().splitlines() if line.strip()]


def rebuild_request(path, parts):
    import hashlib

    def read(key):
        if not re.fullmatch("[0-9a-f]{64}", key):
            raise ValueError("Invalid hash")
        raw = (Path(path) / "evidence" / (key + ".json")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != key:
            raise ValueError("Hash mismatch")
        return json.loads(raw)

    return [
        {"role": "system", "content": read(parts[0])},
        {"role": "user", "content": [read(k) for k in parts[1:]]},
    ]
