"""Independent preview leases and incremental readers per bundle."""

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from urllib.parse import quote
from uuid import uuid4

from fastapi import HTTPException
from starlette.responses import FileResponse, Response

from .provider_hub import clean
from .range_stream import safe_asset_path


@dataclass
class PeekSession:
    cursor: int = -1
    offset: int = 0
    last_access: float = 0
    viewers: dict[str, float] = field(default_factory=dict)
    lock: Lock = field(default_factory=Lock)


class Peek:
    def __init__(self, manager):
        self.manager = manager
        self.lock = Lock()
        self.sessions: dict[Path, PeekSession] = {}

    def session(self, root):
        now = time.monotonic()
        with self.lock:
            for path, item in list(self.sessions.items()):
                if now - item.last_access > 5 and not item.lock.locked():
                    del self.sessions[path]
            item = self.sessions.setdefault(root, PeekSession())
            item.last_access = now
            return item

    def locate(self, rid, jid):
        with self.manager.lock:
            run = self.manager.runs.get(rid)
            if not run or jid not in run["jobs"]:
                raise HTTPException(404, "任务不存在")
            job = run["jobs"][jid]
            status = job["status"]
            uid = job.get("episode_uid")
            if not job.get("bundle_path"):
                return None, status, uid
            expected = self.manager.harness.output / rid
            root = Path(job["bundle_path"])
            if (
                expected.is_symlink()
                or expected.resolve().parent != self.manager.harness.output
                or root.is_symlink()
                or not root.resolve().is_relative_to(expected.resolve())
                or root.resolve() == expected.resolve()
            ):
                raise HTTPException(403, "非法任务目录")
            return root.resolve(), status, uid

    def drop(self, rid, jid, viewer=""):
        root, _, _ = self.locate(rid, jid)
        if root:
            session = self.session(root)
            with session.lock:
                session.viewers.pop(viewer, None)
                if not any(t > time.monotonic() for t in session.viewers.values()):
                    (root / ".peek_until").unlink(missing_ok=True)
                    session.offset, session.cursor = 0, -1
        return Response(status_code=204)

    def events(self, root, after, base, session):
        path = root / "events.jsonl"
        result = []
        if path.is_symlink() or not path.is_file():
            return result
        if after != session.cursor or session.offset > path.stat().st_size:
            session.offset = 0
            session.cursor = -1
        with path.open("rb") as stream:
            stream.seek(session.offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                session.offset = stream.tell()
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                session.cursor = e.get("event_index", session.cursor + 1)
                if session.cursor <= after:
                    continue
                if e.get("type") == "LLMCallEvent":
                    e["resolved_image_urls"] = [
                        base + "/images/" + quote(Path(x).name, safe="")
                        for x in e.get("image_refs", [])
                        if isinstance(x, str)
                    ]
                    e.pop("messages", None)
                    raw = e.get("raw_response")
                    if isinstance(raw, dict):
                        e["raw_response"] = {
                            k: raw[k]
                            for k in ("parsed", "reasoning_summary", "error_type")
                            if k in raw
                        }
                e.pop("snapshot", None)
                e.pop("config", None)
                result.append(clean(e))
        return result

    def read(self, rid, jid, after, viewer=""):
        root, status, uid = self.locate(rid, jid)
        if not root or not root.is_dir():
            return {
                "status": "queued" if status == "running" else status,
                "events": [],
                "episode_uid": uid,
            }
        session = self.session(root)
        with session.lock:
            if status == "running":
                now = time.monotonic()
                session.viewers = {k: t for k, t in session.viewers.items() if t > now}
                session.viewers[viewer] = now + 5
                tmp = root / (".peek_" + uuid4().hex)
                with tmp.open("x") as f:
                    f.write(str(time.time() + 5))
                os.replace(tmp, root / ".peek_until")
            else:
                (root / ".peek_until").unlink(missing_ok=True)
            state = root / "live_state.json"
            try:
                data = clean(json.loads(state.read_text())) if not state.is_symlink() else None
            except (OSError, ValueError):
                data = None
            base = f"/api/v2/runs/{quote(rid, safe='')}/jobs/{quote(jid, safe='')}"
            jpg = root / "live_preview.jpg"
            url = (
                f"{base}/preview.jpg?t={jpg.stat().st_mtime_ns}"
                if jpg.is_file() and not jpg.is_symlink()
                else None
            )
            return {
                "status": status,
                "episode_uid": uid,
                "live_state": data,
                "events": self.events(root, after, base, session),
                "preview_url": url,
            }

    def image(self, rid, jid, name=None):
        root, _, _ = self.locate(rid, jid)
        headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
        if name and root:
            return FileResponse(safe_asset_path(root, "llm_frames/" + name), headers=headers)
        if (
            not root
            or not (root / "live_preview.jpg").is_file()
            or (root / "live_preview.jpg").is_symlink()
        ):
            return Response(status_code=204, headers=headers)
        return FileResponse(root / "live_preview.jpg", media_type="image/jpeg", headers=headers)

    def release(self):
        """Release every outstanding lease during application shutdown."""
        with self.lock:
            for root, session in self.sessions.items():
                with session.lock:
                    (root / ".peek_until").unlink(missing_ok=True)
            self.sessions.clear()
