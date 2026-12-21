"""Episode-local evidence collection. No simulator access from background threads."""

import os
import re
import sys
import threading
from contextlib import contextmanager, redirect_stderr

from harness_rua.llm.redaction import redact


@contextmanager
def worker_stderr(root):
    """Capture Python and native stderr inside this isolated episode process."""
    read, write = os.pipe()
    saved = os.dup(2)

    def drain():
        with (
            os.fdopen(read, "r", errors="replace") as source,
            (root / "worker_stderr.log").open("w") as target,
        ):
            for line in source:
                target.write(redact(line))
                target.flush()

    thread = threading.Thread(target=drain, daemon=True)
    thread.start()
    try:
        sys.stderr.flush()
        os.dup2(write, 2)
        with os.fdopen(write, "w", buffering=1) as stream, redirect_stderr(stream):
            yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        thread.join(timeout=3)


def prune_video(bundle, media, policy, summary):
    if (
        policy != "failures_or_recovery"
        or not summary.get("objective_success")
        or not summary.get("harness_done")
        or summary.get("false_positive")
        or summary.get("recovery_triggers") != 0
        or summary.get("infra_crash")
        or summary.get("budget_exhausted")
        or any(k.endswith("error") for k in summary)
    ):
        return
    (bundle.root / "video.mp4").unlink(missing_ok=True)
    (bundle.root / "video.video.json").unlink(missing_ok=True)
    link = media / "continuous.mp4"
    if link.is_symlink() and link.resolve() == bundle.root / "video.mp4":
        link.unlink()
    summary.pop("video", None)
    summary["video_pruned_by_policy"] = True
    bundle.manifest.update(video=None, video_pruned_by_policy=True)


class Evidence:
    def __init__(self, video, adapter, origin, initial):
        self.video = video
        self.adapter = adapter
        self.origin = origin
        self.visual = None
        self.releases = 0
        video.capture({cid: frame.rgb for cid, frame in initial.items()}, 0.0)
        adapter.before_open = self.before_open
        adapter.want_frame = lambda: video.encode or video.subscribed
        adapter.set_frame_observer(self.control, video.width, video.height)

    def control(self, views, sim):
        marks = self.visual.project() if self.visual else []
        self.video.capture(views, sim - self.origin, marks=marks)

    def refresh(self):
        v = self.video
        sim = self.adapter.get_arm_state().tcp_pose_world.timestamp - self.origin
        if sim > v.last_sim_time + 1e-6:
            v.capture(
                {c: self.adapter.get_camera_frame(c).rgb for c in v.camera_ids},
                sim,
                allow_static=True,
            )

    def before_open(self):
        self.refresh()
        self.releases += 1
        self.video.checkpoint(f"release_{self.releases:03}_{self.video.state_id}.png")

    def event(self, data, engine):
        v = self.video
        kind = data["type"]
        if v.closed:
            return
        marks = self.visual.update(data)
        with v.lock:
            v.marks = marks
            v.state_id = data.get("state_id") or v.state_id
            v.stats.update(
                llm_calls=engine.llm.calls,
                tool_calls=engine.dispatcher.total_calls,
                recovery_triggers=engine.recovery_triggers,
            )
            if kind == "ToolCallEvent":
                v.active_tool = data["call"]["name"]
                v.stats["latest_harness_action"] = f"{v.state_id} · {v.active_tool}"
            elif kind == "ToolEvent":
                result = data["result"]
                v.stats["latest_harness_action"] = (
                    f"{data['call']['name']} · {result.get('error') or 'OK'}"
                )
                v.active_tool = ""
            elif kind == "StateEnterEvent":
                v.stats["latest_harness_action"] = v.state_id
                v.active_tool = ""
            elif kind == "LLMThinkingEvent":
                v.waiting = (
                    data["purpose"]
                    if data["stage"] in ("request_started", "reasoning_delta")
                    else ""
                )
                v.stats["latest_thought"] = {
                    k: data[k] for k in ("stage", "text", "purpose", "call_seq")
                }
            elif kind == "DecisionEvent":
                v.stats["latest_harness_action"] = f"{data['purpose']} · {data['action']}"
        if kind == "ExceptionEscalationEvent" or (kind == "ToolEvent" and not data["result"]["ok"]):
            code = (
                data.get("result", {}).get("error") or data.get("reason", "UNKNOWN").split(":")[0]
            )
            code = re.sub("[^a-zA-Z0-9_-]", "_", code)[:64]
            self.refresh()
            v.checkpoint(f"err_E{data['event_index']}_{v.state_id}_{code}.png")
