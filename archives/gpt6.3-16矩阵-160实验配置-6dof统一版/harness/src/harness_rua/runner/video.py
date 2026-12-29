"""One writer per episode. Only the simulator thread supplies pixels and geometry."""

import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from harness_rua.llm.redaction import redact


class MultiCameraVideoRecorder:
    header_height = 40

    def __init__(
        self,
        path,
        camera_ids,
        width=512,
        height=512,
        fps=20,
        frame_manifest_path=None,
        wall_clock_start=None,
        *,
        encode=True,
        identity=None,
    ):
        if width % 2 or height % 2 or fps <= 0 or not camera_ids:
            raise ValueError("Expected even dimensions, positive FPS and at least one camera")
        self.path = Path(path).resolve()
        self.root = self.path.parent
        self.root.mkdir(parents=True, exist_ok=True)
        self.camera_ids = tuple(camera_ids)
        self.width, self.height, self.fps = width, height, float(fps)
        self.frame_manifest_path = Path(
            frame_manifest_path or self.path.with_suffix(".frames.jsonl")
        )
        self.state_id, self.active_tool, self.waiting = "INIT", "", ""
        self.phase = "thinking"
        self.identity = redact(identity) if identity else None
        self.stats = dict(
            llm_calls=0,
            tool_calls=0,
            recovery_triggers=0,
            latest_thought=None,
            latest_harness_action="reset",
        )
        self.marks = []
        self.frame_count = self.holds = 0
        self.started = wall_clock_start
        self.first_sim_time = self.last_sim_time = self.last_step = None
        self.last_preview = self.next_check = 0
        self.subscribed = False
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.thread = None
        self.error = None
        self.closed = False
        self.canvas = np.empty((height + self.header_height, width * len(camera_ids), 3), np.uint8)
        self.encode = encode
        if not encode:
            return
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("Continuous MP4 recording requires ffmpeg with libx264")
        self.process = subprocess.Popen(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                f"{self.canvas.shape[1]}x{self.canvas.shape[0]}",
                "-framerate",
                str(fps),
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-preset",
                "fast",
                "-crf",
                "18",
                "-profile:v",
                "main",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
        )
        self.manifest = self.frame_manifest_path.open("w", encoding="utf8")

    @property
    def status_banner(self):
        if self.state_id == "HARNESS_ONLY":
            return "Harness: PASS | Benchmark: FAIL"
        if self.state_id == "BENCHMARK_ONLY":
            return "Harness: FAIL | Benchmark: PASS"
        if self.state_id in ("SUCCESS", "FAILED"):
            return self.state_id
        activity = f"Waiting for model ({self.waiting})..." if self.waiting else self.active_tool
        return " | ".join(filter(None, (self.state_id, activity or self.phase)))

    def _draw(self, now):
        bar = self.canvas[: self.header_height]
        bar[:] = (25, 28, 32)
        label = (
            f"wall {now - self.started:.1f}s | sim {self.last_sim_time:.2f}s | {self.status_banner}"
        )
        cv2.putText(
            bar, label, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 220, 240), 1, cv2.LINE_AA
        )
        for i, cid in enumerate(self.camera_ids):
            cv2.putText(
                bar,
                cid,
                (self.width * i + 8, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (245, 245, 245),
                1,
                cv2.LINE_AA,
            )

    def _write(self, now, kind, count=1):
        if not self.encode or count <= 0:
            return
        self._draw(now)
        pixels = memoryview(self.canvas).cast("B")
        info = dict(
            simulation_time=self.last_sim_time,
            sim_time_s=self.last_sim_time,
            wall_clock_elapsed_s=now - self.started,
            state_id=self.state_id,
            active_tool=self.active_tool,
            status_banner=self.status_banner,
            phase=self.phase,
            frame_kind=kind,
            cameras=self.camera_ids,
            visual_marks=self.marks,
        )
        for _ in range(count):
            self.process.stdin.write(pixels)
            self.manifest.write(
                json.dumps(dict(info, frame_index=self.frame_count), ensure_ascii=False) + "\n"
            )
            self.frame_count += 1
        self.manifest.flush()

    def _tick(self, now, flush=False):
        if self.error:
            raise self.error
        if self.closed or self.last_step is None:
            return
        elapsed = now - self.last_step
        if elapsed >= 0.15:
            self.phase = "thinking"
            due = int(elapsed * self.fps) - self.holds
            if due > 0 and (flush or not self.holds or due >= self.fps * 0.2):
                self._write(now, "thinking_hold", due)
                self.holds += due

    def clock(self):
        with self.lock:
            now = time.monotonic()
            if not self.error:
                self._tick(now, True)
            return dict(
                wall_clock_elapsed_s=now - self.started if self.started is not None else 0,
                video_frame_idx=max(0, self.frame_count - 1) if self.encode else -1,
            )

    def _heartbeat(self):
        try:
            while not self.stop.wait(0.05):
                with self.lock:
                    now = time.monotonic()
                    self._tick(now)
                    if self.identity and now >= self.next_check:
                        self.next_check = now + 0.1
                        try:
                            self.subscribed = (
                                float((self.root / ".peek_until").read_text()) > time.time()
                            )
                        except (ValueError, OSError):
                            self.subscribed = False
                        if self.subscribed and now - self.last_preview >= 0.25:
                            self._preview(now)
        except Exception as exc:
            self.error = exc

    def _preview(self, now):
        self._draw(now)
        state = dict(
            **self.identity,
            **self.stats,
            wall_clock_s=now - self.started,
            sim_time_s=self.last_sim_time,
            video_frame_idx=self.frame_count - 1,
            state_id=self.state_id,
            phase=self.phase,
            active_tool=self.active_tool,
            active_visual_marks=self.marks,
            camera_ids=list(self.camera_ids),
            camera_width=self.width,
            camera_height=self.height,
            header_height=self.header_height,
            status_banner=self.status_banner,
        )
        ok, jpg = cv2.imencode(".jpg", self.canvas[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 78])
        if not ok:
            raise RuntimeError("Preview encoding failed")
        for name, payload in [
            ("live_preview.jpg", jpg.tobytes()),
            ("live_state.json", json.dumps(redact(state), ensure_ascii=False).encode()),
        ]:
            path = self.root / name
            tmp = self.root / (name + ".tmp")
            tmp.write_bytes(payload)
            os.replace(tmp, path)
        self.last_preview = time.monotonic()

    def checkpoint(self, name):
        with self.lock:
            self._draw(time.monotonic())
            folder = self.root / "checkpoints"
            folder.mkdir(exist_ok=True)
            if not cv2.imwrite(str(folder / name), self.canvas[:, :, ::-1]):
                raise RuntimeError("Checkpoint encoding failed")

    def capture(self, views, simulation_time, allow_static=False, *, marks=None):
        with self.lock:
            if self.closed:
                raise RuntimeError("Recorder is closed")
            if tuple(views) != self.camera_ids:
                raise ValueError("Every recorded frame must contain every configured camera")
            first = self.last_step is None
            if not first:
                delta = simulation_time - self.last_control_time
                if not (
                    np.isclose(delta, 1 / self.fps, atol=1e-6)
                    or ((allow_static or not self.encode) and delta >= -1e-6)
                ):
                    raise ValueError("Recording skipped or duplicated a simulator control step")
            now = time.monotonic()
            self._tick(now, True)
            if not first and simulation_time < self.last_sim_time - 1e-6:
                raise ValueError("Non-monotonic simulation timestamp")
            if first:
                self.first_sim_time = simulation_time
                if self.started is None:
                    self.started = now
            for i, rgb in enumerate(views.values()):
                if rgb.shape != (self.height, self.width, 3) or rgb.dtype != np.uint8:
                    raise ValueError("Camera frame does not match recording dimensions")
                self.canvas[self.header_height :, i * self.width : (i + 1) * self.width] = rgb
            if marks is not None:
                self.marks = marks
            if first or not allow_static:
                self.last_control_time = simulation_time
            self.last_sim_time = simulation_time
            self.phase = "thinking" if first else "motion"
            self.holds = 0
            self._write(now, "control_step" if not allow_static else "snapshot")
            self.last_step = time.monotonic()
            if first:
                if self.identity:
                    self._preview(now)
                    self.checkpoint("000_INIT_RESET.png")
                self.thread = threading.Thread(
                    target=self._heartbeat, daemon=True, name="episode-heartbeat"
                )
                self.thread.start()

    @property
    def metadata(self):
        return dict(
            path=str(self.path),
            mode="every_control_step",
            codec="h264",
            pixel_format="yuv420p",
            cameras=list(self.camera_ids),
            camera_width=self.width,
            camera_height=self.height,
            header_height=self.header_height,
            width=self.canvas.shape[1],
            height=self.canvas.shape[0],
            fps=self.fps,
            frames=self.frame_count,
            start_simulation_time=self.first_sim_time,
            end_simulation_time=self.last_sim_time,
            duration_s=self.frame_count / self.fps,
            frame_manifest=str(self.frame_manifest_path),
        )

    def close(self, final_state=None):
        if self.closed:
            return
        self.stop.set()
        if self.thread:
            self.thread.join()
        try:
            now = time.monotonic()
            self._tick(now, True)
            if final_state and self.last_step is not None:
                self.state_id, self.active_tool, self.waiting = final_state, "", ""
                self.phase = "thinking"
                self.checkpoint(f"999_END_{final_state}.png")
                self._write(now, "terminal_hold", max(1, round(self.fps * 0.5)))
            if self.encode:
                self.process.stdin.close()
                code = self.process.wait(timeout=30)
                if code or not self.frame_count:
                    raise RuntimeError(f"ffmpeg recording failed ({code})")
                self.path.with_suffix(".video.json").write_text(
                    json.dumps(redact(self.metadata), indent=2) + "\n"
                )
        finally:
            self.closed = True
            if self.encode:
                self.manifest.close()
                if self.process.poll() is None:
                    self.process.kill()
                    self.process.wait(timeout=5)
                if not self.process.stdin.closed:
                    self.process.stdin.close()
