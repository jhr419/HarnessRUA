"""Loopback-only state/tool debugger. The HTTP threads never touch the simulator."""

import base64
import json
import queue
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from harness_rua.llm.redaction import redact


class EndSession(BaseException):
    pass


class Session:
    def __init__(self):
        self.commands = queue.Queue()
        self.mode = "paused"
        self.interrupt = threading.Event()
        self.pending = None
        self.terminal = False
        self.engine = None
        self.reset_request = None

    def attach(self, engine, bundle):
        self.engine = engine
        self.bundle = bundle
        engine.live = self
        engine.dispatcher.live = self
        self.terminal = False
        self.mode = "paused"
        self.interrupt.clear()
        self.stage = "state"
        self.manifest = dict(
            bundle.manifest,
            states=[{"state_id": "AGENT"}],
            exceptions=[],
            tools_schema=engine.schemas(),
            bundle_path=str(bundle.root),
        )
        if self.reset_request:
            self.reset_request.put((200, self.status()))
            self.reset_request = None
        else:
            print(
                "HARNESS_RUA_LIVE_IPC_READY "
                + json.dumps(
                    dict(
                        host="127.0.0.1",
                        port=self.port,
                        episode_uid=bundle.manifest["episode_uid"],
                        bundle_path=str(bundle.root),
                    )
                ),
                file=self.output,
                flush=True,
            )

    def status(self):
        return dict(
            gate_state=self.mode,
            state_id=self.engine.dispatcher.state_id if not self.terminal else self.engine.state_id,
            breakpoint=self.stage,
            episode_uid=self.bundle.manifest["episode_uid"],
            step_index=self.engine.step_index,
            allowed_tools=self.engine.dispatcher.allowed_tools,
            terminal=self.terminal,
        )

    def camera(self, camera):
        import cv2

        if camera not in self.manifest["cameras"]:
            raise ValueError("unknown camera")
        frame = self.engine.adapter.get_camera_frame(camera)
        ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            raise ValueError("JPEG failed")
        depth = (
            np.clip(np.nan_to_num(frame.depth_m, nan=0, posinf=0, neginf=0) * 1000, 0, 65535)
            .round()
            .astype("<u2")
        )
        boxes = []
        for event in reversed(self.engine.logger.timeline):
            marks = event.get("result", {}).get("data", {}).get("visual_marks", [])
            boxes.extend(
                dict(bbox=m["bbox_1000"], event_index=event["event_index"])
                for m in marks
                if m.get("camera_id") == camera and m.get("bbox_1000")
            )
            if boxes:
                break
            call = event.get("call", {})
            if (
                event["type"] == "ToolEvent"
                and call.get("name") == "perc_detect_target"
                and call["arguments"].get("camera_id") == camera
            ):
                box = event["result"].get("data", {}).get("bbox")
                if box:
                    boxes.append(dict(bbox=box, event_index=event["event_index"]))
                break
        return dict(
            camera_id=camera,
            width=depth.shape[1],
            height=depth.shape[0],
            timestamp=frame.timestamp,
            rgb_jpeg_base64=base64.b64encode(jpeg).decode(),
            depth_mm_zlib_base64=base64.b64encode(zlib.compress(depth.tobytes())).decode(),
            depth_dtype="<u2",
            K=frame.K.tolist(),
            cam_to_world=frame.cam_to_world.tolist(),
            overlays=boxes,
        )

    def invoke(self, body):
        if self.mode != "paused" or self.terminal or self.interrupt.is_set():
            raise ValueError("pause an active episode before invoking tools")
        d = self.engine.dispatcher
        from harness_rua.core.catalog import REGISTERED

        name = body["name"]
        if name not in d.allowed_tools:
            raise ValueError("Tool unavailable")
        args = (
            REGISTERED[name][1]
            .model_validate(body.get("arguments", {}))
            .model_dump(exclude_none=True)
        )
        return d.call(name, args, origin="harness")

    def request(self, path, body, reply):
        if path == "manifest":
            return self.manifest
        if path == "snapshot":
            return dict(
                **self.status(),
                world_state=self.engine.world.model_dump(mode="json"),
                recent_events=self.engine.logger.events[-12:],
            )
        if path.startswith("camera/"):
            return self.camera(path[7:])
        if path == "invoke":
            return self.invoke(body)
        action = body.get("action") if path == "control" else path
        if self.pending:
            if action not in ("pause", "estop", "reset", "shutdown"):
                raise ValueError("step in progress")
            self.pending.put((409, dict(error="step interrupted")))
            self.pending = None
        if action in ("reset", "shutdown"):
            if action == "reset":
                self.reset_request = reply
            else:
                reply.put((200, dict(ok=True, gate_state="shutdown")))
            raise EndSession()
        if action == "estop":
            self.mode = "estop"
        elif action == "clear_estop":
            self.interrupt.clear()
            self.mode = "finished" if self.terminal else "paused"
        elif self.mode == "estop" or self.terminal:
            raise ValueError("clear estop or reset the episode")
        elif action in ("run", "pause", "step_state", "step_tool"):
            self.mode = "paused" if action == "pause" else action
        else:
            raise ValueError("unsupported command")
        return self.status()

    def gate(self, stage):
        self.stage = stage
        if stage == "finished":
            self.terminal = True
            self.mode = "finished"
        if self.interrupt.is_set():
            self.mode = "estop"
        if (stage == "state" and self.mode == "step_state") or (
            stage == "tool" and self.mode == "step_tool"
        ):
            self.mode = "paused"
        if self.pending and self.mode in ("finished", "paused", "estop"):
            self.pending.put((200, self.status()))
            self.pending = None
        while True:
            waiting = self.mode in ("paused", "estop", "finished")
            start = time.monotonic()
            try:
                path, body, reply = self.commands.get(block=waiting)
            except queue.Empty:
                return
            if waiting:
                elapsed = time.monotonic() - start
                self.engine.deadline += elapsed
                if getattr(self.engine.llm, "deadline_monotonic", None) is not None:
                    self.engine.llm.deadline_monotonic += elapsed
            try:
                result = self.request(path, body, reply)
                if path == "control" and body.get("action") in ("step_state", "step_tool"):
                    self.pending = reply
                    return
                reply.put((200, result))
            except Exception as exc:
                reply.put((400, dict(error=str(exc))))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_json(self, status, obj):
        data = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.handle_request(False)

    def do_POST(self):
        self.handle_request(True)

    def handle_request(self, post):
        if self.headers.get("Host", "").split(":")[0] not in (
            "127.0.0.1",
            "localhost",
        ) or self.headers.get("Origin"):
            return self.send_json(403, {"error": "local clients only"})
        path = self.path.strip("/")
        if (
            post
            and path not in ("control", "invoke", "shutdown")
            or not post
            and path not in ("manifest", "snapshot")
            and not path.startswith("camera/")
        ):
            return self.send_json(404, {"error": "unknown endpoint"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 <= size <= 65536:
                raise ValueError()
            body = json.loads(self.rfile.read(size)) if size else {}
            if not isinstance(body, dict):
                raise ValueError()
        except ValueError:
            return self.send_json(400, {"error": "invalid JSON"})
        s = self.server.session
        if path == "shutdown" or (
            path == "control" and body.get("action") in ("estop", "reset", "shutdown")
        ):
            s.interrupt.set()
        reply = queue.Queue()
        s.commands.put((path, body, reply))
        code, obj = reply.get()
        self.send_json(code, obj if path.startswith("camera/") else redact(obj))


def serve(job, address, output):
    from .episode_runner import _run_single_episode
    from .system_api import configure_libero

    if job["env"] == "libero":
        configure_libero()
    port = address.removeprefix("127.0.0.1:")
    if not port.isdigit() or int(port) > 65535:
        raise ValueError("Expected loopback port")
    session = Session()
    session.output = output
    job["output_dir"] = str(Path(job["output_dir"]).resolve())
    with ThreadingHTTPServer(("127.0.0.1", int(port)), Handler) as server:
        server.session = session
        session.port = server.server_port
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            while True:
                try:
                    result = _run_single_episode(job, live=session)
                    if result.get("error"):
                        print(redact(result["error"]), file=output, flush=True)
                        return 1
                    break
                except EndSession:
                    if not session.reset_request:
                        break
        finally:
            server.shutdown()
            thread.join()
    return 0
