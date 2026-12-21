"""V2 replay/live single-port bridge. No gate wait executes on the asyncio loop."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from threading import RLock

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response

from . import endpoints
from .episode_repo import EpisodeRepository
from .harness_locator import locate
from .ipc_live_target import Attach, IpcHarnessLiveTarget
from .job_manager import JobManager
from .live_session import LiveSession
from .protocol import (
    CameraFramePacket,
    ControlCommand,
    EpisodeBundleDetail,
    EpisodeListItem,
    LiveSessionSnapshot,
    ManualToolInvokeRequest,
    WorkbenchManifest,
)
from .provider_hub import ProviderHub
from .range_stream import video_response
from .step_gate import GateConflict
from .target_base import BaseDebugTarget, TargetGuardError


def create_app(
    runs_dirs: list[Path] | None = None,
    *,
    repository: EpisodeRepository | None = None,
    live_target: BaseDebugTarget | None = None,
    enable_live_demo: bool = False,
    frontend_dist: Path | None = None,
    harness_dir=None,
    harness_python=None,
    output_root=None,
    local=True,
    background_scan=False,
) -> FastAPI:
    harness = locate(harness_dir, harness_python, output_root)
    if runs_dirs is None and harness:
        runs_dirs = [harness.root / "outputs"]
    if (
        harness
        and harness.output.is_dir()
        and harness.output != harness.root / "outputs"
    ):
        runs_dirs = [*(runs_dirs or []), harness.output]
    repo = (
        repository
        if repository is not None
        else EpisodeRepository(runs_dirs or [], defer=background_scan)
    )
    if live_target is not None and enable_live_demo:
        raise ValueError("Choose either a supplied live target or the demo")
    if enable_live_demo:
        from .demo_target import DemoPickPlaceTarget

        live_target = DemoPickPlaceTarget()
    session = LiveSession(live_target) if live_target is not None else None

    hub = ProviderHub(harness)
    manager = JobManager(hub, repo)
    switching = RLock()

    @asynccontextmanager
    async def lifespan(app):
        if background_scan and repository is None:
            from threading import Thread

            Thread(target=repo.rescan, daemon=True).start()
        if session:
            await run_in_threadpool(session.start)
        try:
            yield
        finally:
            app.state.peek.release()
            await run_in_threadpool(manager.close)
            if session:
                await run_in_threadpool(session.close)

    app = FastAPI(title="HarnessRUA Workbench Bridge", version="2.0", lifespan=lifespan)
    app.state.repository = repo
    app.state.manager = manager
    endpoints.install(app, hub, manager, local)
    app.state.live_session = session

    @app.exception_handler(GateConflict)
    async def gate_conflict(request: Request, exc: GateConflict):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    def live():
        if session is None:
            raise HTTPException(404, "No live target is attached")
        return session

    def location(uid):
        try:
            return repo.location(uid)
        except KeyError:
            raise HTTPException(404, "Episode not found") from None

    @app.get("/api/v2/mode")
    def mode():
        return {
            "has_replay": True,
            "has_harness_runner": bool(harness),
            "harness_dir": str(harness.root) if harness else None,
            "harness_python": harness.python if harness else None,
            "output_root": str(harness.output) if harness else None,
            "live_target_kind": "harness_ipc"
            if isinstance(session, IpcHarnessLiveTarget)
            else "demo"
            if session
            else "none",
            "live_env": getattr(session, "env", None),
            "has_live_target": session is not None,
            "runs_dir": str(repo.runs_dirs[0]) if repo.runs_dirs else "",
            "runs_dirs": [str(path) for path in repo.runs_dirs],
        }

    @app.get("/api/v2/episodes", response_model=list[EpisodeListItem])
    def episodes(
        benchmark: str | None = None,
        model: str | None = None,
        llm_backend: str | None = None,
        status: str | None = None,
    ):
        return repo.list_episodes(
            benchmark=benchmark, model=model, llm_backend=llm_backend, status=status
        )

    @app.post("/api/v2/episodes/rescan", response_model=list[EpisodeListItem])
    def rescan():
        return repo.rescan()

    @app.get("/api/v2/episodes/{episode_uid}", response_model=EpisodeBundleDetail)
    def detail(episode_uid: str):
        location(episode_uid)
        try:
            return repo.get_episode(episode_uid)
        except (OSError, ValueError, TypeError):
            raise HTTPException(
                422, "Episode artifacts are invalid or unavailable; see server log"
            ) from None

    @app.api_route("/api/v2/episodes/{episode_uid}/video", methods=["GET", "HEAD"])
    def video(episode_uid: str, request: Request):
        path = location(episode_uid).video
        if path is None:
            raise HTTPException(404, "Video not found")
        return video_response(
            path, request.headers.get("range"), head=request.method == "HEAD"
        )

    @app.get("/api/v2/episodes/{episode_uid}/assets/{rel_path:path}")
    def asset(episode_uid: str, rel_path: str):
        location(episode_uid)
        path = repo.asset_path(episode_uid, rel_path)
        return FileResponse(path, headers={"X-Content-Type-Options": "nosniff"})

    @app.post("/api/v2/live/detach")
    def detach():
        nonlocal session
        with switching:
            if session:
                session.close()
            session = app.state.live_session = None
            return mode()

    @app.post("/api/v2/live/attach")
    def attach(req: Attach):
        nonlocal session
        with switching:
            if req.mode == "demo":
                from .demo_target import DemoPickPlaceTarget

                new = LiveSession(DemoPickPlaceTarget())
                new.start()
            else:
                new = IpcHarnessLiveTarget(req, hub, repo)
            if session:
                session.close()
            session = app.state.live_session = new
            return mode()

    @app.get("/api/v2/live/manifest", response_model=WorkbenchManifest)
    def live_manifest():
        return live().target.get_manifest()

    @app.get("/api/v2/live/state", response_model=LiveSessionSnapshot)
    def live_state():
        return live().snapshot()

    @app.get("/api/v2/live/cameras/{camera_id}/frame", response_model=CameraFramePacket)
    def camera_frame(camera_id: str):
        try:
            return live().target.get_camera_frame(camera_id)
        except KeyError:
            raise HTTPException(404, "Camera not found") from None

    @app.post("/api/v2/live/control", response_model=LiveSessionSnapshot)
    def control(command: ControlCommand):
        return live().control(command.command)

    @app.post("/api/v2/live/tools/invoke")
    def invoke(request: ManualToolInvokeRequest):
        try:
            return live().invoke(
                request.name, request.arguments, request.bypass_state_guard
            )
        except TargetGuardError as exc:
            raise HTTPException(403, str(exc)) from None
        except KeyError:
            raise HTTPException(404, "Tool or camera not found") from None
        except ValidationError as exc:
            raise HTTPException(422, exc.errors(include_context=False)) from None

    @app.websocket("/ws/v2/live")
    async def live_websocket(websocket: WebSocket):
        if not endpoints.trusted(websocket):
            return await websocket.close(code=1008)
        await websocket.accept()
        if session is None:
            await websocket.close(code=1008, reason="No live target is attached")
            return

        try:
            target = session
            while target is session:
                snapshot = await run_in_threadpool(target.snapshot)
                await websocket.send_json(snapshot.model_dump(mode="json"))
                try:
                    # Receive disconnects without an orphan background sender.
                    await asyncio.wait_for(websocket.receive_text(), timeout=0.1)
                except TimeoutError:
                    pass
        except (WebSocketDisconnect, asyncio.CancelledError, GateConflict):
            return

    candidates = (
        [Path(frontend_dist)]
        if frontend_dist is not None
        else [
            Path.cwd() / "frontend/dist",
            Path(__file__).resolve().parents[3] / "frontend/dist",
        ]
    )
    dist = next(
        (path.resolve() for path in candidates if (path / "index.html").is_file()), None
    )
    if dist:

        @app.get("/{path:path}", include_in_schema=False)
        def frontend(path: str):
            # SPA fallback must never swallow API/WS 404s or expose symlink targets.
            if path.split("/", 1)[0] in {"api", "ws"}:
                raise HTTPException(404, "Not found")
            relative = Path(path)
            resolved = (dist / relative).resolve()
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or "\\" in path
                or not resolved.is_relative_to(dist)
            ):
                raise HTTPException(404, "Not found")
            if resolved.is_file():
                return FileResponse(
                    resolved, headers={"X-Content-Type-Options": "nosniff"}
                )
            if relative.suffix:
                raise HTTPException(404, "Not found")
            return FileResponse(dist / "index.html")

    else:

        @app.get("/", response_class=HTMLResponse, include_in_schema=False)
        def service_home():
            live_link = (
                '<a href="/api/v2/live/state">实时目标状态</a>' if session else ""
            )
            return HTMLResponse(
                """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>HarnessRUA Workbench · 服务入口</title>
<link rel="icon" href="data:,">
<style>
body{margin:0;background:#111827;color:#e5e7eb;font:16px/1.7 system-ui,sans-serif}
main{max-width:680px;margin:12vh auto;padding:32px}
h1{font-size:30px;line-height:1.3}p{color:#b9c5d5}
nav{display:flex;gap:12px;flex-wrap:wrap;margin:28px 0}
a{color:#8ce4e0;border:1px solid #374151;border-radius:8px;padding:10px 16px;text-decoration:none}
a:hover{background:#1f2937}.status{color:#86efac}
</style></head><body><main>
<p class="status">后端服务已就绪</p><h1>HarnessRUA Workbench</h1>
<p>可通过以下入口检查任务和调用接口。</p>
<nav><a href="/docs">交互式 API 文档</a><a href="/api/v2/episodes">回放任务列表</a>
<a href="/api/v2/mode">服务能力</a>"""
                + live_link
                + """</nav>
<p>未找到前端资源。请在仓库根目录执行 ./scripts/start_workbench.sh --rebuild。
手动启动时请传入 --frontend-dist workbench/frontend/dist。</p>
</main></body></html>"""
            )

        @app.get("/favicon.ico", include_in_schema=False)
        def empty_favicon():
            return Response(status_code=204)

    return app
