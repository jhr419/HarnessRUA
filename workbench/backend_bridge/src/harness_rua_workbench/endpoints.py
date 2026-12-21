"""Model configuration and batch endpoints. Long operations run off the ASGI loop."""

from urllib.parse import urlsplit

from fastapi import Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from starlette.responses import JSONResponse

from .diagnostic_pack import PackRequest
from .job_manager import LaunchRunRequest


def trusted(request):
    origin = request.headers.get("origin")
    return not origin or urlsplit(origin).netloc == request.headers.get("host")


def install(app, hub, manager, local):
    @app.middleware("http")
    async def local_origin(request: Request, call_next):
        if request.url.path.startswith("/api/") and (
            not trusted(request)
            or (
                local
                and request.url.hostname not in ("localhost", "127.0.0.1", "::1", "testserver")
            )
        ):
            return JSONResponse({"detail": "不接受跨站调用"}, status_code=403)
        return await call_next(request)

    @app.exception_handler(RequestValidationError)
    async def validation(request, exc):
        return JSONResponse({"detail": "请求参数无效，请检查字段与取值范围"}, status_code=422)

    @app.get("/api/v2/providers/status")
    def status(refresh: bool = False):
        return hub.status(refresh)

    @app.post("/api/v2/providers/profiles")
    def create(data: dict):
        return hub.change("create", data=data)

    @app.put("/api/v2/providers/profiles/{profile_id}")
    def update(profile_id: str, data: dict):
        return hub.change("update", profile_id, data)

    @app.delete("/api/v2/providers/profiles/{profile_id}")
    def delete(profile_id: str):
        return hub.change("delete", profile_id)

    @app.post("/api/v2/providers/active")
    def activate(data: dict):
        return hub.change("activate", data.get("profile_id"))

    @app.post("/api/v2/providers/test")
    def test(data: dict):
        return hub.test(data)

    @app.post("/api/v2/providers/cli-login-assist")
    def login(data: dict, request: Request):
        return hub.login(
            data,
            local and request.client and request.client.host in ("127.0.0.1", "::1"),
        )

    @app.get("/api/v2/catalog/tasks")
    def catalog():
        return manager.catalog()

    @app.get("/api/v2/runs")
    def runs():
        return manager.all()

    @app.post("/api/v2/runs")
    def launch(req: LaunchRunRequest):
        return manager.launch(req)

    @app.get("/api/v2/runs/{run_id}")
    def run(run_id: str):
        return manager.get(run_id)

    @app.post("/api/v2/runs/{run_id}/cancel")
    def cancel(run_id: str):
        return manager.cancel(run_id)

    @app.websocket("/ws/v2/runs")
    async def monitor(websocket: WebSocket):
        if not trusted(websocket):
            return await websocket.close(code=1008)
        try:
            await manager.subscribe(websocket)
        except WebSocketDisconnect:
            return

    from .diagnostic_pack import pack_response
    from .peek import Peek

    peek = Peek(manager)
    app.state.peek = peek
    base = "/api/v2/runs/{run_id}/jobs/{job_id}"

    @app.post(base + "/peek")
    def watch(run_id: str, job_id: str, after_event_idx: int = -1, viewer: str = ""):
        return peek.read(run_id, job_id, after_event_idx, viewer)

    @app.delete(base + "/peek")
    def unwatch(run_id: str, job_id: str, viewer: str = ""):
        return peek.drop(run_id, job_id, viewer)

    @app.get(base + "/preview.jpg")
    def preview(run_id: str, job_id: str):
        return peek.image(run_id, job_id)

    @app.get(base + "/images/{name}")
    def peek_image(run_id: str, job_id: str, name: str):
        return peek.image(run_id, job_id, name)

    @app.post("/api/v2/episodes/export-pack")
    def export(data: PackRequest):
        return pack_response(manager.repo, hub, data.episode_uids, data.include_video)

    @app.get("/api/v2/episodes/{episode_uid}/export-pack")
    def export_one(episode_uid: str, include_video: bool = True):
        return pack_response(manager.repo, hub, [episode_uid], include_video)
