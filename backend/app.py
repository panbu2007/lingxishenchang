import asyncio
from collections import deque
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Annotated

import httpx
from fastapi import FastAPI, Form, Query, Response, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError

from . import schemas as s
from .config import DATA_DIR, ROOT, Settings
from .core.state_machine import StateMachine
from .hardware.serial_bridge import SerialBridge
from .library_scanner import LibraryScanner
from .memory.hippocampus import Hippocampus
from .netease.client import NeteaseClient, Unavailable
from .netease.routes import router as netease_routes
from .voice.asr_tts import transcribe

WS_DISCONNECT_ERRORS = (WebSocketDisconnect, RuntimeError, asyncio.CancelledError)


class Hub:
    """One writer per socket. Slow or closed subscribers cannot hold up the instrument."""
    def __init__(self):
        self.clients: set[asyncio.Queue] = set()
        self.logs: deque[str] = deque(maxlen=32)
        self.last_feed_reset: str | None = None

    def broadcast(self, message: s.ServerMessage) -> None:
        wire = message.model_dump_json(by_alias=True)
        if isinstance(message, s.BrainLog):
            if message.payload.feed_reset_id is not None:
                self.logs.clear()
                self.last_feed_reset = wire
            else:
                self.logs.append(wire)
        for queue in self.clients.copy():
            if queue.full():
                self.clients.remove(queue)
                while not queue.empty():
                    queue.get_nowait()
                queue.put_nowait(None)
            else:
                queue.put_nowait(wire)

    async def send(self, ws: WebSocket, queue: asyncio.Queue):
        with suppress(*WS_DISCONNECT_ERRORS):
            while (wire := await queue.get()) is not None:
                await ws.send_text(wire)
            await ws.close(code=1013, reason="reconnect for current snapshot")


def create_app(settings: Settings | None = None, *, library_dir: Path = ROOT / "audio_library",
               memory_path: Path = DATA_DIR / "hippocampus.json", hardware: bool = True,
               http_transport: httpx.AsyncBaseTransport | None = None,
               netease_client: NeteaseClient | None = None,
               cdn_transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    settings = settings or Settings.load()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        hub = Hub()
        netease = netease_client or NeteaseClient(settings, memory_path.parent)
        library = LibraryScanner(library_dir, netease.catalog, removed_path=memory_path.parent / "removed_tracks.json")
        memory = Hippocampus(DATA_DIR / "innate_priors.json", memory_path, settings.DEFAULT_TRANSITION_MODE)
        machine = StateMachine(settings, library, memory, hub.broadcast, http_transport, netease)
        netease.on_update = machine.refresh_library
        netease.on_synced = machine.refresh_custom_pools
        app.state.netease = netease
        app.state.netease_cdn = httpx.AsyncClient(follow_redirects=True, trust_env=False, transport=cdn_transport,
                                                  timeout=httpx.Timeout(connect=5.0, read=60.0, write=15.0, pool=10.0))
        bridge = SerialBridge(settings.ESP32_SERIAL_PORT, settings.ESP32_BAUDRATE)
        app.state.machine, app.state.hub = machine, hub
        machine.log("FAST_BRAIN", "状态总线就绪 · 等待 ESP32 心跳")
        machine.log("SLOW_BRAIN", f"海马体载入 {len(memory.state.synapses)} 条突触")
        machine.log("FAST_BRAIN", f"曲库扫描完成 · {len(library.library.profiles)} 个声场簇")

        async def clock():
            while True:
                await asyncio.sleep(0.12)
                machine.tick()

        # A slow cloud reply must not queue up sensor or track events on the same socket.
        app.state.utterances = asyncio.Queue()

        async def slow_brain():
            while True:
                args = await app.state.utterances.get()
                await machine.route_utterance(*args)

        tasks = [asyncio.create_task(clock()), asyncio.create_task(slow_brain())]
        netease.schedule_sync()
        if hardware:
            tasks.append(asyncio.create_task(bridge.run(
                machine.on_serial, machine.disconnected, machine.oled_output,
                on_warning=lambda message: machine.log("FAST_BRAIN", message))))
        try:
            yield
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await netease.close()
            await app.state.netease_cdn.aclose()
            await machine.vision.close()
            await machine.voice.close()

    app = FastAPI(title="SynapBox", version="0.1.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
                       allow_methods=["GET", "HEAD", "POST"], allow_headers=["*"])
    app.mount("/audio", StaticFiles(directory=library_dir), name="audio")
    app.include_router(netease_routes)

    @app.exception_handler(Unavailable)
    async def netease_unavailable(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=503, headers={"Cache-Control": "no-store"})

    @app.get("/api/health")
    async def health():
        return {"status": "ok", "service": "SynapBox", "serial_connected": app.state.machine.state.serial_connected}

    @app.get("/api/state", response_model=s.SystemStateSnapshot)
    async def state():
        return app.state.machine.current_snapshot()

    @app.get("/api/camera/stream")
    async def camera_stream():
        vision = app.state.machine.vision
        headers = {"Cache-Control": "no-store", "X-Accel-Buffering": "no"}
        if not vision.live:
            return Response(status_code=204, headers=headers)
        return StreamingResponse(vision.mjpeg(vision.camera.generation),
                                 media_type="multipart/x-mixed-replace; boundary=frame", headers=headers)

    @app.post("/api/voice/transcribe")
    async def voice_input(
        file: UploadFile,
        min_db: Annotated[float | None, Form(ge=-90, le=0)] = None,
        pair_gesture: Annotated[bool, Form()] = True,
    ):
        machine = app.state.machine
        if not settings.asr_enabled():
            return {"status": "browser_fallback", "reason": "no_api_key", "text": "", "route": None}
        pairing = machine.vision.capture() if pair_gesture else None
        activity, revision = machine.state.activity, machine.prior_revision
        player_revision, scene_revision = machine.player_input_revision, machine.demo_scene_revision
        try:
            text = await transcribe(settings, file, http_transport, min_db=min_db)
        except (httpx.HTTPError, httpx.InvalidURL, TimeoutError, ValueError, TypeError, KeyError, IndexError):
            machine.log("SLOW_BRAIN", "语音转写暂不可用 · 切换浏览器识别或文本输入")
            return {"status": "browser_fallback", "reason": "asr_unavailable", "text": "", "route": None}
        if not text:
            return {"status": "no_speech", "reason": "empty_transcript", "text": "", "route": None}
        route = await machine.route_utterance(text, activity, pairing, revision, player_revision, scene_revision)
        return {"status": "ok", "text": text, "route": route}

    @app.get("/api/voice/tts")
    async def voice_output(text: Annotated[str, Query(min_length=1, max_length=15, pattern=r"\S")]):
        audio = await app.state.machine.voice.synthesize(text.strip())
        if not audio:
            return Response(status_code=204, headers={"X-Audio-Fallback": "chime", "Cache-Control": "no-store"})
        return Response(content=audio, media_type="audio/mpeg", headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/api/library", response_model=s.AudioLibrary)
    async def library():
        return app.state.machine.library.library

    @app.post("/api/library/rescan", response_model=s.AudioLibrary)
    async def rescan():
        machine = app.state.machine
        library = machine.refresh_library()
        app.state.netease.schedule_sync()
        machine.log("FAST_BRAIN", "已重新扫描本地曲库")
        return library

    @app.post("/api/library/remove", response_model=s.AudioLibrary)
    async def remove_library_track(payload: s.RemoveTrackPayload):
        machine = app.state.machine
        machine.remove_track(payload.track_url)
        machine.snapshot()
        return machine.library.library

    @app.post("/api/library/restore", response_model=s.AudioLibrary)
    async def restore_library_tracks(payload: s.RestoreTracksPayload = s.RestoreTracksPayload()):
        machine = app.state.machine
        machine.restore_tracks(payload.track_url)
        machine.snapshot()
        return machine.library.library

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        try:
            await ws.accept()
        except WS_DISCONNECT_ERRORS:
            return
        hub, machine = app.state.hub, app.state.machine
        queue = asyncio.Queue(maxsize=96)
        # Register and seed synchronously so no live transition can slip past the handshake.
        hub.clients.add(queue)
        queue.put_nowait(s.SnapshotMessage(payload=machine.current_snapshot()).model_dump_json(by_alias=True))
        if hub.last_feed_reset is not None:
            queue.put_nowait(hub.last_feed_reset)
        for item in hub.logs:
            queue.put_nowait(item)

        async def receive():
            while True:
                try:
                    raw = await ws.receive_text()
                except WS_DISCONNECT_ERRORS:
                    return
                try:
                    message = s.client_adapter.validate_json(raw)
                except ValidationError as exc:
                    error = exc.errors(include_input=False, include_url=False)[0]
                    machine.log("FAST_BRAIN", f"消息校验失败 · {error['loc']} {error['type']}")
                    continue
                if isinstance(message, s.UserUtterance) and (machine.router.remote_enabled or app.state.netease.enabled):
                    pairing = machine.vision.capture() if message.payload.pair_gesture else None
                    app.state.utterances.put_nowait((message.payload.text.strip(), machine.state.activity,
                                                     pairing, machine.prior_revision,
                                                     machine.player_input_revision, machine.demo_scene_revision))
                else:
                    await machine.handle(message)

        tasks = [asyncio.create_task(hub.send(ws, queue)), asyncio.create_task(receive())]
        # The ASGI transport can cancel the endpoint during either wait or cleanup.
        with suppress(asyncio.CancelledError):
            try:
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
            finally:
                hub.clients.discard(queue)
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

    return app


app = create_app()
