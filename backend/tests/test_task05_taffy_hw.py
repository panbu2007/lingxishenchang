import asyncio
import json
import runpy
import sys
import time
from queue import Queue
from types import SimpleNamespace
from typing import get_args

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import schemas as s
from backend.app import create_app
from backend.brain.llm_router import Intent, LlmRouter, RouteDecision
from backend.config import DATA_DIR, ROOT, Settings
from backend.core import focus_timer, state_machine
from backend.core.state_machine import StateMachine
from backend.hardware import serial_bridge
from backend.hardware.serial_bridge import SerialBridge
from backend.library_scanner import LibraryScanner
from backend.memory.hippocampus import Hippocampus
from backend.perception import scene_gate
from backend.perception.controller import Accompaniment
from backend.perception.fast_vision import VisionSample
from backend.perception.gesture_reflex import HeldGesture
from backend.perception.scene_gate import RemoteVision, SceneResult
from firmware_esp32 import taffy_catalog as catalog


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(state_machine, "monotonic", lambda: now[0])
    monkeypatch.setattr(focus_timer, "monotonic", lambda: now[0])
    return now


@pytest.fixture
def machine(tmp_path, clock):
    settings = Settings()
    memory = Hippocampus(DATA_DIR / "innate_priors.json", tmp_path / "memory.json", settings.DEFAULT_TRANSITION_MODE)
    return StateMachine(settings, LibraryScanner(ROOT / "audio_library"), memory, lambda msg: None)


@pytest.mark.parametrize("face", [entry[0] for entry in catalog.EXPRESSIONS])
def test_each_manual_preview_expires_on_both_transports(machine, clock, face):
    assert machine.state.oled_state.taffy == "standby"
    messages = []
    machine.emit = messages.append
    machine.play(False)
    oled = machine.state.oled_state
    title = oled.title
    oled.spectrum = [3, 18, 29, 43, 69, 87]
    msg = s.client_adapter.validate_python({"type": "MOCK_INJECT", "payload": {"taffy": face}})
    asyncio.run(machine.handle(msg))
    revision = machine.oled_revision
    assert messages[-1].payload.oled_state.taffy == oled.taffy == face

    clock[0] += 2.399
    machine.tick()
    assert machine.current_snapshot().oled_state == machine.oled_output()[1]
    assert machine.oled_output()[1].taffy_elapsed_ms == pytest.approx(2399, abs=1)
    assert oled.taffy == face
    clock[0] += 0.002
    machine.tick()
    expected_revision = revision if face == "standby" else revision + 1
    assert machine.state.oled_revision == expected_revision
    assert machine.oled_output()[1].taffy == messages[-1].payload.oled_state.taffy == "standby"
    assert oled.title == title and oled.spectrum == [3, 18, 29, 43, 69, 87]
    machine.tick()
    assert machine.oled_revision == expected_revision


def test_event_highlights_and_paused_companion_face(machine, clock):
    face = machine.state.oled_state
    assert face.taffy == "standby"
    def say(words):
        return asyncio.run(machine.utterance(words))

    machine.gaze(True)
    assert face.taffy == "surprise"
    machine.gaze(False)
    assert face.taffy == "surprise"
    say("以后看书给我放邓紫棋")
    assert face.taffy == "love"
    machine.inject(s.MockPayload(gesture="record"))
    assert face.taffy == "ok"
    for words in ("现在临时放首晴天", "人声太吵换成纯器乐", "恢复播放"):
        say(words)
        assert face.taffy == "smile"
    say("放刚才那首")
    assert face.taffy == "wink"
    say("专注 15 秒后提醒我休息")
    assert face.taffy == "salute"
    clock[0] += 15
    machine.tick()
    assert face.taffy == "smile"
    say("今天上海天气怎么样")
    assert face.taffy == "dizzy"
    for companion in (False, True):
        machine.inject(s.MockPayload(taffy_companion_mode=companion))
        say("暂停")
        assert not machine.state.playing and not face.playing and not face.privacy_lock
        assert (face.oled_cue, face.taffy) == ("SHUSH_LOCK", "shush")
        clock[0] += 2.399
        machine.tick()
        assert face.taffy == "shush"
        clock[0] += 0.002
        machine.tick()
        assert face.taffy == "standby"
    say("恢复播放")
    assert face.playing and not face.privacy_lock and face.taffy == "smile"


@pytest.mark.parametrize(("words", "action"), [("下一首", "NEXT_TRACK"), ("暂停", "PAUSE_MUTE")])
@pytest.mark.parametrize("companion", [False, True])
def test_accompanying_gesture_displays_ok_and_learned_label(machine, clock, words, action, companion):
    machine.inject(s.MockPayload(taffy_companion_mode=companion))
    machine.play(True)
    machine.state.camera_active = True
    pose = HeldGesture(np.ones(66) / np.sqrt(66), np.ones(4), (0.2, 0.3), None)
    pairing = Accompaniment(machine.vision.training_revision, pose)
    asyncio.run(machine.route_utterance(words, machine.state.activity, pairing))
    item, = machine.state.reflexes
    oled = machine.state.oled_state
    assert item.action == action and machine.state.playing == (action == "NEXT_TRACK")
    assert (oled.oled_cue, oled.taffy, oled.toast) == ("SYNAPSE_WINK", "ok", item.label)
    assert machine.vision.live and not oled.privacy_lock
    clock[0] += 2.401
    machine.tick()
    wire = machine.oled_output()[1]
    assert (wire.taffy, wire.toast) == (machine.companion_face(), item.label)
    assert wire.taffy != "none"
    clock[0] += 1
    machine.tick()
    assert oled.toast == "" and oled.taffy == machine.companion_face()


@pytest.mark.parametrize(("elapsed", "face", "weight"), [(14.999, "pout", 0.53), (15, "smile", 0.65)])
def test_skip_feedback_highlights_only_a_penalized_edge(machine, clock, elapsed, face, weight):
    machine.play(True)
    clock[0] += elapsed
    machine.tick()
    asyncio.run(machine.handle(s.TrackEvent(payload=s.TrackEventPayload(event="TRACK_SKIPPED", elapsed_s=elapsed))))
    assert machine.state.oled_state.taffy == face
    assert machine.memory.preferred_edge(machine.state.activity, machine.state.light_level).weight == weight


def test_companion_context_and_repeated_preview(machine, clock):
    oled = machine.state.oled_state
    machine.inject(s.MockPayload(taffy_companion_mode=True))
    assert oled.taffy == "standby"
    machine.play(True)
    clock[0] += 2.5
    machine.tick()
    assert oled.taffy == "wink"
    machine.confirm(s.Activity.GAMING)
    assert oled.taffy == "smile"
    machine.inject(s.MockPayload(light_level="DARK"))
    assert oled.taffy == "shy"
    machine.inject(s.MockPayload(light_level="BRIGHT", taffy="cry"))
    clock[0] += 1.5
    machine.inject(s.MockPayload(taffy="cry"))
    assert machine.oled_output()[1].taffy_elapsed_ms == 0
    machine.inject(s.MockPayload(taffy_companion_mode=False))
    clock[0] += 1
    machine.tick()
    assert oled.taffy == "cry"
    clock[0] += 1.5
    machine.tick()
    assert oled.taffy == "smile"
    machine.inject(s.MockPayload(taffy_companion_mode=True))
    asyncio.run(machine.utterance("以后打游戏时放钢琴"))
    clock[0] += 3
    machine.tick()
    assert oled.taffy == "love"
    machine.inject(s.MockPayload(taffy_companion_mode=False))
    assert oled.taffy == "smile"


def test_song_selection_pause_resume_and_queue_keep_the_current_song_mood(machine, clock):
    sad = s.Track(title="林俊杰 - 江南 (Live)", url="/audio/a.mp3")
    happy = s.Track(title="OneRepublic - Counting Stars", url="/audio/b.mp3")
    pop = next(p for p in machine.library.library.profiles if p.id == "upbeat_pop")
    pop.tracks = [sad, happy]
    for track, face in ((sad, "cry"), (happy, "smile"), (sad, "cry")):
        machine.play_track(s.PlayTrackPayload(profile=pop.id, track_url=track.url))
        oled = machine.oled_output()[1]
        assert (oled.playing, oled.taffy, oled.title) == (True, face, track.title)
        clock[0] += 4
        machine.tick()
        assert machine.current_snapshot().oled_state.taffy == face
    machine.select(pop.id, happy, queue=True)
    assert machine.oled_output()[1].taffy == "cry"
    machine.play(False)
    machine.play(True)
    assert (machine.oled_output()[1].taffy, machine.oled_output()[1].title) == ("cry", sad.title)
    machine.select(pop.id, happy)
    assert (machine.oled_output()[1].taffy, machine.oled_output()[1].title) == ("smile", happy.title)


def test_light_attention_without_ultrasound_preserves_gaze_and_switches_sound(machine, monkeypatch):
    asyncio.run(machine.utterance("以后看书给我放邓紫棋"))
    machine.play(True)
    machine.gaze(True)
    requests = []
    monkeypatch.setattr(machine.vision, "request_scene", requests.append)
    packet = s.Esp32Telemetry(event="ATTENTION_SPIKE", lux=120, light_level="DARK", vol=70, tap_action="none")
    machine.on_serial(packet, "COM11")
    assert packet.presence is None and packet.dist_cm is None and requests == ["ESP32 注意力"]
    assert machine.state.playing and machine.state.gaze_active and machine.state.current_profile == "folk_acoustic"
    assert machine.state.oled_state.taffy == "surprise"


def port(name, vid=None, pid=None, description=""):
    return SimpleNamespace(device=name, vid=vid, pid=pid, description=description)


def test_auto_skips_bluetooth_and_prioritizes_physical_usb(monkeypatch):
    ports = [port("COM3", description="蓝牙链接上的标准串行"), port("COM4", description="Bluetooth SPP"),
             port("COM8"), port("COM2", 0x1234, 9), port("COM7", 0x10C4, 0xEA60),
             port("COM11", 6790, 0x55D3, "USB-Enhanced-SERIAL CH343")]
    monkeypatch.setattr(serial_bridge.list_ports, "comports", lambda: ports)
    assert SerialBridge("AUTO", 115200).candidates() == ["COM11", "COM7", "COM2"]
    assert SerialBridge("COM3", 115200).candidates() == ["COM3"]


def test_input_state_serial_websocket_and_downlink(tmp_path, monkeypatch, clock):
    packet = {"event": "INPUT_STATE", "presence": None, "dist_cm": None, "lux": 500, "light_level": "BRIGHT",
              "vol": 70, "tap_action": "none", "raw_adc": 2048, "encoder_count": -2,
              "encoder_pressed": True, "touch_active": True}
    line = json.dumps(packet).encode() + b"\n"
    chunks = [b"MicroPython\r\n" + line[:13], line[13:]]
    written = Queue()

    class Port:
        in_waiting = 8192
        def read(self, size):
            return chunks.pop(0) if chunks else b""
        def write(self, data):
            assert data.endswith(b"\n") and len(data.splitlines()) == 1
            written.put(json.loads(data))
            return len(data)
        def close(self):
            pass

    def open_port(self, name):
        assert name == "COM11"
        return Port()

    def wait_wire(face, elapsed_ms=None):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            frame = written.get(timeout=2)
            if frame["taffy"] == face and (elapsed_ms is None or frame["taffy_elapsed_ms"] == elapsed_ms):
                return frame
        pytest.fail(f"missing serial expression {face}")

    monkeypatch.setattr(serial_bridge.list_ports, "comports", lambda: [port("COM3"), port("COM11", 6790, 0x55D3)])
    monkeypatch.setattr(SerialBridge, "_open", open_port)
    with TestClient(create_app(Settings(), memory_path=tmp_path / "memory.json")) as client:
        with client.websocket_connect("/ws") as ws:
            wait_wire("standby")
            state = client.get("/api/state").json()
            assert state["esp32"] == packet and state["serial_port"] == "COM11"
            ws.send_json({"type": "MOCK_INJECT", "payload": {"taffy": "cry"}})
            wait_wire("cry", 0)
            clock[0] += 1.25
            with client.websocket_connect("/ws") as late:
                assert late.receive_json()["payload"]["oled_state"]["taffy_elapsed_ms"] == 1250
            wait_wire("cry", 1250)
            clock[0] += 1.2
            assert wait_wire("standby")["title"] == state["oled_state"]["title"]
            while True:
                msg = ws.receive_json()
                if msg["type"] == "STATE_SNAPSHOT" and msg["payload"]["oled_revision"] >= 2:
                    assert msg["payload"]["oled_state"]["taffy"] == "standby"
                    break
            ws.send_json({"type": "MOCK_INJECT", "payload": {"oled_cue": "SHUSH_LOCK"}})
            paused = wait_wire("shush", 0)
            assert paused["privacy_lock"] is False and paused["oled_cue"] == "SHUSH_LOCK"


@pytest.mark.parametrize("kind", ["scene", "intent", "gesture"])
def test_gateway_fences_and_single_format_retry(kind):
    objects = {"scene": {"activity": "RELAX", "confidence": 0.85},
               "intent": {"intent": "PLAYBACK_CONTROL", "action": "RESUME", "reply_tts": '收到 } "{"'},
               "gesture": {"label": "挥手"}}
    calls = []
    def provider(request):
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            return httpx.Response(400, json={"error": "response_format unsupported"})
        content = "说明 {举例}\n```json\n" + json.dumps(objects[kind]) + "\n```\n结束"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    settings = Settings(LLM_API_KEY="test", VLM_MODEL="qwen3-vl-plus")
    transport = httpx.MockTransport(provider)
    if kind == "intent":
        result = asyncio.run(LlmRouter(settings, transport).route("请处理"))
        assert result.intent == Intent.PLAYBACK_CONTROL and result.reply_tts == objects[kind]["reply_tts"]
    else:
        result = asyncio.run(RemoteVision(settings, transport).infer(b"test-jpeg", naming=kind == "gesture"))
        assert result.model_dump(mode="json") == objects[kind]
    first, second = calls
    assert first.pop("response_format") == {"type": "json_object"} and second == first
    if kind == "scene":
        prompt = first["messages"][0]["content"][0]["text"]
        assert first["model"] == "qwen3-vl-plus" and all(term in prompt for term in ("主座位", "路人", "EMPTY"))
        assert '主位置有人但没有上述明确动作或道具事件时，必须输出 "NONE"，严禁输出 "EMPTY"' in prompt


@pytest.mark.parametrize(("status", "expected_calls"), [(400, 2), (401, 1), (503, 1)])
def test_gateway_errors_stop_retrying(status, expected_calls):
    calls = []
    def provider(request):
        calls.append(request)
        return httpx.Response(status)
    router = LlmRouter(Settings(LLM_API_KEY="test"), httpx.MockTransport(provider))
    assert asyncio.run(router.route("今天上海天气怎么样")).intent == Intent.OUT_OF_SCOPE
    assert len(calls) == expected_calls


@pytest.mark.parametrize("activity", ["EMPTY", "NONE"])
def test_low_confidence_keeps_existing_candidate_and_dwell(machine, monkeypatch, activity):
    machine.candidate(s.Activity.CODING, from_camera=True)
    since = machine.gate.since
    vision = machine.vision
    machine.state.camera_active = True
    results = iter([SceneResult(activity=activity, confidence=0.649), SceneResult(activity="EMPTY", confidence=0.65)])
    async def infer(frame):
        return next(results)
    monkeypatch.setattr(vision.remote, "infer", infer)
    async def classify():
        vision.scene_job = asyncio.create_task(vision._classify(b"frame", vision.camera.generation, "手动"))
        await vision.scene_job
    asyncio.run(classify())
    assert machine.state.candidate_activity == "CODING" and machine.gate.since == since
    assert machine.state.vlm_status == "low_confidence"
    asyncio.run(classify())
    assert machine.state.candidate_activity == "EMPTY" and machine.state.vlm_status == "ready"


def scene_sample(*, face_width=None, hand=False):
    frame = np.zeros((60, 100, 3), np.uint8)
    face = None
    if face_width is not None:
        face = np.tile([50., 30., 0.], (468, 1))
        face[[234, 454], 0] = [50 - face_width / 2, 50 + face_width / 2]
    return VisionSample(time=0, seq=1, frame=frame, face=face, hand=np.zeros((21, 3)) if hand else None,
                        gaze_active=False, frontal=False, yaw=None, pitch=None, pose=None, preview=None)


@pytest.fixture
def capture_scene(machine, clock, monkeypatch):
    monkeypatch.setattr(scene_gate, "monotonic", lambda: clock[0])
    vision = machine.vision
    machine.state.camera_active = True

    def capture(activity, confidence, sample, *, latest=None):
        def provider(request):
            if latest is not None:
                vision.latest = latest  # A newer frame arrived while this request was in flight.
            content = json.dumps({"activity": activity, "confidence": confidence})
            return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

        vision.remote = RemoteVision(Settings(LLM_API_KEY="test"), httpx.MockTransport(provider))
        vision.latest = sample

        async def run():
            await machine.handle(s.SceneCapture())
            await vision.scene_job

        asyncio.run(run())
    return capture


@pytest.mark.parametrize("from_camera", [True, False], ids=["camera-candidate", "manual-candidate"])
def test_daily_none_holds_activity_and_only_clears_camera_candidate(machine, clock, capture_scene, from_camera):
    asyncio.run(machine.handle(s.client_adapter.validate_python({"type": "MODE_SWITCH", "payload": {"mode": "PROD_MODE"}})))
    machine.confirm(s.Activity.GAMING)
    machine.candidate(s.Activity.CODING, from_camera=from_camera)
    since = machine.gate.since
    clock[0] += 1
    capture_scene("NONE", 0.91, scene_sample())
    assert machine.state.activity == "GAMING" and machine.state.vlm_status == "holding"
    if from_camera:
        assert machine.state.candidate_activity is None and machine.state.candidate_progress == 0
    else:
        assert machine.state.candidate_activity == "CODING" and machine.gate.since == since


@pytest.mark.parametrize(("captured", "latest", "port"), [
    ({"face_width": 8}, {}, None), ({}, {"hand": True}, None), ({}, {}, "COM-test"),
], ids=["face-at-8-percent-at-capture", "hand-at-reply", "connected-presence"])
def test_local_presence_vetoes_empty_through_dwell(machine, clock, capture_scene, captured, latest, port):
    machine.telemetry(machine.mock_telemetry.model_copy(update={"presence": True}), port)
    machine.candidate(s.Activity.EMPTY, from_camera=True)
    capture_scene("EMPTY", 0.95, scene_sample(**captured), latest=scene_sample(**latest))
    assert machine.state.vlm_status == "holding" and machine.state.candidate_activity is None
    clock[0] += machine.state.dwell_seconds
    machine.tick()
    assert machine.state.activity == "STUDY"


@pytest.mark.parametrize(("face_width", "port", "presence"), [
    (None, None, True), (7.9, None, True), (None, "COM-test", False), (7.9, "COM-test", None),
], ids=["empty-frame", "background-face", "sensor-absent", "sensor-unknown"])
def test_empty_without_local_presence_confirms_after_dwell(machine, clock, capture_scene, face_width, port, presence):
    machine.telemetry(machine.mock_telemetry.model_copy(update={"presence": presence}), port)
    capture_scene("EMPTY", 0.92, scene_sample(face_width=face_width))
    assert machine.state.activity == "STUDY" and machine.state.candidate_activity == "EMPTY"
    assert machine.state.vlm_status == "ready"
    clock[0] += machine.state.dwell_seconds
    machine.tick()
    assert machine.state.activity == "EMPTY"


@pytest.mark.parametrize("observation", ["NONE", "EMPTY"])
def test_return_without_an_event_recovers_last_active_after_dwell(machine, clock, capture_scene, observation):
    machine.confirm(s.Activity.GAMING)
    capture_scene("EMPTY", 0.92, scene_sample())
    clock[0] += machine.state.dwell_seconds
    machine.tick()
    assert machine.state.activity == "EMPTY"
    clock[0] += scene_gate.COOLDOWN_SECONDS[machine.state.mode]
    capture_scene(observation, 0.91, scene_sample(face_width=20))
    assert machine.state.activity == "EMPTY" and machine.state.candidate_activity == "GAMING"
    assert machine.gate.from_camera and machine.state.vlm_status == "ready"
    clock[0] += machine.state.dwell_seconds
    machine.tick()
    assert machine.state.activity == "GAMING" and machine.state.candidate_activity is None


def test_focus_and_reset_update_return_activity(machine):
    assert machine.last_active_activity == s.Activity.STUDY
    for activity in (s.Activity.CODING, s.Activity.EMPTY):
        machine.focus(RouteDecision(intent=Intent.FOCUS_TIMER, action="START", seconds=60, context_activity=activity))
    assert machine.state.activity == "EMPTY" and machine.last_active_activity == s.Activity.CODING
    asyncio.run(machine.handle(s.ResetPriors()))
    assert machine.last_active_activity == s.Activity.STUDY


def test_board_phase_and_bytes_at_every_frame_boundary(monkeypatch):
    assert {name for name, *_ in catalog.EXPRESSIONS} == set(get_args(s.TaffyExpression)) - {"none"}
    assert {"ok", "salute", "shush", "wave", "thumbs_up"} <= set(get_args(s.Animation))
    framebuf = SimpleNamespace(MONO_VLSB=0, FrameBuffer=lambda buf, w, h, mode: buf)
    now = [0]
    monkeypatch.setattr(time, "ticks_ms", lambda: now[0], raising=False)
    monkeypatch.setattr(time, "ticks_diff", lambda end, start: end - start, raising=False)
    monkeypatch.setitem(sys.modules, "framebuf", framebuf)
    monkeypatch.setitem(sys.modules, "taffy_catalog", catalog)
    firmware = ROOT / "firmware_esp32"
    player = runpy.run_path(str(firmware / "taffy_face.py"))["TaffyFace"]
    path = firmware / "taffy_frames.bin"
    packed = path.read_bytes()
    assert len(packed) == catalog.frame_count() * catalog.FRAME_BYTES
    face = player(path)
    assert face.name == "standby"
    screen = SimpleNamespace(blit=lambda buf, x, y: displayed.append(bytes(buf)))
    try:
        for name, _, count, _, _ in catalog.EXPRESSIONS:
            face.set(name)
            holds = catalog.FRAME_TIMES[name]
            elapsed = 3 * sum(holds)
            for i, hold in enumerate(holds):
                displayed = []
                face.sync(elapsed)
                assert face.blit(screen) and face.frame == i
                offset = (catalog.start_of(name) + i) * 1024
                assert displayed[0] == packed[offset:offset + 1024]
                now[0] += hold - 1
                assert face.blit(screen) and face.frame == i
                now[0] += 1
                assert face.blit(screen) and face.frame == (i + 1) % count
                elapsed += hold
    finally:
        face._fh.close()


def test_standby_keeps_the_neck_connected_as_the_upper_body_rises():
    count = len(catalog.FRAME_TIMES["standby"])
    with (ROOT / "firmware_esp32" / "taffy_frames.bin").open("rb") as source:
        source.seek(catalog.start_of("standby") * catalog.FRAME_BYTES)
        packed = source.read(count * catalog.FRAME_BYTES)
    pages = np.frombuffer(packed, dtype=np.uint8).reshape(count, catalog.HEIGHT // 8, 1, catalog.WIDTH)
    frames = np.unpackbits(pages, axis=2, bitorder="little").reshape(count, catalog.HEIGHT, catalog.WIDTH)
    rest = frames[0]

    # The narrowest part between jaw and collar must still read as a neck at 1×.
    neck = rest[49:54, 61:70]
    assert np.all((neck[:-1] & neck[1:]).sum(axis=1) >= 3)
    crowns = frames.any(axis=2).argmax(axis=1)
    assert crowns.max() - crowns.min() == 2
    for frame, dy in zip(frames, crowns - crowns[0]):
        np.testing.assert_array_equal(frame[4 + dy:58 + dy], rest[4:58])  # face, neck, shoulders and chest
        np.testing.assert_array_equal(frame[61:], rest[61:])  # hem


def test_oled_composer_defaults_to_standby_without_roboeyes(monkeypatch):
    class SimFB:
        def __init__(self, buf, w, h, mode):
            self.buffer, self.width, self.height, self.mode = buf, w, h, mode

        def _get(self, x, y):
            if not (0 <= x < self.width and 0 <= y < self.height):
                return 0
            if self.mode == 0:  # MONO_VLSB
                return 1 if (self.buffer[(y >> 3) * self.width + x] & (1 << (y & 7))) else 0
            stride = (self.width + 7) // 8  # MONO_HLSB (used by ufont glyph bitmaps)
            return 1 if (self.buffer[y * stride + (x >> 3)] & (0x80 >> (x & 7))) else 0

        def pixel(self, x, y, c=None):
            if c is None:
                return self._get(x, y)
            if 0 <= x < self.width and 0 <= y < self.height:
                idx = (y >> 3) * self.width + x
                bit = 1 << (y & 7)
                if c:
                    self.buffer[idx] |= bit
                else:
                    self.buffer[idx] &= ~bit

        def fill(self, c):
            fill_byte = 0xFF if c else 0x00
            for i in range(len(self.buffer)):
                self.buffer[i] = fill_byte

        def hline(self, x, y, w, c):
            for dx in range(w):
                self.pixel(x + dx, y, c)

        def vline(self, x, y, h, c):
            for dy in range(h):
                self.pixel(x, y + dy, c)

        def rect(self, x, y, w, h, c):
            self.hline(x, y, w, c)
            self.hline(x, y + h - 1, w, c)
            self.vline(x, y, h, c)
            self.vline(x + w - 1, y, h, c)

        def fill_rect(self, x, y, w, h, c):
            for dy in range(h):
                self.hline(x, y + dy, w, c)

        def blit(self, src, x, y, key=-1):
            for sy in range(src.height):
                for sx in range(src.width):
                    val = src._get(sx, sy)
                    if val != key:
                        self.pixel(x + sx, y + sy, val)

    firmware = ROOT / "firmware_esp32"
    monkeypatch.chdir(firmware)
    monkeypatch.syspath_prepend(str(firmware))
    monkeypatch.syspath_prepend(str(firmware / "vendor"))
    now = [0]
    monkeypatch.setattr(time, "ticks_ms", lambda: now[0], raising=False)
    monkeypatch.setattr(time, "ticks_diff", lambda end, start: end - start, raising=False)
    monkeypatch.setitem(sys.modules, "framebuf", SimpleNamespace(MONO_VLSB=0, MONO_HLSB=1, FrameBuffer=SimFB))
    monkeypatch.setitem(sys.modules, "machine", SimpleNamespace(I2C=object, SPI=object, Pin=object))
    monkeypatch.setitem(sys.modules, "ssd1309", SimpleNamespace(Display=object))
    monkeypatch.setitem(sys.modules, "roboeyes", None)  # Importing roboeyes would raise ModuleNotFoundError.
    sys.modules.pop("ufont", None)

    presented = []
    screen_fb = SimFB(bytearray(catalog.FRAME_BYTES), 128, 64, 0)
    display = SimpleNamespace(
        CONTRAST_CONTROL=0x81,
        monoFB=screen_fb,
        present=lambda: presented.append(bytes(screen_fb.buffer)),
        write_cmd=lambda cmd: None,
    )
    composer_cls = runpy.run_path(str(firmware / "oled_composer.py"))["OledComposer"]
    composer = composer_cls(display)
    try:
        packed = (firmware / "taffy_frames.bin").read_bytes()
        standby_offset = catalog.start_of("standby") * catalog.FRAME_BYTES
        standby_fb = SimFB(packed[standby_offset:standby_offset + 1024], 128, 64, 0)
        assert composer.state["taffy"] == "standby"
        assert len(presented) == 1
        # Standby keeps its native size. The right 64 pixels hold the status panel.
        for y in range(64):
            for x in range(56):
                assert screen_fb.pixel(x, y) == standby_fb.pixel(x + 35, y)
            for x in (64, 65, 126, 127):
                assert screen_fb.pixel(x, y) == 0
        assert screen_fb.pixel(67, 8) == 1 and screen_fb.pixel(69, 8) == 0 and screen_fb.pixel(71, 8) == 1
        assert sum(screen_fb.pixel(x, y) for y in range(19, 35) for x in range(66, 126)) > 40

        composer.update()
        assert len(presented) == 1  # Short static title and paused state do not re-present redundantly.

        # Playing long Chinese title scrolls smoothly and renders play icon + spectrum bars.
        composer.apply({"playing": True, "title": "邓紫棋 - 光年之外", "spectrum": [20, 60, 100, 50, 80, 40]})
        composer.update()
        assert len(presented) == 2
        assert screen_fb.pixel(67, 5) == 1 and screen_fb.pixel(70, 8) == 1 and screen_fb.pixel(70, 5) == 0
        assert screen_fb.pixel(86, 43) == 1  # 100% spectrum bar reaches y=43 (height 18).
        before_scroll = bytes(screen_fb.buffer)
        now[0] += 1400
        composer.update()
        assert len(presented) == 3 and bytes(screen_fb.buffer) != before_scroll

        # Expressions and animation frames can change without overwriting the song panel.
        panel = np.frombuffer(presented[-1], np.uint8).reshape(8, 128)[:, 64:]
        for name in ("cry", "smile"):
            for index in (0, 1):
                elapsed = sum(catalog.FRAME_TIMES[name][:index])
                composer.apply({"taffy": name, "taffy_elapsed_ms": elapsed, "toast": "切歌"})
                composer.update()
                block = np.frombuffer(presented[-1], np.uint8).reshape(8, 128)
                offset = (catalog.start_of(name) + index) * 1024
                source = np.frombuffer(packed[offset:offset + 1024], np.uint8).reshape(8, 128)
                columns = 32 + (np.arange(64) * 2 + 1) * 72 // 128
                np.testing.assert_array_equal(block[:, :64], source[:, columns])
                np.testing.assert_array_equal(block[:, 64:], panel)
        composer.apply({"playing": False, "taffy": "smile", "taffy_elapsed_ms": 0, "toast": ""})
        composer.update()
        smile_offset = catalog.start_of("smile") * catalog.FRAME_BYTES
        smile_source = np.frombuffer(packed[smile_offset:smile_offset + 1024], np.uint8).reshape(8, 128)
        paused_block = np.frombuffer(presented[-1], np.uint8).reshape(8, 128)
        columns = 32 + (np.arange(64) * 2 + 1) * 72 // 128
        assert composer.state["taffy"] == "smile"
        np.testing.assert_array_equal(paused_block[:, :64], smile_source[:, columns])
        assert screen_fb.pixel(67, 8) == 1 and screen_fb.pixel(69, 8) == 0 and screen_fb.pixel(71, 8) == 1
        assert sum(screen_fb.pixel(x, y) for y in range(19, 35) for x in range(66, 126)) > 40
        assert screen_fb.pixel(86, 43) == 1

        composer.apply({"taffy": "none"})
        composer.update()
        assert composer.state["taffy"] == "standby"
        for y in range(64):
            for x in range(56):
                assert screen_fb.pixel(x, y) == standby_fb.pixel(x + 35, y)
        assert screen_fb.pixel(86, 43) == 1
    finally:
        if composer._taffy:
            composer._taffy._fh.close()
        if composer._font and hasattr(composer._font, "font"):
            composer._font.font.close()
