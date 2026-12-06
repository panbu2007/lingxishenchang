import asyncio
import base64
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event
from types import SimpleNamespace

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import config, schemas as s
from backend.app import create_app
from backend.config import DATA_DIR, ROOT, Settings
from backend.core import state_machine
from backend.core.state_machine import StateMachine
from backend.library_scanner import LibraryScanner
from backend.memory.hippocampus import Hippocampus
from backend.perception import controller, fast_vision, scene_gate
from backend.perception.fast_vision import FastVision, GazeGate, VisionSample
from backend.perception.gesture_reflex import GestureReflex, cosine, hand_signature


def landmarks():
    face = np.tile([320., 200., 0.], (468, 1))
    face[[10, 152, 1]] = [[320, 90, 0], [320, 310, 0], [320, 218, -14]]
    face[[33, 263, 234, 454]] = [[275, 175, 0], [365, 175, 0], [245, 200, 0], [395, 200, 0]]
    face[[13, 14]] = [[320, 234, -5], [320, 238, -5]]
    hand = np.array([[0, 0, 0], [-12, -5, 1], [-23, -13, 2], [-28, -20, 3], [-24, -25, 6],
                     [-16, -40, 0], [-16, -58, 1], [-16, -72, 2], [-16, -83, 3],
                     [0, -42, 0], [0, -59, 1], [2, -53, 9], [0, -44, 8],
                     [13, -38, 0], [14, -54, 2], [16, -50, 8], [14, -40, 7],
                     [24, -30, 0], [25, -45, 3], [26, -41, 9], [24, -32, 6]], dtype=float)
    hand += (face[13] + face[14]) / 2 - hand[8]
    return face, hand


@pytest.mark.parametrize("position", ["side", "book", "absent"])
def test_face_geometry_and_asymmetric_debounce(position):
    face, _ = landmarks()
    gate = GazeGate()
    assert [gate.update(face) for _ in range(4)] == [False, False, False, True]
    assert gate.yaw == pytest.approx(0) and 0.4 < gate.pitch < 0.67
    if position == "side":
        face[1, 0] += 58
    elif position == "book":
        face[1, 1] += 52
    else:
        face = None
    assert all(gate.update(face) for _ in range(9))
    assert not gate.frontal and not gate.update(face)


def test_real_solutions_process_an_in_memory_frame():
    import mediapipe as mp
    assert mp.solutions.face_mesh.FaceMesh and mp.solutions.hands.Hands
    with fast_vision.landmark_detector() as detect:
        assert detect(np.zeros((480, 640, 3), np.uint8)) == (None, None)


def test_windows_releases_failed_dshow_before_default_backend(monkeypatch):
    attempts, releases = [], []
    class Device:
        def __init__(self, index, api):
            assert index == 2
            if api == cv2.CAP_ANY:
                assert releases == [cv2.CAP_DSHOW]
            attempts.append(api)
            self.api = api
        def isOpened(self):
            return True
        def set(self, key, value):
            return True
        def read(self):
            return (False, None) if self.api == cv2.CAP_DSHOW else (True, np.zeros((8, 8, 3), np.uint8))
        def release(self):
            releases.append(self.api)
    monkeypatch.setattr(fast_vision, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(cv2, "VideoCapture", Device)
    camera = fast_vision.open_camera(2)
    camera.release()
    assert attempts == releases == [cv2.CAP_DSHOW, cv2.CAP_ANY]


def test_missing_named_macos_camera_never_opens_an_index(monkeypatch):
    name = "UGREEN Camera 2K"
    settings = Settings(CAMERA_INDEX=1, MACOS_CAMERA_NAME=name)
    monkeypatch.setattr(config, "sys", SimpleNamespace(platform="darwin"))
    assert settings.camera_source() == name
    attempts = []

    def unplugged(device, *, format, **kwargs):
        attempts.append((device, format))
        raise OSError(5, "Device unavailable")

    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(open=unplugged, FFmpegError=OSError))
    monkeypatch.setattr(fast_vision, "open_camera", lambda *_: pytest.fail("opened a camera by index"))
    with pytest.raises(OSError, match=name):
        with fast_vision.camera_reader(settings.camera_source()):
            pytest.fail("opened an absent USB camera")
    assert attempts == [(f"{name}:none", "avfoundation")]
    assert Settings(CAMERA_INDEX=3).camera_source() == 3
    monkeypatch.setattr(config, "sys", SimpleNamespace(platform="win32"))
    assert settings.camera_source() == 1


def test_named_camera_waits_for_next_frame_on_the_same_device(monkeypatch):
    image = np.zeros((2, 2, 3), np.uint8)
    attempts = []

    def decode(*, video):
        attempts.append(video)
        if len(attempts) == 1:
            raise BlockingIOError(11, "Frame not ready")
        yield SimpleNamespace(to_ndarray=lambda *, format: image)

    @contextmanager
    def opened(name, **kwargs):
        assert name == "UGREEN Camera 2K:none"
        yield SimpleNamespace(decode=decode)

    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(open=opened, FFmpegError=OSError))
    with fast_vision.camera_reader("UGREEN Camera 2K") as read:
        ok, frame = read()
        assert ok and frame is image
    assert attempts == [0, 0]


def test_66d_signature_scale_translation_and_degenerate_points():
    face, hand = landmarks()
    pose = hand_signature(hand, face)
    shift = [150., -60., 47.]
    transformed = hand_signature(hand * 2 + shift, face * 2 + shift)
    assert pose.vector.shape == (66,) and np.linalg.norm(pose.vector) == pytest.approx(1)
    assert cosine(pose.vector, transformed.vector) > 0.999
    assert np.allclose(pose.fingers, transformed.fingers)
    assert pose.fingers.shape == (5,) and pose.fingers[1] > 0.99 and max(pose.fingers[2:]) < 0.5
    assert hand_signature(hand, None) is None
    assert hand_signature(hand * 0, face) is None
    assert hand_signature(hand, face * 0) is None


def test_ring_requires_consecutive_stable_recent_frames():
    face, hand = landmarks()
    a, b = hand_signature(hand, face), hand_signature(hand + [50, 0, 0], face)
    reflex = GestureReflex()
    for i in range(70):
        reflex.observe(a if i % 2 else b, gaze=True, now=i / 32, refs=[])
    assert len(reflex.frames) == 70 and reflex.capture(69 / 32) is None
    for i in range(70, 79):
        reflex.observe(a, gaze=True, now=i / 32, refs=[], consecutive=i != 70)
    assert reflex.capture(78 / 32) is None
    reflex.observe(a, gaze=False, now=79 / 32, refs=[])
    for i in range(80, 90):
        reflex.observe(a, gaze=True, now=i / 32, refs=[])
    reflex.observe(None, gaze=False, now=90 / 32, refs=[])
    held = reflex.capture(90 / 32)
    assert held is not None and cosine(held.vector, a.vector) > 0.999
    assert reflex.capture(80 / 32 + 4.5) is not None
    assert reflex.capture(80 / 32 + 4.51) is None  # Only nine valid frames remain.


def test_matching_checks_finger_shape_mouth_distance_identity_and_cooldown():
    face, hand = landmarks()
    pose = hand_signature(hand, face)
    reflex = GestureReflex()
    for i in range(10):
        reflex.observe(pose, gaze=True, now=i / 32, refs=[])
    item = reflex.capture(9 / 32).bind("NEXT_TRACK", "切歌")
    curled = hand.copy()
    curled[8] = curled[5] + [0, -3, 3]
    wrong = hand_signature(curled, face)
    assert cosine(pose.vector, wrong.vector) > 0.92
    far = hand_signature(hand + [0, 30, 0], face)
    assert cosine(pose.vector, far.vector) > 0.92
    now = 1.

    def match(count, signature=pose, gaze=True):
        nonlocal now
        results = []
        for _ in range(count):
            now += 1 / 32
            results.append(reflex.observe(signature, gaze=gaze, now=now, refs=[item]))
        return results

    assert not any(match(20, wrong) + match(20, far) + match(20, gaze=False))
    assert not any(match(9) + match(1, gaze=False) + match(9))
    assert match(1) == [item]
    assert not any(match(79))  # Less than 2.5s since the last action.
    assert not any(match(9)) and match(1) == [item]


class Rig:
    def __init__(self, machine, clock):
        self.machine, self.clock = machine, clock
        self.face, self.hand = landmarks()
        self.gate = GazeGate()
        self.seq = 0
        self.image = np.full((480, 640, 3), 65, np.uint8)

    def frame(self, *, hand=True, face=True):
        self.seq += 1
        self.clock[0] += 1 / 32
        f, h = self.face if face else None, self.hand if hand else None
        active = self.gate.update(f)
        sample = VisionSample(self.clock[0], self.seq, self.image, f, h, active, self.gate.frontal,
                              self.gate.yaw, self.gate.pitch, hand_signature(h, f), None)
        self.machine.vision.frame(self.machine.vision.camera.generation, sample)

    def frames(self, n, **fields):
        for _ in range(n):
            self.frame(**fields)


@pytest.fixture
def camera_clock(monkeypatch):
    clock = [100.]
    monkeypatch.setattr(controller, "perf_counter", lambda: clock[0])
    for module in (scene_gate, state_machine):
        monkeypatch.setattr(module, "monotonic", lambda: clock[0])

    def enable(camera, enabled):
        if camera.enabled != enabled:
            camera.enabled = enabled
            camera.generation += 1
    monkeypatch.setattr(FastVision, "enable", enable)
    return clock


@pytest.fixture
def rig_factory(tmp_path, camera_clock):
    def build(provider=None, mode=s.TransitionMode.DEMO_MODE):
        settings = Settings(LLM_API_KEY="test" if provider else "", LLM_API_BASE="https://vision.invalid/v1/",
                            VLM_MODEL="test-vision", LLM_MODEL="test-router")
        messages = []
        memory = Hippocampus(DATA_DIR / "innate_priors.json", tmp_path / "hippocampus.json", mode)
        machine = StateMachine(settings, LibraryScanner(ROOT / "audio_library"), memory,
                               lambda msg: messages.append(msg.model_dump(mode="json")),
                               httpx.MockTransport(provider) if provider else None)
        machine.vision.configure(True)
        return Rig(machine, camera_clock), messages
    return build


def test_spoken_pause_learns_persists_and_10_frontal_frames_fire_locally(rig_factory):
    rig, msgs = rig_factory()
    machine = rig.machine
    machine.play(True)
    rig.frames(15)
    assert machine.state.oled_state.oled_cue == "WAKE_GAZE" and machine.state.hand_stability == 1
    duck = next(m["payload"] for m in msgs if m["payload"].get("command") == "SET_DUCKING")
    assert (duck["gain"], duck["duration_s"]) == (0.2, 0.25)
    asyncio.run(machine.utterance("嘘，先别放了"))
    item, = machine.state.reflexes
    assert item.action == "PAUSE_MUTE" and item.label == "食指贴唇·嘘" and len(item.pose_vector) == 66
    persisted = s.MemoryState.model_validate_json(machine.memory.path.read_bytes())
    oled = machine.state.oled_state
    assert persisted.reflexes == [item] and (oled.taffy, oled.toast) == ("ok", item.label)
    assert any("习得成功" in m["payload"].get("message", "") for m in msgs)
    assert not machine.state.playing and not oled.privacy_lock and machine.vision.live
    rig.frames(16)  # Keeping the newly learned pose must not fire a second pause.
    assert sum(m["payload"].get("command") == "PAUSE_MUTE" for m in msgs) == 1
    rig.face[1, 1] += 55
    rig.frames(18)
    assert not machine.state.gaze_active
    assert any(m["payload"].get("command") == "SET_DUCKING" and m["payload"]["gain"] == 1 for m in msgs)
    rig.face[1, 1] -= 55
    rig.frames(4, hand=False)
    assert machine.state.gaze_active and not machine.state.playing and oled.oled_cue == "WAKE_GAZE"
    asyncio.run(machine.utterance("继续播放"))
    assert machine.state.playing
    rig.clock[0] += 3
    rig.frame()
    started = rig.clock[0]
    rig.frames(8)
    assert machine.state.playing and machine.state.reflex_match_score > 0.92
    rig.frame()
    assert rig.clock[0] - started == 9 / 32 < 0.300
    assert (oled.oled_cue, oled.taffy) == ("SHUSH_LOCK", "shush") and not machine.state.playing
    assert not oled.privacy_lock and machine.vision.live
    assert sum(m["payload"].get("command") == "PAUSE_MUTE" for m in msgs) == 2
    machine.on_serial(machine.mock_telemetry.model_copy(update={"event": "ENCODER_PRESS"}), "COM-test")
    assert machine.state.encoder_press_revision == 1 and machine.state.gaze_active
    assert oled.oled_cue == "WAKE_GAZE" and not machine.state.playing


def reply(content):
    return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(content)}}]})


def vision_image(request):
    payload = json.loads(request.content)
    assert request.url.path == "/v1/chat/completions" and request.headers["Authorization"] == "Bearer test"
    assert payload["model"] == "test-vision" and payload["response_format"] == {"type": "json_object"}
    uri = payload["messages"][0]["content"][1]["image_url"]["url"]
    prefix, data = uri.split(",", 1)
    assert prefix == "data:image/jpeg;base64"
    jpg = base64.b64decode(data, validate=True)
    assert jpg.startswith(b"\xff\xd8")
    return cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)


@pytest.mark.parametrize("mode", list(s.TransitionMode))
@pytest.mark.parametrize("activity", ["CODING", "EMPTY"])
def test_event_vision_memory_jpeg_dwell_and_next_track(rig_factory, tmp_path, monkeypatch, mode, activity):
    calls = []
    def provider(request):
        calls.append(vision_image(request))
        return reply({"activity": activity, "confidence": 0.92})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cv2, "imwrite", lambda *args: pytest.fail("image written to disk"))
    rig, messages = rig_factory(provider, mode)
    machine = rig.machine
    occupied = activity != "EMPTY"

    async def run():
        machine.play(True)
        machine.vision.request_scene("手动")  # No live frame yet.
        rig.frames(12, hand=False, face=occupied)
        assert calls == [] and machine.vision.scene_job is None
        machine.telemetry(machine.mock_telemetry.model_copy(update={"event": "ATTENTION_SPIKE"}), None)
        await machine.vision.scene_job
        assert machine.state.candidate_activity == activity
        assert calls[0].shape == (384, 512, 3) and np.all(calls[0] == 65)
        await machine.handle(s.SceneCapture())
        assert len(calls) == 1 and machine.vision.scene_job is None
        rig.clock[0] += scene_gate.DWELL_SECONDS[mode] - 0.01
        machine.tick()
        assert machine.state.activity == "STUDY"
        rig.clock[0] += 0.02
        machine.tick()
        target = "lofi_beats" if activity == "CODING" else "SILENCE"
        assert machine.state.activity == activity
        if mode == "PROD_MODE":
            assert machine.state.current_profile == "piano_calm" and machine.state.playing
            assert machine.state.next_track_profile == target
            await machine.handle(s.TrackEvent(payload=s.TrackEventPayload(event="TRACK_FINISHED")))
        assert machine.state.current_profile == target
        if activity == "CODING":
            assert any(m["payload"].get("command") == "CROSSFADE_TO" and m["payload"]["duration_s"] == 1.5
                       for m in messages)
        else:
            assert not machine.state.playing and machine.vision.live
        machine.play(False)
        rig.clock[0] += scene_gate.COOLDOWN_SECONDS[mode]
        await machine.handle(s.SceneCapture())
        machine.telemetry(machine.mock_telemetry.model_copy(update={"event": "ATTENTION_SPIKE"}), None)
        rig.frames(12, hand=occupied, face=occupied)
        await machine.vision.scene_job
        assert len(calls) == 2 and machine.state.vlm_status == "ready"
        assert machine.vision.live and not machine.state.playing and not machine.state.oled_state.privacy_lock
    asyncio.run(run())
    assert [p.name for p in tmp_path.iterdir()] == ["hippocampus.json"]


@pytest.mark.parametrize("mode,settle_frames,cooldown", [
    (s.TransitionMode.DEMO_MODE, 3, 1.0), (s.TransitionMode.PROD_MODE, 7, 15.0),
])
def test_motion_settles_once_and_all_sources_share_cooldown(rig_factory, mode, settle_frames, cooldown):
    calls = []
    def provider(request):
        calls.append(vision_image(request))
        return reply({"activity": "GAMING", "confidence": 0.9})
    rig, _ = rig_factory(provider, mode)
    m, vision = rig.machine, rig.machine.vision

    async def run():
        rig.frames(10)
        await m.handle(s.SceneCapture())
        await vision.scene_job
        first = rig.clock[0]
        rig.image = rig.image + 90
        rig.frame()
        assert m.state.candidate_activity == ("GAMING" if mode == s.TransitionMode.DEMO_MODE else None)
        rig.frames(settle_frames - 1)
        assert vision.motion.moving and not vision.pending_scene
        rig.frame()
        assert vision.pending_scene and len(calls) == 1
        rig.clock[0] = first + cooldown - 0.01
        m.tick()
        assert vision.scene_job is None
        rig.clock[0] = first + cooldown
        m.tick()
        await vision.scene_job
        assert len(calls) == 2
        rig.clock[0] += 40
        rig.frames(10)
        m.tick()
        assert vision.scene_job is None
    asyncio.run(run())


def test_desk_change_and_manual_capture_survive_busy_automatic_recognition(rig_factory):
    started, release = asyncio.Event(), asyncio.Event()
    images = []

    async def provider(request):
        images.append(vision_image(request))
        if len(images) == 1:
            started.set()
            await release.wait()
            return reply({"activity": "RELAX", "confidence": 0.9})
        return reply({"activity": "CODING", "confidence": 0.95})

    rig, messages = rig_factory(provider)
    m, vision = rig.machine, rig.machine.vision

    async def run():
        rig.frame()
        rig.image = rig.image.copy()
        rig.image[180:300, 240:400] = 205  # 6.25% of the desk, no head or wrist movement.
        rig.frames(4)
        auto = vision.scene_job
        assert auto is not None
        await asyncio.wait_for(started.wait(), 2)
        rig.image = np.full_like(rig.image, 141)
        rig.frame()
        await m.handle(s.SceneCapture())
        assert vision.motion.moving and vision.scene_job is auto and m.state.vlm_manual_status == "queued"
        rig.image = np.full_like(rig.image, 149)
        rig.frames(4)
        for _ in range(5):
            vision.request_scene("ESP32 注意力")
        release.set()
        await auto
        assert len(images) == 1 and m.state.candidate_activity == "RELAX"
        assert "RELAX 90%" in m.state.vlm_last_result and m.state.vlm_status == "ready"

        rig.clock[0] += 1
        m.tick()
        assert m.state.vlm_manual_status == "analyzing"
        await vision.scene_job
        assert np.all(images[1] == 141) and m.state.vlm_manual_status == "idle"
        assert m.state.candidate_activity == "CODING" and "手动抽帧 #2" in m.state.vlm_last_result
        rig.clock[0] += 0.5
        m.tick()
        assert m.state.activity == "CODING" and vision.scene_job is None
        rig.clock[0] += 0.5
        m.tick()
        await vision.scene_job
        assert len(images) == 3 and np.all(images[2] == 149) and not vision.pending_scene
        logs = [msg["payload"]["message"] for msg in messages if msg["type"] == "BRAIN_LOG"]
        for index in range(1, 4):
            assert sum(f"抽帧 #{index} ·" in log for log in logs) == 2

    asyncio.run(run())


def test_typing_motion_does_not_discard_completed_office_recognition(rig_factory):
    started, release = asyncio.Event(), asyncio.Event()

    async def provider(request):
        started.set()
        await release.wait()
        return reply({"activity": "CODING", "confidence": 0.95})

    rig, _ = rig_factory(provider)
    m = rig.machine

    async def run():
        rig.frame()
        rig.hand[:, 0] += 100
        rig.frame()
        assert m.vision.motion.moving
        await m.handle(s.SceneCapture())
        task = m.vision.scene_job
        assert task is not None
        await asyncio.wait_for(started.wait(), 2)
        rig.frames(3)
        rig.hand[:, 0] -= 100
        rig.frame()
        assert m.vision.scene_job is task
        release.set()
        await task
        assert m.state.candidate_activity == "CODING"
        rig.frames(3)
        rig.hand[:, 0] += 100
        rig.frame()
        rig.clock[0] += 0.5
        m.tick()
        assert m.state.activity == "CODING"

    asyncio.run(run())


@pytest.mark.parametrize("requested_profile", ["upbeat_pop", "epic_battle"])
def test_demo_gaming_then_none_confirms_once_and_replaces_song_request(rig_factory, requested_profile):
    outcomes = iter(["GAMING", "NONE", "NONE"])
    started, release = asyncio.Event(), asyncio.Event()

    async def provider(request):
        activity = next(outcomes)
        if activity == "GAMING":
            started.set()
            await release.wait()
        return reply({"activity": activity, "confidence": 0.95})

    rig, messages = rig_factory(provider)
    m, vision = rig.machine, rig.machine.vision

    async def run():
        await m.handle(s.PlayTrack(payload=s.PlayTrackPayload(profile=requested_profile)))
        m.confirm(s.Activity.STUDY)
        assert m.state.working_memory.active and m.state.current_profile == requested_profile
        request_revision = m.state.playback_revision
        rig.frame()
        vision.request_scene("ESP32 注意力")
        first = vision.scene_job
        await asyncio.wait_for(started.wait(), 2)
        rig.clock[0] += 5
        rig.image = rig.image + 80
        rig.frames(4)
        await m.handle(s.SceneCapture())
        release.set()
        await first
        assert m.state.candidate_activity == "GAMING"
        since = m.gate.since
        m.tick()
        await vision.scene_job  # A newer manual frame returns NONE during the dwell.
        assert m.state.candidate_activity == "GAMING" and m.gate.since == since
        rig.clock[0] += 0.49
        m.tick()
        assert m.state.activity == "STUDY"
        rig.clock[0] += 0.02
        m.tick()
        assert m.state.activity == "GAMING" and m.state.playing and m.state.current_profile == "epic_battle"
        assert not m.state.working_memory.active and not m.memory.state.working_memory.active
        assert not m.temporary_playback and m.state.playback_revision == request_revision + 1
        rig.clock[0] += 1
        await m.handle(s.SceneCapture())
        await vision.scene_job
        assert m.state.activity == "GAMING" and "维持 GAMING" in m.state.vlm_last_result
        assert sum(msg["payload"].get("message") == "活动稳态已确认 · GAMING" for msg in messages) == 1
        assert any(msg["payload"].get("command") == "CROSSFADE_TO" and msg["payload"]["profile"] == "epic_battle"
                   for msg in messages)

    asyncio.run(run())


@pytest.mark.parametrize("switch_camera_off", [False, True])
def test_inflight_scene_survives_pause_and_is_discarded_on_camera_off(rig_factory, switch_camera_off):
    started, released = asyncio.Event(), asyncio.Event()
    calls = []
    async def slow(request):
        calls.append(request)
        started.set()
        try:
            await released.wait()
        except asyncio.CancelledError:
            pass  # Even a transport that returns after cancellation cannot restore the old scene.
        return reply({"activity": "RELAX", "confidence": 1})
    rig, _ = rig_factory(slow)
    m = rig.machine
    async def run():
        m.play(True)
        rig.frame()
        m.vision.request_scene("ESP32 注意力")
        task = m.vision.scene_job
        await started.wait()
        m.play(False)
        assert m.vision.scene_job is task and m.vision.live
        m.vision.request_scene("手动")
        assert m.state.vlm_manual_status == "queued"
        if switch_camera_off:
            m.vision.configure(False)
            m.vision.configure(True)
            rig.frame()
            assert m.state.vlm_manual_status == "idle" and m.vision.manual_frame is None
        released.set()
        await task
        assert m.state.candidate_activity == (None if switch_camera_off else "RELAX")
        assert not m.state.playing and m.state.activity == "STUDY" and len(calls) == 1
    asyncio.run(run())


@pytest.mark.parametrize("bad", [{"activity": "SLEEP", "confidence": 1},
                                 {"activity": "CODING", "confidence": "0.92"},
                                 {"activity": "STUDY", "confidence": 1.2}, {}])
def test_bad_vision_result_does_not_change_scene(rig_factory, bad):
    rig, _ = rig_factory(lambda request: reply(bad))
    async def run():
        rig.frame()
        rig.machine.vision.request_scene("手动")
        await rig.machine.vision.scene_job
        assert rig.machine.state.vlm_status == "unavailable" and rig.machine.state.candidate_activity is None
        assert "模型回复格式异常" in rig.machine.state.vlm_last_result
    asyncio.run(run())


@pytest.mark.parametrize("action,text", [("NEXT", "切歌"), ("PAUSE", "嘘，先别放了")])
def test_capture_precedes_slow_routing_remote_name_uses_held_crop(rig_factory, action, text):
    images = []
    async def provider(request):
        if json.loads(request.content)["model"] == "test-router":
            rig.clock[0] += 5  # A cloud round trip outlasts the entire live ring.
            rig.image = rig.image + 10  # A different capture, below the scene transition threshold.
            rig.frames(12, hand=False)
            return reply({"intent": "PLAYBACK_CONTROL", "action": action})
        assert not rig.machine.state.oled_state.privacy_lock
        images.append(vision_image(request))
        return reply({"label": "举指示意"})
    rig, _ = rig_factory(provider)
    m = rig.machine
    async def run():
        m.play(True)
        rig.frames(16)
        await m.utterance(text)
        assert m.state.playing == (action == "NEXT") and m.vision.live
        assert len(m.state.reflexes) == 1 and m.vision.names
        await asyncio.gather(*m.vision.names)
        item, = m.state.reflexes
        assert item.label == "举指示意" and item.learned_from_utterance == text
        assert len(images) == 1 and max(images[0].shape[:2]) < 512 and np.all(images[0] == 65)
        assert s.MemoryState.model_validate_json(m.memory.path.read_bytes()).reflexes == [item]
        if action == "NEXT":
            before = m.state.playback_revision
            rig.frames(12)
            assert m.state.playback_revision == before
            rig.clock[0] += 3
            rig.frames(9)
            assert m.state.playback_revision == before
            rig.frame()
            assert m.state.playback_revision == before + 1 and len(images) == 1
    asyncio.run(run())


def test_audio_upload_pairs_before_asr_and_reset_invalidates_old_pair(tmp_path, camera_clock):
    calls = []
    def provider(request):
        calls.append(request.url.path)
        if request.url.path.endswith("/transcriptions"):
            camera_clock[0] += 5
            rig.frames(12, hand=False)
            return httpx.Response(200, json={"text": "嘘，先别放了"})
        if json.loads(request.content)["model"] == "test-vision":
            return reply({"label": "举指示意"})
        return reply({"intent": "PLAYBACK_CONTROL", "action": "PAUSE", "reply_tts": "已暂停"})
    settings = Settings(LLM_API_KEY="mock", VLM_MODEL="test-vision", ASR_MODEL="whisper-1")
    app = create_app(settings, memory_path=tmp_path / "memory.json", hardware=False,
                     http_transport=httpx.MockTransport(provider))
    with TestClient(app) as client:
        m = app.state.machine
        rig = Rig(m, camera_clock)
        client.portal.call(m.play, True)
        client.portal.call(m.vision.configure, True)
        client.portal.call(rig.frames, 16)
        result = client.post("/api/voice/transcribe", files={"file": ("clip.webm", b"utterance", "audio/webm")})
        assert result.json()["route"]["action"] == "PAUSE"
        client.portal.call(lambda: asyncio.gather(*m.vision.names))
        assert calls == ["/v1/audio/transcriptions", "/v1/chat/completions", "/v1/chat/completions"]
        item, = m.state.reflexes
        assert (item.action, item.label) == ("PAUSE_MUTE", "举指示意")
        assert not m.state.playing and not m.state.oled_state.privacy_lock and m.vision.live
        client.portal.call(m.handle, s.ResetPriors())
        # A slow, already queued command cannot resurrect a pre-reset gesture.
        client.portal.call(rig.frames, 16)
        pairing = client.portal.call(m.vision.capture)
        assert pairing is not None
        client.portal.call(m.handle, s.ResetPriors())
        client.portal.call(m.route_utterance, "暂停", m.state.activity, pairing)
        assert m.state.reflexes == []


def test_no_key_and_no_camera_keep_simulator_available(tmp_path, monkeypatch):
    attempted = Event()
    def unavailable(index):
        attempted.set()
        raise OSError("无测试摄像头")
    monkeypatch.setattr(fast_vision, "open_camera", unavailable)
    def unexpected(request):
        pytest.fail("no-key mode made an HTTP request")
    with TestClient(create_app(Settings(), memory_path=tmp_path / "memory.json", hardware=False,
                               http_transport=httpx.MockTransport(unexpected))) as client, client.websocket_connect("/ws") as ws:
        assert not ws.receive_json()["payload"]["camera_active"] and not attempted.is_set()
        assert client.get("/api/camera/stream").status_code == 204
        ws.send_json({"type": "CAMERA_CONTROL", "payload": {"enabled": True}})
        while True:
            msg = ws.receive_json()
            if msg["type"] == "STATE_SNAPSHOT" and msg["payload"]["camera_status"] == "unavailable":
                break
        assert attempted.is_set() and not msg["payload"]["camera_available"]
        ws.send_json({"type": "SCENE_CAPTURE", "payload": {}})
        ws.send_json({"type": "MOCK_INJECT", "payload": {"activity": "GAMING", "gaze_active": True}})
        while True:
            msg = ws.receive_json()
            if msg["type"] == "STATE_SNAPSHOT" and msg["payload"]["activity"] == "GAMING":
                break
        assert msg["payload"]["gaze_active"] and msg["payload"]["vlm_status"] == "no_key"


def test_blank_key_with_live_frames_never_dispatches_vision(rig_factory, tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("LLM_API_KEY\n", encoding="utf-8")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    assert not Settings.load(env).LLM_API_KEY.get_secret_value()
    rig, _ = rig_factory()
    m = rig.machine
    async def forbidden(*args, **kwargs):
        pytest.fail("scene or naming request dispatched without a key")
    monkeypatch.setattr(m.vision.remote, "infer", forbidden)
    async def run():
        rig.frames(12)
        m.vision.request_scene("手动")
        m.telemetry(m.mock_telemetry.model_copy(update={"event": "ATTENTION_SPIKE"}), None)
        rig.image = rig.image + 100
        rig.frames(12)
        await m.utterance("下一首")
        await asyncio.sleep(0)
        assert m.state.camera_active and m.vision.scene_job is None and not m.vision.names
        assert m.state.vlm_status == "no_key" and m.state.reflexes[0].action == "NEXT_TRACK"
    asyncio.run(run())


def test_single_camera_mjpeg_continues_through_pause_until_camera_off(tmp_path, monkeypatch):
    opened, released, streamed, streamed_paused = [], Event(), Event(), Event()
    face, hand = landmarks()
    class Camera:
        def read(self):
            return True, np.zeros((480, 640, 3), np.uint8)
        def release(self):
            released.set()
    def open_test(index):
        opened.append(index)
        return Camera()
    @contextmanager
    def detector():
        yield lambda frame: (face, hand)
    monkeypatch.setattr(fast_vision, "open_camera", open_test)
    monkeypatch.setattr(fast_vision, "landmark_detector", detector)
    with TestClient(create_app(Settings(CAMERA_INDEX=3), memory_path=tmp_path / "memory.json", hardware=False)) as client:
        m = client.app.state.machine
        original = m.vision.mjpeg
        async def observed(generation):
            async for part in original(generation):
                if m.state.playing:
                    streamed.set()
                else:
                    streamed_paused.set()
                yield part
        monkeypatch.setattr(m.vision, "mjpeg", observed)
        with client.websocket_connect("/ws") as ws:
            assert not ws.receive_json()["payload"]["camera_requested"]
            client.portal.call(m.play, True)
            for _ in range(2):
                ws.send_json({"type": "CAMERA_CONTROL", "payload": {"enabled": True}})
            while True:
                msg = ws.receive_json()
                if msg["type"] == "STATE_SNAPSHOT" and msg["payload"]["camera_active"]:
                    break
            with ThreadPoolExecutor(1) as pool:
                response = pool.submit(client.get, "/api/camera/stream")
                try:
                    assert streamed.wait(3)
                    client.portal.call(m.play, False)
                    assert streamed_paused.wait(3)
                    assert m.vision.live and not released.is_set() and not m.state.oled_state.privacy_lock
                finally:
                    ws.send_json({"type": "CAMERA_CONTROL", "payload": {"enabled": False}})
                res = response.result(timeout=3)
            assert opened == [3] and released.wait(2)
            assert res.headers["content-type"] == "multipart/x-mixed-replace; boundary=frame"
            assert res.headers["cache-control"] == "no-store"
            jpg = res.content.split(b"\r\n\r\n", 1)[1]
            image = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            assert image[306:314, 242:256].max() > 100  # face corner on the otherwise black image
            assert image[232:242, 316:325].max() > 100  # index fingertip
            assert client.get("/api/camera/stream").status_code == 204
            assert m.vision.preview is None and m.vision.latest is None
            client.portal.call(m.play, True)
            assert client.get("/api/camera/stream").status_code == 204 and opened == [3]
