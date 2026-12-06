import asyncio
import json

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import Settings
from backend.perception.fast_vision import GazeGate, VisionSample
from backend.perception.gesture_reflex import GestureReflex, hand_signature, pose_similarity
from backend.tests.test_task03_fastbrain import Rig, camera_clock, landmarks, reply, rig_factory  # noqa: F401
from backend.tests.test_task10_universal_gesture import hovering_hand


def _rotate_hand_xy(hand: np.ndarray, degrees: float) -> np.ndarray:
    rotated = hand.copy()
    origin = rotated[0, :2].copy()
    rel = rotated[:, :2] - origin
    rad = np.deg2rad(degrees)
    c, s = np.cos(rad), np.sin(rad)
    rotated[:, 0] = origin[0] + rel[:, 0] * c - rel[:, 1] * s
    rotated[:, 1] = origin[1] + rel[:, 0] * s + rel[:, 1] * c
    return rotated


def test_desktop_off_axis_gaze_and_single_frame_frontal_flicker_keep_hold(rig_factory):
    rig, messages = rig_factory()
    m = rig.machine
    rig.face, rig.hand = hovering_hand({1, 2})
    # Typical desktop speaker placement: ~18 deg off-axis yaw (-0.31) and slight downward pitch (~0.68).
    rig.face[1, 0] -= 46.5
    rig.face[1, 1] += 22.0
    gate = GazeGate()
    assert [gate.update(rig.face) for _ in range(4)] == [False, False, False, True]
    assert gate.yaw == pytest.approx(-0.31, abs=0.01)
    assert 0.67 < gate.pitch < 0.75

    # Deliver 3 gaze-entry frames + 10 active hold frames with coalesced seq gaps and a 2-frame nod flicker.
    for i in range(13):
        rig.seq += 2 if i in (3, 7) else 1
        rig.clock[0] += 0.055 if i in (3, 7) else 1 / 32
        face = rig.face.copy()
        if i in (5, 6):
            face[1, 1] += 35.0  # Momentary non-frontal nod while speaking; GazeGate stays active via debounce.
        active = rig.gate.update(face)
        pose = hand_signature(rig.hand, face) if active else None
        sample = VisionSample(rig.clock[0], rig.seq, rig.image, face, rig.hand,
                              active, rig.gate.frontal, rig.gate.yaw, rig.gate.pitch, pose, None)
        m.vision.frame(m.vision.camera.generation, sample)

    assert m.state.gaze_active and m.state.hand_stability == 1.0
    asyncio.run(m.utterance("下一首"))
    assert len(m.state.reflexes) == 1


def test_palm_depth_noise_and_wrist_tilt_still_trigger_reflex_without_false_inversion():
    face, base_hand = hovering_hand({0})  # Thumbs-up
    reflex = GestureReflex()
    rng = np.random.default_rng(7)
    for i in range(10):
        noisy = base_hand.copy()
        # Strong monocular depth spike between wrist and middle knuckle.
        noisy[9, 2] += rng.uniform(-45, 45)
        pose = hand_signature(noisy, face)
        reflex.observe(pose, gaze=True, now=i / 32, refs=[])
    assert reflex.stability == 1.0
    item = reflex.capture(9 / 32).bind("NEXT_TRACK", "下一首")

    # Repeat the same thumbs-up tilted by 24 degrees in-plane (previously cosine < 0.92).
    tilted = hand_signature(_rotate_hand_xy(base_hand, 24.0), face)
    assert pose_similarity(tilted.vector, item.pose_vector) > 0.96
    now = 4.0
    hits = []
    for _ in range(10):
        now += 1 / 32
        hits.append(reflex.observe(tilted, gaze=True, now=now, refs=[item]))
    assert hits[:-1] == [None] * 9 and hits[-1] == item

    # Inverted 180-degree thumbs-down must never match thumbs-up.
    inverted = hand_signature(_rotate_hand_xy(base_hand, 180.0), face)
    assert pose_similarity(inverted.vector, item.pose_vector) < 0.5
    now += 4.0
    assert not any(reflex.observe(inverted, gaze=True, now=now + (k + 1) / 32, refs=[item]) for k in range(15))


def test_only_explicit_user_text_and_active_voice_bind_gestures(tmp_path, camera_clock):
    def provider(request):
        if request.url.path.endswith("/transcriptions"):
            return httpx.Response(200, json={"text": "下一首"})
        body = json.loads(request.content)
        if body["model"] == "test-vision":
            return reply({"label": "剪刀手"})
        text = body["messages"][-1]["content"]
        if "雨声" in text:
            return reply({"intent": "AMBIENT_CONTROL", "enabled": True, "ambient_layer": "rain", "reply_tts": "已叠加雨声"})
        return reply({"intent": "PLAYBACK_CONTROL", "action": "NEXT", "reply_tts": "换下一首"})

    settings = Settings(LLM_API_KEY="mock", VLM_MODEL="test-vision", ASR_MODEL="whisper-1")
    app = create_app(settings, memory_path=tmp_path / "memory.json", hardware=False,
                     http_transport=httpx.MockTransport(provider))
    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        ws.receive_json()  # Initial snapshot
        m = app.state.machine
        rig = Rig(m, camera_clock)
        rig.face, rig.hand = hovering_hand({1, 2})
        client.portal.call(m.play, True)
        client.portal.call(m.vision.configure, True)
        client.portal.call(rig.frames, 15)

        # 1) UI button click (e.g. Rain / Focus / Script chip) sends pair_gesture=False -> executes, no reflex bound.
        ws.send_json({"type": "USER_UTTERANCE_TEXT", "payload": {"text": "叠加雨声", "pair_gesture": False}})
        while True:
            msg = ws.receive_json()
            if msg["type"] == "STATE_SNAPSHOT" and msg["payload"]["rain_enabled"]:
                assert msg["payload"]["reflexes"] == []
                break

        # 2) Always-on background VAD upload sends pair_gesture="false" -> executes route, no reflex bound.
        before_rev = m.state.playback_revision
        res = client.post(
            "/api/voice/transcribe",
            data={"pair_gesture": "false"},
            files={"file": ("bg.webm", b"ambient", "audio/webm")},
        )
        assert res.json()["status"] == "ok"
        assert m.state.playback_revision == before_rev + 1
        assert m.state.reflexes == []

        # 3) Active voice capture (manual / gaze / encoder) sends pair_gesture="true" -> binds the held gesture!
        res = client.post(
            "/api/voice/transcribe",
            data={"pair_gesture": "true"},
            files={"file": ("active.webm", b"spoken", "audio/webm")},
        )
        assert res.json()["status"] == "ok"
        client.portal.call(lambda: asyncio.gather(*m.vision.names))
        assert len(m.state.reflexes) == 1
        assert m.state.reflexes[0].action == "NEXT_TRACK"

        # 4) Explicit typed command sends pair_gesture=True on a new pose -> binds / overwrites cleanly.
        rig.face, rig.hand = hovering_hand({0})
        client.portal.call(lambda: rig.frame(hand=False))
        client.portal.call(rig.frames, 12)
        ws.send_json({"type": "USER_UTTERANCE_TEXT", "payload": {"text": "叠加雨声", "pair_gesture": True}})
        while True:
            msg = ws.receive_json()
            if msg["type"] == "STATE_SNAPSHOT" and len(msg["payload"]["reflexes"]) == 2:
                break
        client.portal.call(lambda: asyncio.gather(*m.vision.names))
        assert [r.command_summary for r in m.state.reflexes] == ["下一首", "叠加雨声"]
