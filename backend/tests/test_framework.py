import asyncio
import json
import shutil
import wave

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app import create_app
from backend.config import DATA_DIR, ROOT, Settings
from backend.hardware import serial_bridge
from backend.hardware.serial_bridge import SerialBridge
from backend.schemas import Esp32Telemetry, OledStatePayload, SystemStateSnapshot, client_adapter


@pytest.fixture
def paths(tmp_path):
    library = tmp_path / "audio_library"
    library.mkdir()
    manifest = library / "manifest.json"
    shutil.copyfile(ROOT / "audio_library" / "manifest.json", manifest)
    for profile in json.loads(manifest.read_text(encoding="utf-8"))["profiles"]:
        (library / profile["id"]).mkdir()
    (library / "ambient").mkdir()
    return library, tmp_path / "data" / "hippocampus.json"


@pytest.fixture
def client(paths):
    with TestClient(create_app(Settings(), library_dir=paths[0], memory_path=paths[1], hardware=False)) as client:
        yield client


def until(ws, kind="STATE_SNAPSHOT", predicate=lambda payload: True):
    for _ in range(45):
        message = ws.receive_json()
        if message["type"] == kind and predicate(message["payload"]):
            return message["payload"]
    pytest.fail(f"missing message {kind}")


def send(ws, kind, **payload):
    ws.send_json({"type": kind, "payload": payload})


def test_health_and_state(client):
    assert client.get("/api/health").json()["status"] == "ok"
    raw = client.get("/api/state").json()
    state = SystemStateSnapshot.model_validate(raw)
    assert state.dwell_seconds == 0.5
    assert len(state.synapses) == 5 and raw["synapses"][0]["from"] == "STUDY"
    assert state.oled_driver_mode == "SPI_7PIN" and not state.serial_connected
    assert len(state.oled_state.spectrum) == 6


def test_rescan_and_static_audio(client, paths):
    library, _ = paths
    before = client.get("/api/library").json()
    assert len(before["profiles"]) == 9 and len(before["ambient"]) == 2
    path = library / "piano_calm" / "子目录" / "琴 & 雨 #1.WaV"
    path.parent.mkdir()
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\0\0" * 160)
    ambient = library / "ambient" / "rain.ogg"
    ambient.write_bytes(b"OggS")
    data = client.post("/api/library/rescan").json()
    piano = next(p for p in data["profiles"] if p["id"] == "piano_calm")
    track = next(t for t in piano["tracks"] if t["title"] == path.stem)
    assert client.get(track["url"]).content == path.read_bytes()
    assert data["ambient"][0]["tracks"][0]["title"] == "rain"
    path.unlink()
    data = client.post("/api/library/rescan").json()
    assert track not in data["profiles"][0]["tracks"]


def test_mock_broadcast_and_oled(client):
    with client.websocket_connect("/ws") as first, client.websocket_connect("/ws") as second:
        for ws in (first, second):
            assert ws.receive_json()["type"] == "STATE_SNAPSHOT"
        send(first, "MOCK_INJECT", activity="GAMING", lux=219, dist_cm=65, gaze_active=True,
             oled_cue="SYNAPSE_WINK")
        for ws in (first, second):
            until(ws, "BRAIN_LOG", lambda d: "虚拟注入" in d["message"])
            state = until(ws)
            assert state["activity"] == "GAMING" and state["current_profile"] == "epic_battle"
            assert state["light_level"] == "DARK" and state["gaze_active"]
            assert not state["esp32"]["presence"] and state["esp32"]["dist_cm"] == 65
            assert state["oled_state"]["one_shot_anim"] == "wink"
        send(second, "SPECTRUM_FRAME", spectrum=[0, 4, 30, 60, 85, 100])
        assert until(first)["oled_state"]["spectrum"] == [0, 4, 30, 60, 85, 100]


def test_mode_queue_reset_persistence(client, paths):
    with client.websocket_connect("/ws") as ws:
        until(ws)
        send(ws, "MODE_SWITCH", mode="PROD_MODE")
        assert until(ws)["dwell_seconds"] == 35
        send(ws, "USER_UTTERANCE_TEXT", text="播放")
        assert until(ws)["playing"]
        send(ws, "TRACK_EVENT", event="TRACK_SKIPPED_EARLY", elapsed_s=10)
        assert until(ws)["synapses"][0]["weight"] == 0.53
        send(ws, "MOCK_INJECT", activity="CODING", gesture="record")
        state = until(ws)
        assert state["current_profile"] == "piano_calm" and state["next_track_profile"] == "lofi_beats"
        assert len(state["reflexes"]) == 1
        send(ws, "MOCK_INJECT", tap_action="double_tap")
        assert until(ws)["current_profile"] == "lofi_beats"
        send(ws, "RESET_PRIORS")
        until(ws, "BRAIN_LOG", lambda p: "出厂先验已恢复" in p["message"])
        state = until(ws)
        factory = json.loads((DATA_DIR / "innate_priors.json").read_text(encoding="utf-8"))
        saved = json.loads(paths[1].read_text(encoding="utf-8"))
        assert state["mode"] == saved["mode"] == "PROD_MODE"
        for key in ("synapses", "working_memory", "reflexes"):
            assert state[key] == saved[key] == factory[key]
    with TestClient(create_app(Settings(), library_dir=paths[0], memory_path=paths[1], hardware=False)) as restarted:
        assert restarted.get("/api/state").json()["mode"] == "PROD_MODE"


def test_reset_clears_event_feed_for_open_and_reconnecting_clients(client):
    with client.websocket_connect("/ws") as first, client.websocket_connect("/ws") as second:
        for ws in (first, second):
            until(ws, "BRAIN_LOG", lambda p: "曲库扫描完成" in p["message"])
        send(first, "RESET_PRIORS")
        reset = until(first, "BRAIN_LOG", lambda p: p.get("feed_reset_id"))
        assert until(second, "BRAIN_LOG", lambda p: p.get("feed_reset_id")) == reset
        send(second, "MODE_SWITCH", mode="PROD_MODE")
        for ws in (first, second):
            new_log = until(ws, "BRAIN_LOG")
            assert "PROD_MODE" in new_log["message"]

    with client.websocket_connect("/ws") as returning:
        until(returning)
        assert returning.receive_json()["payload"] == reset
        assert returning.receive_json()["payload"] == new_log
        send(returning, "RESET_PRIORS")
        second_reset = until(returning, "BRAIN_LOG", lambda p: p.get("feed_reset_id"))
        assert second_reset["feed_reset_id"] != reset["feed_reset_id"]

    # An offline tab can miss both the reset and more events than the replay buffer holds.
    def fill_replay():
        for i in range(40):
            client.app.state.machine.log("FAST_BRAIN", f"新事件 {i}")

    client.portal.call(fill_replay)
    with client.websocket_connect("/ws") as returning:
        until(returning)
        assert returning.receive_json()["payload"] == second_reset
        assert [returning.receive_json()["payload"]["message"] for _ in range(32)] == [
            f"新事件 {i}" for i in range(8, 40)]


def test_invalid_frame_is_recoverable(client):
    with client.websocket_connect("/ws") as ws:
        until(ws)
        ws.send_text("bad json")
        until(ws, "BRAIN_LOG", lambda log: "消息校验失败" in log["message"])
        send(ws, "MOCK_INJECT", light_level="BRIGHT", dist_cm=64.9, oled_cue="AMBIENT_RAIN")
        state = until(ws)
        assert state["esp32"]["presence"] and state["oled_state"]["rain_overlay"]


def test_two_players_confirm_same_finished_track_once(client):
    with client.websocket_connect("/ws") as first, client.websocket_connect("/ws") as second:
        revision = until(first)["playback_revision"]
        until(second)
        send(first, "USER_UTTERANCE_TEXT", text="播放")
        for ws in (first, second):
            assert until(ws)["playing"]
        for ws in (first, second):
            send(ws, "TRACK_EVENT", event="TRACK_FINISHED", elapsed_s=60, playback_revision=revision)
        for _ in range(2):
            state = until(first)
            assert state["synapses"][0]["weight"] == 0.70
            assert state["playback_revision"] == revision + 1


def test_player_acknowledges_rapid_controls_and_ignores_finish_after_pause(client):
    with client.websocket_connect("/ws") as ws:
        initial = until(ws)
        states = [True, False, True, True, False]
        for i, playing in enumerate(states):
            ws.send_json({"type": "SET_PLAYING", "request_id": str(i), "payload": {"playing": playing}})
        for i, expected in enumerate(states):
            while True:
                message = ws.receive_json()
                if message.get("request_id") == str(i):
                    assert message["type"] == "STATE_SNAPSHOT"
                    assert message["payload"]["playing"] is expected
                    assert message["payload"]["playback_revision"] == initial["playback_revision"]
                    break
        send(ws, "TRACK_EVENT", event="TRACK_FINISHED", playback_revision=initial["playback_revision"])
        assert not until(ws)["playing"]
        send(ws, "MOCK_INJECT", activity="GAMING")
        assert not until(ws, predicate=lambda p: p["activity"] == "GAMING")["playing"]


def test_candidate_dwell_and_disconnect(client, monkeypatch):
    from backend.perception import scene_gate

    now = [120.0]
    monkeypatch.setattr(scene_gate, "monotonic", lambda: now[0])
    with client.websocket_connect("/ws") as ws:
        until(ws)
        send(ws, "MOCK_INJECT", candidate_activity="RELAX")
        state = until(ws)
        assert state["candidate_activity"] == "RELAX" and state["activity"] == "STUDY"
        now[0] += 0.5
        state = until(ws, predicate=lambda p: p["activity"] == "RELAX")
        assert state["candidate_activity"] is None
    with client.websocket_connect("/ws") as ws:
        assert until(ws)["activity"] == "RELAX"


@pytest.mark.parametrize("spectrum", [[0] * 5, [0] * 7, [0, 1, 2, 3, 4, 101], [0, 1, 2, 3, 4, -1]])
def test_spectrum_contract(spectrum):
    with pytest.raises(ValidationError):
        client_adapter.validate_python({"type": "SPECTRUM_FRAME", "payload": {"spectrum": spectrum}})
    with pytest.raises(ValidationError):
        OledStatePayload(spectrum=spectrum)


def test_serial_handshake_and_offline_recovery(client):
    machine = client.app.state.machine
    frame = Esp32Telemetry(event="ATTENTION_SPIKE", presence=False, dist_cm=90, lux=220,
                           light_level="BRIGHT", vol=32, tap_action="none")
    client.portal.call(machine.on_serial, frame, "COM-test")
    state = client.get("/api/state").json()
    assert state["serial_connected"] and state["serial_port"] == "COM-test"
    assert state["oled_state"]["vol"] == 32
    client.portal.call(machine.disconnected)
    state = client.get("/api/state").json()
    assert not state["serial_connected"] and state["esp32"]["vol"] == 70


def test_serial_sensor_values_and_controls(client):
    machine = client.app.state.machine
    base = Esp32Telemetry(event="HEARTBEAT", presence=None, dist_cm=None, lux=500,
                          light_level="BRIGHT", raw_adc=2048, vol=100, encoder_count=15,
                          encoder_pressed=False, touch_active=False, tap_action="none")

    def report(**changes):
        client.portal.call(machine.on_serial, base.model_copy(update=changes), "COM-test")

    with client.websocket_connect("/ws") as ws:
        until(ws)
        report()
        state = until(ws, predicate=lambda p: p["serial_connected"])
        assert state["esp32"]["dist_cm"] is None and state["esp32"]["presence"] is None
        assert state["esp32"]["raw_adc"] == 2048 and state["esp32"]["encoder_count"] == 15

        send(ws, "MOCK_INJECT", vol=80)
        assert until(ws, predicate=lambda p: p["esp32"]["vol"] == 80)["oled_state"]["vol"] == 80
        report(event="ENCODER_TURN", encoder_count=16)
        state = until(ws, predicate=lambda p: p["esp32"]["encoder_count"] == 16)
        assert state["esp32"]["vol"] == state["oled_state"]["vol"] == 82

        report(event="ENCODER_PRESS", encoder_count=16, encoder_pressed=True)
        state = until(ws, predicate=lambda p: p["esp32"]["encoder_pressed"])
        assert state["encoder_press_revision"] == 1
        report(event="INPUT_STATE", encoder_count=16, touch_active=True)
        state = until(ws, predicate=lambda p: p["esp32"]["touch_active"])
        assert not state["esp32"]["encoder_pressed"] and state["encoder_press_revision"] == 1
        assert not state["playing"]

        report(event="TOUCH_TAP", encoder_count=16, tap_action="single_tap")
        state = until(ws, predicate=lambda p: p["esp32"]["event"] == "TOUCH_TAP")
        assert state["playing"] and state["esp32"]["tap_action"] == "single_tap"
        report(encoder_count=16)
        state = until(ws, predicate=lambda p: p["esp32"]["event"] == "HEARTBEAT")
        assert state["playing"] and state["esp32"]["tap_action"] == "single_tap"
        revision = state["playback_revision"]
        report(event="TOUCH_TAP", encoder_count=16, tap_action="double_tap")
        state = until(ws, predicate=lambda p: p["playback_revision"] > revision)
        assert state["esp32"]["tap_action"] == "double_tap"

        client.portal.call(machine.disconnected)
        state = until(ws, predicate=lambda p: not p["serial_connected"])
        assert state["esp32"]["dist_cm"] == 48.5 and state["esp32"]["raw_adc"] is None
        assert state["esp32"]["tap_action"] == "none"


def test_serial_waits_for_boot_then_uses_heartbeat_timeout(monkeypatch):
    now = 0.0
    received, written = [], []
    frame = Esp32Telemetry(event="HEARTBEAT", lux=700, light_level="BRIGHT", vol=70, tap_action="none")
    line = frame.model_dump_json().encode() + b"\r\n"
    chunks = {0.5: b"ESP-ROM:esp32s3\r\n", 2.5: line[:15], 3.0: line[15:],
              4.0: line, 5.5: b"not telemetry\r\n"}

    class Port:
        in_waiting = 8192

        def read(self, size):
            nonlocal now
            now += 0.5
            return chunks.get(now, b"")

        def write(self, data):
            written.append(now)
            return len(data)

        def close(self):
            pass

    bridge = SerialBridge("COM-fixture", 115200)
    monkeypatch.setattr(bridge, "_open", lambda name: Port())
    monkeypatch.setattr(serial_bridge, "monotonic", lambda: now)

    async def observe():
        offline = asyncio.Event()
        task = asyncio.create_task(bridge.run(lambda pkt, name: received.append((now, pkt)),
                                               offline.set, lambda: (0, OledStatePayload())))
        try:
            await asyncio.wait_for(offline.wait(), 2)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(observe())
    assert received == [(3.0, frame), (4.0, frame)]
    assert written and min(written) == 3.0
    assert now == 6.5 and bridge.port is None


def test_serial_json_lines_and_one_shot(monkeypatch):
    bridge = SerialBridge("COM-fixture", 115200)
    frame = Esp32Telemetry(event="INPUT_STATE", presence=None, dist_cm=None, lux=120,
                           light_level="DARK", raw_adc=492, vol=70, encoder_count=-3,
                           encoder_pressed=False, touch_active=True, tap_action="none")
    line = frame.model_dump_json().encode() + b"\n"
    chunks = [b"MicroPython REPL\r\n" + line[:9], line[9:]]
    writes, received = [], []
    finished = asyncio.Event()

    class Port:
        in_waiting = 8192

        def read(self, size):
            return chunks.pop(0) if chunks else b""

        def write(self, data):
            writes.append(data)
            return len(data)

        def close(self):
            pass

    monkeypatch.setattr(bridge, "_open", lambda name: Port())
    oled = OledStatePayload(one_shot_anim="wink", title="灵犀声场", save_prefs={"study_vol": 65})

    async def exchange():
        task = asyncio.create_task(bridge.run(
            lambda data, name: received.append((data, name)), finished.set, lambda: (1, oled)))
        try:
            async with asyncio.timeout(2):
                while len(writes) < 2:
                    await asyncio.sleep(0.01)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(exchange())
    assert received == [(frame, "COM-fixture")] and finished.is_set()
    assert all(w.endswith(b"\n") and len(w.splitlines()) == 1 for w in writes)
    first, second = [OledStatePayload.model_validate_json(w) for w in writes[:2]]
    assert first == oled and second.title == oled.title
    assert second.one_shot_anim == "none" and second.save_prefs is None


@pytest.mark.parametrize("first_write", ["timeout_after_queue", "short_write"])
def test_oled_backpressure_preserves_heartbeats_and_recovers(monkeypatch, first_write):
    now = 0.0
    received, attempts, warnings = [], [], []
    wire = bytearray()
    frame = Esp32Telemetry(event="HEARTBEAT", lux=700, light_level="BRIGHT", vol=70, tap_action="none")
    line = frame.model_dump_json().encode() + b"\n"
    oled = OledStatePayload(one_shot_anim="wink", save_prefs={"study_vol": 65})

    class Port:
        in_waiting = len(line)

        def read(self, size):
            nonlocal now
            now += 0.05
            if len(attempts) == 4:
                raise serial_bridge.serial.SerialException("device removed")
            return line

        def write(self, data):
            attempts.append(now)
            if len(attempts) == 1:
                if first_write == "timeout_after_queue":
                    wire.extend(data)
                    raise serial_bridge.serial.SerialTimeoutException("Write timeout")
                wire.extend(data[:-1])
                return len(data) - 1
            if len(attempts) == 2:
                wire.extend(data[:8])
                return 8
            wire.extend(data)
            return len(data)

        def close(self):
            pass

    bridge = SerialBridge("COM-fixture", 115200)
    monkeypatch.setattr(bridge, "_open", lambda name: Port())
    monkeypatch.setattr(serial_bridge, "monotonic", lambda: now)

    async def exchange():
        offline = asyncio.Event()
        task = asyncio.create_task(bridge.run(lambda data, _: received.append(now), offline.set,
                                               lambda: (1, oled), on_warning=warnings.append))
        try:
            await asyncio.wait_for(offline.wait(), 2)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(exchange())
    assert len(attempts) == 4 and any(attempts[0] < t < attempts[2] for t in received)
    assert attempts[1] - attempts[0] >= serial_bridge.OLED_RETRY_INTERVAL
    assert len(warnings) == 2 and "OLED 下发受阻" in warnings[0] and "device removed" in warnings[1]
    delivered = []
    for raw in wire.splitlines():
        try:
            delivered.append(OledStatePayload.model_validate_json(raw))
        except ValidationError:
            pass  # The board also drops interrupted or invalid JSON lines.
    assert sum(state.one_shot_anim == "wink" for state in delivered) == 1
    assert delivered[-2].save_prefs == oled.save_prefs and delivered[-1].save_prefs is None
