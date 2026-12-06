import asyncio
import json
import shutil
from threading import Event
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fastapi.testclient import TestClient

from backend import schemas as s
from backend.app import create_app
from backend.brain.llm_router import Intent, local_route
from backend.config import DATA_DIR, ROOT, Settings
from backend.core import focus_timer, state_machine
from backend.core.state_machine import StateMachine
from backend.library_scanner import LibraryScanner
from backend.memory.hippocampus import Hippocampus
from backend.voice import asr_tts


@pytest.fixture
def paths(tmp_path):
    library = tmp_path / "audio"
    library.mkdir()
    shutil.copyfile(ROOT / "audio_library" / "manifest.json", library / "manifest.json")
    return library, tmp_path / "memory.json"


def add_track(root, profile, title):
    folder = root / profile
    folder.mkdir(exist_ok=True)
    (folder / (title + ".mp3")).touch()


@pytest.fixture
def rig(paths):
    library, path = paths
    messages = []
    memory = Hippocampus(DATA_DIR / "innate_priors.json", path, s.TransitionMode.DEMO_MODE)
    machine = StateMachine(Settings(), LibraryScanner(library), memory,
                           lambda message: messages.append(message.model_dump(mode="json")))
    return machine, messages


def say(machine, text):
    return asyncio.run(machine.utterance(text))


def track_event(machine, event, seconds=0, revision=None):
    payload = s.TrackEventPayload(event=event, elapsed_s=seconds, playback_revision=revision)
    asyncio.run(machine.handle(s.TrackEvent(payload=payload)))


def commands(messages, command):
    return [m["payload"] for m in messages if m["type"] == "AUDIO_COMMAND" and m["payload"]["command"] == command]


def weights(machine, scene="STUDY"):
    return {(e.light, e.to): e.weight for e in machine.state.synapses if e.from_activity == scene}


def persisted(machine):
    return json.loads(machine.memory.path.read_text(encoding="utf-8"))


def test_named_context_plasticity_dark_modulation_and_persistence(rig):
    machine, messages = rig
    machine.confirm(s.Activity.GAMING)
    say(machine, "播放")
    decision = say(machine, "以后看书给我放邓紫棋")
    assert (decision.intent, decision.profile, decision.persistence, decision.context_activity) == (
        "LONG_TERM_PREF", "rock_band", "long_term", "STUDY")
    state = machine.state
    assert state.current_profile == "epic_battle" and state.activity == "GAMING"
    assert weights(machine) == {("ANY", "piano_calm"): 0.23, ("ANY", "SILENCE"): 0.10,
                                ("ANY", "rock_band"): 0.88, ("DARK", "folk_acoustic"): 0.82}
    assert {e.to: e.origin for e in state.synapses if e.to in ("folk_acoustic", "rock_band")} == {
        "folk_acoustic": "light_modulated", "rock_band": "explicit_override"}
    machine.confirm(s.Activity.STUDY)
    assert state.current_profile == "rock_band"
    machine.inject(s.MockPayload(lux=219))
    assert state.current_profile == "folk_acoustic" and commands(messages, "CROSSFADE_TO")[-1]["duration_s"] == 1.5
    machine.inject(s.MockPayload(lux=220))
    assert state.current_profile == "rock_band"
    summary = state.oled_state.save_prefs
    assert summary["profiles"]["STUDY"] == "rock_band"
    assert summary["dark_profiles"]["STUDY"] == "folk_acoustic" and summary["vol"] == 70
    assert len(state.oled_state.model_dump_json().encode()) < 4096
    say(machine, "以后放钢琴")
    assert weights(machine)["ANY", "piano_calm"] == 0.68  # existing 0.23 + 0.45
    assert weights(machine)["ANY", "rock_band"] == 0.31
    assert weights(machine)["DARK", "folk_acoustic"] == 0.82
    assert machine.memory.target(s.Activity.STUDY, s.LightLevel.DARK) == "piano_calm"
    say(machine, "以后放钢琴")
    assert weights(machine)["ANY", "piano_calm"] == 0.98
    assert persisted(machine)["synapses"] == [e.model_dump(mode="json") for e in state.synapses]


def test_explicit_light_scope_keeps_other_conditions(rig):
    machine, _ = rig
    say(machine, "以后白天看书放邓紫棋")
    assert weights(machine)["BRIGHT", "rock_band"] == 0.88
    before = weights(machine)["ANY", "piano_calm"]
    say(machine, "晚上看书保持安静")
    assert weights(machine)["DARK", "SILENCE"] == 0.88
    assert weights(machine)["DARK", "folk_acoustic"] == 0.29
    assert weights(machine)["ANY", "piano_calm"] == before
    say(machine, "播放")
    machine.inject(s.MockPayload(light_level="DARK"))
    assert machine.state.current_profile == "SILENCE" and not machine.state.playing
    machine.inject(s.MockPayload(light_level="BRIGHT"))
    assert machine.state.current_profile == "rock_band" and machine.state.playing


@pytest.mark.parametrize("end", ["TRACK_FINISHED", "TRACK_SKIPPED_EARLY", "tap", "下一首"])
def test_one_shot_ends_once_and_uses_current_context(rig, end):
    machine, _ = rig
    asyncio.run(machine.handle(s.ModeSwitch(payload=s.ModePayload(mode=s.TransitionMode.PROD_MODE))))
    before = persisted(machine)["synapses"]
    decision = say(machine, "现在放首江南听听")
    state = machine.state
    temporary = state.working_memory
    assert decision.persistence == "one_shot" and temporary.active and temporary.expires_after_tracks == 1
    assert temporary.override_profile == "upbeat_pop" and temporary.override_track is None
    assert "江南" in temporary.reason and state.playing
    machine.inject(s.MockPayload(activity="CODING", light_level="DARK", vol=91))
    revision = state.playback_revision
    assert machine.memory.target(s.Activity.CODING, s.LightLevel.DARK) == state.current_profile == "upbeat_pop"
    if end == "tap":
        machine.inject(s.MockPayload(tap_action="double_tap"))
    elif end == "下一首":
        say(machine, end)
    else:
        track_event(machine, end, 6, revision)
    track_event(machine, "TRACK_FINISHED", 6, revision)  # a second tab still has the old deck
    assert state.working_memory == s.WorkingMemoryState()
    assert state.current_profile == "lofi_beats" and state.playback_revision == revision + 1
    assert persisted(machine)["synapses"] == before


def test_slow_song_request_expires_when_demo_leaves_and_returns_to_scene(rig, monkeypatch):
    machine, _ = rig
    started, release = asyncio.Event(), asyncio.Event()

    async def delayed(text, on_fallback):
        started.set()
        await release.wait()
        return local_route(text)

    monkeypatch.setattr(machine.router, "route", delayed)

    async def run():
        task = asyncio.create_task(machine.utterance("现在放首江南听听"))
        await asyncio.wait_for(started.wait(), 2)
        machine.confirm(s.Activity.GAMING)
        machine.confirm(s.Activity.STUDY)
        revision = machine.state.playback_revision
        release.set()
        assert (await task).intent == Intent.ONE_SHOT_PLAY
        assert machine.state.playback_revision == revision and not machine.state.working_memory.active

    asyncio.run(run())


def test_file_matching_count_and_contextual_history(rig, paths):
    machine, _ = rig
    for title in ("A - 游戏序曲", "B - 第二乐章"):
        add_track(paths[0], "epic_battle", title)
    add_track(paths[0], "upbeat_pop", "A - 稻香")
    add_track(paths[0], "upbeat_pop", "周杰伦 - 晴天 (Live)")
    add_track(paths[0], "lofi_beats", "夜航 - 星 海")
    machine.library.rescan()
    say(machine, "播放")
    machine.confirm(s.Activity.GAMING)
    machine.next()
    remembered = machine.state.current_track
    machine.confirm(s.Activity.STUDY)
    before = persisted(machine)["synapses"]
    say(machine, "现在放两首周杰伦的晴天")
    wm = machine.state.working_memory
    assert wm.expires_after_tracks == 2 and wm.override_track == "周杰伦 - 晴天 (Live)"
    assert machine.state.current_track.title == wm.override_track
    track_event(machine, "TRACK_FINISHED")
    assert machine.state.working_memory.expires_after_tracks == 1 and machine.state.current_track.title == "A - 稻香"
    say(machine, "下一首")
    assert machine.state.current_profile == "piano_calm" and not machine.state.working_memory.active
    say(machine, "放刚才打游戏那首")
    assert machine.state.current_track == remembered and machine.state.activity == "STUDY"
    assert machine.state.working_memory.active and machine.state.oled_state.oled_cue == "SYNAPSE_WINK"
    say(machine, "放首《星海》")
    assert machine.state.current_profile == "lofi_beats" and machine.state.current_track.title == "夜航 - 星 海"
    assert persisted(machine)["synapses"] == before
    for _ in range(23):
        machine.next()
    assert len(machine.state.playback_history) == 20
    assert all(r.timestamp and r.activity == "STUDY" for r in machine.state.playback_history)


def test_previous_song_in_same_scene_and_paused_finish(rig, paths):
    machine, _ = rig
    for title in ("A - 开场", "B - 间奏"):
        add_track(paths[0], "epic_battle", title)
    machine.library.rescan()
    machine.confirm(s.Activity.GAMING)
    say(machine, "播放")
    machine.next()
    assert machine.state.current_track.title == "B - 间奏"
    say(machine, "换回刚才打游戏听的歌")
    assert machine.state.current_track.title == "A - 开场"
    say(machine, "暂停")
    revision = machine.state.playback_revision
    track_event(machine, "TRACK_FINISHED", revision=revision)
    assert machine.state.working_memory.active and machine.state.playback_revision == revision
    say(machine, "放两首")
    assert machine.state.working_memory.override_profile == "epic_battle"
    assert machine.state.working_memory.expires_after_tracks == 2


def test_silence_interrupts_even_with_a_previous_dark_preference(rig):
    machine, _ = rig
    machine.inject(s.MockPayload(light_level="DARK"))
    say(machine, "以后晚上看书听爵士")
    say(machine, "临时来首孙燕姿")
    say(machine, "看书时保持安静")
    assert machine.state.current_profile == "SILENCE" and not machine.state.playing
    assert not machine.state.working_memory.active


@pytest.mark.parametrize("mode", list(s.TransitionMode))
def test_explicit_preemption_and_immediate_silence(rig, mode):
    machine, messages = rig
    asyncio.run(machine.handle(s.ModeSwitch(payload=s.ModePayload(mode=mode))))
    say(machine, "临时来首孙燕姿")
    say(machine, "以后打游戏放爵士")
    assert machine.state.working_memory.active  # correction for another scene
    say(machine, "以后看书给我放邓紫棋")
    assert not machine.state.working_memory.active
    if mode == "PROD_MODE":
        assert machine.state.current_profile == "upbeat_pop" and machine.state.next_track_profile == "rock_band"
        before = persisted(machine)["synapses"]
        machine.inject(s.MockPayload(tap_action="double_tap"))
        assert persisted(machine)["synapses"] == before  # outgoing deck is still temporary
    assert machine.state.current_profile == "rock_band" and machine.state.playing
    say(machine, "先放一首光年之外")
    say(machine, "看书时保持安静")
    assert not machine.state.working_memory.active and machine.state.current_profile == "SILENCE"
    assert not machine.state.playing and machine.state.next_track_profile is None
    oled = machine.state.oled_state
    assert not oled.privacy_lock and (oled.oled_cue, oled.taffy) == ("SHUSH_LOCK", "shush")
    assert commands(messages, "PAUSE_MUTE")[-1]["profile"] == "SILENCE"


def test_encoder_turn_accumulation_cooldown_and_feedback_attribution(rig, monkeypatch):
    machine, _ = rig
    now = [100.0]
    monkeypatch.setattr(state_machine, "monotonic", lambda: now[0])
    say(machine, "播放")
    for vol in range(72, 81, 2):
        machine.inject(s.MockPayload(vol=vol))
    assert weights(machine)["ANY", "piano_calm"] == 0.65
    machine.inject(s.MockPayload(vol=82))
    machine.inject(s.MockPayload(vol=96))
    assert weights(machine)["ANY", "piano_calm"] == 0.68
    now[0] += 6
    machine.inject(s.MockPayload(vol=65))
    machine.inject(s.MockPayload(vol=82))
    assert weights(machine)["ANY", "piano_calm"] == 0.71
    asyncio.run(machine.handle(s.ModeSwitch(payload=s.ModePayload(mode="PROD_MODE"))))
    machine.confirm(s.Activity.GAMING)
    track_event(machine, "TRACK_FINISHED", 90)
    assert weights(machine)["ANY", "piano_calm"] == 0.76 and weights(machine, "GAMING")["ANY", "epic_battle"] == 0.72
    track_event(machine, "TRACK_SKIPPED_EARLY", 15)
    assert weights(machine, "GAMING")["ANY", "epic_battle"] == 0.72
    track_event(machine, "TRACK_SKIPPED_EARLY", 14.9)
    assert weights(machine, "GAMING")["ANY", "epic_battle"] == 0.60


def test_tuning_and_independent_ambient_layers(rig):
    machine, messages = rig
    profiles = {p.id: p for p in machine.library.library.profiles}
    def sound():
        return profiles[machine.state.current_profile]

    before = sound().energy
    say(machine, "鼓点再明显一点")
    raised = sound().energy
    assert raised > before
    say(machine, "舒缓一点")
    assert sound().energy < raised
    say(machine, "来点人声")
    assert sound().vocal
    energy = sound().energy
    say(machine, "人声太吵了换成纯器乐")
    assert not sound().vocal and abs(sound().energy - energy) == min(abs(p.energy - energy) for p in profiles.values() if not p.vocal)
    revision = machine.state.playback_revision
    for text, layer in [("背景叠一层窗外雨声", "rain"), ("换成壁炉柴火", "campfire"), ("关闭白噪音", None)]:
        say(machine, text)
        assert machine.state.ambient_layer == commands(messages, "SET_AMBIENT")[-1]["ambient_layer"] == layer
        assert machine.state.rain_enabled == machine.state.oled_state.rain_overlay == (layer == "rain")
        assert machine.state.playback_revision == revision


def test_focus_progress_cancel_and_single_completion(rig, monkeypatch):
    machine, messages = rig
    now = [350.0]
    monkeypatch.setattr(focus_timer, "monotonic", lambda: now[0])
    say(machine, "以后写代码给我放爵士")
    say(machine, "现在临时放首江南")
    decision = say(machine, "我先写二十五分钟代码叫我")
    assert decision.seconds == 1500 and machine.state.current_profile == "acoustic_jazz"
    assert not machine.state.working_memory.active and machine.state.oled_state.oled_cue == "FOCUS_TIMER"
    assert machine.state.focus_remaining_s == 1500 and machine.state.oled_state.focus_progress == 0
    say(machine, "取消专注计时")
    assert machine.state.focus_remaining_s is None and machine.state.oled_state.focus_progress is None
    say(machine, "专注 15 秒后提醒我休息")
    assert machine.state.activity == "CODING"
    now[0] += 6
    machine.tick()
    assert machine.state.focus_remaining_s == 9 and machine.state.oled_state.focus_progress == pytest.approx(0.4)
    now[0] += 9
    machine.tick()
    assert machine.state.focus_remaining_s == 0 and machine.state.oled_state.focus_progress == 1
    assert "时间到" in machine.state.oled_state.toast and commands(messages, "SET_DUCKING")[-1]["gain"] == 0.2
    machine.tick()
    alerts = [p for p in commands(messages, "PLAY_TTS_OR_CHIME") if p["chime"] == "focus_done"]
    assert len(alerts) == 1 and "时间到" in alerts[0]["tts_text"]
    assert parse_qs(urlsplit(alerts[0]["tts_url"]).query)["text"] == [alerts[0]["tts_text"]]


@pytest.mark.parametrize("text", ["讲个笑话", "今天上海天气怎么样？", "二加二等于几", "邓紫棋是谁", "陪我聊聊天",
                                  "这张桌子是什么木头", "明天上海是晴天吗", "今天下雨了吗", "我梦见孙燕姿了"])
def test_boundary_is_silent(rig, text):
    machine, messages = rig
    before = persisted(machine)
    decision = say(machine, text)
    assert decision.intent == "OUT_OF_SCOPE" and decision.reply_tts == ""
    oled = machine.state.oled_state
    assert (oled.oled_cue, oled.one_shot_anim, oled.toast) == ("BOUNDARY_CONFUSED", "confused", "专注桌面声场陪伴")
    sound, = commands(messages, "PLAY_TTS_OR_CHIME")
    assert sound["chime"] == "reject" and sound["tts_url"] is None and sound["tts_text"] is None
    assert persisted(machine) == before and machine.state.playback_revision == 0


@pytest.mark.parametrize(("text", "intent", "field", "value"), [
    ("以后关灯看书放电音", "LONG_TERM_PREF", "light", "DARK"),
    ("以后办公听Lo-Fi", "LONG_TERM_PREF", "profile", "lofi_beats"),
    ("以后写代码给我放 R&B", "LONG_TERM_PREF", "profile", "rnb_soul"),
    ("放点说唱", "ONE_SHOT_PLAY", "profile", "hiphop_rap"),
    ("来首民谣", "ONE_SHOT_PLAY", "profile", "folk_acoustic"),
    ("摇滚", "ONE_SHOT_PLAY", "profile", "rock_band"),
    ("换成古典钢琴", "ONE_SHOT_PLAY", "profile", "piano_calm"),
    ("放木吉他弹唱", "ONE_SHOT_PLAY", "profile", "folk_acoustic"),
    ("放邓紫棋的喜欢你", "ONE_SHOT_PLAY", "profile", "folk_acoustic"),
    ("看书时保持安静", "LONG_TERM_PREF", "profile", "SILENCE"),
    ("临时来首孙燕姿", "ONE_SHOT_PLAY", "profile", "upbeat_pop"),
    ("临时来首周杰伦", "ONE_SHOT_PLAY", "profile", None),
    ("放首遇见", "ONE_SHOT_PLAY", "profile", "upbeat_pop"),
    ("放首年少有为", "ONE_SHOT_PLAY", "profile", "upbeat_pop"),
    ("放首特别的人", "ONE_SHOT_PLAY", "profile", "rnb_soul"),
    ("放首李荣浩的模特", "ONE_SHOT_PLAY", "profile", "rnb_soul"),
    ("先放一首光年之外", "ONE_SHOT_PLAY", "track", "光年之外"),
    ("放首泡沫", "ONE_SHOT_PLAY", "profile", "rock_band"),
    ("来点木吉他", "ONE_SHOT_PLAY", "profile", "acoustic_jazz"),
    ("节奏再轻快一点", "TUNE_DIMENSION", "dimension", "ENERGY_UP"),
    ("燃一点", "TUNE_DIMENSION", "dimension", "ENERGY_UP"),
    ("慢一点", "TUNE_DIMENSION", "dimension", "ENERGY_DOWN"),
    ("不要歌词", "TUNE_DIMENSION", "dimension", "VOCAL_OFF"),
    ("来点白噪音", "AMBIENT_CONTROL", "ambient_layer", "campfire"),
    ("换回刚才看书听的歌", "HISTORY_RECALL", "context_activity", "STUDY"),
    ("我先写 25 分钟代码叫我", "FOCUS_TIMER", "context_activity", "CODING"),
    ("我学二十五分钟叫我", "FOCUS_TIMER", "context_activity", "STUDY"),
    ("专注一分三十秒", "FOCUS_TIMER", "seconds", 90),
    ("专注十五秒后提醒我休息", "FOCUS_TIMER", "context_activity", None),
    ("打开安静书房模式", "QUIET_DUCKING_MODE", "enabled", True),
    ("关闭交谈闪避", "QUIET_DUCKING_MODE", "enabled", False),
    ("嘘，别放了", "PLAYBACK_CONTROL", "action", "PAUSE"),
    ("恢复", "PLAYBACK_CONTROL", "action", "RESUME"),
    ("音量调低", "PLAYBACK_CONTROL", "action", "VOLUME_DOWN"),
    ("音量调高", "PLAYBACK_CONTROL", "action", "VOLUME_UP"),
])
def test_offline_vocabulary(text, intent, field, value):
    decision = local_route(text)
    assert decision.intent == intent and getattr(decision, field) == value
    assert 0 < len(decision.reply_tts) <= 15


def test_quiet_mode_and_voice_volume_survive_heartbeat(rig):
    machine, _ = rig
    say(machine, "开启安静书房模式")
    assert machine.state.study_quiet_ducking and persisted(machine)["study_quiet_ducking"]
    machine.on_serial(machine.mock_telemetry, "COM-test")
    say(machine, "音量调高")
    machine.on_serial(machine.mock_telemetry, "COM-test")
    assert machine.state.esp32.vol == machine.state.oled_state.vol == 80
    say(machine, "关闭安静书房模式")
    assert not machine.state.study_quiet_ducking and not persisted(machine)["study_quiet_ducking"]


def cloud_app(paths, handler):
    settings = Settings(LLM_API_BASE="https://mock.invalid/v1/", LLM_API_KEY="test-key",
                        LLM_MODEL="test-router", ASR_MODEL="test-asr")
    return create_app(settings, library_dir=paths[0], memory_path=paths[1], hardware=False,
                      http_transport=httpx.MockTransport(handler))


def test_remote_asr_routes_once_and_validates_model(paths):
    calls = []
    def provider(request):
        calls.append(request.url.path)
        assert request.headers["Authorization"] == "Bearer test-key"
        assert request.extensions["timeout"]["read"] == 6
        if request.url.path == "/v1/audio/transcriptions":
            assert b"test-asr" in request.content and b'filename="voice.webm"' in request.content
            assert b"recorded audio" in request.content
            return httpx.Response(200, json={"text": "听一段松弛的节拍"})
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        assert body["model"] == "test-router" and body["messages"][-1]["content"] == "听一段松弛的节拍"
        content = {"intent": "ONE_SHOT_PLAY", "profile": "lofi_beats", "reply_tts": "好" * 24}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(content)}}]})

    with TestClient(cloud_app(paths, provider)) as client:
        result = client.post("/api/voice/transcribe", files={"file": ("voice.webm", b"recorded audio", "audio/webm")}).json()
        assert result["status"] == "ok" and result["text"] == "听一段松弛的节拍"
        assert result["route"]["intent"] == "ONE_SHOT_PLAY" and len(result["route"]["reply_tts"]) == 15
        state = client.get("/api/state").json()
        assert state["current_profile"] == "lofi_beats" and state["playback_revision"] == 1
        assert calls == ["/v1/audio/transcriptions", "/v1/chat/completions"]


@pytest.mark.parametrize("failure", ["timeout", "invalid_json", "invalid_command", "http_error"])
def test_remote_fallback_publishes_thinking_first(paths, failure):
    observed = []
    def failed(request):
        observed.append(machine.state.oled_state.oled_cue)
        if failure == "timeout":
            raise httpx.ReadTimeout("offline", request=request)
        if failure == "http_error":
            return httpx.Response(503)
        content = "{" if failure == "invalid_json" else '{"intent": "LONG_TERM_PREF"}'
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})
    with TestClient(cloud_app(paths, failed)) as client:
        machine = client.app.state.machine
        with client.websocket_connect("/ws") as ws:
            assert ws.receive_json()["type"] == "STATE_SNAPSHOT"
            ws.send_json({"type": "USER_UTTERANCE_TEXT", "payload": {"text": "背景叠一层窗外雨声"}})
            snapshots, logs = [], []
            while not snapshots or not snapshots[-1]["rain_enabled"]:
                msg = ws.receive_json()
                if msg["type"] == "STATE_SNAPSHOT":
                    snapshots.append(msg["payload"])
                if msg["type"] == "BRAIN_LOG":
                    logs.append(msg["payload"]["message"])
            assert snapshots[0]["oled_state"]["oled_cue"] == "THINKING"
            assert snapshots[-1]["ambient_layer"] == "rain"
            assert observed == ["THINKING"] and any("本地规则" in log for log in logs)


def test_pause_supersedes_pending_cloud_playback_on_same_socket(paths):
    release = Event()

    async def slow(request):
        assert await asyncio.to_thread(release.wait, 5)
        decision = {"intent": "PLAYBACK_CONTROL", "action": "RESUME", "reply_tts": "继续播放"}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(decision)}}]})

    with TestClient(cloud_app(paths, slow)) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "USER_UTTERANCE_TEXT", "payload": {"text": "恢复音乐"}})
        while True:
            msg = ws.receive_json()
            if msg["type"] == "STATE_SNAPSHOT" and msg["payload"]["oled_state"]["oled_cue"] == "THINKING":
                break
        ws.send_json({"type": "SET_PLAYING", "request_id": "pause", "payload": {"playing": False}})
        while (msg := ws.receive_json()).get("request_id") != "pause":
            assert msg["type"] != "AUDIO_COMMAND"
        assert not msg["payload"]["playing"]
        release.set()
        while True:
            msg = ws.receive_json()
            assert msg["type"] != "AUDIO_COMMAND"
            if msg["type"] == "BRAIN_LOG" and "较早的播放指令" in msg["payload"]["message"]:
                break
        assert not client.get("/api/state").json()["playing"]


def test_slow_request_allows_sensor_events_on_same_socket(paths):
    release = Event()
    async def slow(request):
        await asyncio.to_thread(release.wait, 3)
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"intent":"OUT_OF_SCOPE","reply_tts":"不应播报"}'}}]})
    with TestClient(cloud_app(paths, slow)) as client, client.websocket_connect("/ws") as ws:
        ws.receive_json()
        ws.send_json({"type": "USER_UTTERANCE_TEXT", "payload": {"text": "百科问答"}})
        while True:
            msg = ws.receive_json()
            if msg["type"] == "STATE_SNAPSHOT" and msg["payload"]["oled_state"]["oled_cue"] == "THINKING":
                break
        ws.send_json({"type": "MOCK_INJECT", "payload": {"dist_cm": 31}})
        while True:
            msg = ws.receive_json()
            assert msg["type"] != "AUDIO_COMMAND"
            if msg["type"] == "STATE_SNAPSHOT" and msg["payload"]["esp32"]["dist_cm"] == 31:
                break
        release.set()
        while True:
            msg = ws.receive_json()
            if msg["type"] == "AUDIO_COMMAND":
                assert msg["payload"]["chime"] == "reject" and msg["payload"]["tts_url"] is None
                break


@pytest.mark.parametrize("cloud,reason", [(False, "no_api_key"), (True, "asr_unavailable")])
def test_asr_fallback_does_not_route_twice(paths, cloud, reason):
    calls = []
    def timeout(request):
        calls.append(request.url.path)
        raise httpx.ReadTimeout("offline", request=request)
    app = cloud_app(paths, timeout) if cloud else create_app(Settings(), library_dir=paths[0], memory_path=paths[1], hardware=False)
    with TestClient(app) as client:
        result = client.post("/api/voice/transcribe", files={"file": ("mic.webm", b"sound")}).json()
        assert result == {"status": "browser_fallback", "reason": reason, "text": "", "route": None}
        assert calls == (["/v1/audio/transcriptions"] if cloud else [])
        assert client.get("/api/state").json()["playback_revision"] == 0


def test_edge_tts_http_lru_and_offline(paths, monkeypatch):
    calls = []
    class Speech:
        def __init__(self, text, voice):
            assert voice == "zh-CN-XiaoxiaoNeural"
            calls.append(text)
            self.text = text

        async def stream(self):
            if self.text == "离线":
                raise TimeoutError
            await asyncio.sleep(0)
            yield {"type": "WordBoundary"}
            yield {"type": "audio", "data": b"MP3"}
            yield {"type": "audio", "data": b" audio"}

    monkeypatch.setattr(asr_tts.edge_tts, "Communicate", Speech)
    app = create_app(Settings(), library_dir=paths[0], memory_path=paths[1], hardware=False)
    with TestClient(app) as client:
        for _ in range(2):
            res = client.get("/api/voice/tts", params={"text": "继续播放"})
            assert res.content == b"MP3 audio" and res.headers["content-type"] == "audio/mpeg"
        assert calls == ["继续播放"]
        assert client.get("/api/voice/tts", params={"text": "长" * 16}).status_code == 422
        res = client.get("/api/voice/tts", params={"text": "离线"})
        assert res.status_code == 204 and res.headers["x-audio-fallback"] == "chime"
        async def fill():
            voice = client.app.state.machine.voice
            await asyncio.gather(*(voice.synthesize("同时请求") for _ in range(3)))
            for i in range(64):
                await voice.synthesize(str(i))
            assert len(voice.cache) == 64 and "继续播放" not in voice.cache
        client.portal.call(fill)
        assert calls.count("同时请求") == 1
