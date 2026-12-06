import asyncio
import json
import shutil
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import schemas as s
from backend.app import create_app
from backend.brain.llm_router import LlmRouter, RouteDecision, local_route
from backend.config import ROOT, Settings
from backend.library_scanner import LibraryScanner
from backend.perception.gesture_reflex import GestureReflex, compatible, cosine, finger_extension, hand_signature
from backend.tests.test_task03_fastbrain import camera_clock, landmarks, reply, rig_factory
from backend.voice.text import normalize_utterance


def hovering_hand(extended):
    face, hand = landmarks()
    # Each chain starts at the metacarpal. Only the chosen fingers are straight.
    for finger, base in enumerate(range(1, 21, 4)):
        if finger == 0 and finger in extended:
            joints = [[-7, -13, 0], [-14, -26, 1], [-21, -39, 2]]
        elif finger in extended:
            joints = [[0, -17, 0], [1, -31, 1], [2, -43, 2]]
        else:
            joints = [[0, -15, 0], [3, -10, 6], [1, -3, 4]]
        hand[base + 1:base + 4] = hand[base] + joints
    if extended == {2, 3, 4}:  # OK: the curved thumb and index meet at the tips.
        hand[4] = hand[8] = (hand[1] + hand[5]) / 2 + [-9, -5, 3]
    # 225 × 150 pixels from the lips is three eye spans at this scale.
    hand += (face[13] + face[14]) / 2 - hand[8] + [225, 150, 0]
    return face, hand


@pytest.mark.parametrize("extended", [{0}, set(), {1, 2}, {2, 3, 4}, set(range(5))],
                         ids=["thumbs-up", "fist", "v", "ok", "open-palm"])
def test_hover_holds_through_independent_depth_noise_and_usb_delay(extended):
    face, hand = hovering_hand(extended)
    rng = np.random.default_rng(42)
    reflex = GestureReflex()
    now = 0.
    for i in range(10):
        now += 0.13 if i == 5 else 1 / 32
        noisy = hand.copy()
        noisy[:, :2] += rng.uniform(-7, 7, 2) + rng.uniform(-0.35, 0.35, (21, 2))
        noisy[:, 2] += rng.uniform(-25, 25, 21)
        face[:, 2] = rng.uniform(-100, 100, len(face))
        pose = hand_signature(noisy, face)
        assert pose.lip_dist == pytest.approx(3.0, abs=0.15)
        reflex.observe(pose, gaze=True, now=now, refs=[])
        assert reflex.stability == pytest.approx((i + 1) / 10)
    held = reflex.capture(now)
    assert held is not None and len(held.vector) == 66 and len(held.fingers) == 5
    # The camera keeps delivering empty frames while the speaker finishes the sentence.
    for _ in range(125):
        now += 1 / 32
        reflex.observe(None, gaze=True, now=now, refs=[])
    assert reflex.capture(now) is not None
    assert reflex.capture(now + 0.7) is None


def test_thumb_and_lip_zone_separate_otherwise_similar_poses():
    face, thumb = hovering_hand({0})
    _, fist = hovering_hand(set())
    raised, closed = hand_signature(thumb, face), hand_signature(fist, face)
    assert raised.fingers[0] - closed.fingers[0] > 0.5
    assert raised.fingers[1:] == pytest.approx(closed.fingers[1:])
    reflex = GestureReflex()
    for i in range(10):
        reflex.observe(raised, gaze=True, now=i / 32, refs=[])
    item = reflex.capture(9 / 32).bind("NEXT_TRACK", "下一首")
    assert not compatible(closed, item)
    moved = hand_signature(thumb - [360, 60, 0], face)
    assert compatible(moved, item) and cosine(moved.vector, item.pose_vector) > 0.92
    assert not compatible(hand_signature(thumb - [225, 150, 0], face), item)


def test_signature_uses_only_planar_face_geometry_and_bounded_proximity():
    face, hand = hovering_hand({1, 2})
    pose = hand_signature(hand, face)
    relative = (hand - hand[0]) / np.linalg.norm(hand[0] - hand[9])
    relative[:, 2] *= 0.25
    lip_xy = (hand[8, :2] - (face[13, :2] + face[14, :2]) / 2) / np.linalg.norm(face[33, :2] - face[263, :2])
    proximity = np.array([*lip_xy, 1.]) * 0.55 / (1 + np.linalg.norm(lip_xy))
    expected = np.concatenate((relative.ravel(), proximity))
    face[:, 2] = np.arange(len(face)) * 10
    assert np.linalg.norm(proximity) <= 0.55 and pose.vector == pytest.approx(expected / np.linalg.norm(expected))
    assert hand_signature(hand, face).vector == pytest.approx(pose.vector)


def test_old_four_finger_templates_match_and_remain_overwritable(rig_factory):
    rig, _ = rig_factory()
    m = rig.machine
    rig.face, rig.hand = hovering_hand({1, 2})
    face, hand = rig.face, rig.hand
    rel = (hand - hand[0]) / np.linalg.norm(hand[0] - hand[9])
    offset = (hand[8] - (face[13] + face[14]) / 2) / np.linalg.norm(face[33] - face[263])
    raw = np.concatenate((rel.ravel(), offset))
    old = s.GestureReflexItem(id="old", label="剪刀手", pose_vector=(raw / np.linalg.norm(raw)).tolist(),
                              action="PAUSE_MUTE", learned_from_utterance="暂停",
                              finger_shape=tuple(finger_extension(hand)[1:]), lip_distance_range=(2.9, 3.1))
    assert not {"bound_decision", "bound_tracks", "command_summary"}.intersection(old.model_dump())
    m.memory.store_reflex(old)
    m.sync_memory()
    m.play(True)
    rig.frames(13)
    assert not m.state.playing and m.vision.capture().gesture.same_pose(old)
    m.trigger_reflex(old.model_copy(update={"action": "NEXT_TRACK"}))
    assert m.state.playback_revision == 1
    asyncio.run(m.utterance("继续播放"))
    fresh, = m.state.reflexes
    assert fresh.id != old.id and fresh.action == "REPLAY_COMMAND"


def test_frontal_gate_and_chin_distance_protect_shush(rig_factory):
    rig, messages = rig_factory()
    m = rig.machine
    rig.frames(15)
    asyncio.run(m.utterance("暂停"))
    shush, = m.state.reflexes
    rig.hand[:, 1] += 40
    assert not compatible(hand_signature(rig.hand, rig.face), shush)
    m.play(True)
    rig.clock[0] += 3
    rig.frames(12)
    rig.face[1, 1] += 55  # Read a book with the same finger back at the lips.
    rig.hand[:, 1] -= 40
    rig.frames(16)
    assert m.state.playing and not m.state.gaze_active
    assert not any("无声手势" in msg["payload"].get("message", "") for msg in messages)


def local_catalog(machine, tmp_path, results):
    shutil.copyfile(ROOT / "audio_library" / "manifest.json", tmp_path / "manifest.json")
    machine.library = LibraryScanner(tmp_path)
    search = AsyncMock(return_value=results)
    machine.netease = SimpleNamespace(enabled=True, status=lambda: {"syncing": False}, search=search)
    return search


def silent_replay(rig, messages, item, monkeypatch):
    m = rig.machine
    forbid = AsyncMock(side_effect=AssertionError("无声重放调用了路由或检索"))
    monkeypatch.setattr(m.router, "route", forbid)
    monkeypatch.setattr(m, "resolve_tracks", forbid)
    rig.frame(hand=False)
    rig.clock[0] += 3
    messages.clear()
    rig.frame()
    start = rig.clock[0]
    rig.frames(8)
    assert not any("无声手势" in msg["payload"].get("message", "") for msg in messages)
    rig.frame()
    assert rig.clock[0] - start == pytest.approx(9 / 32)
    assert rig.clock[0] - start < 0.300
    logs = [msg["payload"]["message"] for msg in messages if msg["type"] == "BRAIN_LOG"
            and msg["payload"]["brain"] == "FAST_BRAIN"]
    assert f"无声手势 · {item.label} → {item.command_summary}" in logs
    assert not any(msg["payload"].get("command") == "PLAY_TTS_OR_CHIME" for msg in messages)
    forbid.assert_not_awaited()


@pytest.mark.parametrize("words,intent,summary", [
    ("叠加窗外雨声", "AMBIENT_CONTROL", "叠加雨声"),
    ("临时放首晴天", "ONE_SHOT_PLAY", "临时点播 · 晴天"),
    ("继续播放", "PLAYBACK_CONTROL", "继续播放"),
    ("专注 15 秒后提醒我休息", "FOCUS_TIMER", "专注 15s"),
    ("以后看书给我放陶喆", "LONG_TERM_PREF", "R&B · 律动 · 陶喆"),
    ("调高音量", "PLAYBACK_CONTROL", "调高音量"),
    ("节奏再轻快一点", "TUNE_DIMENSION", "提高能量"),
    ("开启交谈闪避", "QUIET_DUCKING_MODE", "开启交谈闪避"),
    ("换回刚才看书听的歌", "HISTORY_RECALL", "回播历史曲目"),
])
def test_successful_command_replays_on_tenth_frame_from_saved_decision(
        rig_factory, tmp_path, monkeypatch, words, intent, summary):
    rig, messages = rig_factory()
    m = rig.machine
    sunny = s.Track(title="周杰伦 - 晴天", url="/api/netease/stream/101")
    tao = [s.Track(title=f"陶喆 - {title}", url=f"/api/netease/stream/{n}")
           for n, title in enumerate(("普通朋友", "爱很简单"), 201)]
    tracks = tao if intent == "LONG_TERM_PREF" else [sunny] if intent == "ONE_SHOT_PLAY" else []
    search = local_catalog(m, tmp_path, tracks)
    if intent == "HISTORY_RECALL":
        m.one_shot("upbeat_pop", sunny, "测试播放记录")
    rig.face, rig.hand = hovering_hand({1, 2})
    rig.frames(14)
    rig.frames(100, hand=False)  # Hold ends more than three seconds before the command arrives.
    decision = asyncio.run(m.utterance(words))
    item, = m.state.reflexes
    assert decision.intent == intent and item.action == "REPLAY_COMMAND"
    assert item.command_summary == summary and item.bound_tracks == tracks
    assert RouteDecision.model_validate(item.bound_decision) == decision
    assert s.MemoryState.model_validate_json(m.memory.path.read_bytes()).reflexes == [item]
    if tracks:
        query, limit = ("陶喆", 5) if intent == "LONG_TERM_PREF" else ("晴天", 1)
        search.assert_awaited_once_with(query, limit)
    else:
        search.assert_not_awaited()

    if intent == "LONG_TERM_PREF":
        m.apply_route(local_route("以后看书放爵士"), m.state.activity, [])
    elif intent == "FOCUS_TIMER":
        m.apply_route(local_route("取消专注计时"), m.state.activity, [])
    elif intent == "AMBIENT_CONTROL":
        m.apply_route(local_route("关闭环境音"), m.state.activity, [])
    elif intent == "QUIET_DUCKING_MODE":
        m.apply_route(local_route("关闭交谈闪避"), m.state.activity, [])
    elif intent == "ONE_SHOT_PLAY":
        m.next()
    m.play(False)
    before = m.state.esp32.vol
    search.reset_mock()
    rig.hand += [-300, -60, 0]  # Another comfortable hovering position.
    silent_replay(rig, messages, item, monkeypatch)
    search.assert_not_awaited()
    state = m.state
    if intent == "AMBIENT_CONTROL":
        assert state.rain_enabled and state.ambient_layer == "rain"
    elif intent in ("ONE_SHOT_PLAY", "HISTORY_RECALL"):
        assert state.playing and state.current_track == sunny
    elif intent == "FOCUS_TIMER":
        assert state.focus_remaining_s == 15
    elif intent == "LONG_TERM_PREF":
        assert state.current_track == tao[0] and m.memory.preferred_edge(state.activity, state.light_level).custom_tracks == tao
    elif intent == "TUNE_DIMENSION":
        assert state.playing and state.working_memory.active
    elif intent == "QUIET_DUCKING_MODE":
        assert state.study_quiet_ducking
    elif decision.action == "VOLUME_UP":
        assert state.esp32.vol == before + 10
    else:
        assert state.playing


def test_overwrite_and_late_visual_name_only_touch_current_id(rig_factory, monkeypatch):
    started, release = asyncio.Event(), asyncio.Event()
    name_calls = 0
    requests = []

    async def provider(request):
        nonlocal name_calls
        body = json.loads(request.content)
        requests.append(body["model"])
        if body["model"] == "test-router":
            return reply(local_route(body["messages"][-1]["content"]).model_dump(mode="json"))
        if '"activity"' in body["messages"][0]["content"][0]["text"]:
            return reply({"activity": "NONE", "confidence": 1.0})
        name_calls += 1
        if name_calls == 1:
            started.set()
            await release.wait()
            return reply({"label": "过期命名"})
        return reply({"label": "剪刀手"})

    rig, messages = rig_factory(provider)
    m = rig.machine
    rig.face, rig.hand = hovering_hand({1, 2})

    async def teach():
        rig.frames(14)
        await m.utterance("下一首")
        first, = m.state.reflexes
        assert first.action == "NEXT_TRACK"
        await started.wait()
        rig.frame(hand=False)
        rig.hand += [-100, 30, 0]
        rig.frames(10)
        await m.utterance("叠加窗外雨声")
        second, = m.state.reflexes
        assert first.id != second.id
        release.set()
        await asyncio.gather(*m.vision.names)
        return second

    second = asyncio.run(teach())
    renamed, = m.state.reflexes
    assert renamed == second.model_copy(update={"label": "剪刀手"})
    assert renamed.command_summary == "叠加雨声" and renamed.bound_decision["intent"] == "AMBIENT_CONTROL"
    assert s.MemoryState.model_validate_json(m.memory.path.read_bytes()).reflexes == [renamed]
    assert any("覆盖" in msg["payload"].get("message", "") for msg in messages)
    revision = m.state.playback_revision
    m.apply_route(local_route("关闭环境音"), m.state.activity, [])
    before = list(requests)

    async def replay_in_new_position():
        rig.hand += [-150, 0, 0]
        silent_replay(rig, messages, renamed, monkeypatch)
        assert m.vision.scene_job is None

    asyncio.run(replay_in_new_position())
    assert requests == before
    assert m.state.rain_enabled and m.state.playback_revision == revision and name_calls == 2


def test_named_track_and_visual_label_survive_restart_without_search(rig_factory, tmp_path, monkeypatch):
    def provider(request):
        if json.loads(request.content)["model"] == "test-router":
            return reply({"intent": "ONE_SHOT_PLAY", "track": "晴天", "profile": "upbeat_pop"})
        return reply({"label": "点赞"})

    rig, _ = rig_factory(provider)
    track = s.Track(title="周杰伦 - 晴天", url="/api/netease/stream/105", preview=True)
    search = local_catalog(rig.machine, tmp_path, [track])
    rig.face, rig.hand = hovering_hand({0})

    async def teach():
        rig.frames(14)
        await rig.machine.utterance("放首晴天")
        await asyncio.gather(*rig.machine.vision.names)

    asyncio.run(teach())
    search.assert_awaited_once_with("晴天", 1)
    restarted, messages = rig_factory()
    m = restarted.machine
    item, = m.state.reflexes
    assert (item.label, item.command_summary, item.bound_tracks) == ("点赞", "临时点播 · 晴天", [track])
    assert RouteDecision.model_validate(item.bound_decision).track == "晴天"
    m.next()
    restarted.face, restarted.hand = hovering_hand({0})
    restarted.frames(4, hand=False)
    monkeypatch.setattr(m, "match_request", lambda *args: pytest.fail("已缓存的点播不应重搜曲库"))
    silent_replay(restarted, messages, item, monkeypatch)
    assert m.state.playing and m.state.current_track == track


@pytest.mark.parametrize("words,feedback", [
    ("今天天气怎么样", ""),
    ("以后看书放查无此人", "暂未找到可播曲目"),
    ("以后看书放陶喆", "暂未找到可播曲目"),
    ("换回刚才打游戏听的歌", "还没有那段播放记录"),
])
def test_unsuccessful_command_never_overwrites_existing_binding(rig_factory, tmp_path, words, feedback):
    rig, _ = rig_factory()
    m = rig.machine
    local_catalog(m, tmp_path, [])
    rig.face, rig.hand = hovering_hand({0})
    rig.frames(14)
    asyncio.run(m.utterance("下一首"))
    original, = m.state.reflexes
    assert m.vision.capture() is not None
    decision = asyncio.run(m.utterance(words))
    assert decision.reply_tts == feedback
    assert m.state.reflexes == [original]
    assert s.MemoryState.model_validate_json(m.memory.path.read_bytes()).reflexes == [original]


@pytest.mark.parametrize("words,normalized,profile,action", [
    ("来首适合夜晚的歌。", "来首适合夜晚的歌。", "folk_acoustic", None),
    ("哪首适合夜晚的歌", "来首适合夜晚的歌", "folk_acoustic", None),
    ("那首适合深夜放松", "来首适合深夜放松", "lofi_beats", None),
    ("来首适合助眠的歌", "来首适合助眠的歌", "piano_calm", None),
    ("来首适合治愈的歌", "来首适合治愈的歌", "piano_calm", None),
    ("来首适合提神的歌", "来首适合提神的歌", "rock_band", None),
    ("来首适合晚上看书的歌", "来首适合晚上看书的歌", "folk_acoustic", None),
    ("写代码太困了来点带劲的", "写代码太困了来点带劲的", "rock_band", None),
    ("换一手", "换一首", None, "NEXT"), ("买一首", "来一首", None, None),
    ("请帮我拿一首", "请帮我来一首", None, None),
])
def test_mood_selection_and_asr_spellings_survive_remote_rejection(words, normalized, profile, action):
    assert normalize_utterance(words) == normalized
    fallback = []
    router = LlmRouter(Settings(LLM_API_KEY="mock"),
                       httpx.MockTransport(lambda _: reply({"intent": "OUT_OF_SCOPE"})))
    offline = local_route(words)
    assert offline.intent == ("PLAYBACK_CONTROL" if action else "ONE_SHOT_PLAY")
    assert (offline.profile, offline.track, offline.action) == (profile, None, action)
    assert asyncio.run(router.route(words, lambda: fallback.append(True))) == offline and fallback == [True]
    assert asyncio.run(router.route("今天天气怎么样", lambda: fallback.append(True))).intent == "OUT_OF_SCOPE"
    assert fallback == [True]


def test_remote_can_use_weather_as_context_for_an_explicit_song_request():
    router = LlmRouter(Settings(LLM_API_KEY="mock"), httpx.MockTransport(
        lambda _: reply({"intent": "ONE_SHOT_PLAY", "profile": "acoustic_jazz"})))
    result = asyncio.run(router.route("今天天气凉，来点暖心的音乐"))
    assert result.intent == "ONE_SHOT_PLAY" and result.profile == "acoustic_jazz"
    assert asyncio.run(router.route("今天天气怎么样")).intent == "OUT_OF_SCOPE"


def test_whisper_outros_are_no_speech_but_explicit_song_title_is_preserved(tmp_path):
    from backend.voice.asr_tts import ASR_PROMPT, CLOUD_HOTWORDS, HOTWORDS

    outros = [
        "欢迎收听。", "感謝收聽", "謝謝觀看！", "感谢观看", "字幕由某某工作室提供",
        "请不吝点赞、订阅、转发及打赏支持本频道", "欢迎收听！感谢收听！",
        "本期视频就分享到这里了,欢迎订阅我的频道哦!",
        "本期視頻就分享到這裡了，歡迎訂閱我的頻道哦！",
        "今天的视频就先到这里啦，我们下期再见！",
        "喜欢的话记得点赞订阅收藏哦！",
        CLOUD_HOTWORDS,
        HOTWORDS,
        ASR_PROMPT,
        "播放、暂停、下一首",
        "邓紫棋、林俊杰、孙燕姿、李荣浩",
        "RnB、说唱、民谣、爵士",
    ]
    valid = [
        ("放首《欢迎收听》", "欢迎收听"),
        ("现在临时放首《江南》", "江南"),
        ("来一首适合夜晚的歌", None),
    ]
    transcripts = iter([*outros, *(item[0] for item in valid)])
    stages = []

    def gateway(request):
        stages.append(request.url.path)
        if request.url.path.endswith("/transcriptions"):
            return httpx.Response(200, json={"text": next(transcripts)})
        content = json.loads(request.content)["messages"][-1]["content"]
        if "欢迎收听" in content:
            return reply({"intent": "ONE_SHOT_PLAY", "track": "欢迎收听"})
        if "江南" in content:
            return reply({"intent": "ONE_SHOT_PLAY", "track": "江南", "profile": "upbeat_pop"})
        return reply({"intent": "ONE_SHOT_PLAY", "profile": "folk_acoustic"})

    app = create_app(Settings(LLM_API_KEY="mock", ASR_MODEL="whisper-1"), hardware=False,
                     memory_path=tmp_path / "memory.json", http_transport=httpx.MockTransport(gateway))
    with TestClient(app) as client:
        clip = {"file": ("clip.webm", b"audio", "audio/webm")}
        for _ in outros:
            assert client.post("/api/voice/transcribe", files=clip).json() == {
                "status": "no_speech", "reason": "empty_transcript", "text": "", "route": None}
        assert stages == ["/v1/audio/transcriptions"] * len(outros)
        for _, expected_track in valid:
            result = client.post("/api/voice/transcribe", files=clip).json()
            assert result["status"] == "ok" and result["route"]["track"] == expected_track
