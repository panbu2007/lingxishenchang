import asyncio
import base64
import io
import json
import shutil
import wave
from unittest.mock import AsyncMock, Mock

import httpx
import pyncm
import pytest
from fastapi.testclient import TestClient

from backend import schemas as s
from backend.app import create_app
from backend.brain.llm_router import LlmRouter, local_route
from backend.config import ROOT, Settings
from backend.netease.client import _session
from backend.voice.text import normalize_utterance


@pytest.fixture
def wav():
    data = io.BytesIO()
    with wave.open(data, "wb") as clip:
        clip.setparams((1, 2, 16000, 0, "NONE", "PCM"))
        clip.writeframes(b"\x20\x00" * 320)
    return data.getvalue()


@pytest.fixture
def make_app(tmp_path, wav):
    library = tmp_path / "library"
    library.mkdir()
    shutil.copyfile(ROOT / "audio_library" / "manifest.json", library / "manifest.json")
    for profile, title in [("upbeat_pop", "晴天"), ("acoustic_jazz", "夜曲"), ("piano_calm", "钢琴")]:
        (library / profile).mkdir()
        (library / profile / f"{title}.wav").write_bytes(wav)

    def build(provider=None, *, cdn_transport=None, **models):
        settings = Settings(LLM_API_BASE="https://mock.invalid/v1/", LLM_API_KEY="test" if provider else "", **models)
        return create_app(settings, hardware=False, memory_path=tmp_path / "memory.json", library_dir=library,
                          http_transport=httpx.MockTransport(provider) if provider else None, cdn_transport=cdn_transport)
    return build


def completion(content):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_model_chains_keep_first_occurrence_and_are_opt_in():
    assert Settings().asr_model_chain() == ["qwen3-omni-flash"]
    assert Settings().llm_model_chain() == ["gpt-4.1"]
    settings = Settings(ASR_FALLBACK_MODELS=" whisper-1, ,qwen3-omni-flash,gemini-2.5-flash, whisper-1 ",
                        LLM_FALLBACK_MODELS="qwen-plus, gpt-4.1, qwen-plus,, gemini-2.5-flash")
    assert settings.asr_model_chain() == ["qwen3-omni-flash", "whisper-1", "gemini-2.5-flash"]
    assert settings.llm_model_chain() == ["gpt-4.1", "qwen-plus", "gemini-2.5-flash"]


def test_gemini_transcribes_wav_and_routes_normalized_text_once(make_app, wav):
    stages = []

    def gateway(request):
        assert request.url.path == "/v1/chat/completions" and request.headers["Authorization"] == "Bearer test"
        body = json.loads(request.content)
        assert body["model"] == "gemini-2.5-flash"
        content = body["messages"][-1]["content"]
        if isinstance(content, list):
            stages.append("asr")
            assert request.extensions["timeout"]["read"] == 8
            prompt, audio = content
            assert prompt["type"] == "text" and all(t in prompt["text"] for t in ("简体中文", "邓紫棋", "NONE"))
            assert audio == {"type": "image_url", "image_url": {"url": "data:audio/wav;base64," + base64.b64encode(wav).decode()}}
            return completion("現在臨時放手晴天")
        stages.append("route")
        assert body["response_format"] == {"type": "json_object"} and content == "现在临时放首晴天"
        return completion('{"intent":"ONE_SHOT_PLAY","profile":"upbeat_pop","track":"晴天"}')

    with TestClient(make_app(gateway, ASR_MODEL="gemini-2.5-flash", LLM_MODEL="gemini-2.5-flash")) as client:
        result = client.post("/api/voice/transcribe", files={"file": ("speech.wav", wav, "audio/wav")}).json()
        assert result["status"] == "ok" and result["text"] == "现在临时放首晴天"
        assert result["route"]["intent"] == "ONE_SHOT_PLAY" and stages == ["asr", "route"]
        snapshot = client.get("/api/state").json()
        assert snapshot["playing"] and snapshot["current_track"]["title"] == "晴天" and snapshot["playback_revision"] == 1


@pytest.mark.parametrize("reply", ["NONE", " “Ｎｏｎｅ。” ", "...？！", "  ", "", None])
def test_silence_is_never_routed(make_app, wav, monkeypatch, reply):
    models = []

    def gateway(request):
        models.append(json.loads(request.content)["model"])
        return completion(reply)

    with TestClient(make_app(gateway, ASR_FALLBACK_MODELS="whisper-1,gemini-2.5-flash")) as client:
        route = AsyncMock(side_effect=AssertionError("空语音不能路由"))
        monkeypatch.setattr(client.app.state.machine, "route_utterance", route)
        result = client.post("/api/voice/transcribe", files={"file": ("speech.wav", wav, "audio/wav")}).json()
        assert result == {"status": "no_speech", "reason": "empty_transcript", "text": "", "route": None}
        route.assert_not_awaited()
        assert models == ["qwen3-omni-flash"]


def test_empty_audio_skips_both_remote_calls(make_app):
    with TestClient(make_app(lambda request: pytest.fail("空文件不能调用网关"))) as client:
        result = client.post("/api/voice/transcribe", files={"file": ("speech.wav", b"", "audio/wav")}).json()
        assert result["status"] == "no_speech" and result["route"] is None


@pytest.mark.parametrize(("sample_width", "sample"), [(2, b"\0\0"), (1, b"\x80"), (2, b"\x18\x00\xe8\xff")])
def test_digital_silence_skips_asr_and_cannot_trigger_playback(make_app, sample_width, sample):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as clip:
        clip.setparams((1, sample_width, 16000, 0, "NONE", "PCM"))
        clip.writeframes(sample * (16000 // (len(sample) // sample_width)))

    def unexpected_request(request):
        pytest.fail("全静音或微弱底噪 PCM 不应触发转写或播控路由")

    with TestClient(make_app(unexpected_request, ASR_FALLBACK_MODELS="whisper-1,gemini-2.5-flash")) as client:
        result = client.post("/api/voice/transcribe", files={"file": ("silent.wav", buffer.getvalue(), "audio/wav")}).json()
        assert result == {"status": "no_speech", "reason": "empty_transcript", "text": "", "route": None}


@pytest.mark.parametrize(("model", "filename", "declared", "mime"), [
    ("gemini-2.5-flash", "speech.bin", "audio/x-wav", "audio/wav"),
    ("other-audio", "speech.bin", "audio/webm;codecs=opus", "audio/webm"),
    ("other-audio", "speech.MP3", "application/octet-stream", "audio/mpeg"),
    ("gemini-2.5-flash", "speech.ogg", "audio/ogg", "audio/ogg"),
    ("gemini-2.5-flash", "speech.m4a", "application/octet-stream", "audio/mp4"),
])
def test_chat_audio_mime(make_app, model, filename, declared, mime):
    def gateway(request):
        assert request.url.path == "/v1/chat/completions"
        parts = json.loads(request.content)["messages"][0]["content"]
        assert parts[1]["image_url"]["url"] == f"data:{mime};base64,AQID"
        return completion("NONE")

    with TestClient(make_app(gateway, ASR_MODEL=model)) as client:
        assert client.post("/api/voice/transcribe", files={"file": (filename, b"\1\2\3", declared)}).json()["status"] == "no_speech"


@pytest.mark.parametrize(("filename", "declared", "mime", "audio_format"), [
    ("speech.wav", "audio/x-wav", "audio/wav", "wav"),
    ("speech.MP3", "application/octet-stream", "audio/mpeg", "mp3"),
    ("speech.webm", "audio/webm;codecs=opus", "audio/webm", "webm"),
    ("speech.ogg", "audio/ogg", "audio/ogg", "ogg"),
    ("speech.m4a", "audio/mp4", "audio/mp4", "mp4"),
])
def test_omni_input_audio_transcribes_and_routes(make_app, filename, declared, mime, audio_format):
    calls = []

    def gateway(request):
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        calls.append(body["model"])
        content = body["messages"][-1]["content"]
        if body["model"] == "qwen3-omni-flash":
            assert request.extensions["timeout"]["read"] == 8
            audio, prompt = content
            assert audio == {"type": "input_audio", "input_audio": {"data": f"data:{mime};base64,AQID", "format": audio_format}}
            assert prompt["type"] == "text" and all(word in prompt["text"] for word in ("简体中文", "NONE", "邓紫棋"))
            return completion("輕一點")
        assert content == "轻一点"
        return completion('{"intent":"PLAYBACK_CONTROL","action":"VOLUME_DOWN"}')

    with TestClient(make_app(gateway, ASR_FALLBACK_MODELS="whisper-1")) as client:
        result = client.post("/api/voice/transcribe", files={"file": (filename, b"\1\2\3", declared)}).json()
        assert result["status"] == "ok" and result["text"] == "轻一点" and result["route"]["action"] == "VOLUME_DOWN"
    assert calls == ["qwen3-omni-flash", "gpt-4.1"]


@pytest.mark.parametrize("first_failure", [503, 400, "timeout", "malformed"])
def test_asr_replays_one_upload_across_three_models_and_routes_once(make_app, wav, first_failure):
    calls = []
    uri = "data:audio/wav;base64," + base64.b64encode(wav).decode("ascii")

    def gateway(request):
        if request.url.path == "/v1/audio/transcriptions":
            calls.append("whisper-1")
            assert request.extensions["timeout"]["read"] == 8
            assert b'name="model"\r\n\r\nwhisper-1\r\n' in request.content
            assert b'name="language"\r\n\r\nzh\r\n' in request.content and "邓紫棋".encode() in request.content
            assert b'filename="speech.wav"' in request.content and wav in request.content
            return httpx.Response(429)
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        model, content = body["model"], body["messages"][-1]["content"]
        calls.append(model)
        if model == "qwen3-omni-flash":
            assert content[0]["input_audio"] == {"data": uri, "format": "wav"}
            if first_failure == "timeout":
                raise httpx.ReadTimeout("ASR timeout", request=request)
            if first_failure == "malformed":
                return httpx.Response(200, json={"choices": []})
            return httpx.Response(first_failure)
        if model == "gemini-2.5-flash":
            assert content[1] == {"type": "image_url", "image_url": {"url": uri}}
            assert request.extensions["timeout"]["read"] == 8
            return completion("小点声")
        assert content == "小点声"
        return completion('{"intent":"PLAYBACK_CONTROL","action":"VOLUME_DOWN"}')

    with TestClient(make_app(gateway, ASR_FALLBACK_MODELS="whisper-1, gemini-2.5-flash")) as client:
        before = client.get("/api/state").json()["esp32"]["vol"]
        result = client.post("/api/voice/transcribe", files={"file": ("speech.wav", wav, "audio/wav")}).json()
        assert result["status"] == "ok" and result["text"] == "小点声" and result["route"]["action"] == "VOLUME_DOWN"
        assert client.get("/api/state").json()["esp32"]["vol"] == before - 10
    assert calls == ["qwen3-omni-flash", "whisper-1", "gemini-2.5-flash", "gpt-4.1"]


@pytest.mark.parametrize("statuses", [(401,), (503, 403), (503, 429, 503)])
def test_asr_auth_or_exhaustion_returns_unavailable_without_routing(make_app, wav, statuses):
    calls = []

    def gateway(request):
        if request.url.path == "/v1/audio/transcriptions":
            assert b'name="model"\r\n\r\nwhisper-1\r\n' in request.content
            calls.append("whisper-1")
        else:
            calls.append(json.loads(request.content)["model"])
        return httpx.Response(statuses[len(calls) - 1])

    with TestClient(make_app(gateway, ASR_FALLBACK_MODELS="whisper-1,gemini-2.5-flash")) as client:
        result = client.post("/api/voice/transcribe", files={"file": ("speech.wav", wav, "audio/wav")}).json()
        assert result == {"status": "browser_fallback", "reason": "asr_unavailable", "text": "", "route": None}
    assert calls == ["qwen3-omni-flash", "whisper-1", "gemini-2.5-flash"][:len(statuses)]


@pytest.mark.parametrize("failure", [503, 429, "timeout", "invalid_json", "invalid_command"])
def test_llm_switches_models_without_signalling_local_fallback(failure):
    calls = []

    def gateway(request):
        assert request.url.path == "/v1/chat/completions" and request.extensions["timeout"]["read"] == 6
        body = json.loads(request.content)
        calls.append(body["model"])
        assert body["messages"][-1]["content"] == "轻一点"
        if body["model"] == "gpt-4.1":
            if failure == "timeout":
                raise httpx.ReadTimeout("router timeout", request=request)
            if failure == "invalid_json":
                return completion("{")
            if failure == "invalid_command":
                return completion('{"intent":"PLAYBACK_CONTROL"}')
            return httpx.Response(failure)
        return completion('{"intent":"PLAYBACK_CONTROL","action":"VOLUME_DOWN","reply_tts":"已调小"}')

    settings = Settings(LLM_API_KEY="test", LLM_FALLBACK_MODELS="qwen-plus,gemini-2.5-flash")
    on_fallback = Mock()
    decision = asyncio.run(LlmRouter(settings, httpx.MockTransport(gateway)).route("轻一点", on_fallback))
    assert (decision.intent, decision.action, decision.reply_tts) == ("PLAYBACK_CONTROL", "VOLUME_DOWN", "已调小")
    assert calls == ["gpt-4.1", "qwen-plus"]
    on_fallback.assert_not_called()


@pytest.mark.parametrize("statuses", [(401,), (503, 403), (503, 429, 503)])
def test_llm_auth_or_exhaustion_signals_local_fallback_once(statuses):
    calls = []

    def gateway(request):
        calls.append(json.loads(request.content)["model"])
        return httpx.Response(statuses[len(calls) - 1])

    settings = Settings(LLM_API_KEY="test", LLM_FALLBACK_MODELS="qwen-plus,gemini-2.5-flash")
    on_fallback = Mock()
    decision = asyncio.run(LlmRouter(settings, httpx.MockTransport(gateway)).route("轻一点", on_fallback))
    assert decision == local_route("轻一点")
    assert calls == ["gpt-4.1", "qwen-plus", "gemini-2.5-flash"][:len(statuses)]
    on_fallback.assert_called_once_with()


@pytest.mark.parametrize("model", ["whisper-1", "whisper-audio", "gpt-4o-transcribe", "test-asr"])
def test_legacy_asr_keeps_multipart_and_chinese_hints(make_app, model, wav):
    calls = []

    def gateway(request):
        calls.append(request.url.path)
        if request.url.path.endswith("/audio/transcriptions"):
            assert request.extensions["timeout"]["read"] == 6
            for field, value in [("language", "zh"), ("model", model)]:
                assert f'name="{field}"\r\n\r\n{value}\r\n'.encode() in request.content
            assert b'name="prompt"' in request.content and "邓紫棋".encode() in request.content
            assert wav in request.content
            return httpx.Response(200, json={"text": "以後看書給我放凳子騎"})
        assert json.loads(request.content)["messages"][-1]["content"] == "以后看书给我放邓紫棋"
        raise httpx.ReadTimeout("test local fallback", request=request)

    with TestClient(make_app(gateway, ASR_MODEL=model)) as client:
        result = client.post("/api/voice/transcribe", files={"file": ("speech.wav", wav, "audio/wav")}).json()
        assert result["status"] == "ok" and result["text"] == "以后看书给我放邓紫棋"
        assert result["route"]["intent"] == "LONG_TERM_PREF" and result["route"]["profile"] == "rock_band"
        assert calls == ["/v1/audio/transcriptions", "/v1/chat/completions"]


@pytest.mark.parametrize(("raw", "normalized", "intent", "field", "value"), [
    ("現在臨時放手晴天", "现在临时放首晴天", "ONE_SHOT_PLAY", "track", "晴天"),
    ("现在临时放手情天。", "现在临时放首晴天。", "ONE_SHOT_PLAY", "track", "晴天"),
    ("現 在 臨 時 放 手 《 晴 天 》 。", "现在临时放首《晴天》。", "ONE_SHOT_PLAY", "track", "晴天"),
    ("放 首 The Sound of Silence", "放首 The Sound of Silence", "ONE_SHOT_PLAY", "track", "The Sound of Silence"),
    ("以後看書給我放凳子騎", "以后看书给我放邓紫棋", "LONG_TERM_PREF", "context_activity", "STUDY"),
    ("放首周傑倫的稻香", "放首周杰伦的稻香", "ONE_SHOT_PLAY", "track", "周杰伦的稻香"),
    ("純器樂", "纯器乐", "TUNE_DIMENSION", "dimension", "VOCAL_OFF"),
    ("關掉專注計時", "关闭专注计时", "FOCUS_TIMER", "action", "CANCEL"),
    ("調低音量", "调低音量", "PLAYBACK_CONTROL", "action", "VOLUME_DOWN"),
    ("轻一点", "轻一点", "PLAYBACK_CONTROL", "action", "VOLUME_DOWN"),
    ("声音轻一点", "声音轻一点", "PLAYBACK_CONTROL", "action", "VOLUME_DOWN"),
    ("小点声", "小点声", "PLAYBACK_CONTROL", "action", "VOLUME_DOWN"),
    ("轻柔一点", "轻柔一点", "TUNE_DIMENSION", "dimension", "ENERGY_DOWN"),
    ("温柔一点", "温柔一点", "TUNE_DIMENSION", "dimension", "ENERGY_DOWN"),
    ("換回剛才的歌", "换回刚才的歌", "HISTORY_RECALL", "context_activity", None),
    ("放手《放手》", "放首《放手》", "ONE_SHOT_PLAY", "track", "放手"),
    ("放手光年之外", "放首光年之外", "ONE_SHOT_PLAY", "track", "光年之外"),
    ("給我放手音樂", "给我放首音乐", "PLAYBACK_CONTROL", "action", "RESUME"),
])
def test_command_normalization_in_local_fallback(raw, normalized, intent, field, value):
    assert normalize_utterance(raw) == normalized
    decision = local_route(raw)
    assert decision.intent == intent and getattr(decision, field) == value


@pytest.mark.parametrize("name", ["鄧紫棋", "邓子棋", "凳子騎", "凳子起"])
def test_artist_aliases(name):
    assert local_route("以後看書給我放" + name).profile == "rock_band"


@pytest.mark.parametrize("trigger", ["play", "touch", "skip", "player_event", "voice"])
def test_wake_from_empty_is_audible_and_preserves_synapses(make_app, trigger, wav):
    def gateway(request):
        content = json.loads(request.content)["messages"][-1]["content"]
        return completion("播放" if isinstance(content, list) else '{"intent":"PLAYBACK_CONTROL","action":"RESUME"}')

    with TestClient(make_app(gateway)) as client:
        machine = client.app.state.machine
        call = client.portal.call
        call(lambda: machine.memory.override(s.Activity.STUDY, s.LightLevel.DARK, "acoustic_jazz", clear_working=True))
        call(machine.sync_memory)
        call(machine.inject, s.MockPayload(activity="EMPTY", light_level="DARK"))
        before = client.get("/api/state").json()
        assert before["current_profile"] == "SILENCE" and not before["playing"]
        if trigger == "voice":
            response = client.post("/api/voice/transcribe", files={"file": ("speech.wav", wav, "audio/wav")}).json()
            assert response["route"]["action"] == "RESUME"
        elif trigger == "player_event":
            call(machine.handle, s.TrackEvent(payload=s.TrackEventPayload(event="TRACK_SKIPPED_EARLY", elapsed_s=0)))
        elif trigger == "touch":
            call(machine.tap, "single_tap")
        elif trigger == "skip":
            call(machine.skip)
        else:
            call(machine.play, True)
        state = client.get("/api/state").json()
        assert state["activity"] == "EMPTY" and state["playing"] and state["current_profile"] == "acoustic_jazz"
        assert client.get(state["current_track"]["url"]).content == wav
        assert state["synapses"] == before["synapses"] and state["playback_revision"] == before["playback_revision"] + 1
        call(machine.next, 0.05)
        after = client.get("/api/state").json()
        assert after["current_profile"] == "SILENCE" and not after["playing"] and after["synapses"] == before["synapses"]
        assert json.loads(machine.memory.path.read_bytes())["synapses"] == before["synapses"]


def test_explicit_dark_silence_can_wake_to_piano(make_app):
    with TestClient(make_app()) as client:
        machine = client.app.state.machine
        client.portal.call(machine.utterance, "以后晚上看书保持安静")
        client.portal.call(machine.play, True)
        client.portal.call(machine.inject, s.MockPayload(light_level="DARK"))
        before = client.get("/api/state").json()
        assert not before["playing"] and before["current_profile"] == "SILENCE"
        client.portal.call(machine.utterance, "开始专注计时")
        assert machine.state.focus_remaining_s and not machine.state.playing
        client.portal.call(machine.skip)
        state = client.get("/api/state").json()
        assert state["playing"] and state["current_profile"] == "piano_calm" and state["current_track"]["title"] == "钢琴"
        assert state["preferred_profile"] == "SILENCE" and state["synapses"] == before["synapses"]


def test_explicit_wake_prefers_current_scene_to_study_fallback(make_app):
    with TestClient(make_app(DEFAULT_TRANSITION_MODE="PROD_MODE")) as client:
        machine = client.app.state.machine
        client.portal.call(machine.confirm, s.Activity.EMPTY)
        client.portal.call(lambda: machine.confirm(s.Activity.GAMING, from_camera=True))
        assert machine.state.current_profile == "SILENCE" and machine.state.next_track_profile == "epic_battle"
        before = client.get("/api/state").json()["synapses"]
        client.portal.call(machine.play, True)
        state = client.get("/api/state").json()
        assert state["playing"] and state["current_profile"] == "epic_battle"
        assert not state["working_memory"]["active"] and state["synapses"] == before


def test_netease_sessions_and_stream_bypass_environment_proxy(make_app, monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    with _session() as fresh, _session(pyncm.DumpSessionAsString(fresh)) as restored:
        assert fresh.trust_env is False and restored.trust_env is False

    def cdn(request):
        assert request.extensions["timeout"] == {"connect": 5.0, "read": 60.0, "write": 15.0, "pool": 10.0}
        return httpx.Response(206, content=b"range")

    with TestClient(make_app(cdn_transport=httpx.MockTransport(cdn))) as client:
        upstream = client.app.state.netease_cdn
        assert upstream.trust_env is False
        assert client.portal.call(upstream.get, "https://cdn.invalid/track").content == b"range"


def _pcm_clip(frames_spec: list[tuple[int, int]]) -> bytes:
    import struct
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as clip:
        clip.setparams((1, 2, 16000, 0, "NONE", "PCM"))
        for amplitude, count in frames_spec:
            clip.writeframes(struct.pack("<h", amplitude) * count)
    return buffer.getvalue()


def test_db_gate_filters_distant_voice_and_transient_spike_before_asr(make_app):
    # -38 dBFS distant voice (~412/32768) plus a single 20 ms transient click (~4100/32768 = -18 dBFS)
    distant = _pcm_clip([(412, 320 * 18), (4100, 320), (412, 320 * 10)])

    def unexpected_request(request):
        pytest.fail("低于分贝门限的远场语音不应调用 ASR 网关")

    with TestClient(make_app(unexpected_request)) as client:
        result = client.post(
            "/api/voice/transcribe",
            data={"min_db": "-28"},
            files={"file": ("speech.wav", distant, "audio/wav")},
        ).json()
        assert result == {"status": "no_speech", "reason": "empty_transcript", "text": "", "route": None}


def test_db_gate_passes_sustained_near_field_voice_and_respects_env_default(make_app, tmp_path):
    # -20 dBFS near-field speech (~3277/32768) for 160 ms surrounded by quiet pre/post roll
    near_field = _pcm_clip([(200, 320 * 8), (3277, 320 * 8), (200, 320 * 10)])
    calls = []

    def gateway(request):
        calls.append(json.loads(request.content)["model"])
        content = json.loads(request.content)["messages"][-1]["content"]
        if isinstance(content, list):
            return completion("小点声")
        return completion('{"intent":"PLAYBACK_CONTROL","action":"VOLUME_DOWN"}')

    with TestClient(make_app(gateway, ASR_MIN_DB=-28)) as client:
        quiet = _pcm_clip([(400, 320 * 20)])
        dropped = client.post("/api/voice/transcribe", files={"file": ("quiet.wav", quiet, "audio/wav")}).json()
        assert dropped["status"] == "no_speech" and calls == []

        passed = client.post(
            "/api/voice/transcribe",
            data={"min_db": "-28"},
            files={"file": ("near.wav", near_field, "audio/wav")},
        ).json()
        assert passed["status"] == "ok" and passed["text"] == "小点声"
        assert calls == ["qwen3-omni-flash", "gpt-4.1"]

    env_file = tmp_path / ".env"
    env_file.write_text("ASR_MIN_DB=\n", encoding="utf-8")
    assert Settings.load(env_file).ASR_MIN_DB is None
