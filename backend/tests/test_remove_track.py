import asyncio
import shutil

import pytest
from fastapi.testclient import TestClient
from pyncm.apis import cloudsearch, login, track
from pydantic import ValidationError

from backend import schemas as s
from backend.app import create_app
from backend.config import DATA_DIR, ROOT, Settings
from backend.core.state_machine import StateMachine
from backend.library_scanner import LibraryScanner
from backend.memory.hippocampus import Hippocampus
from backend.netease.client import NeteaseClient


def _dispatch(machine: StateMachine, kind: str, **payload) -> None:
    msg = s.client_adapter.validate_python({"type": kind, "payload": payload})
    asyncio.run(machine.handle(msg))


def test_remove_persists_across_rescan_sync_restart_and_restores(tmp_path, monkeypatch):
    monkeypatch.setattr(login, "LoginViaAnonymousAccount", lambda: {"success": True})
    monkeypatch.setattr(
        cloudsearch,
        "GetSearchResult",
        lambda query, limit, offset=0: {
            "code": 200,
            "result": {
                "songs": (
                    [{"id": 101, "ar": [{"name": "久石让"}], "name": "Summer"}]
                    if "Summer" in query
                    else [{"id": 102, "ar": [{"name": "坂本龙一"}], "name": "Merry Christmas Mr. Lawrence"}]
                    if "坂本龙一" in query
                    else []
                )
            },
        },
    )
    monkeypatch.setattr(
        track,
        "GetTrackAudio",
        lambda ids, bitrate: {
            "code": 200,
            "data": [{"id": i, "url": f"https://m1.music.126.net/{i}.mp3", "type": "mp3", "freeTrialInfo": None} for i in ids],
        },
    )

    library_dir = tmp_path / "audio_library"
    library_dir.mkdir()
    shutil.copyfile(ROOT / "audio_library/manifest.json", library_dir / "manifest.json")
    piano_dir = library_dir / "piano_calm"
    piano_dir.mkdir()
    local_file = piano_dir / "本地夜曲.mp3"
    local_file.write_bytes(b"ID3")
    memory_path = tmp_path / "data/hippocampus.json"

    def open_client():
        settings = Settings()
        music = NeteaseClient(settings, memory_path.parent)
        app = create_app(settings, library_dir=library_dir, memory_path=memory_path, hardware=False, netease_client=music)
        return app, music

    app, music = open_client()
    with TestClient(app) as client:
        client.portal.call(lambda: asyncio.wait_for(music.sync_task, timeout=4))
        initial_status = client.get("/api/netease/status").json()
        assert initial_status["synced_tracks"] == 2
        piano = next(p for p in client.get("/api/library").json()["profiles"] if p["id"] == "piano_calm")
        assert [t["url"] for t in piano["tracks"]] == [
            "/audio/piano_calm/%E6%9C%AC%E5%9C%B0%E5%A4%9C%E6%9B%B2.mp3",
            "/api/netease/stream/101",
            "/api/netease/stream/102",
        ]
        local_url = piano["tracks"][0]["url"]

        # Remove one NetEase track via HTTP and one local track via WebSocket.
        after_ncm = client.post("/api/library/remove", json={"track_url": "/api/netease/stream/101"}).json()
        assert [t["url"] for t in after_ncm["removed_tracks"]] == ["/api/netease/stream/101"]
        assert client.get("/api/netease/status").json()["synced_tracks"] == 1

        with client.websocket_connect("/ws") as ws:
            ws.receive_json()
            ws.send_json({"type": "REMOVE_TRACK", "payload": {"track_url": local_url}})
            while True:
                frame = ws.receive_json()
                if frame["type"] == "STATE_SNAPSHOT":
                    break

        assert local_file.is_file()  # Local audio file on disk is preserved.
        after_both = client.get("/api/library").json()
        piano = next(p for p in after_both["profiles"] if p["id"] == "piano_calm")
        assert [t["url"] for t in piano["tracks"]] == ["/api/netease/stream/102"]
        assert [t["url"] for t in after_both["removed_tracks"]] == ["/api/netease/stream/101", local_url]

        # Rescanning and NetEase syncing must not re-add removed tracks.
        client.post("/api/library/rescan")
        client.portal.call(lambda: asyncio.wait_for(music.sync_task, timeout=4))
        piano = next(p for p in client.get("/api/library").json()["profiles"] if p["id"] == "piano_calm")
        assert [t["url"] for t in piano["tracks"]] == ["/api/netease/stream/102"]

    # Restarting the app keeps the exclusions persisted.
    app2, music2 = open_client()
    with TestClient(app2) as restarted:
        restarted.portal.call(lambda: asyncio.wait_for(music2.sync_task, timeout=4))
        lib = restarted.get("/api/library").json()
        piano = next(p for p in lib["profiles"] if p["id"] == "piano_calm")
        assert [t["url"] for t in piano["tracks"]] == ["/api/netease/stream/102"]
        assert restarted.get("/api/netease/status").json()["synced_tracks"] == 1

        # Restore single track, then restore remaining tracks.
        partial = restarted.post("/api/library/restore", json={"track_url": "/api/netease/stream/101"}).json()
        piano = next(p for p in partial["profiles"] if p["id"] == "piano_calm")
        assert [t["url"] for t in piano["tracks"]] == ["/api/netease/stream/101", "/api/netease/stream/102"]
        assert [t["url"] for t in partial["removed_tracks"]] == [local_url]
        assert restarted.get("/api/netease/status").json()["synced_tracks"] == 2

        full = restarted.post("/api/library/restore", json={}).json()
        piano = next(p for p in full["profiles"] if p["id"] == "piano_calm")
        assert [t["url"] for t in piano["tracks"]] == [
            local_url,
            "/api/netease/stream/101",
            "/api/netease/stream/102",
        ]
        assert full["removed_tracks"] == []


def test_remove_playing_paused_queued_oneshot_and_custom_pool_tracks(tmp_path):
    root = tmp_path / "audio"
    root.mkdir()
    shutil.copyfile(ROOT / "audio_library/manifest.json", root / "manifest.json")
    t1 = s.Track(title="曲目一", url="/api/netease/stream/1")
    t2 = s.Track(title="曲目二", url="/api/netease/stream/2")
    t3 = s.Track(title="曲目三", url="/api/netease/stream/3")
    rock_track = s.Track(title="摇滚一", url="/api/netease/stream/10")
    scanner = LibraryScanner(root, {"piano_calm": [t1, t2, t3], "rock_band": [rock_track], "lofi_beats": [
        s.Track(title="节拍一", url="/api/netease/stream/20"),
        s.Track(title="节拍二", url="/api/netease/stream/21"),
    ]})
    memory = Hippocampus(DATA_DIR / "innate_priors.json", tmp_path / "memory.json", s.TransitionMode.PROD_MODE)
    messages = []
    machine = StateMachine(Settings(), scanner, memory, messages.append)

    # 1. Advance to t2, start playing, remove t2 -> advances in sequence to t3 (not resetting to t1).
    machine.play(True)
    machine.next()
    assert machine.state.current_track == t2 and machine.state.playing
    messages.clear()
    _dispatch(machine, "REMOVE_TRACK", track_url=t2.url)
    assert machine.state.current_track == t3 and machine.state.playing
    assert all(r.track != t2 for r in machine.state.playback_history)
    fades = [m.payload for m in messages if isinstance(m, s.AudioCommand) and m.payload.command == "CROSSFADE_TO"]
    assert len(fades) == 1 and fades[0].track == t3

    # 2. Paused on t3: removing t3 updates current_track to t1, bumps playback_revision, stays paused.
    machine.play(False)
    rev_before = machine.state.playback_revision
    _dispatch(machine, "REMOVE_TRACK", track_url=t3.url)
    assert not machine.state.playing and machine.state.current_track == t1
    assert machine.state.playback_revision == rev_before + 1

    # 3. Playing the last remaining track t1 and removing it -> switches to synth fallback (None), then restore recovers t1.
    machine.play(True)
    _dispatch(machine, "REMOVE_TRACK", track_url=t1.url)
    assert machine.state.playing and machine.state.current_track is None and machine.state.current_profile == "piano_calm"
    _dispatch(machine, "RESTORE_TRACKS", track_url=t1.url)
    assert machine.state.playing and machine.state.current_track == t1

    # 4. Queued track in PROD_MODE: removing the queued track updates next_track to the next available song.
    machine.confirm(s.Activity.CODING, from_camera=True)
    assert machine.state.next_track_profile == "lofi_beats"
    assert machine.state.next_track.url == "/api/netease/stream/20"
    _dispatch(machine, "REMOVE_TRACK", track_url="/api/netease/stream/20")
    assert machine.state.next_track.url == "/api/netease/stream/21"

    # 5. Removing an active PLAY_TRACK one-shot exits working_memory and returns to current scene (CODING -> lofi_beats).
    _dispatch(machine, "PLAY_TRACK", profile="rock_band", track_url=rock_track.url)
    assert machine.state.working_memory.active and machine.state.current_track == rock_track
    _dispatch(machine, "REMOVE_TRACK", track_url=rock_track.url)
    assert not machine.state.working_memory.active
    assert machine.state.current_profile == "lofi_beats" and machine.state.current_track.url == "/api/netease/stream/21"

    # 6. Removing a custom_tracks song excludes it from custom_pool and PLAY_TRACK until restored.
    c1 = s.Track(title="陶喆 - 普通朋友", url="/api/netease/stream/301")
    c2 = s.Track(title="陶喆 - 爱很简单", url="/api/netease/stream/302")
    machine.memory.override(s.Activity.CODING, "ANY", "rnb_soul", clear_working=True,
                            custom_query="陶喆", tracks=[c1, c2])
    machine.sync_memory()
    machine.choose_context(force=True, immediate=True)
    assert machine.state.current_track == c1
    _dispatch(machine, "REMOVE_TRACK", track_url=c1.url)
    assert machine.state.current_track == c2
    _dispatch(machine, "PLAY_TRACK", profile="rnb_soul", track_url=c1.url)
    assert machine.state.current_track == c2  # Removed URL cannot be played via direct click.
    _dispatch(machine, "RESTORE_TRACKS", track_url=c1.url)
    edge = machine.memory.preferred_edge(s.Activity.CODING, s.LightLevel.BRIGHT)
    assert [t.url for t in machine.library.custom_pool(edge)] == [c1.url, c2.url]


@pytest.mark.parametrize("bad_payload", [
    {},
    {"track_url": ""},
    {"track_url": "   "},
    {"track_url": "x" * 513},
])
def test_remove_track_payload_validation(bad_payload):
    with pytest.raises(ValidationError):
        s.client_adapter.validate_python({"type": "REMOVE_TRACK", "payload": bad_payload})
