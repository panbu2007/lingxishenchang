import asyncio
from collections.abc import Callable
from datetime import datetime
from itertools import chain
from time import monotonic
from uuid import uuid4

import httpx
from pydantic import ValidationError

from .. import schemas as s
from ..brain.llm_router import Intent, LlmRouter, RouteDecision, exact_profile
from ..config import Settings
from ..hardware.serial_bridge import SerialBridge
from ..library_scanner import LibraryScanner
from ..memory.hippocampus import Hippocampus, LightScope
from ..netease.client import NeteaseClient, Unavailable
from ..perception.controller import Accompaniment, VisionController
from ..perception.gesture_reflex import GestureReflex
from ..perception.scene_gate import DWELL_SECONDS, SceneGate
from ..voice.asr_tts import VoiceFeedback
from .focus_timer import FocusTimer

CUES: dict[s.OledCue, tuple[s.Mood, s.Animation]] = {
    "IDLE_BREATH": ("DEFAULT", "none"), "WAKE_GAZE": ("CURIOUS", "none"),
    "THINKING": ("TIRED", "none"), "TUNE_HAPPY": ("HAPPY", "laugh"),
    "AMBIENT_RAIN": ("DEFAULT", "none"), "SYNAPSE_WINK": ("HAPPY", "wink"),
    "SHUSH_LOCK": ("FROZEN", "none"), "FOCUS_TIMER": ("DEFAULT", "none"),
    "BOUNDARY_CONFUSED": ("CURIOUS", "confused"),
}
TAFFY_HIGHLIGHT_SECONDS = 2.4
CUE_FACES: dict[s.OledCue, s.TaffyExpression] = {
    "WAKE_GAZE": "surprise", "THINKING": "idle", "TUNE_HAPPY": "smile",
    "AMBIENT_RAIN": "idle", "SYNAPSE_WINK": "wink", "SHUSH_LOCK": "shush",
    "FOCUS_TIMER": "salute", "BOUNDARY_CONFUSED": "dizzy",
}


class StateMachine:
    """Single event-loop owner for hardware, simulator and browser state."""
    def __init__(self, settings: Settings, library: LibraryScanner, memory: Hippocampus,
                 emit: Callable[[s.ServerMessage], None], transport: httpx.AsyncBaseTransport | None = None,
                 netease: NeteaseClient | None = None):
        self.library, self.memory, self.emit = library, memory, emit
        self.netease = netease
        if netease is not None:
            netease.excluded_urls = library.removed
        self.prior_revision = 0
        self.player_input_revision = 0
        self.demo_scene_revision = 0
        self.last_active_activity: s.Activity = s.Activity.STUDY
        self.gate, self.timer = SceneGate(), FocusTimer()
        self.router = LlmRouter(settings, transport)
        self.voice = VoiceFeedback()
        self.route_lock = asyncio.Lock()
        self.mock_telemetry = SerialBridge.offline_telemetry()
        profile = memory.target(s.Activity.STUDY, self.mock_telemetry.light_level)
        working = memory.state.working_memory
        edge = memory.preferred_edge(s.Activity.STUDY, self.mock_telemetry.light_level)
        self.playing_query = edge.custom_query if edge and not working.active else None
        self.state = s.SystemStateSnapshot(
            **memory.state.model_dump(by_alias=True), activity=s.Activity.STUDY,
            dwell_seconds=DWELL_SECONDS[memory.state.mode], light_level=self.mock_telemetry.light_level,
            esp32=self.mock_telemetry, oled_driver_mode=settings.OLED_DRIVER_MODE,
            current_profile=profile, cloud_asr_available=settings.asr_enabled(), oled_state=s.OledStatePayload())
        self.state.current_track = self.context_track(profile)
        self.state.oled_state.title = library.title(profile, self.state.current_track)
        self.oled_revision = 0
        self.taffy_started_at = monotonic()
        self.taffy_until = 0.0
        self.anim_until = self.tap_until = self.listened = 0.0
        self.started_at: float | None = None
        self.play_requested = False
        self.vision = VisionController(self, settings, transport)
        self.track_edge: tuple[s.Activity, LightScope, s.SoundTarget] | None = None
        self.temporary_playback = working.active
        self.history_key = None
        self.last_volume_turn = self.last_volume_reward = float("-inf")
        self.volume_baseline = self.raw_volume = self.mock_telemetry.vol
        self.bind_track_edge()
        if profile == "SILENCE":
            self.cue("SHUSH_LOCK")

    def oled_output(self) -> tuple[int, s.OledStatePayload]:
        oled = self.state.oled_state
        if oled.taffy != "none":
            elapsed = int((monotonic() - self.taffy_started_at) * 1000)
            oled = oled.model_copy(update={"taffy_elapsed_ms": elapsed})
        return self.oled_revision, oled

    def current_snapshot(self) -> s.SystemStateSnapshot:
        return self.state.model_copy(update={"oled_state": self.oled_output()[1]})

    def snapshot(self, request_id: str | None = None) -> None:
        self.emit(s.SnapshotMessage(payload=self.current_snapshot(), request_id=request_id))

    def log(self, brain: s.Brain, message: str, *, feed_reset_id: str | None = None) -> None:
        self.emit(s.BrainLog(payload=s.BrainLogPayload(
            brain=brain, timestamp=datetime.now().astimezone().isoformat(timespec="milliseconds"),
            message=message, feed_reset_id=feed_reset_id)))

    def audio(self, command, **fields) -> None:
        self.emit(s.AudioCommand(payload=s.AudioCommandPayload(command=command, **fields)))

    def oled_changed(self) -> None:
        self.oled_revision += 1
        self.state.oled_revision = self.oled_revision

    def companion_face(self) -> s.TaffyExpression:
        state = self.state
        if not state.playing:
            return "standby"
        if not state.taffy_companion_mode:
            return "cry" if self.library.song_mood(state.current_profile, state.current_track) == "sad" else "smile"
        if state.light_level == s.LightLevel.DARK:
            return "shy"
        if self.track_edge and any(e.origin == "explicit_override" and
                                   (e.from_activity, e.light, e.to) == self.track_edge for e in state.synapses):
            return "love"
        profile = next((p for p in self.library.library.profiles if p.id == state.current_profile), None)
        return "smile" if profile and profile.energy >= 0.7 else "wink"

    def update_taffy(self, highlight: s.TaffyExpression = "none") -> bool:
        oled = self.state.oled_state
        now = monotonic()
        if highlight != "none":
            oled.taffy, self.taffy_started_at = highlight, now
            self.taffy_until = now + TAFFY_HIGHLIGHT_SECONDS
            return True
        if now < self.taffy_until:
            return False
        self.taffy_until = 0.0
        face = self.companion_face()
        if face == oled.taffy:
            return False
        oled.taffy, self.taffy_started_at = face, now
        return True

    def cue(self, name: s.OledCue, toast: str = "", *, taffy: s.TaffyExpression | None = None) -> None:
        oled = self.state.oled_state
        oled.oled_cue = name
        oled.mood, oled.one_shot_anim = CUES[name]
        oled.rain_overlay = self.state.rain_enabled or name == "AMBIENT_RAIN"
        oled.toast = toast
        self.update_taffy(taffy if taffy is not None else CUE_FACES.get(name, "none"))
        self.oled_changed()
        self.anim_until = monotonic() + 1.0

    def sync_memory(self) -> None:
        memory = self.memory.state
        self.state.mode = memory.mode
        self.state.dwell_seconds = DWELL_SECONDS[memory.mode]
        self.state.synapses = memory.synapses
        self.state.working_memory = memory.working_memory
        self.state.reflexes = memory.reflexes
        self.state.study_quiet_ducking = memory.study_quiet_ducking

    def save_prefs(self) -> None:
        self.state.oled_state.save_prefs = self.memory.prefs_summary(self.state.esp32.vol)
        self.oled_changed()

    def bind_track_edge(self) -> None:
        state = self.state
        edge = self.memory.preferred_edge(state.activity, state.light_level)
        state.preferred_profile = edge.to if edge else "SILENCE"
        self.track_edge = None
        if not self.temporary_playback and edge and edge.to == state.current_profile:
            self.track_edge = (edge.from_activity, edge.light, edge.to)

    def remember_playback(self) -> None:
        state = self.state
        key = (state.playback_revision, state.activity, state.light_level)
        if state.playing and key != self.history_key:
            state.playback_history.append(s.PlaybackRecord(timestamp=datetime.now().astimezone().isoformat(),
                activity=state.activity, light_level=state.light_level, profile=state.current_profile,
                track=state.current_track))
            del state.playback_history[:-20]
            self.history_key = key

    def context_track(self, target: s.SoundTarget, after: s.Track | None = None,
                      *, edge: s.SynapseEdge | None = None) -> s.Track | None:
        working = self.memory.state.working_memory
        if working.active:
            if working.resolved_track is not None and working.resolved_track.url not in self.library.removed:
                return working.resolved_track
            # Older working memories may only have the title.
            _, match = self.library.match_track(working.override_track, target)
            return match or self.library.next_track(target, after)
        if edge is None:
            edge = self.memory.preferred_edge(self.state.activity, self.state.light_level)
        pool = self.library.custom_pool(edge) if edge and edge.to == target and edge.custom_query else None
        return self.library.next_track(target, after, pool)

    def refresh_library(self) -> s.AudioLibrary:
        library = self.library.rescan(self.netease.catalog if self.netease else None)
        state = self.state
        state.library_revision += 1
        if not state.playing or not state.current_track:
            track = self.context_track(state.current_profile)
            if state.playing and track:
                self.select(state.current_profile, track)
            elif not state.playing:
                state.current_track = track
                state.oled_state.title = self.library.title(state.current_profile, track)
                self.oled_changed()
        self.snapshot()
        return library

    async def refresh_custom_pools(self):
        queries = dict.fromkeys(e.custom_query for e in self.memory.state.synapses if e.custom_query)
        for query in queries:
            tracks = [t for t in await self.netease.search(query) if t.url not in self.library.removed]
            # A reset or a new preference can arrive while the network request is in flight.
            if not self.memory.refresh_pool(query, tracks):
                continue
            self.sync_memory()
            state = self.state
            edge = self.memory.preferred_edge(state.activity, state.light_level)
            if not state.working_memory.active and edge and edge.custom_query == query:
                current = state.current_track
                pool = self.library.custom_pool(edge)
                if not current or not any(t.url == current.url and t.preview == current.preview for t in pool):
                    self.choose_context(force=True, immediate=True)
            self.snapshot()

    def select(self, target: s.SoundTarget, track: s.Track | None, *, queue: bool = False,
               taffy: s.TaffyExpression = "none") -> None:
        state = self.state
        if queue:
            state.next_track_profile, state.next_track = target, track
            self.audio("QUEUE_NEXT", profile=target, track=track)
            return
        state.current_profile, state.current_track = target, track
        state.next_track_profile = state.next_track = None
        state.oled_state.title = self.library.title(target, track)
        state.playback_revision += 1
        self.temporary_playback = state.working_memory.active
        edge = self.memory.preferred_edge(state.activity, state.light_level)
        self.playing_query = edge.custom_query if edge and edge.to == target and not self.temporary_playback else None
        self.bind_track_edge()
        self.last_volume_turn = float("-inf")
        state.playing = self.play_requested and target != "SILENCE"
        state.oled_state.playing = state.playing
        self.started_at = monotonic() if state.playing else None
        self.listened = 0.0
        if target == "SILENCE":
            state.oled_state.spectrum = [0] * 6
            self.cue("SHUSH_LOCK")
            self.audio("PAUSE_MUTE", profile=target, duration_s=0.25)
        else:
            self.cue("TUNE_HAPPY", taffy=taffy)
            self.audio("CROSSFADE_TO", profile=target, track=track)
            self.remember_playback()

    def choose_context(self, *, force: bool = False, immediate: bool = False, queue_only: bool = False) -> None:
        state = self.state
        edge = self.memory.preferred_edge(state.activity, state.light_level)
        state.preferred_profile = edge.to if edge else "SILENCE"
        target = self.memory.target(state.activity, state.light_level)
        query = edge.custom_query if edge and not state.working_memory.active else None
        if target == state.current_profile and query == self.playing_query and not force and not queue_only:
            state.next_track_profile = state.next_track = None
            self.bind_track_edge()
            self.remember_playback()
        else:
            after = state.current_track if queue_only and target == state.current_profile else None
            self.select(target, self.context_track(target, after, edge=edge),
                        queue=queue_only or (not immediate and state.mode == s.TransitionMode.PROD_MODE
                                             and state.playing and target != "SILENCE"))

    def candidate(self, activity: s.Activity | None, *, from_camera: bool = False) -> None:
        self.gate.observe(activity if activity != self.state.activity else None, from_camera=from_camera)
        self.state.candidate_activity = self.gate.candidate
        self.state.candidate_progress = self.gate.progress(self.state.mode)

    def _set_activity(self, activity: s.Activity) -> None:
        if self.state.mode == s.TransitionMode.DEMO_MODE and activity != self.state.activity:
            self.demo_scene_revision += 1
        self.gate.observe(None)
        self.state.candidate_activity, self.state.candidate_progress = None, 0
        self.state.activity = activity
        if activity != s.Activity.EMPTY:
            self.last_active_activity = activity

    def confirm(self, activity: s.Activity, *, from_camera: bool = False) -> None:
        end_request = (self.state.mode == s.TransitionMode.DEMO_MODE and activity != self.state.activity
                       and self.state.working_memory.active)
        if end_request:
            self.memory.set_working(s.WorkingMemoryState())
            self.sync_memory()
            self.log("SLOW_BRAIN", f"切换至 {activity.value} · 临时点歌结束，恢复场景配乐")
        self._set_activity(activity)
        self.choose_context(force=end_request, queue_only=from_camera and self.state.mode == s.TransitionMode.PROD_MODE)
        self.log("FAST_BRAIN", f"活动稳态已确认 · {activity.value}")

    def play(self, enabled: bool) -> None:
        state = self.state
        self.play_requested = enabled
        if enabled and state.current_profile == "SILENCE":
            edge = self.memory.preferred_edge(state.activity, state.light_level)
            if edge and edge.to != "SILENCE":
                self.select(edge.to, self.context_track(edge.to, edge=edge))
            else:
                study = self.memory.preferred_edge(s.Activity.STUDY, state.light_level)
                target = study.to if study and study.to != "SILENCE" else "piano_calm"
                self.one_shot(target, self.context_track(target, edge=study), "主动播放 · 临时唤醒")
            return
        state.playing = enabled
        state.oled_state.playing = state.playing
        if state.playing and self.started_at is None:
            self.started_at = monotonic()
        elif not state.playing:
            self.listened = self.elapsed()
            self.started_at = None
            state.oled_state.spectrum = [0] * 6
        if state.playing:
            self.taffy_until = 0.0
            self.cue("TUNE_HAPPY", taffy="smile" if state.taffy_companion_mode else "none")
        else:
            self.cue("SHUSH_LOCK")
        self.audio("RESUME" if state.playing else "PAUSE_MUTE",
                   profile=state.current_profile, track=state.current_track)
        self.remember_playback()

    def elapsed(self) -> float:
        return self.listened + (monotonic() - self.started_at if self.started_at is not None else 0)

    def gaze(self, enabled: bool, *, show_cue: bool = True) -> None:
        if self.state.gaze_active == enabled:
            return
        self.state.gaze_active = enabled
        self.audio("SET_DUCKING", gain=0.2 if enabled else 1, duration_s=0.25)
        if show_cue:
            self.cue("WAKE_GAZE" if enabled else "IDLE_BREATH")

    def reinforce(self, delta: float) -> bool:
        if self.track_edge and self.state.playing and not self.state.working_memory.active:
            edge = self.memory.reinforce(self.track_edge, delta)
            if edge:
                self.sync_memory()
                self.save_prefs()
                self.log("SLOW_BRAIN", f"{edge.to} · 反馈 {delta:+.2f} → {edge.weight:.2f}")
                return True
        return False

    def next(self, feedback: float = 0) -> None:
        state = self.state
        working = state.working_memory
        early_penalty = False
        if working.active:
            remaining = working.expires_after_tracks - 1
            if remaining > 0 and working.override_profile:
                track = self.library.next_track(working.override_profile, state.current_track)
                self.memory.set_working(working.model_copy(update={
                    "override_track": track.title if track else None, "resolved_track": track,
                    "expires_after_tracks": remaining}))
                self.sync_memory()
                self.select(working.override_profile, track)
                return
            self.memory.set_working(s.WorkingMemoryState())
            self.sync_memory()
            self.log("SLOW_BRAIN", "临时点播结束 · 恢复当前情景偏好")
        elif feedback:
            early_penalty = self.reinforce(feedback) and feedback < 0
        target = self.memory.target(state.activity, state.light_level)
        track = (state.next_track if not working.active and state.next_track_profile == target
                 else self.context_track(target, state.current_track))
        self.select(target, track, taffy="pout" if early_penalty else "none")

    def skip(self, elapsed_s: float | None = None) -> None:
        if self.state.current_profile == "SILENCE":
            self.play(True)
            return
        elapsed = self.elapsed() if elapsed_s is None else elapsed_s
        self.next(-0.12 if elapsed < 15 else 0)

    def encoder_feedback(self, before: int, after: int) -> None:
        now = monotonic()
        if now - self.last_volume_turn > 2 or after <= before:
            self.volume_baseline = min(before, after)
        self.last_volume_turn = now
        if after - self.volume_baseline > 10 and now - self.last_volume_reward >= 5:
            self.volume_baseline = after
            if self.reinforce(0.03):
                self.last_volume_reward = now

    def tap(self, action: s.TapAction) -> None:
        if action != "none":
            self.player_input_revision += 1
        if action == "single_tap":
            self.play(not self.state.playing)
        elif action == "double_tap":
            self.skip()
            self.log("FAST_BRAIN", "触摸双击 · 下一首")

    def telemetry(self, data: s.Esp32Telemetry, port: str | None) -> None:
        state = self.state
        old_light, old_vol = state.light_level, state.esp32.vol
        if port != state.serial_port:
            self.tap_until = 0.0
        if data.event == "TOUCH_TAP":
            self.tap_until = monotonic() + 0.9 if data.tap_action != "none" else 0.0
        elif self.tap_until:
            data = data.model_copy(update={"tap_action": state.esp32.tap_action})
        state.esp32 = data
        state.light_level, state.oled_state.vol = data.light_level, data.vol
        if port is not None and not state.serial_connected:
            self.log("FAST_BRAIN", f"ESP32 心跳验证成功 · {port}")
        state.serial_connected, state.serial_port = port is not None, port
        if data.event == "TOUCH_TAP":
            self.tap(data.tap_action)
        elif data.event == "ENCODER_TURN":
            self.encoder_feedback(old_vol, data.vol)
        elif data.event == "ENCODER_PRESS":
            state.encoder_press_revision += 1
            self.cue("WAKE_GAZE")
        elif data.event == "ATTENTION_SPIKE":
            if data.presence is not None:
                self.cue("WAKE_GAZE" if data.presence else "IDLE_BREATH")
            self.vision.request_scene("ESP32 注意力")
        if old_light != data.light_level:
            self.choose_context()
            if self.update_taffy():
                self.oled_changed()

    def on_serial(self, data: s.Esp32Telemetry, port: str) -> None:
        state, raw = self.state, data.vol
        if port == state.serial_port:
            count, previous_count = data.encoder_count, state.esp32.encoder_count
            delta = raw - self.raw_volume
            if count is not None and previous_count is not None:
                # A heartbeat can rebase the count after a board reset. Only a turn changes volume.
                delta = 2 * (count - previous_count) if data.event == "ENCODER_TURN" else 0
            data = data.model_copy(update={"vol": min(100, max(0, state.esp32.vol + delta))})
        self.raw_volume = raw
        self.telemetry(data, port)
        self.snapshot()

    def disconnected(self) -> None:
        self.telemetry(self.mock_telemetry.model_copy(update={"event": "HEARTBEAT", "tap_action": "none"}), None)
        self.log("FAST_BRAIN", "串口心跳断开 · 已恢复离线仿真")
        self.snapshot()

    def inject(self, data: s.MockPayload) -> None:
        state = self.state
        if any(v is not None for v in (data.dist_cm, data.lux, data.light_level, data.vol, data.tap_action)):
            changes = {}
            event = "HEARTBEAT"
            if data.dist_cm is not None:
                changes.update(dist_cm=data.dist_cm, presence=data.dist_cm < 65)
                event = "ATTENTION_SPIKE"
            if data.lux is not None or data.light_level is not None:
                lux = data.lux if data.lux is not None else (120 if data.light_level == "DARK" else 420)
                changes.update(lux=lux, light_level=s.LightLevel.DARK if lux < 220 else s.LightLevel.BRIGHT,
                               raw_adc=None)
            if data.vol is not None:
                changes["vol"] = data.vol
                event = "ENCODER_TURN"
            if data.tap_action is not None:
                event = "TOUCH_TAP"
            packet = state.esp32.model_copy(update={**changes, "event": event, "tap_action": data.tap_action or "none"})
            self.mock_telemetry = self.mock_telemetry.model_copy(update=changes)
            self.telemetry(packet, state.serial_port)
        if data.activity is not None:
            self.confirm(data.activity)
        if data.candidate_activity is not None:
            self.candidate(data.candidate_activity)
        if data.gaze_active is not None and not state.camera_active:
            self.gaze(data.gaze_active)
        if data.gesture == "record":
            item = GestureReflex.record_mock()
            self.memory.store_reflex(item)
            self.sync_memory()
            self.cue("SYNAPSE_WINK", taffy="ok")
        elif data.gesture == "trigger":
            if GestureReflex.matches_mock(state.reflexes, state.gaze_active):
                self.play(False)
            else:
                self.log("FAST_BRAIN", "手势未触发 · 需先录制且开启正脸注视")
        if data.oled_cue:
            if data.oled_cue == "SHUSH_LOCK":
                self.play(False)
            else:
                if data.oled_cue == "IDLE_BREATH":
                    self.taffy_until = 0.0
                self.cue(data.oled_cue)
        if data.mood:
            state.oled_state.mood = data.mood
        if data.taffy_companion_mode is not None:
            state.taffy_companion_mode = data.taffy_companion_mode
        if data.taffy == "none":
            self.taffy_until = 0.0
        if self.update_taffy(data.taffy or "none"):
            self.oled_changed()
        detail = " · ".join(f"{k}={v}" for k, v in data.model_dump(exclude_none=True, mode="json").items())
        self.log("FAST_BRAIN", "虚拟注入 · " + detail)

    def one_shot(self, profile: s.SoundTarget, track: s.Track | None, reason: str, count: int = 1) -> None:
        self.memory.set_working(s.WorkingMemoryState(active=True, override_profile=profile,
            override_track=track.title if track else None, reason=reason, expires_after_tracks=count,
            resolved_track=track))
        self.sync_memory()
        self.play_requested = True
        self.taffy_until = 0.0
        self.select(profile, track, taffy="smile" if self.state.taffy_companion_mode else "none")

    def play_track(self, data: s.PlayTrackPayload) -> None:
        if data.track_url is None:
            track = self.library.next_track(data.profile)
        else:
            pools = chain(
                ((edge.to, [t for t in edge.custom_tracks if t.url not in self.library.removed])
                 for edge in self.memory.state.synapses),
                ((p.id, p.tracks) for p in self.library.library.profiles),
            )
            # The same URL can carry different title/preview metadata in two profiles.
            ordered = sorted(pools, key=lambda pool: pool[0] != data.profile)
            track = next((t for _, tracks in ordered for t in tracks if t.url == data.track_url), None)
            if track is None:
                self.log("FAST_BRAIN", "曲库直点 · 曲目未收录，请刷新曲库")
                return
        reason = "曲库直点播放"
        self.player_input_revision += 1
        state = self.state
        if (state.working_memory.active and state.working_memory.reason == reason
                and state.current_profile == data.profile and state.current_track == track):
            if not state.playing:
                self.play(True)
            return
        self.one_shot(data.profile, track, reason, 1)
        self.log("FAST_BRAIN", f"{reason} · {self.library.title(data.profile, track)}")

    def _find_track(self, track_url: str) -> s.Track | None:
        state = self.state
        sources = chain(
            (t for p in self.library.library.profiles for t in p.tracks),
            (t for a in self.library.library.ambient for t in a.tracks),
            (t for edge in self.memory.state.synapses for t in edge.custom_tracks if t.url not in self.library.removed),
            (t for t in (state.working_memory.resolved_track, state.current_track, state.next_track)
             if t is not None and t.url not in self.library.removed),
        )
        return next((t for t in sources if t.url == track_url), None)

    def remove_track(self, track_url: str) -> bool:
        track = self._find_track(track_url)
        if track is None:
            self.log("FAST_BRAIN", "移出曲库 · 曲目不存在或已移出")
            return False
        state = self.state
        working = state.working_memory
        current_removed = state.current_track is not None and state.current_track.url == track_url
        working_removed = working.active and (
            (working.resolved_track is not None and working.resolved_track.url == track_url) or current_removed
        )
        queued_removed = state.next_track is not None and state.next_track.url == track_url

        next_in_working = None
        next_in_context = None
        if working_removed and working.override_profile and working.override_profile != "SILENCE":
            next_in_working = self.library.successor(working.override_profile, track_url)
        elif current_removed and state.current_profile != "SILENCE":
            edge = self.memory.preferred_edge(state.activity, state.light_level)
            pool = (self.library.custom_pool(edge)
                    if edge and edge.to == state.current_profile and edge.custom_query else None)
            next_in_context = self.library.successor(state.current_profile, track_url, pool)

        self.library.remove(track)
        state.library_revision += 1
        state.playback_history = [r for r in state.playback_history if not r.track or r.track.url != track_url]

        if working_removed or current_removed or queued_removed:
            self.player_input_revision += 1
        if working_removed:
            remaining = working.expires_after_tracks - 1
            if remaining > 0 and working.override_profile and working.override_profile != "SILENCE":
                replacement = next_in_working or self.library.next_track(working.override_profile)
                self.memory.set_working(working.model_copy(update={
                    "override_track": replacement.title if replacement else None,
                    "resolved_track": replacement,
                    "expires_after_tracks": remaining,
                }))
                self.sync_memory()
                if state.playing:
                    self.select(working.override_profile, replacement)
                else:
                    state.current_track = replacement
                    state.oled_state.title = self.library.title(working.override_profile, replacement)
                    state.playback_revision += 1
                    self.oled_changed()
            else:
                was_playing = state.playing
                self.play_requested = was_playing
                self.memory.set_working(s.WorkingMemoryState())
                self.sync_memory()
                if was_playing:
                    self.choose_context(force=True, immediate=True)
                else:
                    edge = self.memory.preferred_edge(state.activity, state.light_level)
                    state.preferred_profile = edge.to if edge else "SILENCE"
                    target = self.memory.target(state.activity, state.light_level)
                    replacement = None if target == "SILENCE" else self.context_track(target, edge=edge)
                    state.current_profile, state.current_track = target, replacement
                    state.next_track_profile = state.next_track = None
                    state.oled_state.title = self.library.title(target, replacement)
                    state.playback_revision += 1
                    self.temporary_playback = False
                    self.playing_query = edge.custom_query if edge and edge.to == target else None
                    self.bind_track_edge()
                    self.oled_changed()
        elif current_removed:
            target = state.current_profile
            replacement = next_in_context or self.context_track(target)
            if state.playing:
                self.select(target, replacement)
            else:
                state.current_track = replacement
                state.oled_state.title = self.library.title(target, replacement)
                state.playback_revision += 1
                self.oled_changed()
                if queued_removed and state.next_track_profile:
                    after = state.current_track if state.next_track_profile == state.current_profile else None
                    state.next_track = self.context_track(state.next_track_profile, after)
        elif queued_removed and state.next_track_profile:
            after = state.current_track if state.next_track_profile == state.current_profile else None
            replacement = self.context_track(state.next_track_profile, after)
            state.next_track = replacement
            self.audio("QUEUE_NEXT", profile=state.next_track_profile, track=replacement)

        self.log("FAST_BRAIN", f"已移出曲库 · {track.title}")
        return True

    def restore_tracks(self, track_url: str | None = None) -> int:
        count = self.library.restore(track_url)
        if not count:
            self.log("FAST_BRAIN", "恢复曲库 · 暂无可恢复曲目")
            return 0
        state = self.state
        state.library_revision += 1
        if state.current_profile != "SILENCE" and state.current_track is None:
            track = self.context_track(state.current_profile)
            if track is not None:
                if state.playing:
                    self.select(state.current_profile, track)
                else:
                    state.current_track = track
                    state.oled_state.title = self.library.title(state.current_profile, track)
                    self.oled_changed()
        self.log("FAST_BRAIN", f"已恢复曲库曲目 · {count} 首")
        return count

    def focus(self, decision: RouteDecision, *, start_playback: bool = True) -> None:
        state = self.state
        if decision.action == "CANCEL":
            self.timer.stop()
            state.focus_remaining_s = state.oled_state.focus_progress = None
            self.cue("IDLE_BREATH", "专注计时已取消")
            return
        if decision.context_activity:
            if state.working_memory.active:
                self.memory.set_working(s.WorkingMemoryState())
                self.sync_memory()
            self._set_activity(decision.context_activity)
            self.choose_context(force=self.temporary_playback, immediate=True)
        if start_playback:
            if state.current_profile == "SILENCE":
                self.play_requested = True  # Follow the scene's silence until its preference changes.
            else:
                self.play(True)
        self.timer.start(decision.seconds)
        state.focus_remaining_s, state.oled_state.focus_progress = decision.seconds, 0
        self.cue("FOCUS_TIMER", "专注计时开始")

    def match_request(self, query: str | None, preferred: s.SoundTarget):
        profile, match = self.library.match_track(query, preferred)
        if query and (not match or match.preview):
            for edge in self.memory.state.synapses:
                for item in edge.custom_tracks:
                    if item.url not in self.library.removed and self.library.title_matches(query, item):
                        if not item.preview:
                            return edge.to, item
                        if not match:
                            profile, match = edge.to, item
        return profile, match

    async def resolve_tracks(self, decision: RouteDecision) -> list[s.Track]:
        query = decision.custom_query if decision.intent == Intent.LONG_TERM_PREF else None
        local = None
        if decision.intent == Intent.ONE_SHOT_PLAY and decision.track:
            query = decision.track
            profile, local = self.match_request(query, decision.profile or self.state.current_profile)
            if local:
                decision.profile = profile
                if not local.preview:
                    return [local]
        if not query:
            return []
        tracks = []
        if self.netease and self.netease.enabled:
            try:
                if self.netease.status()["syncing"]:
                    await self.netease.connect()
                limit = 5 if (decision.intent == Intent.LONG_TERM_PREF or self.library.removed) else 1
                tracks = [t for t in await self.netease.search(query, limit) if t.url not in self.library.removed]
                if decision.intent != Intent.LONG_TERM_PREF:
                    tracks = tracks[:1]
            except Unavailable:
                self.log("SLOW_BRAIN", "网易云检索暂不可用 · 使用已载入曲库")
        if local and (not tracks or tracks[0].preview):
            return [local]
        if not tracks and decision.intent == Intent.LONG_TERM_PREF:
            cached = next((e for e in self.memory.state.synapses if e.custom_query == query and e.custom_tracks), None)
            if cached:
                return self.library.custom_pool(cached)
            return [track for _, track in self.library.matches(query, decision.profile)]
        return tracks

    def command_summary(self, decision: RouteDecision) -> str:
        intent = decision.intent
        if intent == Intent.ONE_SHOT_PLAY:
            target = decision.track or (self.library.title(decision.profile, None) if decision.profile else None)
            summary = f"临时点播 · {target}" if target else "临时点播"
            return f"{summary}（{decision.track_count} 首）" if decision.track_count > 1 else summary
        if intent == Intent.LONG_TERM_PREF:
            profile = self.library.title(decision.profile, None)
            return f"{profile} · {decision.custom_query}" if decision.custom_query else f"偏好 · {profile}"
        if intent == Intent.FOCUS_TIMER:
            return f"专注 {decision.seconds}s" if decision.action == "START" else "取消专注计时"
        if intent == Intent.AMBIENT_CONTROL:
            if not decision.enabled:
                return "关闭环境音"
            return "叠加雨声" if decision.ambient_layer == "rain" else "叠加壁炉声"
        if intent == Intent.QUIET_DUCKING_MODE:
            return "开启交谈闪避" if decision.enabled else "关闭交谈闪避"
        if intent == Intent.HISTORY_RECALL:
            return "回播历史曲目"
        if intent == Intent.PLAYBACK_CONTROL:
            return {"PAUSE": "暂停", "NEXT": "下一首", "RESUME": "继续播放",
                    "VOLUME_UP": "调高音量", "VOLUME_DOWN": "调低音量"}[decision.action]
        if intent == Intent.TUNE_DIMENSION:
            return {"ENERGY_UP": "提高能量", "ENERGY_DOWN": "降低能量",
                    "VOCAL_ON": "开启人声", "VOCAL_OFF": "纯器乐"}[decision.dimension]
        return decision.reply_tts or intent.value

    def apply_route(self, decision: RouteDecision, context: s.Activity, tracks: list[s.Track],
                    *, start_playback: bool = True) -> bool:
        state, intent = self.state, decision.intent
        scene = decision.context_activity or context
        if intent == Intent.LONG_TERM_PREF:
            query = decision.custom_query
            has_custom_tracks = bool(query and (tracks or self.library.matches(query, decision.profile)))
            if query and not has_custom_tracks:
                decision.reply_tts = "暂未找到可播曲目"
                # Keep the existing offline genre preference for known artists. There is
                # no playable artist pool to bind until a later search actually finds one.
                if exact_profile(query) != decision.profile or (self.netease and self.netease.enabled):
                    self.cue("IDLE_BREATH", decision.reply_tts)
                    return False
            applies = scene == state.activity
            was_temporary = state.working_memory.active
            self.memory.override(scene, decision.light, decision.profile, clear_working=applies,
                                 custom_query=query, tracks=tracks)
            self.sync_memory()
            play_custom = start_playback and has_custom_tracks and applies and decision.light in ("ANY", state.light_level)
            if play_custom:
                self.play_requested = True
            if applies and decision.profile == "SILENCE" and decision.light in ("ANY", state.light_level):
                self.select("SILENCE", None)
            elif applies:
                self.choose_context(force=was_temporary or play_custom, immediate=play_custom)
            self.save_prefs()
            if applies and state.current_profile == "SILENCE":
                self.cue("SHUSH_LOCK", decision.reply_tts)
            else:
                self.cue("SYNAPSE_WINK", decision.reply_tts, taffy="love")
            self.log("SLOW_BRAIN", f"长期偏好 · {scene} × {decision.light} → {decision.custom_query or decision.profile}")
            return not query or has_custom_tracks
        elif intent == Intent.ONE_SHOT_PLAY:
            preferred = decision.profile or state.current_profile
            if preferred == "SILENCE":
                preferred = "upbeat_pop"
            match = tracks[0] if tracks else None
            if decision.track and not match:
                preferred, match = self.match_request(decision.track, preferred)
            if decision.track:
                decision.profile = preferred
            reason = "临时点播" + (f" · {decision.track}" if decision.track else "")
            if decision.track and match is None:
                reason += "（曲库未收录，播放相近声场）"
            self.one_shot(preferred, match or self.library.next_track(preferred), reason, decision.track_count)
        elif intent == Intent.TUNE_DIMENSION:
            target = self.library.tune(state.current_profile, decision.dimension)
            if target != state.current_profile or not state.playing:
                self.one_shot(target, self.library.next_track(target), decision.reply_tts,
                              max(1, state.working_memory.expires_after_tracks))
            self.cue("TUNE_HAPPY", decision.reply_tts)
        elif intent == Intent.AMBIENT_CONTROL:
            state.ambient_layer = decision.ambient_layer if decision.enabled else None
            state.rain_enabled = state.ambient_layer == "rain"
            ambient_cue = {"rain": "AMBIENT_RAIN", "campfire": "TUNE_HAPPY", None: "IDLE_BREATH"}
            self.cue(ambient_cue[state.ambient_layer], decision.reply_tts)
            self.audio("SET_AMBIENT", enabled=bool(state.ambient_layer), ambient_layer=state.ambient_layer)
        elif intent == Intent.HISTORY_RECALL:
            matches = [r for r in reversed(state.playback_history) if decision.context_activity is None
                       or r.activity == decision.context_activity]
            if matches:
                # “刚才” prefers the previous performance when this scene is still playing.
                current = state.playing and self.history_key and self.history_key[0] == state.playback_revision
                record = matches[1] if current and matches[0] is state.playback_history[-1] and len(matches) > 1 else matches[0]
                self.one_shot(record.profile, record.track, "情景回溯 · " + record.activity.value)
                self.cue("SYNAPSE_WINK", decision.reply_tts)
            else:
                decision.reply_tts = "还没有那段播放记录"
                self.cue("IDLE_BREATH", decision.reply_tts)
                return False
        elif intent == Intent.FOCUS_TIMER:
            self.focus(decision, start_playback=start_playback)
        elif intent == Intent.QUIET_DUCKING_MODE:
            self.memory.save(self.memory.state.model_copy(update={"study_quiet_ducking": decision.enabled}))
            self.sync_memory()
            self.cue("TUNE_HAPPY", decision.reply_tts)
        elif intent == Intent.PLAYBACK_CONTROL:
            if decision.action == "NEXT":
                self.skip()
            elif decision.action in ("VOLUME_UP", "VOLUME_DOWN"):
                volume = max(0, min(100, state.esp32.vol + (10 if decision.action == "VOLUME_UP" else -10)))
                state.esp32 = state.esp32.model_copy(update={"vol": volume})
                state.oled_state.vol = volume
                if not state.serial_connected:
                    self.mock_telemetry = self.mock_telemetry.model_copy(update={"vol": volume})
                self.cue("TUNE_HAPPY", decision.reply_tts)
            else:
                self.play(decision.action == "RESUME")
        else:
            self.cue("BOUNDARY_CONFUSED", "专注桌面声场陪伴")
            return False
        return True

    def trigger_reflex(self, hit: s.GestureReflexItem) -> None:
        if hit.bound_decision is not None:
            try:
                decision = RouteDecision.model_validate(hit.bound_decision)
            except ValidationError:
                self.log("FAST_BRAIN", f"手势绑定无效 · {hit.label}")
                return
            self.apply_route(decision, self.state.activity,
                             [t for t in hit.bound_tracks if t.url not in self.library.removed])
        elif hit.action == "PAUSE_MUTE":
            self.play(False)
        elif hit.action == "NEXT_TRACK":
            self.skip()
        else:
            self.log("FAST_BRAIN", f"手势缺少绑定指令 · {hit.label}")
            return
        self.log("FAST_BRAIN", f"无声手势 · {hit.label} → {hit.command_summary or hit.action}")

    async def utterance(self, text: str, context: s.Activity | None = None, *, pair_gesture: bool = True) -> RouteDecision:
        pairing = self.vision.capture() if pair_gesture else None
        return await self.route_utterance(text, context or self.state.activity, pairing)

    async def route_utterance(self, text: str, context: s.Activity, pairing: Accompaniment | None,
                              revision: int | None = None, player_input_revision: int | None = None,
                              demo_scene_revision: int | None = None) -> RouteDecision:
        revision = self.prior_revision if revision is None else revision
        if player_input_revision is None:
            player_input_revision = self.player_input_revision
        if demo_scene_revision is None:
            demo_scene_revision = self.demo_scene_revision
        async with self.route_lock:
            if self.router.remote_enabled:
                self.cue("THINKING")
                self.log("SLOW_BRAIN", f"正在解析语音意图 · {text}")
                self.snapshot()
            decision = await self.router.route(text, lambda: self.log("SLOW_BRAIN", "已使用本地规则解析"))
            tracks = await self.resolve_tracks(decision)
            if self.prior_revision != revision:
                return decision
            player_current = player_input_revision == self.player_input_revision
            changes_track = decision.intent in (Intent.ONE_SHOT_PLAY, Intent.HISTORY_RECALL, Intent.TUNE_DIMENSION)
            if changes_track and demo_scene_revision != self.demo_scene_revision:
                self.log("FAST_BRAIN", "场景已切换 · 已忽略此前的临时点歌")
                return decision
            moves_player = decision.intent == Intent.PLAYBACK_CONTROL and decision.action in ("RESUME", "PAUSE", "NEXT")
            if not player_current and (changes_track or moves_player):
                self.log("FAST_BRAIN", "已忽略较早的播放指令 · 播放器已收到新操作")
                return decision
            success = self.apply_route(decision, context, tracks, start_playback=player_current)
            if success and pairing:
                learned = self.vision.learn(pairing, decision, text, tracks, self.command_summary(decision))
                if learned:
                    self.cue("SYNAPSE_WINK", learned.label, taffy="ok")
                    # The board can show the name strip once the full-screen OK animation finishes.
                    self.anim_until += TAFFY_HIGHLIGHT_SECONDS
                    if pairing.gesture.crop is not None:
                        self.vision.name_gesture(learned.id, pairing.gesture.crop)
            self.log("SLOW_BRAIN", f"{decision.intent.value} · {text}")
            chime = "reject" if decision.intent == Intent.OUT_OF_SCOPE else "confirm"
            self.emit(s.AudioCommand(payload=self.voice.confirmation(decision.reply_tts, chime)))
            self.snapshot()
            return decision

    async def handle(self, message: s.ClientMessage) -> None:
        data = message.payload
        if isinstance(message, s.MockInject):
            self.inject(data)
        elif isinstance(message, s.CameraControl):
            self.vision.configure(data.enabled)
        elif isinstance(message, s.SceneCapture):
            self.vision.request_scene("手动")
        elif isinstance(message, s.ModeSwitch):
            self.memory.save(self.memory.state.model_copy(update={"mode": data.mode}))
            self.sync_memory()
            self.log("FAST_BRAIN", f"切换驻留档位 · {data.mode.value}")
        elif isinstance(message, s.ResetPriors):
            self.prior_revision += 1
            self.vision.clear_training()
            self.memory.reset()
            self.last_active_activity = s.Activity.STUDY
            self.sync_memory()
            self.choose_context(force=self.temporary_playback or bool(self.playing_query), immediate=bool(self.playing_query))
            self.save_prefs()
            self.cue("SYNAPSE_WINK", "已重置先验")
            self.log("SLOW_BRAIN", "出厂先验已恢复 · 工作记忆与手势表已清空", feed_reset_id=uuid4().hex)
        elif isinstance(message, s.SpectrumFrame):
            self.state.oled_state.spectrum = data.spectrum
        elif isinstance(message, s.SetPlaying):
            self.player_input_revision += 1
            if self.state.playing != data.playing or self.play_requested != data.playing:
                self.play(data.playing)
            self.snapshot(message.request_id)
            return
        elif isinstance(message, s.PlayTrack):
            self.play_track(data)
        elif isinstance(message, s.RemoveTrack):
            self.remove_track(data.track_url)
        elif isinstance(message, s.RestoreTracks):
            self.restore_tracks(data.track_url)
        elif isinstance(message, s.TrackEvent):
            # Two listening tabs can finish the same file. Credit that playback only once.
            if data.playback_revision is not None and data.playback_revision != self.state.playback_revision:
                self.snapshot()
                return
            if data.event == "TRACK_FINISHED" and not self.state.playing:
                self.snapshot()
                return
            if data.event == "TRACK_FINISHED":
                self.next(0.05)
            else:
                self.player_input_revision += 1
                self.skip(data.elapsed_s)
            self.log("FAST_BRAIN", f"播放器事件 · {data.event}")
        elif isinstance(message, s.UserUtterance):
            await self.utterance(data.text.strip(), pair_gesture=data.pair_gesture)
            return
        self.snapshot()

    def tick(self) -> None:
        state, dirty = self.state, False
        self.vision.tick()
        if self.gate.candidate is not None:
            state.candidate_progress = self.gate.progress(state.mode)
            if state.candidate_progress >= 1:
                self.confirm(self.gate.candidate, from_camera=self.gate.from_camera)
            dirty = True
        remaining = self.timer.remaining()
        if remaining != state.focus_remaining_s:
            state.focus_remaining_s = remaining
            state.oled_state.focus_progress = self.timer.progress(remaining)
            if remaining == 0:
                self.timer.stop()
                reminder = "时间到，起身放松一下吧"
                self.audio("SET_DUCKING", gain=0.2, duration_s=0.25)
                self.emit(s.AudioCommand(payload=self.voice.confirmation(reminder, "focus_done")))
                self.cue("TUNE_HAPPY", reminder)
                self.anim_until = monotonic() + 4
                self.log("SLOW_BRAIN", "专注计时完成 · 风铃提醒")
            dirty = True
        if self.anim_until and monotonic() >= self.anim_until:
            state.oled_state.one_shot_anim, state.oled_state.toast = "none", ""
            if self.timer.deadline is not None:
                state.oled_state.oled_cue, state.oled_state.mood = "FOCUS_TIMER", "DEFAULT"
            elif state.gaze_active:
                state.oled_state.oled_cue, state.oled_state.mood = "WAKE_GAZE", "CURIOUS"
            elif not state.playing:
                state.oled_state.oled_cue, state.oled_state.mood = "SHUSH_LOCK", "FROZEN"
            elif state.oled_state.oled_cue == "WAKE_GAZE":
                state.oled_state.oled_cue, state.oled_state.mood = "IDLE_BREATH", "DEFAULT"
            self.anim_until, dirty = 0, True
        if self.tap_until and monotonic() >= self.tap_until:
            state.esp32.tap_action = "none"
            self.tap_until, dirty = 0, True
        if self.update_taffy():
            self.oled_changed()
            dirty = True
        if dirty:
            self.snapshot()
