"""Event-loop side of the camera: local reflexes, MJPEG and sparse remote jobs."""
import asyncio
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING

import httpx
import numpy as np

from .. import schemas as s
from ..brain.llm_router import Intent, RouteDecision
from ..config import Settings
from .fast_vision import FastVision, VisionSample
from .gesture_reflex import MATCH_THRESHOLD, GestureReflex, HeldGesture
from .scene_gate import (
    MIN_SCENE_CONFIDENCE, GestureName, RemoteVision, SceneMotion, SceneResult, VisionFailure,
    scene_view, view_changed,
)

if TYPE_CHECKING:
    from ..core.state_machine import StateMachine

AUTO_RESULT_PAUSE_SECONDS = 1.0


@dataclass
class Accompaniment:
    revision: int
    gesture: HeldGesture


class VisionController:
    def __init__(self, machine: "StateMachine", settings: Settings, transport: httpx.AsyncBaseTransport | None):
        self.machine, self.state = machine, machine.state
        source = settings.camera_source()
        self.camera = FastVision(source, self.frame, self.failed)
        self.state.camera_name = source if isinstance(source, str) else None
        self.reflex = GestureReflex()
        self.remote = RemoteVision(settings, transport)
        self.motion = SceneMotion()
        self.latest: VisionSample | None = None
        self.preview: bytes | None = None
        self.preview_seq = 0
        self.changed = asyncio.Event()
        self.last_snapshot = float("-inf")
        self.scene_job: asyncio.Task | None = None
        self.names: set[asyncio.Task] = set()
        self.training_revision = 0
        self.pending_scene: str | None = None
        self.manual_frame: tuple[np.ndarray, bool] | None = None
        self.last_scene_reply = float("-inf")
        self.scene_request_count = 0
        self.state.vlm_status = "idle" if self.remote.enabled else "no_key"

    @property
    def live(self):
        return self.state.camera_active

    def notify_stream(self):
        self.changed.set()
        self.changed = asyncio.Event()

    async def mjpeg(self, generation: int):
        seq = -1
        while self.live and generation == self.camera.generation:
            changed = self.changed
            if self.preview and seq != self.preview_seq:
                seq = self.preview_seq
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                       str(len(self.preview)).encode() + b"\r\n\r\n" + self.preview + b"\r\n")
            else:
                await changed.wait()

    def reset_scene(self):
        if self.scene_job:
            self.scene_job.cancel()
            self.scene_job = None
        if self.machine.gate.from_camera:
            self.machine.candidate(None)
        self.pending_scene = None
        self.manual_frame = None
        self.last_scene_reply = float("-inf")
        self.state.vlm_manual_status = "idle"
        self.state.vlm_last_result = None

    def clear_training(self):
        self.training_revision += 1
        self.reflex.clear()
        self.state.hand_stability = self.state.reflex_match_score = 0
        for task in self.names:
            task.cancel()

    def configure(self, enabled: bool):
        if self.state.camera_requested != enabled:
            self.state.camera_requested = enabled
            self.refresh()

    def refresh(self):
        self.camera.enable(self.state.camera_requested)
        self.latest = self.preview = None
        self.state.camera_active = False
        self.state.camera_status = "opening" if self.camera.enabled else "off"
        self.reset_scene()
        self.clear_training()
        self.motion = SceneMotion()
        self.state.vlm_status = "idle" if self.remote.enabled else "no_key"
        self.state.yaw_ratio = self.state.pitch_ratio = None
        if self.state.gaze_active:
            self.machine.gaze(False, show_cue=False)
        self.notify_stream()

    def failed(self, generation: int, reason: str):
        if self.camera.generation != generation:
            return
        self.configure(False)
        self.state.camera_available = False
        self.state.camera_status = "unavailable"
        self.machine.log("FAST_BRAIN", f"摄像头不可用 · 可继续仿真或重试（{reason}）")
        self.machine.snapshot()

    def frame(self, generation: int, sample: VisionSample):
        if generation != self.camera.generation or not self.camera.enabled:
            return
        state = self.state
        first = self.latest is None
        consecutive = first or sample.seq > self.latest.seq
        self.latest = sample
        state.camera_active = state.camera_available = True
        state.camera_status = "live"
        state.yaw_ratio, state.pitch_ratio = sample.yaw, sample.pitch
        gaze_changed = state.gaze_active != sample.gaze_active
        if gaze_changed:
            self.machine.gaze(sample.gaze_active)
        crop = sample.gesture_crop() if self.remote.enabled and sample.pose is not None else None
        hit = self.reflex.observe(sample.pose, gaze=sample.gaze_active, now=sample.time,
                                  refs=state.reflexes, crop=crop, consecutive=consecutive)
        state.hand_stability, state.reflex_match_score = self.reflex.stability, self.reflex.score
        if hit:
            self.machine.trigger_reflex(hit)
        if sample.preview:
            self.preview, self.preview_seq = sample.preview, sample.seq
            self.notify_stream()
        motion = self.motion.update(sample.frame, sample.face, sample.hand, state.mode)
        gate = self.machine.gate
        if gate.from_camera:
            empty = gate.candidate == s.Activity.EMPTY
            if ((motion == "moving" and (state.mode == s.TransitionMode.PROD_MODE or empty))
                    or (empty and self._has_local_person(sample))):
                self.machine.log("FAST_BRAIN", f"在位或姿态发生变化 · 已撤回候选 {gate.candidate}")
                self.machine.candidate(None)
        if motion == "moving":
            if self.pending_scene in ("姿态稳定", "画面更新"):
                self.pending_scene = None
            if not self.scene_job and self.remote.enabled:
                state.vlm_status = "waiting"
        elif motion == "settled" and self.reflex.score <= MATCH_THRESHOLD:
            # A known gesture settling in a new position is handled by the local reflex.
            self.request_scene("姿态稳定")
        elif motion == "settled" and state.vlm_status == "waiting" and not self.pending_scene:
            state.vlm_status = "idle"
        if first or hit or gaze_changed or sample.time - self.last_snapshot >= 0.12:
            self.last_snapshot = sample.time
            self.machine.snapshot()

    def request_scene(self, source: str):
        sample = self.latest
        if not self.live or sample is None or not self.remote.enabled:
            return
        if source == "手动":
            if self.state.vlm_manual_status == "idle":
                self.manual_frame = (sample.frame, self._has_local_person(sample))
                self.state.vlm_manual_status = "queued"
                self.pending_scene = None  # This click already covers older automatic events.
        else:
            self.pending_scene = source
        self._dispatch_scene()

    def _dispatch_scene(self):
        if self.scene_job or (self.manual_frame is None and not self.pending_scene):
            return
        if self.manual_frame is None and self.motion.moving:
            self.state.vlm_status = "waiting"
            return
        if self.manual_frame is None and perf_counter() - self.last_scene_reply < AUTO_RESULT_PAUSE_SECONDS:
            return
        if not self.machine.gate.reserve(self.state.mode):
            self.state.vlm_status = "cooldown"
            return
        if self.manual_frame is not None:
            frame, present = self.manual_frame
            self.manual_frame = None
            source = "手动"
            self.state.vlm_manual_status = "analyzing"
        else:
            source = self.pending_scene
            self.pending_scene = None
            frame, present = self.latest.frame, self._has_local_person(self.latest)
        self.state.vlm_status = "analyzing"
        self.scene_job = asyncio.create_task(
            self._classify(frame, self.camera.generation, source, local_person=present))

    def _has_local_person(self, sample: VisionSample | None) -> bool:
        if self.state.serial_connected and self.state.esp32.presence is True:
            return True
        if sample is None:
            return False
        if sample.hand is not None:
            return True
        if sample.face is None:
            return False
        face_x = sample.face[:, 0]
        return float(face_x.max() - face_x.min()) / max(1, sample.frame.shape[1]) >= 0.08

    def _observe_scene(self, result: SceneResult, message: str, *, present: bool) -> str:
        activity = result.activity
        if result.confidence < MIN_SCENE_CONFIDENCE:
            self.state.vlm_status = "low_confidence"
            message += " · 低于置信门槛，已忽略"
        elif activity == "NONE" or (activity == s.Activity.EMPTY and present):
            if activity == s.Activity.EMPTY:
                message += " · 本地检测到有人，已拦截 EMPTY，按 NONE 处理"
            candidate = self.machine.gate.candidate
            if (self.state.mode == s.TransitionMode.DEMO_MODE and self.machine.gate.from_camera
                    and candidate not in (None, s.Activity.EMPTY)):
                self.state.vlm_status = "ready"
                message += f" · 未见新动作，继续确认 {candidate}"
            elif self.state.activity == s.Activity.EMPTY:
                target = self.machine.last_active_activity
                self.machine.candidate(target, from_camera=True)
                self.state.vlm_status = "ready"
                message += f" · 有人回到主位置，已提交恢复 {target}"
            else:
                if self.machine.gate.from_camera:
                    self.machine.candidate(None)
                self.state.vlm_status = "holding"
                message += f" · 有人在位，维持 {self.state.activity}"
        else:
            self.machine.candidate(activity, from_camera=True)
            self.state.vlm_status = "ready"
            message += " · 已提交新候选" if self.machine.gate.from_camera else " · 与当前场景一致"
        return message

    async def _classify(self, frame, generation, source, *, local_person: bool = False):
        self.scene_request_count += 1
        request = f"{source}抽帧 #{self.scene_request_count}"
        started = perf_counter()
        self.machine.log("SLOW_BRAIN", f"{request} · 发起 VLM 请求")
        self.machine.snapshot()
        try:
            result = await self.remote.infer(frame)
            if not self.live or self.camera.generation != generation or self.scene_job is not asyncio.current_task():
                return
            self.last_scene_reply = perf_counter()
            elapsed = f"{self.last_scene_reply - started:.2f} 秒"
            if isinstance(result, SceneResult):
                message = f"{request} · {result.activity} {result.confidence:.0%} · {elapsed}"
                # Demo treats each completed classification as an activity event. The next
                # capture can update it even if the user kept moving during inference.
                if (self.state.mode == s.TransitionMode.PROD_MODE and isinstance(frame, np.ndarray)
                        and self.latest is not None and self.latest.frame is not frame
                        and view_changed(scene_view(frame), scene_view(self.latest.frame), self.state.mode)):
                    self.state.vlm_status = "superseded"
                    message += " · 画面已改变，跳过这张旧帧"
                    if self.manual_frame is None and not self.pending_scene and self.reflex.score <= MATCH_THRESHOLD:
                        self.pending_scene = "画面更新"
                else:
                    message = self._observe_scene(result, message, present=local_person or self._has_local_person(self.latest))
            else:
                self.state.vlm_status = "unavailable"
                reason = result.reason if isinstance(result, VisionFailure) else "未取得有效识别结果"
                message = f"{request} · {reason} · {elapsed}"
            self.state.vlm_last_result = message
            self.machine.log("SLOW_BRAIN", message)
        finally:
            if self.scene_job is asyncio.current_task():
                self.scene_job = None
                if source == "手动":
                    self.state.vlm_manual_status = "idle"
                self.machine.snapshot()

    def tick(self):
        if self.pending_scene or self.manual_frame is not None:
            self._dispatch_scene()
        elif self.state.vlm_status == "cooldown" and self.machine.gate.ready(self.state.mode):
            self.state.vlm_status = "idle"
            self.machine.snapshot()

    def capture(self) -> Accompaniment | None:
        held = self.reflex.capture(perf_counter()) if self.live else None
        return Accompaniment(self.training_revision, held) if held else None

    def learn(self, pairing: Accompaniment, decision: RouteDecision, text: str,
              tracks: list[s.Track], summary: str) -> s.GestureReflexItem | None:
        if not self.live or pairing.revision != self.training_revision:
            return None
        action: s.ReflexAction = "REPLAY_COMMAND"
        if decision.intent == Intent.PLAYBACK_CONTROL:
            if decision.action == "PAUSE":
                action = "PAUSE_MUTE"
            elif decision.action == "NEXT":
                action = "NEXT_TRACK"
        item = pairing.gesture.bind(action, text).model_copy(update={
            "bound_decision": decision.model_dump(mode="json"), "bound_tracks": list(tracks), "command_summary": summary,
        })
        previous = [r.id for r in self.state.reflexes if pairing.gesture.same_pose(r)]
        self.machine.memory.store_reflex(item, replace_id=previous)
        self.machine.sync_memory()
        self.machine.save_prefs()
        self.reflex.last_bound_run = max(self.reflex.last_bound_run, pairing.gesture.run)
        self.reflex.last_fire = perf_counter()
        status = "已覆盖手势绑定" if previous else "伴随手势习得成功"
        self.machine.log("FAST_BRAIN", f"{status} · {item.label} → {summary}")
        return item

    def name_gesture(self, item_id: str, crop: bytes):
        if not self.remote.enabled or not self.live:
            return
        generation = self.camera.generation

        async def name():
            result = await self.remote.infer(crop, naming=True)
            if self.live and self.camera.generation == generation and isinstance(result, GestureName):
                item = next((r for r in self.state.reflexes if r.id == item_id), None)
                if item:
                    self.machine.memory.store_reflex(item.model_copy(update={"label": result.label.strip()}))
                    self.machine.sync_memory()
                    self.machine.snapshot()

        task = asyncio.create_task(name())
        self.names.add(task)
        task.add_done_callback(self.names.discard)

    async def close(self):
        jobs = list(self.names)
        if self.scene_job:
            jobs.append(self.scene_job)
        self.configure(False)
        await self.camera.close()
        await asyncio.gather(*jobs, return_exceptions=True)
