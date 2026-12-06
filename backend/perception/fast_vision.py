"""One camera owner; only the asyncio thread publishes frames or mutates system state."""
import asyncio
import os
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter, sleep

import cv2
import numpy as np

from .gesture_reflex import Pose, hand_signature

CAPTURE_FPS = 32
PREVIEW_FPS = 18
FINGERS = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (5, 9, 13, 17, 0),
           (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))


class GazeGate:
    def __init__(self):
        self.active = self.frontal = False
        self.enter = self.leave = 0
        self.yaw = self.pitch = None

    def update(self, face: np.ndarray | None) -> bool:
        self.yaw = self.pitch = None
        if face is not None:
            nose, brow, chin = face[1, :2], face[10, :2], face[152, :2]
            left, right = face[234, :2], face[454, :2]
            eyes = (face[33, :2] + face[263, :2]) * 0.5
            across, down = right - left, chin - brow
            width_sq, height_sq = across @ across, down @ down
            if min(width_sq, height_sq) > 1e-8:
                center = ((left + right) * 0.5 + eyes) * 0.5
                self.yaw = float((nose - center) @ across / width_sq)
                self.pitch = float((nose - brow) @ down / height_sq)
        self.frontal = self.yaw is not None and abs(self.yaw) <= 0.34 and 0.32 <= self.pitch <= 0.76
        self.enter = self.enter + 1 if self.frontal else 0
        self.leave = 0 if self.frontal else self.leave + 1
        if self.enter >= 4:
            self.active = True
        elif self.leave >= 10:
            self.active = False
        return self.active


@contextmanager
def _resources():
    # Legacy Windows calculators open paths via narrow strings. Expose the installed
    # package through a temporary ASCII junction for checkouts such as D:/大二.
    from mediapipe.python import solution_base
    original = Path(solution_base.__file__)
    if os.name != "nt" or str(original).isascii():
        yield
        return
    import _winapi
    with tempfile.TemporaryDirectory(prefix="synapbox-mp-") as directory:
        alias = Path(directory) / "packages"
        root = original.parents[2]
        _winapi.CreateJunction(str(root), str(alias))
        solution_base.__file__ = str(alias / original.relative_to(root))
        try:
            yield
        finally:
            solution_base.__file__ = str(original)


@contextmanager
def landmark_detector():
    import mediapipe as mp
    from mediapipe.calculators.tensor.inference_calculator_pb2 import InferenceCalculatorOptions

    class CpuHands(mp.solutions.hands.Hands):
        # The pinned Solutions graph uses one XNNPACK thread for palm detection by default.
        def _initialize_graph_interface(self, *args, **kwargs):
            graph = super()._initialize_graph_interface(*args, **kwargs)
            for node in graph.node:
                if node.options.HasExtension(InferenceCalculatorOptions.ext):
                    options = node.options.Extensions[InferenceCalculatorOptions.ext]
                    options.delegate.xnnpack.num_threads = min(4, os.cpu_count() or 1)
            return graph

    with ExitStack() as stack:
        stack.enter_context(_resources())
        hands = stack.enter_context(CpuHands(
            max_num_hands=1, model_complexity=0, min_detection_confidence=0.45, min_tracking_confidence=0.40))
        face = stack.enter_context(mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=False))
        parallel = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="FaceMesh"))

        def points(result, width, height):
            if not result:
                return None
            # MediaPipe scales depth in image-width units. Use common units for x, y, z.
            return np.array([(p.x * width, p.y * height, p.z * width) for p in result[0].landmark])

        def detect(frame):
            height, width = frame.shape[:2]
            scale = min(1.0, 480 / max(height, width))
            small = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                               interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            pending = parallel.submit(face.process, rgb)
            hand_result = hands.process(rgb).multi_hand_landmarks
            return points(pending.result().multi_face_landmarks, width, height), points(hand_result, width, height)

        yield detect


def overlay(frame, face, hand, gaze: GazeGate) -> bytes:
    canvas = frame.copy()
    color = (141, 239, 170) if gaze.active else (68, 174, 252)
    if face is not None:
        x, y, w, h = cv2.boundingRect(face[:, :2].astype(np.float32))
        for cx, sx in ((x, 1), (x + w, -1)):
            for cy, sy in ((y, 1), (y + h, -1)):
                cv2.line(canvas, (cx, cy), (cx + 12 * sx, cy), color, 2)
                cv2.line(canvas, (cx, cy), (cx, cy + 12 * sy), color, 2)
        if gaze.yaw is not None:
            cv2.putText(canvas, f"YAW {gaze.yaw:+.2f}  PITCH {gaze.pitch:.2f}", (max(4, x), max(18, y - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    if hand is not None:
        xy = hand[:, :2].astype(np.int32)
        for chain in FINGERS:
            cv2.polylines(canvas, [xy[list(chain)]], False, (210, 200, 80), 2, cv2.LINE_AA)
        for point in xy:
            cv2.circle(canvas, tuple(point), 3, (157, 244, 188), -1, cv2.LINE_AA)
    ok, jpg = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 76])
    return jpg.tobytes() if ok else b""


@dataclass
class VisionSample:
    time: float
    seq: int
    frame: np.ndarray
    face: np.ndarray | None
    hand: np.ndarray | None
    gaze_active: bool
    frontal: bool
    yaw: float | None
    pitch: float | None
    pose: Pose | None
    preview: bytes | None

    def gesture_crop(self) -> np.ndarray | None:
        if self.hand is None or self.face is None:
            return None
        xy = np.vstack((self.hand[:, :2], self.face[[13, 14], :2]))
        low, high = xy.min(axis=0), xy.max(axis=0)
        pad = max(12, np.max(high - low) * 0.2)
        x, y = np.maximum(0, low - pad).astype(int)
        r, b = np.maximum(0, np.ceil(high + pad)).astype(int)
        crop = self.frame[y:b, x:r]
        return crop if crop.size else None


def open_camera(index: int):
    for api in ([cv2.CAP_DSHOW, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]):
        camera = None
        try:
            camera = cv2.VideoCapture(index, api)
            if camera.isOpened():
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                for fps in (60, 30):
                    camera.set(cv2.CAP_PROP_FPS, fps)
                    ok, first = camera.read()
                    if ok and first is not None:
                        return camera
        except (cv2.error, OSError):
            pass
        if camera is not None:
            camera.release()
    raise OSError("摄像头不可用")


@contextmanager
def camera_reader(source: int | str):
    if isinstance(source, int):
        camera = open_camera(source)
        try:
            yield camera.read
        finally:
            camera.release()
        return

    import av
    # AVFoundation accepts the USB camera's name directly; :none disables audio capture.
    try:
        with av.open(f"{source}:none", format="avfoundation", timeout=(8, 4),
                     options={"video_size": "640x480", "framerate": "30"}) as camera:
            frames = camera.decode(video=0)

            def read():
                nonlocal frames
                deadline = perf_counter() + 2
                while True:
                    try:
                        frame = next(frames, None)
                        break
                    except BlockingIOError:
                        # AVFoundation returns EAGAIN between frames, ending this PyAV iterator.
                        if perf_counter() >= deadline:
                            raise
                        sleep(0.01)
                        frames = camera.decode(video=0)
                if frame is None:
                    return False, None
                return True, frame.to_ndarray(format="bgr24")

            yield read
    except av.FFmpegError as error:
        raise OSError(f"无法从 {source} 读取画面（{error.strerror}）") from error


class FastVision:
    def __init__(self, camera_source: int | str, receive: Callable, failed: Callable):
        self.camera_source, self.receive, self.failed = camera_source, receive, failed
        self.condition = threading.Condition()
        self.thread: threading.Thread | None = None
        self.generation = 0
        self.enabled = self.closing = False
        self.pending: tuple[int, VisionSample] | None = None
        self.scheduled = False

    def enable(self, enabled: bool) -> None:
        with self.condition:
            if self.enabled == enabled:
                return
            self.generation += 1
            self.enabled, self.pending = enabled, None
            if enabled and self.thread is None:
                self.loop = asyncio.get_running_loop()
                self.thread = threading.Thread(target=self._run, name="FastVision", daemon=True)
                self.thread.start()
            self.condition.notify_all()

    def _deliver(self):
        with self.condition:
            packet, self.pending, self.scheduled = self.pending, None, False
        if packet and packet[0] == self.generation and self.enabled:
            self.receive(*packet)

    def _run(self):
        attempted = -1
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.closing or (self.enabled and self.generation != attempted))
                if self.closing:
                    return
                attempted = self.generation
            try:
                self._capture(attempted)
            except (OSError, ImportError, ValueError, RuntimeError, cv2.error) as error:
                self.loop.call_soon_threadsafe(self.failed, attempted, str(error))

    def _capture(self, generation: int):
        with ExitStack() as stack:
            read = stack.enter_context(camera_reader(self.camera_source))
            if generation != self.generation or self.closing:
                return
            detect = stack.enter_context(landmark_detector())
            gate, seq, last_preview = GazeGate(), 0, float("-inf")
            while generation == self.generation and not self.closing:
                started = perf_counter()
                ok, frame = read()
                now = perf_counter()
                if not ok or frame is None:
                    raise OSError("摄像头已断开")
                if generation != self.generation or self.closing:
                    return
                face, hand = detect(frame)
                gate.update(face)
                preview = None
                if now - last_preview >= 1 / PREVIEW_FPS:
                    preview = overlay(frame, face, hand, gate)
                    last_preview = now
                seq += 1
                sample = VisionSample(now, seq, frame, face, hand, gate.active, gate.frontal, gate.yaw, gate.pitch,
                                      hand_signature(hand, face) if gate.active else None, preview)
                with self.condition:
                    if generation != self.generation or self.closing:
                        return
                    # A busy event loop gets the freshest frame. Sequence gaps reset match streaks.
                    self.pending = generation, sample
                    if not self.scheduled:
                        self.scheduled = True
                        self.loop.call_soon_threadsafe(self._deliver)
                # Python 3.11 sleep uses a high-resolution Windows timer. A timed
                # Condition wait can add a full 15.6ms scheduler tick to every frame.
                remaining = 1 / CAPTURE_FPS - (perf_counter() - started)
                if remaining > 0:
                    sleep(remaining)

    async def close(self):
        self.enable(False)
        with self.condition:
            self.closing = True
            self.condition.notify_all()
        if self.thread:
            await asyncio.to_thread(self.thread.join)
