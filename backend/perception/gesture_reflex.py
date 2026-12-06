"""Timestamped, local-only hand geometry. The ring stores landmarks, never images."""
from collections import deque
from dataclasses import dataclass
from uuid import uuid4

import numpy as np

from ..schemas import GestureReflexItem, ReflexAction
from .scene_gate import jpeg_bytes

HOLD_FRAMES = 10
WINDOW_SECONDS = 4.5
MAX_FRAME_GAP = 0.35
MATCH_THRESHOLD = 0.92
NEAR_LIPS = 0.90
Z_DAMPING = 0.25
MAX_HOLD_TILT = 0.22
MAX_MATCH_TILT = 0.49
COOLDOWN = 2.5
EPS = 1e-7


def cosine(left, right) -> float:
    a, b = np.asarray(left), np.asarray(right)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(np.dot(a, b) / denom, -1, 1)) if denom > EPS else 0.0


def pose_similarity(left, right, max_tilt: float = MAX_MATCH_TILT) -> float:
    a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom <= EPS:
        return 0.0
    if len(a) != 66 or len(b) != 66 or max_tilt <= 0:
        return float(np.clip(np.dot(a, b) / denom, -1, 1))
    ax, ay, az = a[0:63:3], a[1:63:3], a[2:63:3]
    bx, by, bz = b[0:63:3], b[1:63:3], b[2:63:3]
    dot_xy = float(ax @ bx + ay @ by)
    cross_xy = float(ax @ by - ay @ bx)
    theta = (float(np.clip(np.arctan2(cross_xy, dot_xy), -max_tilt, max_tilt))
             if abs(dot_xy) + abs(cross_xy) > EPS else 0.0)
    xy_aligned = dot_xy * np.cos(theta) + cross_xy * np.sin(theta)
    return float(np.clip((xy_aligned + float(az @ bz + a[63:] @ b[63:])) / denom, -1, 1))


def finger_extension(hand: np.ndarray) -> np.ndarray:
    # Straight fingers have chord / total phalanx length near one.
    fingers = hand[1:21].reshape(5, 4, 3)  # thumb, index, middle, ring, little
    chords = np.linalg.norm(fingers[:, -1] - fingers[:, 0], axis=1)
    lengths = np.linalg.norm(np.diff(fingers, axis=1), axis=2).sum(axis=1)
    return chords / np.maximum(lengths, EPS)


@dataclass(frozen=True)
class Pose:
    vector: np.ndarray
    fingers: np.ndarray
    lip_dist: float


def pose_vector(rel: np.ndarray, lip_xy: np.ndarray, lip_dist: float) -> np.ndarray:
    proximity = np.array([*lip_xy, 1.0]) * (0.55 / (1.0 + lip_dist))
    vector = np.concatenate((rel.ravel(), proximity))
    return vector / np.linalg.norm(vector)


def hand_signature(hand: np.ndarray | None, face: np.ndarray | None) -> Pose | None:
    if (hand is None or hand.shape != (21, 3) or face is None
            or face.ndim != 2 or len(face) <= 263 or face.shape[1] < 2):
        return None
    palm_delta = hand[0] - hand[9]
    palm = float(np.hypot(np.linalg.norm(palm_delta[:2]), palm_delta[2] * Z_DAMPING))
    eyes = np.linalg.norm(face[33, :2] - face[263, :2])
    if min(palm, eyes) < EPS or not np.isfinite([palm, eyes]).all():
        return None
    rel = (hand - hand[0]) / palm
    rel[:, 2] *= Z_DAMPING
    lips_xy = (face[13, :2] + face[14, :2]) * 0.5
    lip_xy = (hand[8, :2] - lips_xy) / eyes
    if not np.isfinite(rel).all() or not np.isfinite(lip_xy).all():
        return None
    lip_dist = float(np.linalg.norm(lip_xy))
    vector = pose_vector(rel, lip_xy, lip_dist)
    # Independent depth errors at adjacent knuckles change a folded finger's short
    # chord much more than the whole palm. Damp those local lengths once more.
    rel[:, 2] *= Z_DAMPING
    return Pose(vector, finger_extension(rel), lip_dist)


def template_vector(item: GestureReflexItem) -> np.ndarray:
    vector = np.asarray(item.pose_vector)
    if item.finger_shape is not None and len(item.finger_shape) == 5:
        return vector
    # Legacy unit vectors contain an unbounded xyz offset. Recover their original
    # scale from the unit-length palm, then compare in the current feature space.
    hand = vector[:63].reshape(21, 3)
    palm = np.linalg.norm(hand[9] - hand[0])
    if palm < EPS:
        return vector
    rel = (hand - hand[0]) / palm
    rel[:, 2] *= Z_DAMPING
    lip_xy = vector[63:65] / palm
    return pose_vector(rel, lip_xy, float(np.linalg.norm(lip_xy)))


def finger_difference(fingers: np.ndarray, item: GestureReflexItem) -> float:
    shape = item.finger_shape
    if shape is None:
        shape = finger_extension(np.asarray(item.pose_vector[:63]).reshape(21, 3))[1:]
    if len(shape) == 4:
        fingers = fingers[-4:]
    if len(shape) != len(fingers):
        return float("inf")
    return float(np.max(np.abs(fingers - shape)))


@dataclass(frozen=True)
class HeldGesture:
    vector: np.ndarray
    fingers: np.ndarray
    distances: tuple[float, float]
    crop: bytes | None
    run: int = 0

    def same_pose(self, item: GestureReflexItem) -> bool:
        if len(item.pose_vector) != 66 or item.lip_distance_range is None:
            return False
        return ((self.distances[1] < NEAR_LIPS) == (item.lip_distance_range[1] < NEAR_LIPS)
                and finger_difference(self.fingers, item) < 0.18
                and pose_similarity(self.vector, template_vector(item)) > MATCH_THRESHOLD)

    def bind(self, action: ReflexAction, text: str) -> GestureReflexItem:
        index, *others = self.fingers[-4:]
        shush = self.distances[1] < 0.65 and index > 0.80 and np.mean(others) < 0.82
        return GestureReflexItem(id=uuid4().hex, label="食指贴唇·嘘" if shush else "定格手势控制",
                                 pose_vector=self.vector.tolist(), finger_shape=tuple(self.fingers),
                                 lip_distance_range=self.distances, action=action, learned_from_utterance=text)


@dataclass(frozen=True)
class Observation:
    time: float
    pose: Pose | None
    run: int


def compatible(pose: Pose, item: GestureReflexItem) -> bool:
    if len(item.pose_vector) != 66:
        return False
    difference = finger_difference(pose.fingers, item)
    if item.lip_distance_range is None:
        return difference <= 0.20
    low, high = item.lip_distance_range
    if high < NEAR_LIPS:
        return difference <= 0.20 and low - 0.25 <= pose.lip_dist <= high + 0.30
    return difference <= 0.22 and pose.lip_dist >= 0.65


class GestureReflex:
    MOCK_ID = "mock_shush"

    def __init__(self):
        self.frames: deque[Observation] = deque()  # Evict by capture time, independent of frame rate.
        self.last_fire = float("-inf")
        self.clear()

    def clear(self) -> None:
        self.frames.clear()
        self.anchor: Pose | None = None
        self.run = self.held = self.hits = 0
        self.last_bound_run = -1
        self.winner: str | None = None
        self.score = 0.0
        self.crop: np.ndarray | None = None
        self.crop_time = float("-inf")

    @property
    def stability(self) -> float:
        return min(1.0, self.held / HOLD_FRAMES)

    def observe(self, pose: Pose | None, *, gaze: bool, now: float, refs: list[GestureReflexItem],
                crop: np.ndarray | None = None, consecutive: bool = True) -> GestureReflexItem | None:
        pose = pose if gaze else None
        if self.frames:
            consecutive = consecutive and 0 < now - self.frames[-1].time <= MAX_FRAME_GAP
        while self.frames and self.frames[0].time < now - WINDOW_SECONDS:
            self.frames.popleft()
        if now - self.crop_time > WINDOW_SECONDS:
            self.crop = None
        prev = self.frames[-1].pose if self.frames and consecutive else None
        anchor = self.anchor
        stable = (consecutive and pose is not None and anchor is not None
                  and pose_similarity(pose.vector, anchor.vector, MAX_HOLD_TILT) > 0.955
                  and np.max(np.abs(pose.fingers - anchor.fingers)) < 0.20
                  and abs(pose.lip_dist - anchor.lip_dist) < (0.35 if anchor.lip_dist < NEAR_LIPS else 1.1))
        if not stable:
            self.run += 1
            self.held = 0
            self.anchor = pose
        self.held += int(pose is not None)
        self.frames.append(Observation(now, pose, self.run))
        if self.held >= HOLD_FRAMES:
            self.crop, self.crop_time = crop, now

        self.score = 0.0
        winner = None
        if pose is not None:
            for item in refs:
                if len(item.pose_vector) != 66:
                    continue
                score = pose_similarity(pose.vector, template_vector(item))
                if score > self.score and compatible(pose, item):
                    self.score, winner = score, item
        if winner is None or self.score <= MATCH_THRESHOLD or now - self.last_fire < COOLDOWN:
            self.winner, self.hits = None, 0
            return None
        steady_step = (prev is not None
                       and pose_similarity(pose.vector, prev.vector, MAX_HOLD_TILT) > 0.955
                       and np.max(np.abs(pose.fingers - prev.fingers)) < 0.20
                       and abs(pose.lip_dist - prev.lip_dist) < (0.35 if prev.lip_dist < NEAR_LIPS else 1.1))
        self.hits = self.hits + 1 if steady_step and self.winner == winner.id else 1
        self.winner = winner.id
        if self.hits < HOLD_FRAMES:
            return None
        self.last_fire, self.hits = now, 0
        return winner

    def capture(self, now: float) -> HeldGesture | None:
        # A command can arrive just after the hand drops. Find the most recent complete hold.
        poses: list[Pose] = []
        run = end = None
        live_run = self.run if self.frames and now - self.frames[-1].time <= MAX_FRAME_GAP else None
        for sample in reversed(self.frames):
            if now - sample.time > WINDOW_SECONDS:
                break
            # A released hold that already taught a command must not bind the next utterance.
            if sample.run <= self.last_bound_run and sample.run != live_run:
                break
            if sample.run != run:
                if len(poses) >= HOLD_FRAMES:
                    break
                poses = []
                run, end = sample.run, sample.time
            if sample.pose is not None:
                poses.append(sample.pose)
        if len(poses) < HOLD_FRAMES:
            return None
        mean = np.mean([p.vector for p in poses], axis=0)
        distances = [p.lip_dist for p in poses]
        crop = jpeg_bytes(self.crop) if end == self.crop_time and self.crop is not None else None
        return HeldGesture(mean / np.linalg.norm(mean), np.mean([p.fingers for p in poses], axis=0),
                           (min(distances), max(distances)), crop, run)

    @classmethod
    def record_mock(cls) -> GestureReflexItem:
        return GestureReflexItem(id=cls.MOCK_ID, label="食指贴唇 · 仿真", pose_vector=[],
                                 requires_gaze=True, action="PAUSE_MUTE",
                                 learned_from_utterance="模拟录制：先别放了")

    @classmethod
    def matches_mock(cls, reflexes: list[GestureReflexItem], gaze_active: bool) -> bool:
        return gaze_active and any(r.id == cls.MOCK_ID for r in reflexes)
