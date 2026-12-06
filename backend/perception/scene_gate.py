import asyncio
import base64
from time import monotonic
from typing import Literal

import cv2
import httpx
import numpy as np
from pydantic import Field

from ..brain.chat_gateway import chat_object
from ..config import Settings
from ..schemas import Activity, Contract, Fraction, TransitionMode

SETTLE_FRAMES = {TransitionMode.DEMO_MODE: 3, TransitionMode.PROD_MODE: 7}
COOLDOWN_SECONDS = {TransitionMode.DEMO_MODE: 1.0, TransitionMode.PROD_MODE: 15.0}
DWELL_SECONDS = {TransitionMode.DEMO_MODE: 0.5, TransitionMode.PROD_MODE: 35.0}
MIN_SCENE_CONFIDENCE = 0.65


class SceneResult(Contract):
    activity: Activity | Literal["NONE"]
    confidence: Fraction = Field(strict=True)


class GestureName(Contract):
    label: str = Field(min_length=1, max_length=16, pattern=r"[\u3400-\u9fff]")


class VisionFailure(Contract):
    reason: str


def jpeg_bytes(frame: np.ndarray) -> bytes:
    height, width = frame.shape[:2]
    scale = min(1.0, 512 / max(height, width))
    if scale < 1:
        frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 78])
    if not ok:
        raise ValueError("JPEG 编码失败")
    return jpg.tobytes()


class RemoteVision:
    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None):
        self.settings, self.transport = settings, transport

    @property
    def enabled(self):
        return bool(self.settings.LLM_API_KEY.get_secret_value().strip())

    async def infer(self, frame: np.ndarray | bytes, *, naming: bool = False) -> SceneResult | GestureName | VisionFailure | None:
        if not self.enabled:
            return None
        if naming:
            prompt = '给画面中的手势起简短中文名。只输出 JSON {"label":"手势名"}。'
        else:
            prompt = (
                '先判断镜头正前方近处的主位置是否有人，再判断主用户是否有明确的活动事件。'
                '主用户包括桌前主座位上的人，也包括在展台近处正对镜头站立或俯身面向音箱体验的人。'
                '只忽略远处背景中走动或围观的无关路人。'
                '翻阅书本或纸质资料、执笔书写或低头阅读桌面书页，选 "STUDY"。'
                '双手握持游戏手柄，选 "GAMING"。可见的手正在键盘上打字，或在电脑前操作鼠标，选 "CODING"。'
                '书本和电脑同时出现时，以手正在操作的对象为准。仅有电脑或目光看向屏幕不足以判定办公。'
                '身体明显后仰、倚靠椅背放松休息，选 "RELAX"。'
                '近处主位置有人但没有上述明确动作或道具事件时，必须输出 "NONE"，严禁输出 "EMPTY"。'
                '例如正常端坐、看向镜头或屏幕、说话交互、近处站立体验、双手在画面外或静放桌面，'
                '以及手部或道具被遮挡而无法确认事件，都选 "NONE"。'
                '只有近处主位置完全空无一人（空椅或空桌，近处也没有站立或俯身的人）才选 "EMPTY"。'
                '只输出单个 JSON 对象，格式为 {"activity": "STUDY" | "GAMING" | "CODING" | "RELAX" | "NONE" | "EMPTY", '
                '"confidence": 0到1的数值}，activity 只选其中一个值。'
            )
        try:
            jpg = frame if isinstance(frame, bytes) else await asyncio.to_thread(jpeg_bytes, frame)
            uri = "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")
            async with asyncio.timeout(8), httpx.AsyncClient(timeout=8, transport=self.transport) as client:
                obj = await chat_object(client, self.settings, self.settings.VLM_MODEL, [{"role": "user", "content": [
                    {"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": uri}}]}])
                return (GestureName if naming else SceneResult).model_validate(obj)
        except httpx.HTTPStatusError as exc:
            reason = f"网关返回 HTTP {exc.response.status_code}"
        except (httpx.TimeoutException, TimeoutError):
            reason = "等待视觉网关超时"
        except (httpx.HTTPError, httpx.InvalidURL):
            reason = "视觉网关连接失败"
        except (ValueError, KeyError, IndexError, TypeError, cv2.error):
            reason = "图像编码或模型回复格式异常"
        return None if naming else VisionFailure(reason=reason)


def scene_view(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.resize(frame, (32, 24), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def view_changed(before: np.ndarray, after: np.ndarray, mode: TransitionMode) -> bool:
    delta = cv2.absdiff(before, after)
    # A book moved aside can reveal the keyboard in a small part of an otherwise fixed view.
    return delta.mean() > 16 or (mode == TransitionMode.DEMO_MODE and np.mean(delta >= 48) >= 0.05)


class SceneMotion:
    """A changed baseline opens one transition; quiet consecutive frames close it."""
    def __init__(self):
        self.baseline = self.quiet_anchor = None
        self.moving, self.quiet = False, 0

    def update(self, frame: np.ndarray, face: np.ndarray | None, hand: np.ndarray | None,
               mode: TransitionMode) -> str | None:
        thumb = scene_view(frame)
        height, width = frame.shape[:2]
        nose = face[1, :2] / (width, height) if face is not None else np.array([-1., -1.])
        wrist = hand[0, :2] / (width, height) if hand is not None else None
        current = (thumb, nose, wrist)
        if self.baseline is None:
            self.baseline = current
            return None
        reference = self.quiet_anchor if self.moving else self.baseline
        shift = np.linalg.norm(nose - reference[1])
        if wrist is not None and reference[2] is not None:
            shift = max(shift, np.linalg.norm(wrist - reference[2]))
        if not self.moving and (shift > 0.13 or view_changed(reference[0], thumb, mode)):
            self.moving, self.quiet = True, 0
            self.quiet_anchor = current
            return "moving"
        if self.moving:
            if shift >= 0.035 or cv2.absdiff(thumb, reference[0]).mean() >= 4:
                self.quiet_anchor, self.quiet = current, 0
                return None
            self.quiet += 1
            if self.quiet >= SETTLE_FRAMES[mode]:
                self.baseline, self.moving = current, False
                return "settled"
        return None


class SceneGate:
    def __init__(self):
        self.candidate: Activity | None = None
        self.since = 0.0
        self.last_request = float("-inf")
        self.from_camera = False

    def ready(self, mode: TransitionMode) -> bool:
        return monotonic() - self.last_request >= COOLDOWN_SECONDS[mode]

    def reserve(self, mode: TransitionMode) -> bool:
        if not self.ready(mode):
            return False
        self.last_request = monotonic()
        return True

    def observe(self, candidate: Activity | None, *, from_camera: bool = False) -> None:
        self.from_camera = candidate is not None and from_camera
        if self.candidate != candidate:
            self.candidate, self.since = candidate, monotonic()

    def progress(self, mode: TransitionMode) -> float:
        if self.candidate is None:
            return 0.0
        return min(1.0, (monotonic() - self.since) / DWELL_SECONDS[mode])
