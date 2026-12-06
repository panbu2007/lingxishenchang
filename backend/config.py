"""Settings are resolved relative to the checkout, including when launched from elsewhere."""
import os
import sys
from pathlib import Path
from typing import get_args

from dotenv import dotenv_values
from pydantic import BaseModel, Field, SecretStr, field_validator

from .profile_migration import LEGACY_PROFILE_IDS
from .schemas import AmbientId, DriverMode, ProfileId, TransitionMode

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "backend" / "data"


def _model_chain(primary: str, fallbacks: str) -> list[str]:
    models = (name.strip() for name in (primary, *fallbacks.split(",")))
    return list(dict.fromkeys(name for name in models if name))


class Settings(BaseModel):
    LLM_API_BASE: str = "https://api.openai.com/v1"
    LLM_API_KEY: SecretStr = SecretStr("")
    LLM_MODEL: str = "gpt-4.1"
    LLM_FALLBACK_MODELS: str = ""
    VLM_MODEL: str = "qwen3-vl-plus"
    ASR_MODEL: str = "qwen3-omni-flash"
    ASR_FALLBACK_MODELS: str = ""
    LOCAL_ASR_BASE: str = ""
    LOCAL_ASR_MODEL: str = "Qwen/Qwen3-ASR-0.6B"
    LOCAL_ASR_TIMEOUT_S: float = Field(default=120, gt=0, allow_inf_nan=False)
    ASR_MIN_DB: float | None = Field(default=None, ge=-90, le=0)
    ESP32_SERIAL_PORT: str = "AUTO"
    ESP32_BAUDRATE: int = Field(default=115200, gt=0)
    OLED_DRIVER_MODE: DriverMode = "SPI_7PIN"
    CAMERA_INDEX: int = Field(default=0, ge=0)
    MACOS_CAMERA_NAME: str = ""
    DEFAULT_TRANSITION_MODE: TransitionMode = TransitionMode.DEMO_MODE
    NETEASE_MUSIC_U: SecretStr = SecretStr("")
    netease_playlists: dict[ProfileId | AmbientId, int] = Field(default_factory=dict)

    @field_validator("ASR_MIN_DB", mode="before")
    @classmethod
    def _blank_min_db(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value

    def camera_source(self) -> str | int:
        name = self.MACOS_CAMERA_NAME.strip()
        return name if sys.platform == "darwin" and name else self.CAMERA_INDEX

    def llm_model_chain(self) -> list[str]:
        return _model_chain(self.LLM_MODEL, self.LLM_FALLBACK_MODELS)

    def asr_model_chain(self) -> list[str]:
        return _model_chain(self.ASR_MODEL, self.ASR_FALLBACK_MODELS)

    def local_asr_enabled(self) -> bool:
        return bool(self.LOCAL_ASR_BASE.strip())

    def asr_enabled(self) -> bool:
        return self.local_asr_enabled() or bool(self.LLM_API_KEY.get_secret_value().strip())

    @classmethod
    def load(cls, env_path: Path = ROOT / ".env") -> "Settings":
        values = {**dotenv_values(env_path, encoding="utf-8-sig"), **os.environ}
        for old, new in LEGACY_PROFILE_IDS.items():
            old_key = "NETEASE_PLAYLIST_" + old.upper()
            if old_key in values:
                values.setdefault("NETEASE_PLAYLIST_" + new.upper(), values[old_key])
        playlists = {}
        for group in (*get_args(ProfileId), *get_args(AmbientId)):
            value = (values.get("NETEASE_PLAYLIST_" + group.upper()) or "").strip()
            if value.isascii() and value.isdecimal() and int(value) > 0:
                playlists[group] = int(value)
        return cls.model_validate({**{k: values[k] for k in cls.model_fields if values.get(k) is not None},
                                   "netease_playlists": playlists})
