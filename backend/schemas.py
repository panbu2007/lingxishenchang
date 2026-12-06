"""Wire models. Both transports serialize using aliases (in particular the key 'from')."""
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, serialize_by_alias=True)


class Activity(StrEnum):
    STUDY = "STUDY"
    GAMING = "GAMING"
    CODING = "CODING"
    RELAX = "RELAX"
    EMPTY = "EMPTY"


class LightLevel(StrEnum):
    BRIGHT = "BRIGHT"
    DARK = "DARK"


class TransitionMode(StrEnum):
    DEMO_MODE = "DEMO_MODE"
    PROD_MODE = "PROD_MODE"


ProfileId = Literal["piano_calm", "acoustic_jazz", "lofi_beats", "folk_acoustic", "rnb_soul",
                    "upbeat_pop", "hiphop_rap", "rock_band", "epic_battle"]
SoundTarget = ProfileId | Literal["SILENCE"]
AmbientId = Literal["rain", "campfire"]
Chime = Literal["confirm", "focus_done", "reject"]
OledCue = Literal["IDLE_BREATH", "WAKE_GAZE", "THINKING", "TUNE_HAPPY", "AMBIENT_RAIN",
                  "SYNAPSE_WINK", "SHUSH_LOCK", "FOCUS_TIMER", "BOUNDARY_CONFUSED"]
Mood = Literal["DEFAULT", "HAPPY", "TIRED", "CURIOUS", "FROZEN"]
SongMood = Literal["happy", "sad"]
Animation = Literal["none", "wink", "confused", "laugh", "salute", "ok", "wave", "shush", "thumbs_up"]
TaffyExpression = Literal["none", "idle", "smile", "angry", "cry", "pout", "surprise", "love",
                          "dizzy", "wink", "shy", "ok", "salute", "shush", "standby"]
TapAction = Literal["none", "single_tap", "double_tap"]
DriverMode = Literal["SPI_7PIN", "I2C_4PIN"]
Percent = Annotated[int, Field(strict=True, ge=0, le=100)]
Spectrum = Annotated[list[Percent], Field(min_length=6, max_length=6)]
Fraction = Annotated[float, Field(ge=0, le=1)]
Lux = Annotated[int, Field(ge=0, le=1000)]
Distance = Annotated[float, Field(ge=0)]
Brain = Literal["FAST_BRAIN", "SLOW_BRAIN"]
ReflexAction = Literal["PAUSE_MUTE", "NEXT_TRACK", "REPLAY_COMMAND"]


class Track(Contract):
    title: str
    url: str
    preview: bool = Field(default=False, exclude_if=lambda value: not value)


class SynapseEdge(Contract):
    from_activity: Activity = Field(alias="from")
    light: LightLevel | Literal["ANY"]
    to: SoundTarget
    weight: Fraction
    origin: str
    updated_at: str
    custom_query: str | None = Field(default=None, exclude_if=lambda value: value is None)
    custom_tracks: list[Track] = Field(default_factory=list, exclude_if=lambda value: not value)


class WorkingMemoryState(Contract):
    active: bool = False
    override_profile: SoundTarget | None = None
    override_track: str | None = None
    resolved_track: Track | None = Field(default=None, exclude_if=lambda value: value is None)
    reason: str | None = None
    expires_after_tracks: int = Field(default=0, ge=0)


class GestureReflexItem(Contract):
    id: str
    label: str
    pose_vector: list[float]
    requires_gaze: bool = True
    action: ReflexAction
    learned_from_utterance: str
    finger_shape: tuple[float, ...] | None = None
    lip_distance_range: tuple[float, float] | None = None
    bound_decision: dict[str, JsonValue] | None = Field(default=None, exclude_if=lambda v: v is None)
    bound_tracks: list[Track] = Field(default_factory=list, exclude_if=lambda v: not v)
    command_summary: str | None = Field(default=None, exclude_if=lambda v: v is None)


class MemoryState(Contract):
    mode: TransitionMode
    study_quiet_ducking: bool = False
    synapses: list[SynapseEdge]
    working_memory: WorkingMemoryState
    reflexes: list[GestureReflexItem]


class OledStatePayload(Contract):
    oled_cue: OledCue = "IDLE_BREATH"
    mood: Mood = "DEFAULT"
    one_shot_anim: Animation = "none"
    taffy: TaffyExpression = "standby"
    taffy_elapsed_ms: int = Field(default=0, ge=0)
    playing: bool = False
    rain_overlay: bool = False
    privacy_lock: bool = False
    spectrum: Spectrum = Field(default_factory=lambda: [0] * 6)
    title: str = ""
    toast: str = ""
    vol: Percent = 70
    focus_progress: Fraction | None = None
    save_prefs: dict[str, JsonValue] | None = None


class Esp32Telemetry(Contract):
    event: Literal["HEARTBEAT", "ATTENTION_SPIKE", "ENCODER_TURN", "ENCODER_PRESS", "TOUCH_TAP", "INPUT_STATE"]
    presence: bool | None = None
    dist_cm: Distance | None = None
    lux: Lux
    light_level: LightLevel
    vol: Percent
    tap_action: TapAction
    raw_adc: Annotated[int, Field(strict=True, ge=0, le=4095)] | None = None
    encoder_count: int | None = None
    encoder_pressed: bool | None = None
    touch_active: bool | None = None


class PlaybackRecord(Contract):
    timestamp: str
    activity: Activity
    light_level: LightLevel
    profile: SoundTarget
    track: Track | None


class SynthPreset(Contract):
    waveform: Literal["sine", "triangle", "square", "sawtooth"]
    root_hz: float = Field(gt=0)
    bpm: int = Field(gt=0)
    cutoff_hz: int = Field(gt=0)
    notes: list[int] = Field(min_length=1)


class AudioProfile(Contract):
    id: ProfileId
    name: str
    energy: Fraction
    default_mood: SongMood = Field(default="happy", exclude=True)
    vocal: bool
    artist: str | None = None
    synth: SynthPreset
    tracks: list[Track] = Field(default_factory=list)


class AmbientLayer(Contract):
    id: AmbientId
    name: str
    filename: str
    gain: Fraction
    synth: Literal["filtered_noise", "crackle"]
    tracks: list[Track] = Field(default_factory=list)


class AudioLibrary(Contract):
    song_moods: dict[str, SongMood] = Field(default_factory=dict, exclude=True)
    profiles: list[AudioProfile]
    ambient: list[AmbientLayer]
    ambient_tracks: list[Track] = Field(default_factory=list)
    removed_tracks: list[Track] = Field(default_factory=list)


class SystemStateSnapshot(MemoryState):
    activity: Activity
    candidate_activity: Activity | None = None
    candidate_progress: Fraction = 0
    dwell_seconds: float
    light_level: LightLevel
    gaze_active: bool = False
    camera_requested: bool = False
    camera_active: bool = False
    camera_available: bool = False
    camera_status: str = "off"
    camera_name: str | None = None
    yaw_ratio: float | None = None
    pitch_ratio: float | None = None
    hand_stability: Fraction = 0
    reflex_match_score: Fraction = 0
    vlm_status: str = "no_key"
    vlm_manual_status: Literal["idle", "queued", "analyzing"] = "idle"
    vlm_last_result: str | None = None
    encoder_press_revision: int = 0
    esp32: Esp32Telemetry
    serial_connected: bool = False
    serial_port: str | None = None
    oled_driver_mode: DriverMode
    oled_revision: int = 0
    taffy_companion_mode: bool = False
    library_revision: int = 0
    current_profile: SoundTarget
    preferred_profile: SoundTarget | None = None
    playback_revision: int = 0
    current_track: Track | None = None
    next_track_profile: SoundTarget | None = None
    next_track: Track | None = None
    playing: bool = False
    rain_enabled: bool = False
    ambient_layer: AmbientId | None = None
    playback_history: list[PlaybackRecord] = Field(default_factory=list)
    cloud_asr_available: bool = False
    focus_remaining_s: int | None = None
    oled_state: OledStatePayload


class MockPayload(Contract):
    # activity injects an already confirmed state. candidate_activity exercises dwell timing.
    activity: Activity | None = None
    candidate_activity: Activity | None = None
    light_level: LightLevel | None = None
    dist_cm: Distance | None = None
    lux: Lux | None = None
    vol: Percent | None = None
    gaze_active: bool | None = None
    tap_action: TapAction | None = None
    gesture: Literal["record", "trigger"] | None = None
    oled_cue: OledCue | None = None
    mood: Mood | None = None
    taffy_companion_mode: bool | None = None
    taffy: TaffyExpression | None = None

    @model_validator(mode="after")
    def consistent(self):
        if not any(getattr(self, key) is not None for key in type(self).model_fields):
            raise ValueError("至少指定一个注入字段")
        if self.activity is not None and self.candidate_activity is not None:
            raise ValueError("请选择稳态或候选态")
        if self.lux is not None and self.light_level is not None:
            if (self.lux < 220) != (self.light_level == LightLevel.DARK):
                raise ValueError("照度与明暗枚举冲突")
        return self


class AudioCommandPayload(Contract):
    command: Literal["CROSSFADE_TO", "QUEUE_NEXT", "SET_DUCKING", "SET_AMBIENT",
                     "PLAY_TTS_OR_CHIME", "PAUSE_MUTE", "RESUME"]
    profile: SoundTarget | None = None
    track: Track | None = None
    gain: Fraction | None = None
    enabled: bool | None = None
    ambient_layer: AmbientId | None = None
    tts_url: str | None = None
    tts_text: str | None = Field(default=None, max_length=15)
    chime: Chime | None = None
    duration_s: float = Field(default=1.5, ge=0)


class BrainLogPayload(Contract):
    brain: Brain
    timestamp: str
    message: str
    feed_reset_id: str | None = Field(default=None, exclude_if=lambda value: value is None)


class SpectrumPayload(Contract):
    spectrum: Spectrum


class TrackEventPayload(Contract):
    event: Literal["TRACK_SKIPPED_EARLY", "TRACK_SKIPPED", "TRACK_FINISHED"]
    elapsed_s: float | None = Field(default=None, ge=0)
    playback_revision: int | None = Field(default=None, ge=0)


class PlayTrackPayload(Contract):
    profile: ProfileId
    track_url: str | None = Field(default=None, max_length=512)


class RemoveTrackPayload(Contract):
    track_url: str = Field(min_length=1, max_length=512, pattern=r"\S")


class RestoreTracksPayload(Contract):
    track_url: str | None = Field(default=None, min_length=1, max_length=512, pattern=r"\S")


class SetPlayingPayload(Contract):
    playing: bool = Field(strict=True)


RequestId = Annotated[str, Field(min_length=1, max_length=64)]


class UtterancePayload(Contract):
    text: str = Field(min_length=1, max_length=512, pattern=r"\S")
    pair_gesture: bool = Field(default=True, strict=True)


class ModePayload(Contract):
    mode: TransitionMode


class EmptyPayload(Contract):
    pass


class MockInject(Contract):
    type: Literal["MOCK_INJECT"] = "MOCK_INJECT"
    payload: MockPayload


class ModeSwitch(Contract):
    type: Literal["MODE_SWITCH"] = "MODE_SWITCH"
    payload: ModePayload


class CameraPayload(Contract):
    enabled: bool = Field(strict=True)


class CameraControl(Contract):
    type: Literal["CAMERA_CONTROL"] = "CAMERA_CONTROL"
    payload: CameraPayload


class SceneCapture(Contract):
    type: Literal["SCENE_CAPTURE"] = "SCENE_CAPTURE"
    payload: EmptyPayload = Field(default_factory=EmptyPayload)


class ResetPriors(Contract):
    type: Literal["RESET_PRIORS"] = "RESET_PRIORS"
    payload: EmptyPayload = Field(default_factory=EmptyPayload)


class SpectrumFrame(Contract):
    type: Literal["SPECTRUM_FRAME"] = "SPECTRUM_FRAME"
    payload: SpectrumPayload


class TrackEvent(Contract):
    type: Literal["TRACK_EVENT"] = "TRACK_EVENT"
    payload: TrackEventPayload


class PlayTrack(Contract):
    type: Literal["PLAY_TRACK"] = "PLAY_TRACK"
    payload: PlayTrackPayload


class RemoveTrack(Contract):
    type: Literal["REMOVE_TRACK"] = "REMOVE_TRACK"
    payload: RemoveTrackPayload


class RestoreTracks(Contract):
    type: Literal["RESTORE_TRACKS"] = "RESTORE_TRACKS"
    payload: RestoreTracksPayload = Field(default_factory=RestoreTracksPayload)


class SetPlaying(Contract):
    type: Literal["SET_PLAYING"] = "SET_PLAYING"
    payload: SetPlayingPayload
    request_id: RequestId | None = None


class UserUtterance(Contract):
    type: Literal["USER_UTTERANCE_TEXT"] = "USER_UTTERANCE_TEXT"
    payload: UtterancePayload


class SnapshotMessage(Contract):
    type: Literal["STATE_SNAPSHOT"] = "STATE_SNAPSHOT"
    payload: SystemStateSnapshot
    request_id: RequestId | None = Field(default=None, exclude_if=lambda value: value is None)


class AudioCommand(Contract):
    type: Literal["AUDIO_COMMAND"] = "AUDIO_COMMAND"
    payload: AudioCommandPayload


class BrainLog(Contract):
    type: Literal["BRAIN_LOG"] = "BRAIN_LOG"
    payload: BrainLogPayload


ClientMessage = Annotated[MockInject | ModeSwitch | ResetPriors | SpectrumFrame | TrackEvent | PlayTrack |
                          RemoveTrack | RestoreTracks | SetPlaying | UserUtterance | CameraControl | SceneCapture,
                          Field(discriminator="type")]
ServerMessage = Annotated[SnapshotMessage | AudioCommand | BrainLog, Field(discriminator="type")]
client_adapter = TypeAdapter(ClientMessage)
