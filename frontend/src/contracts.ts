export const activities = ["STUDY", "GAMING", "CODING", "RELAX", "EMPTY"] as const;
export type Activity = (typeof activities)[number];
export const activityNames: Record<Activity, string> = {
  STUDY: "阅读学习",
  GAMING: "游戏娱乐",
  CODING: "键盘办公",
  RELAX: "放松休息",
  EMPTY: "无人",
};
export const profileIds = [
  "piano_calm",
  "acoustic_jazz",
  "lofi_beats",
  "folk_acoustic",
  "rnb_soul",
  "upbeat_pop",
  "hiphop_rap",
  "rock_band",
  "epic_battle",
] as const;
export type ProfileId = (typeof profileIds)[number];
export type Target = ProfileId | "SILENCE";
export type AmbientId = "rain" | "campfire";
export type Chime = "confirm" | "focus_done" | "reject";
export type Mode = "DEMO_MODE" | "PROD_MODE";
export type Light = "BRIGHT" | "DARK";
export const cues = {
  IDLE_BREATH: "待机呼吸",
  WAKE_GAZE: "注视唤醒",
  THINKING: "思考",
  TUNE_HAPPY: "开心律动",
  AMBIENT_RAIN: "雨滴",
  SYNAPSE_WINK: "眨眼",
  SHUSH_LOCK: "静音",
  FOCUS_TIMER: "专注钟",
  BOUNDARY_CONFUSED: "困惑",
} as const;
export type Cue = keyof typeof cues;
export type Mood = "DEFAULT" | "HAPPY" | "TIRED" | "CURIOUS" | "FROZEN";
export type Animation = "none" | "wink" | "confused" | "laugh" | "salute" | "ok" | "wave" | "shush" | "thumbs_up";
export const taffyExpressions = ["idle", "smile", "angry", "cry", "pout", "surprise", "love",
  "dizzy", "wink", "shy", "ok", "salute", "shush", "standby"] as const;
export type TaffyExpression = "none" | (typeof taffyExpressions)[number];
export type Spectrum = [number, number, number, number, number, number];
export type Tap = "none" | "single_tap" | "double_tap";
export type Brain = "FAST_BRAIN" | "SLOW_BRAIN";
export interface Telemetry {
  event: "HEARTBEAT" | "ATTENTION_SPIKE" | "ENCODER_TURN" | "ENCODER_PRESS" | "TOUCH_TAP" | "INPUT_STATE";
  presence: boolean | null;
  dist_cm: number | null;
  lux: number;
  light_level: Light;
  vol: number;
  tap_action: Tap;
  raw_adc?: number | null;
  encoder_count?: number | null;
  encoder_pressed?: boolean | null;
  touch_active?: boolean | null;
}
export interface Oled {
  oled_cue: Cue;
  mood: Mood;
  one_shot_anim: Animation;
  taffy: TaffyExpression;
  taffy_elapsed_ms: number;
  playing?: boolean;
  rain_overlay: boolean;
  privacy_lock: boolean;
  spectrum: Spectrum;
  title: string;
  toast: string;
  vol: number;
  focus_progress: number | null;
  save_prefs: Record<string, unknown> | null;
}
export interface Edge {
  from: Activity;
  light: Light | "ANY";
  to: Target;
  weight: number;
  origin: string;
  updated_at: string;
  custom_query?: string;
  custom_tracks?: Track[];
}
export interface WorkingMemory {
  active: boolean;
  override_profile: Target | null;
  override_track: string | null;
  resolved_track?: Track | null;
  reason: string | null;
  expires_after_tracks: number;
}
export interface Reflex {
  id: string;
  label: string;
  pose_vector: number[];
  action: "PAUSE_MUTE" | "NEXT_TRACK" | "REPLAY_COMMAND";
  requires_gaze: boolean;
  learned_from_utterance: string;
  finger_shape?: number[] | null;
  lip_distance_range?: [number, number] | null;
  bound_decision?: Record<string, JsonValue>;
  bound_tracks?: Track[];
  command_summary?: string;
}
type JsonValue = string | number | boolean | null | JsonValue[] | { [key: string]: JsonValue };
export interface Track {
  title: string;
  url: string;
  preview?: boolean;
}
export interface NeteaseStatus {
  mode: "vip_or_user" | "anonymous" | "offline";
  nickname: string | null;
  synced_tracks: number;
  vip: boolean;
  syncing: boolean;
  last_error: string | null;
}
export interface Preset {
  waveform: OscillatorType;
  root_hz: number;
  bpm: number;
  cutoff_hz: number;
  notes: number[];
}
export interface Profile {
  id: ProfileId;
  name: string;
  artist: string | null;
  energy: number;
  vocal: boolean;
  synth: Preset;
  tracks: Track[];
}
export interface Ambient {
  id: AmbientId;
  name: string;
  filename: string;
  gain: number;
  synth: string;
  tracks: Track[];
}
export interface Library {
  profiles: Profile[];
  ambient: Ambient[];
  ambient_tracks: Track[];
  removed_tracks?: Track[];
}
export interface Snapshot {
  mode: Mode;
  study_quiet_ducking: boolean;
  synapses: Edge[];
  working_memory: WorkingMemory;
  reflexes: Reflex[];
  activity: Activity;
  candidate_activity: Activity | null;
  candidate_progress: number;
  dwell_seconds: number;
  light_level: Light;
  gaze_active: boolean;
  camera_requested?: boolean;
  camera_active?: boolean;
  camera_available?: boolean;
  camera_status?: string;
  camera_name?: string | null;
  yaw_ratio?: number | null;
  pitch_ratio?: number | null;
  hand_stability?: number;
  reflex_match_score?: number;
  vlm_status?: string;
  vlm_manual_status?: "idle" | "queued" | "analyzing";
  vlm_last_result?: string | null;
  encoder_press_revision?: number;
  esp32: Telemetry;
  serial_connected: boolean;
  serial_port: string | null;
  oled_driver_mode: "SPI_7PIN" | "I2C_4PIN";
  current_profile: Target;
  preferred_profile?: Target | null;
  current_track: Track | null;
  playback_revision: number;
  next_track_profile: Target | null;
  next_track: Track | null;
  playing: boolean;
  rain_enabled: boolean;
  ambient_layer?: AmbientId | null;
  cloud_asr_available?: boolean;
  playback_history?: { timestamp: string; activity: Activity; light_level: Light; profile: Target; track: Track | null }[];
  focus_remaining_s: number | null;
  oled_state: Oled;
  oled_revision: number;
  taffy_companion_mode: boolean;
  library_revision: number;
}
export interface Mock {
  activity?: Activity;
  candidate_activity?: Activity;
  light_level?: Light;
  lux?: number;
  vol?: number;
  dist_cm?: number;
  gaze_active?: boolean;
  tap_action?: Tap;
  oled_cue?: Cue;
  mood?: Mood;
  taffy?: TaffyExpression;
  taffy_companion_mode?: boolean;
  gesture?: "record" | "trigger";
}
export interface Log {
  brain: Brain;
  timestamp: string;
  message: string;
  feed_reset_id?: string;
}
export interface AudioCommand {
  command:
    | "CROSSFADE_TO"
    | "QUEUE_NEXT"
    | "SET_DUCKING"
    | "SET_AMBIENT"
    | "PLAY_TTS_OR_CHIME"
    | "PAUSE_MUTE"
    | "RESUME";
  profile: Target | null;
  track: Track | null;
  gain: number | null;
  enabled: boolean | null;
  duration_s: number;
  ambient_layer?: AmbientId | null;
  tts_url?: string | null;
  tts_text?: string | null;
  chime?: Chime | null;
}
export type ServerMessage =
  | { type: "STATE_SNAPSHOT"; payload: Snapshot; request_id?: string }
  | { type: "BRAIN_LOG"; payload: Log }
  | { type: "AUDIO_COMMAND"; payload: AudioCommand };
export type ClientMessage =
  | { type: "MODE_SWITCH"; payload: { mode: Mode } }
  | { type: "CAMERA_CONTROL"; payload: { enabled: boolean } }
  | { type: "SCENE_CAPTURE"; payload: Record<string, never> }
  | { type: "RESET_PRIORS"; payload: Record<string, never> }
  | { type: "MOCK_INJECT"; payload: Mock }
  | { type: "SPECTRUM_FRAME"; payload: { spectrum: Spectrum } }
  | { type: "SET_PLAYING"; payload: { playing: boolean }; request_id: string }
  | { type: "PLAY_TRACK"; payload: { profile: ProfileId; track_url?: string | null } }
  | { type: "REMOVE_TRACK"; payload: { track_url: string } }
  | { type: "RESTORE_TRACKS"; payload: { track_url?: string | null } }
  | {
      type: "TRACK_EVENT";
      payload: {
        event: "TRACK_SKIPPED_EARLY" | "TRACK_SKIPPED" | "TRACK_FINISHED";
        elapsed_s?: number;
        playback_revision?: number;
      };
    }
  | { type: "USER_UTTERANCE_TEXT"; payload: { text: string; pair_gesture?: boolean } };
