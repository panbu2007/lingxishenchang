import { useRef, useState } from "react";
import {
  AudioLines,
  CloudRain,
  Flame,
  Headphones,
  Pause,
  Play,
  RefreshCw,
  SkipForward,
  Square,
} from "lucide-react";
import type { AmbientId, ClientMessage, Library, ProfileId, Snapshot, Track } from "../contracts";
import type { WebAudioEngine } from "../audio/WebAudioEngine";
import LibraryDrawer from "./LibraryDrawer";
import NeteaseControl from "./NeteaseControl";

const sourceLabels = { "合成": "SYNTH · 合成音源", NCM: "NCM · 网易云", "本地": "LOCAL · 本地文件" };

interface Props {
  state: Snapshot;
  library?: Library;
  engine: WebAudioEngine;
  audioEnabled: boolean;
  localOutput: boolean;
  togglePlayback: () => void;
  online: boolean;
  send: (message: ClientMessage) => boolean;
  rescan: () => Promise<void>;
  warn: (message: string) => void;
}
export default function Player({ state, library, engine, audioEnabled, localOutput, togglePlayback, online, send, rescan, warn }: Props) {
  const [selected, setSelected] = useState<ProfileId>("piano_calm");
  const [audition, setAudition] = useState(false);
  const [scanning, setScanning] = useState(false);
  const activationOnly = useRef(false);
  const profile = library?.profiles.find((p) => p.id === state.current_profile);
  const utter = (text: string) => send({ type: "USER_UTTERANCE_TEXT", payload: { text, pair_gesture: false } });
  const withAudio = async (action: () => void) => {
    try {
      await engine.unlock();
      action();
    } catch {
      warn("本机音频输出未就绪，请重新点击播放");
    }
  };
  const preview = () => {
    if (audition) {
      engine.stopPreview();
      setAudition(false);
      return;
    }
    const p = library?.profiles.find((p) => p.id === selected);
    if (p)
      void withAudio(() => {
        engine.preview(p, () => setAudition(false));
        setAudition(true);
      });
  };
  const toggle = () => {
    // Global pointerdown/keydown can unlock the context before this same gesture's click.
    const needsUnlock = activationOnly.current || (state.playing && !engine.enabled);
    activationOnly.current = false;
    if (!needsUnlock) {
      engine.stopPreview();
      setAudition(false);
      togglePlayback();
    }
    if (!engine.enabled) void engine.unlock().catch(() => warn("本机音频输出未就绪，请重新点击播放"));
  };
  const stopIcon = state.playing && audioEnabled;
  const rememberActivation = () => { activationOnly.current = state.playing && !engine.enabled; };
  const track = state.current_track;
  const sourceFor = (item: Track | null, channel: "music" | "ambient" = "music") => {
    if (!item || engine.synthFallback(item, channel)) return "合成";
    if (item.url.startsWith("/api/netease/stream/")) return "NCM";
    return item.url.startsWith("/audio/") ? "本地" : "合成";
  };
  const source = sourceFor(track);
  const ambientLayer = state.ambient_layer ?? (state.rain_enabled ? "rain" : null);
  const toggleAmbient = (id: AmbientId) => void withAudio(() => {
    const enabled = ambientLayer === id;
    if (id === "rain") utter(enabled ? "关闭雨声" : "叠加雨声");
    else utter(enabled ? "关闭篝火" : "叠加壁炉柴火声");
  });
  const playTrack = (profile: ProfileId, track: Track | null) => {
    engine.stopPreview();
    setAudition(false);
    send({ type: "PLAY_TRACK", payload: { profile, track_url: track?.url ?? null } });
    if (!engine.enabled) void engine.unlock().catch(() => warn("本机音频输出未就绪，请重新点击播放"));
  };
  const removeTrack = (item: Track) => {
    if (send({ type: "REMOVE_TRACK", payload: { track_url: item.url } }))
      warn(`已移出曲库 · ${item.title}`);
  };
  const restoreTracks = (trackUrl?: string) => {
    if (send({ type: "RESTORE_TRACKS", payload: trackUrl ? { track_url: trackUrl } : {} }))
      warn(trackUrl ? "已恢复曲目至曲库" : "已恢复全部已移出曲目");
  };
  return (
    <section className="panel player">
      <header className="panel-head player-head">
        <h2>
          <AudioLines />
          双轨播放器
        </h2>
        <NeteaseControl online={online} revision={state.library_revision} />
        <button
          className="text-action"
          disabled={scanning || !online}
          onClick={async () => {
            setScanning(true);
            try {
              await rescan();
            } finally {
              setScanning(false);
            }
          }}
        >
          <RefreshCw size={12} className={scanning ? "spin" : ""} />
          刷新曲库
        </button>
      </header>
      <div className="deck">
        <div className={"album-icon" + (stopIcon ? " is-playing" : "")}>
          <i />
          <i />
          <i />
          <i />
          <i />
        </div>
        <div className="track-info">
          <strong>
            {state.current_track?.title ||
              profile?.name ||
              (state.current_profile === "SILENCE" ? "静音守护" : "等待曲库")}
          </strong>
          <span>
            {state.current_profile === "SILENCE" ? "静音" : sourceLabels[source]}
            {track?.preview && source !== "合成" ? " · 试听" : ""}
            <b>·</b>
            {!state.playing ? "已暂停" : !audioEnabled ? "点击激活音频" : !localOutput ? "其他标签页播放中" : engine.buffering ? "缓冲中" : "播放中"}
          </span>
        </div>
        <button
          className="play-button"
          disabled={!online || !library}
          aria-label={stopIcon ? "暂停播放" : state.playing ? "激活本机音频" : "播放声场"}
          onPointerDown={rememberActivation}
          onKeyDown={e => { if (!e.repeat && (e.key === "Enter" || e.key === " ")) rememberActivation(); }}
          onClick={toggle}
        >
          {stopIcon ? <Pause /> : <Play />}
        </button>
        <button
          className="icon-btn next"
          aria-label="下一首"
          disabled={!online || !library}
          onClick={() => {
            const elapsed_s = state.playing && localOutput ? engine.elapsed() : undefined;
            send({
              type: "TRACK_EVENT",
              payload: {
                event: elapsed_s !== undefined && elapsed_s < 15 ? "TRACK_SKIPPED_EARLY" : "TRACK_SKIPPED",
                elapsed_s,
                playback_revision: state.playback_revision,
              },
            });
          }}
        >
          <SkipForward />
        </button>
      </div>
      {state.next_track_profile && (
        <div className="queued">
          待播 ·{" "}
          {state.next_track?.title ||
            library?.profiles.find((p) => p.id === state.next_track_profile)?.name ||
            state.next_track_profile}
        </div>
      )}
      <div className="player-tools">
        <label>
          <Headphones size={14} />
          <select
            aria-label="合成试听声场"
            value={selected}
            onChange={(e) => setSelected(e.target.value as ProfileId)}
          >
            {library?.profiles.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </select>
        </label>
        <button
          className={"preview-button " + (audition ? "on" : "")}
          disabled={!online || !library}
          onClick={preview}
        >
          {audition ? <Square /> : <Play />}
          {audition ? "停止试听" : "合成试听"}
        </button>
        <button
          className={"rain-button " + (ambientLayer === "rain" ? "on" : "")}
          disabled={!online}
          aria-pressed={ambientLayer === "rain"}
          onClick={() => toggleAmbient("rain")}
        >
          <CloudRain />
          雨声
        </button>
        <button
          className={"rain-button fire-button " + (ambientLayer === "campfire" ? "on" : "")}
          disabled={!online}
          aria-pressed={ambientLayer === "campfire"}
          onClick={() => toggleAmbient("campfire")}
        >
          <Flame />
          壁炉
        </button>
      </div>
      <LibraryDrawer state={state} library={library} online={online} ambientLayer={ambientLayer}
        sourceFor={sourceFor} playTrack={playTrack} removeTrack={removeTrack}
        restoreTracks={restoreTracks} toggleAmbient={toggleAmbient} />
    </section>
  );
}
