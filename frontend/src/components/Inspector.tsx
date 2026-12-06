import { useState } from "react";
import {
  Activity as Pulse,
  ChevronDown,
  ChevronRight,
  Eye,
  Fingerprint,
  FlaskConical,
  Moon,
  Monitor,
  Play,
  Sun,
} from "lucide-react";
import {
  activities,
  cues,
  type Brain,
  type Cue,
  type Log,
  type Mock,
  type Snapshot,
} from "../contracts";
import VoiceInput from "./VoiceInput";
import type { WebAudioEngine } from "../audio/WebAudioEngine";
import { activeTaffy } from "./OledPreview";
import { taffyClips } from "./TaffyFrames";

const scripts = [
  "以后看书给我放邓紫棋", "现在临时放首江南", "人声太吵换成纯器乐", "背景叠一层窗外雨声",
  "专注 15 秒后提醒我休息", "放刚才打游戏那首", "今天上海天气怎么样？",
];

export function EventFeed({
  logs,
  submit,
  online,
  state,
  engine,
}: {
  logs: Log[];
  submit: (text: string, pairGesture?: boolean) => Promise<boolean>;
  online: boolean;
  state: Snapshot;
  engine: WebAudioEngine;
}) {
  const [filter, setFilter] = useState<Brain>();
  const visible = logs.filter((l) => !filter || l.brain === filter);
  return (
    <section className="panel events">
      <header className="panel-head">
        <h2>
          <Pulse />
          双脑事件流
        </h2>
        <span className={"live-tag " + (online ? "linked" : "")}>
          <i className="dot" /> {online ? "实时" : "离线"}
        </span>
      </header>
      <div className="brain-filters">
        {(["FAST_BRAIN", "SLOW_BRAIN"] as const).map((brain, i) => (
          <button
            key={brain}
            aria-pressed={filter === brain}
            className={!filter || filter === brain ? "on" : ""}
            onClick={() => setFilter(filter === brain ? undefined : brain)}
          >
            <i className={"dot " + (i ? "amber" : "green")} />
            System {i + 1} {i ? "慢脑" : "快脑"}
          </button>
        ))}
      </div>
      <div className="log-scroll" role="log" aria-live="off">
        {visible.map((log, i) => (
          <div
            className={"log-entry " + (log.brain === "SLOW_BRAIN" ? "slow" : "fast")}
            key={log.timestamp + log.message + i}
          >
            <i className="log-node" />
            <div className="log-meta">
              <span>{log.brain === "FAST_BRAIN" ? "SYSTEM 1" : "SYSTEM 2"}</span>
              <time>{new Date(log.timestamp).toLocaleTimeString("en-GB", { hour12: false })}</time>
            </div>
            <div>{log.message}</div>
          </div>
        ))}
        {!visible.length && <p className="empty-line">等待通道事件</p>}
      </div>
      <VoiceInput online={online} state={state} engine={engine} submit={submit} logs={logs} />
      <details className="script-drawer">
        <summary>游园会核心剧本</summary>
        <div className="script-chips">
          {scripts.map((script) => <button type="button" disabled={!online} key={script}
            onClick={() => void submit(script, false)}>{script}</button>)}
        </div>
      </details>
    </section>
  );
}

interface ControlProps {
  state: Snapshot;
  inject: (value: Mock) => void;
  online: boolean;
}

export function TaffyControls({ state, inject, online }: ControlProps) {
  const face = activeTaffy(state.oled_state.taffy);
  return (
    <section className="panel">
      <header className="panel-head"><h2><Monitor />OLED 塔菲模式</h2></header>
      <fieldset className="taffy-controls" disabled={!online}>
        <div className="segment taffy-modes" role="group" aria-label="塔菲显示模式">
          <button aria-pressed={!state.taffy_companion_mode}
            onClick={() => inject({ taffy_companion_mode: false })}>随歌曲情绪</button>
          <button aria-pressed={state.taffy_companion_mode}
            onClick={() => inject({ taffy_companion_mode: true })}>情景陪伴</button>
        </div>
        <fieldset className="taffy-previews">
          <legend>表情预览</legend>
          <div className="taffy-grid">
            {Array.from(taffyClips, ([name, clip]) => (
              <button key={name} aria-pressed={face === name}
                onClick={() => inject({ taffy: name })}>{clip.label}</button>
            ))}
          </div>
        </fieldset>
      </fieldset>
    </section>
  );
}

const shortNames = ["学习", "游戏", "办公", "休息", "无人"];
export function Injection({ state, inject, online }: ControlProps) {
  const [open, setOpen] = useState(true);
  const [candidate, setCandidate] = useState(false);
  const [cue, setCue] = useState<Cue>("SYNAPSE_WINK");
  return (
    <section className="panel injector">
      <button className="panel-head drawer-toggle" aria-expanded={open} onClick={() => setOpen(!open)}>
        <h2>
          <FlaskConical />
          离线仿真注入
        </h2>
        {open ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
      </button>
      {open && (
        <fieldset className="inject-body" disabled={!online}>
          <div className="field-label">
            <span>活动稳态</span>
            <label className="check">
              <input
                type="checkbox"
                checked={candidate}
                onChange={(e) => setCandidate(e.target.checked)}
              />
              验证驻留
            </label>
          </div>
          <div className="segment scenes">
            {activities.map((id, i) => (
              <button
                key={id}
                title={id}
                aria-label={"注入 " + id}
                aria-pressed={state.activity === id}
                onClick={() => inject(candidate ? { candidate_activity: id } : { activity: id })}
              >
                {shortNames[i]}
              </button>
            ))}
          </div>
          <div className="control-row">
            <span>环境光照</span>
            <div className="segment">
              <button
                aria-pressed={state.light_level === "BRIGHT"}
                onClick={() => inject({ light_level: "BRIGHT" })}
              >
                <Sun />
                明亮
              </button>
              <button
                aria-pressed={state.light_level === "DARK"}
                onClick={() => inject({ light_level: "DARK" })}
              >
                <Moon />
                暗光
              </button>
            </div>
          </div>
          <label className="field-label distance" htmlFor="encoder-volume">
            <span>旋钮音量</span>
            <b className="mono">{state.esp32.vol}%</b>
          </label>
          <input id="encoder-volume" className="distance-range" type="range" min="0" max="100"
            aria-label="模拟旋钮音量" value={state.esp32.vol}
            onChange={(e) => inject({ vol: Number(e.target.value) })} />
          <div className="control-row">
            <span>
              <Eye />
              正脸注视
            </span>
            <button
              className="switch"
              role="switch"
              aria-label="模拟正脸注视"
              aria-checked={state.gaze_active}
              onClick={() => inject({ gaze_active: !state.gaze_active })}
            >
              <i />
            </button>
          </div>
          <div className="control-row">
            <span>
              <Fingerprint />
              金属触摸
            </span>
            <div className="tiny-actions">
              <button onClick={() => inject({ tap_action: "single_tap" })}>单击</button>
              <button onClick={() => inject({ tap_action: "double_tap" })}>双击</button>
            </div>
          </div>
          <div className="control-row">
            <span>手势反射</span>
            <div className="tiny-actions">
              <button onClick={() => inject({ gesture: "record" })}>录制</button>
              <button onClick={() => inject({ gesture: "trigger" })}>触发</button>
            </div>
          </div>
          <div className="cue-row">
            <label htmlFor="cue">OLED 反馈</label>
            <select id="cue" value={cue} onChange={(e) => setCue(e.target.value as Cue)}>
              {Object.entries(cues).map(([id, name]) => (
                <option key={id} value={id}>
                  {name}
                </option>
              ))}
            </select>
            <button
              aria-label="触发 OLED 动画"
              title="触发 OLED 动画"
              onClick={() => inject({ oled_cue: cue })}
            >
              <Play size={13} />
            </button>
          </div>
        </fieldset>
      )}
    </section>
  );
}
