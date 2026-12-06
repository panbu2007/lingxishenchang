import {
  Aperture,
  Camera,
  CameraOff,
  CircuitBoard,
  CircleDot,
  Fingerprint,
  Gauge,
  Monitor,
  Sun,
  ScanFace,
} from "lucide-react";
import { activityNames, cues, type ClientMessage, type Snapshot } from "../contracts";
import OledPreview, { activeTaffy } from "./OledPreview";
import { taffyClips } from "./TaffyFrames";

const hand = [
  [114, 128],
  [93, 116],
  [75, 105],
  [57, 92],
  [45, 82],
  [92, 83],
  [77, 63],
  [66, 45],
  [59, 30],
  [110, 77],
  [102, 52],
  [95, 31],
  [90, 16],
  [127, 76],
  [127, 51],
  [124, 34],
  [120, 22],
  [142, 85],
  [151, 69],
  [157, 55],
  [162, 44],
];
const fingers = [
  [0, 1, 2, 3, 4],
  [0, 5, 6, 7, 8],
  [5, 9, 13, 17, 0],
  [9, 10, 11, 12],
  [13, 14, 15, 16],
  [17, 18, 19, 20],
];

interface Props {
  state: Snapshot;
  online: boolean;
  send: (message: ClientMessage) => boolean;
}

const vlmStatus: Record<string, string> = {
  no_key: "未配置视觉 API", idle: "等待事件", analyzing: "自动识别中", ready: "已识别",
  cooldown: "抽帧冷却中", waiting: "等待画面稳定", unavailable: "识别暂不可用",
  low_confidence: "置信度偏低 · 已忽略", holding: "有人在位 · 维持稳态",
  superseded: "画面已改变",
};

const captureLabels = { idle: "立即远程抽帧识别", queued: "手动抽帧已排队", analyzing: "正在识别手动抽帧" };

function CameraView({ state, online, send }: Props) {
  const stream = online && state.camera_active;
  const cameraName = state.camera_name || "后端摄像头";
  const cameraLabel = `${state.camera_requested ? "关闭" : "打开"}${cameraName}`;
  const stability = state.hand_stability ?? 0;
  const status = state.vlm_status ?? "no_key";
  const manual = state.vlm_manual_status;
  const captureBusy = manual ? manual !== "idle" : status === "analyzing" || status === "cooldown";
  return (
    <section className="panel perception">
      <header className="panel-head">
        <h2>
          <ScanFace />
          多模态感知
        </h2>
        <button
          className="icon-btn"
          title={cameraLabel}
          aria-label={cameraLabel}
          aria-pressed={!!state.camera_requested}
          disabled={!online}
          onClick={() => send({ type: "CAMERA_CONTROL", payload: { enabled: !state.camera_requested } })}
        >
          {state.camera_requested ? <CameraOff /> : <Camera />}
        </button>
      </header>
      <div className={"camera-grid" + (stream ? " is-live" : "")}>
        {stream ? (
          <img src="/api/camera/stream" alt="实时面部朝向与手部骨骼叠加画面" />
        ) : (
          <svg viewBox="0 0 240 148" aria-label="模拟手部骨架示意">
            <g className={"hand " + (state.gaze_active ? "gazing" : "")} transform="translate(14,0)">
              <polygon points="114,128 92,83 110,77 127,76 142,85" fill="#147a50" opacity=".09" />
              {fingers.map((chain, i) => (
                <polyline
                  key={i}
                  points={chain.map((n) => hand[n].join(",")).join(" ")}
                  fill="none"
                  stroke="#2f8560"
                  strokeWidth="1.65"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              ))}
              {hand.map(([x, y], i) => (
                <circle
                  key={i}
                  cx={x}
                  cy={y}
                  r={i % 4 === 0 ? 3.1 : 2.35}
                  fill={i % 4 === 0 ? "#147a50" : "#5e9c80"}
                  stroke="#ffffff"
                  strokeWidth="0.9"
                />
              ))}
            </g>
          </svg>
        )}
        <span className="view-id">
          <Aperture size={11} />
          {stream ? "CAM · 实时骨骼" : "CAM · 骨架示意"}
        </span>
        <span className="camera-corner c1" />
        <span className="camera-corner c2" />
        <span className="camera-corner c3" />
        <span className="camera-corner c4" />
        <span className="cam-label">{stream ? state.camera_name || "实时画面" : state.camera_status === "unavailable"
          ? `${cameraName}不可用 · 仿真中` : state.camera_status === "opening" ? "正在打开摄像头…" : "模拟视窗"}</span>
      </div>
      <div className="vision-metrics">
        <label>手势定格稳定度 <progress max={1} value={stability} /> <b>{Math.round(stability * 100)}%</b></label>
        <div><span>反射匹配 {Math.round((state.reflex_match_score ?? 0) * 100)}%</span>
          <span role="status">{manual === "analyzing" ? "手动识别中" : vlmStatus[status] ?? status}</span></div>
        <div><span>当前场景 · <strong>{activityNames[state.activity]}</strong></span>
          {state.candidate_activity && <span>确认中 · {activityNames[state.candidate_activity]}</span>}</div>
        <button disabled={!stream || status === "no_key" || captureBusy}
          onClick={() => send({ type: "SCENE_CAPTURE", payload: {} })}>{captureLabels[manual ?? "idle"]}</button>
        {state.vlm_last_result && <span aria-live="polite">最近结果 · {state.vlm_last_result}</span>}
      </div>
      <div className="channel-foot">
        <span>
          <i className={"dot " + (state.gaze_active ? "green" : "")} />
          注视门控
        </span>
        <b className={state.gaze_active ? "lime" : ""}>{state.gaze_active ? "已开启" : "待注视"}</b>
      </div>
    </section>
  );
}

export default function Perception({ state, online, send }: Props) {
  const e = state.esp32;
  const face = activeTaffy(state.oled_state.taffy);
  const lightLabel = e.light_level === "DARK" ? "暗光" : "明亮";
  const tapLabel = e.tap_action === "double_tap" ? "双击" : e.tap_action === "single_tap" ? "单击" : "无";
  const tapActive = e.tap_action !== "none";
  return (
    <div className="column">
      <CameraView state={state} online={online} send={send} />
      <section className="panel oled-panel">
        <header className="panel-head">
          <h2>
            <Monitor />
            OLED 镜像
          </h2>
          <span className="mono micro">128 × 64</span>
        </header>
        <OledPreview state={state.oled_state} revision={state.oled_revision} />
        <div className="channel-foot">
          <span>
            <i className="dot green" />
            {state.oled_state.toast || cues[state.oled_state.oled_cue]}
          </span>
          <b className="mono">{taffyClips.get(face)?.label ?? "待机"}</b>
        </div>
      </section>
      <section className="panel telemetry">
        <header className="panel-head">
          <h2>
            <CircuitBoard />
            传感器遥测
          </h2>
          <span className="micro mono">{online ? (state.serial_connected ? "SERIAL" : "MOCK") : "等待遥测"}</span>
        </header>
        <div className="metrics">
          <div title="原始 ADC 范围 0–4095，归一化光强范围 0–1000">
            <label>
              <Sun />
              光敏电阻
            </label>
            <strong>
              {e.raw_adc ?? e.lux}
              <small>{e.raw_adc == null ? "光强" : "ADC"}</small>
            </strong>
            <span className="metric-detail">{e.raw_adc == null ? lightLabel : `${lightLabel} · ${e.lux}/1000`}</span>
          </div>
          <div>
            <label>
              <Gauge />
              编码器音量
            </label>
            <strong>
              {e.vol}
              <small>%</small>
            </strong>
            {e.encoder_count != null && <span className="metric-detail">计数 {e.encoder_count}</span>}
          </div>
          {e.encoder_pressed != null && (
            <div className={e.encoder_pressed ? "is-active" : undefined}>
              <label>
                <CircleDot />
                旋钮按键
              </label>
              <strong className="status-val">{e.encoder_pressed ? "已按下" : "未按下"}</strong>
            </div>
          )}
          <div className={tapActive ? "is-active" : undefined}>
            <label>
              <Fingerprint />
              金属触摸
            </label>
            <strong className={"status-val" + (tapActive ? " lime" : "")}>
              {tapLabel}
            </strong>
          </div>
        </div>
        <div className="telemetry-note">归一化光强低于 220 为暗光</div>
      </section>
    </div>
  );
}
