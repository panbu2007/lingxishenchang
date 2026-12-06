import { useCallback, useEffect, useState } from "react";
import { Clock3, Hand, Layers2, Radio, RotateCcw, Timer, Usb, Waypoints } from "lucide-react";
import { useConsole } from "./useConsole";
import { type Mock } from "./contracts";
import Perception from "./components/Perception";
import SynapseGraph from "./components/SynapseGraph";
import Player from "./components/Player";
import { EventFeed, Injection, TaffyControls } from "./components/Inspector";

const transitionModes = [
  { mode: "DEMO_MODE", label: "Demo 档", dwellSeconds: 0.5 },
  { mode: "PROD_MODE", label: "日常档", dwellSeconds: 35 },
] as const;

function LocalClock() {
  const [now, setNow] = useState(new Date());
  useEffect(() => {
    const timer = setInterval(() => setNow(new Date()), 1000);
    return () => clearInterval(timer);
  }, []);
  return (
    <time className="clock">
      <Clock3 size={13} />
      {now.toLocaleTimeString("en-GB", { hour12: false })}
    </time>
  );
}

export default function App() {
  const { state, library, logs, online, send, engine, audioEnabled, localOutput, togglePlayback, rescan, notice, setNotice } = useConsole();
  const remaining = state?.focus_remaining_s;
  const timing = remaining != null && remaining > 0;
  const demo = state?.mode === "DEMO_MODE";
  const inject = (payload: Mock) => send({ type: "MOCK_INJECT", payload });
  const submit = useCallback(async (text: string, pairGesture = true) => {
    try {
      await engine.unlock();
    } catch {
      setNotice("本机音频输出未就绪");
    }
    return send({ type: "USER_UTTERANCE_TEXT", payload: { text, pair_gesture: pairGesture } });
  }, [engine, send, setNotice]);
  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <img src="/signal.svg" width="33" height="33" alt="" />
          <span>SynapBox</span>
          <b>· 灵犀声场</b>
        </div>
        <div className="status-group">
          <span className={"connection " + (online ? "connected" : "")}>
            <i className="dot" />
            WebSocket {online ? "在线" : "连接中"}
          </span>
          <span className="hardware-status">
            <Usb size={13} />
            {state?.oled_driver_mode === "I2C_4PIN" ? "4-Pin I2C OLED" : "7-Pin SPI OLED"}
            <b>/</b>
            {online ? (state?.serial_connected ? state.serial_port : "离线仿真中") : "等待遥测"}
          </span>
        </div>
      </header>
      <main className="workspace">
        <div className="workspace-bar">
          <div className="page-title">
            <span className="title-rule" />
            <h1>声场控制台</h1>
            <span className="console-clock">
              <LocalClock />
            </span>
          </div>
          <div className="global-actions">
            <button className="focus-toggle" disabled={!online} aria-pressed={timing}
              title={timing ? "取消专注计时" : demo ? "开始 15 秒专注演示" : "开始 25 分钟专注"}
              onClick={() => void submit(timing ? "取消专注计时" : demo ? "专注15秒后提醒我休息" : "专注25分钟后提醒我休息", false)}>
              <Timer size={14} />{timing ? "取消专注" : "专注钟"}
            </button>
            <div className="mode-group" aria-label="稳态驻留档位">
              {transitionModes.map(({ mode, label, dwellSeconds }) => (
                <button
                  key={mode}
                  aria-pressed={state?.mode === mode}
                  disabled={!online}
                  onClick={() => send({ type: "MODE_SWITCH", payload: { mode } })}
                >
                  {label} <small>{state?.mode === mode ? state.dwell_seconds : dwellSeconds}s</small>
                </button>
              ))}
            </div>
            <button
              className="reset"
              disabled={!online}
              onClick={() => send({ type: "RESET_PRIORS", payload: {} })}
            >
              <RotateCcw size={14} />
              重置出厂先验
            </button>
          </div>
        </div>
        {remaining != null && <div className="focus-strip">
          <span><Timer size={14} />{remaining ? "专注中" : "专注完成"}</span>
          <progress aria-label="专注进度" max={1} value={state?.oled_state.focus_progress ?? 0} />
          <time role="timer">{Math.floor(remaining / 60)}:{String(remaining % 60).padStart(2, "0")}</time>
        </div>}
        {state ? (
          <div className="console-grid">
            <Perception state={state} online={online} send={send} />
            <div className="column">
              <SynapseGraph state={state} library={library} />
              <section className="panel memory">
                <header className="panel-head">
                  <h2>
                    <Layers2 />
                    工作记忆
                  </h2>
                  <span className={"micro mono status-pill" + (state.working_memory.active ? " is-active" : "")}>
                    {state.working_memory.active ? "ACTIVE" : "STANDBY"}
                  </span>
                </header>
                <div className={"memory-row" + (state.working_memory.active ? " is-active" : "")}>
                  <span className="memory-icon">
                    <Layers2 size={18} />
                  </span>
                  <div>
                    <strong>
                      {state.working_memory.active
                        ? state.working_memory.override_track ||
                          library?.profiles.find(p => p.id === state.working_memory.override_profile)?.name ||
                          state.working_memory.override_profile
                        : "暂无临时点播"}
                    </strong>
                    <small>
                      {state.working_memory.active ? state.working_memory.reason : "单次点播插槽"}
                    </small>
                  </div>
                  <span className="slot-count">{state.working_memory.expires_after_tracks} 首</span>
                </div>
                <div className="reflex-row">
                  <span>
                    <Hand size={14} />
                    已习得手势
                  </span>
                  <b>
                    {state.reflexes.map(({ label, command_summary }) =>
                      command_summary ? `${label}（${command_summary}）` : label
                    ).join("、") || "暂无记录"}
                  </b>
                </div>
              </section>
              <Player
                state={state}
                library={library}
                engine={engine}
                audioEnabled={audioEnabled}
                localOutput={localOutput}
                togglePlayback={togglePlayback}
                send={send}
                online={online}
                rescan={rescan}
                warn={setNotice}
              />
            </div>
            <aside className="column">
              <EventFeed logs={logs} submit={submit} online={online} state={state} engine={engine} />
              <div className="column">
                <TaffyControls state={state} inject={inject} online={online} />
                <Injection state={state} inject={inject} online={online} />
              </div>
            </aside>
          </div>
        ) : (
          <div className="connect-wait">
            <Radio size={22} />
            <h2>正在连接状态总线</h2>
            <span>等待本地 FastAPI 服务 · 127.0.0.1:8000</span>
          </div>
        )}
        <footer>
          <a href="http://127.0.0.1:8000/docs" target="_blank" rel="noreferrer">
            <Waypoints size={13} /> HTTP 接口文档 ↗
          </a>
          <span>
            ESP32-S3<span className="footer-divider">/</span>SSD1309 · 2.42″
          </span>
        </footer>
      </main>
      {notice && <output className="notice">{notice}</output>}
    </div>
  );
}
