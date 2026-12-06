import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { Mic, Send, Terminal } from "lucide-react";
import {
  SpeechSegment,
  clampGateDb,
  DEFAULT_GATE_DB,
  MAX_GATE_DB,
  MIN_GATE_DB,
  rmsToDb,
  type CaptureSource,
} from "../audio/SpeechSegment";
import type { WebAudioEngine } from "../audio/WebAudioEngine";
import type { Log, Snapshot } from "../contracts";

interface Recognition {
  lang: string;
  interimResults: boolean;
  onresult: ((event: { results: { transcript: string }[][] }) => void) | null;
  onerror: (() => void) | null;
  onend: (() => void) | null;
  start(): void;
  stop(): void;
  abort(): void;
}

const browser = window as Window & {
  SpeechRecognition?: new () => Recognition;
  webkitSpeechRecognition?: new () => Recognition;
};
const BrowserSpeech = browser.SpeechRecognition ?? browser.webkitSpeechRecognition;
type Session = {
  source: CaptureSource;
  finish: () => void;
  frame?: (data: Int16Array, rms: number) => void;
  setMinDb?: (db: number) => void;
};
type UploadQueue = { controller: AbortController; source?: CaptureSource; tail?: Promise<void> };
const PARSING_PREFIX = "正在解析语音意图 · ";
const GATE_STORAGE_KEY = "synapbox.voiceGateDb.v2";

function loadGateDb() {
  try {
    localStorage.removeItem("synapbox.voiceGateDb");
    const saved = localStorage.getItem(GATE_STORAGE_KEY);
    if (saved != null && saved.trim() !== "") return clampGateDb(Number(saved));
  } catch {
    // Ignore storage errors in restricted browsing contexts.
  }
  return DEFAULT_GATE_DB;
}

function gatePercent(db: number) {
  return Math.max(0, Math.min(100, ((db - MIN_GATE_DB) / (MAX_GATE_DB - MIN_GATE_DB)) * 100));
}

interface Props {
  online: boolean;
  state: Snapshot;
  engine: WebAudioEngine;
  submit: (text: string, pairGesture?: boolean) => Promise<boolean>;
  logs?: Log[];
}

export default function VoiceInput({ online, state, engine, submit, logs }: Props) {
  const [mode, setMode] = useState<"always" | "gaze" | "off">("always");
  const alwaysOn = mode === "always";
  const gazeAuto = mode === "gaze";
  const [wake, setWake] = useState<"gaze" | "encoder" | null>(null);
  const [manual, setManual] = useState(false);
  const [recording, setRecording] = useState(false);
  const [sending, setSending] = useState(false);
  const [transcript, setTranscript] = useState("");
  const [ready, setReady] = useState(false);
  const [preferBrowser, setPreferBrowser] = useState(false);
  const [micError, setMicError] = useState("");
  const [message, setMessage] = useState("");
  const [text, setText] = useState("");
  const [minDb, setMinDb] = useState(loadGateDb);
  const minDbRef = useRef(minDb);
  const meterFillRef = useRef<HTMLSpanElement>(null);
  const meterValueRef = useRef<HTMLSpanElement>(null);
  const meterEnv = useRef({ db: -90, tick: 0, open: false });
  const session = useRef<Session | null>(null);
  const uploads = useRef<UploadQueue | null>(null);
  const latestLogs = useRef(logs);
  const activeUpload = useRef<{ startedAt: number; previousLogs?: Log[] } | null>(null);
  const gaze = state.gaze_active;
  const press = state.encoder_press_revision ?? 0;
  const previous = useRef({ eligible: false, gaze, press });
  const source = !online ? null : manual ? "manual" : gazeAuto ? wake : alwaysOn ? "always" : null;
  const useBrowser = !!BrowserSpeech && source !== "always" && (!state.cloud_asr_available || preferBrowser);
  const needsPcm = !!source && !useBrowser;

  const paintMeter = useCallback((rms: number | null) => {
    if (rms === null) {
      meterEnv.current = { db: -90, tick: 0, open: false };
      if (meterFillRef.current) {
        meterFillRef.current.style.width = "0%";
        meterFillRef.current.classList.remove("is-open");
      }
      if (meterValueRef.current) {
        meterValueRef.current.textContent = "-- dB";
        meterValueRef.current.classList.remove("is-open");
      }
      return;
    }
    const rawDb = rmsToDb(rms);
    const env = meterEnv.current;
    const smoothed = rawDb >= env.db ? rawDb : Math.max(rawDb, env.db - 2.0);
    env.db = smoothed;
    const gate = minDbRef.current;
    const open = smoothed >= gate && smoothed > -68;
    const crossed = open !== env.open;
    env.open = open;
    env.tick = (env.tick + 1) % 3;
    if (env.tick !== 1 && !crossed) return;
    if (meterFillRef.current) {
      meterFillRef.current.style.width = `${gatePercent(smoothed).toFixed(1)}%`;
      meterFillRef.current.classList.toggle("is-open", open);
    }
    if (meterValueRef.current) {
      meterValueRef.current.textContent = smoothed <= -82 ? "静音" : `${Math.round(smoothed)} dB`;
      meterValueRef.current.classList.toggle("is-open", open);
    }
  }, []);

  const updateMinDb = useCallback((next: number) => {
    const db = clampGateDb(next);
    setMinDb(db);
    try {
      localStorage.setItem(GATE_STORAGE_KEY, String(db));
    } catch {
      // Ignore storage errors in restricted browsing contexts.
    }
  }, []);

  useLayoutEffect(() => {
    minDbRef.current = minDb;
    engine.setVoiceGateDb(minDb);
    session.current?.setMinDb?.(minDb);
    if (meterEnv.current.db > -89) {
      const open = meterEnv.current.db >= minDb && meterEnv.current.db > -68;
      meterEnv.current.open = open;
      meterFillRef.current?.classList.toggle("is-open", open);
      meterValueRef.current?.classList.toggle("is-open", open);
    }
  }, [engine, minDb]);

  useLayoutEffect(() => {
    latestLogs.current = logs;
    const request = activeUpload.current;
    if (!sending || !request) return;
    // The console prepends events and deduplicates replayed logs by timestamp and message.
    const parsed = logs?.find(log => log.brain === "SLOW_BRAIN" && log.message.startsWith(PARSING_PREFIX)
      && Date.parse(log.timestamp) >= request.startedAt - 1000
      && !request.previousLogs?.some(old => old.timestamp === log.timestamp && old.message === log.message));
    if (parsed) setTranscript(parsed.message.slice(PARSING_PREFIX.length).trim());
  }, [logs, sending]);

  useLayoutEffect(() => {
    if (!online) {
      setManual(false);
      setSending(false);
      setTranscript("");
      setPreferBrowser(false);
      setMessage("");
      return;
    }
    const queue: UploadQueue = { controller: new AbortController() };
    uploads.current = queue;
    return () => {
      activeUpload.current = null;
      uploads.current = null;
      queue.controller.abort();
    };
  }, [online]);

  const upload = useCallback((wav: Blob, captureSource: CaptureSource = "always") => {
    let queue = uploads.current;
    if (!queue) return;
    if (captureSource !== "always" && queue.tail && queue.source === "always") {
      queue.controller.abort();
      activeUpload.current = null;
      setTranscript("");
      queue = { controller: new AbortController() };
      uploads.current = queue;
    }
    queue.source = captureSource;
    const { signal } = queue.controller;
    setSending(true);
    // A manual press may interrupt standby while the previous sentence is still being routed.
    const job = (queue.tail ?? Promise.resolve()).then(async () => {
      if (signal.aborted) return;
      const body = new FormData();
      body.append("file", wav, "speech.wav");
      body.append("pair_gesture", captureSource === "always" ? "false" : "true");
      try {
        activeUpload.current = { startedAt: Date.now(), previousLogs: latestLogs.current };
        setTranscript("");
        const response = await fetch("/api/voice/transcribe", { method: "POST", body, signal });
        if (!response.ok) throw Error();
        const result = await response.json();
        if (signal.aborted) return;
        if (result.status === "no_speech") setMessage("");
        else if (result.status === "ok") {
          setMessage("已识别 · " + result.text);
          setPreferBrowser(false);
        } else if (result.status === "browser_fallback") {
          const noKey = result.reason === "no_api_key";
          setPreferBrowser(noKey);
          if (noKey) {
            setMessage(BrowserSpeech ? "云端转写暂不可用，可按住使用浏览器识别。" : "转写暂不可用，可输入文字指令。");
          } else {
            setMessage("云端转写繁忙，请再说一次或输入文字。");
          }
        } else throw Error();
      } catch {
        if (!signal.aborted) setMessage("转写暂不可用，请重试或输入文字。");
      } finally {
        if (!signal.aborted) {
          activeUpload.current = null;
          setTranscript("");
        }
      }
    });
    queue.tail = job;
    void job.then(() => {
      if (!signal.aborted && uploads.current === queue && queue.tail === job) {
        queue.tail = undefined;
        queue.source = undefined;
        setSending(false);
      }
    });
  }, []);

  useLayoutEffect(() => {
    const eligible = online && gazeAuto;
    const prev = previous.current;
    previous.current = { eligible, gaze, press };
    if (!eligible) setWake(null);
    else if (session.current?.source !== "manual") {
      if (prev.eligible && press > prev.press) setWake(active => active ?? "encoder");
      else if (gaze && (!prev.eligible || !prev.gaze)) setWake(active => active ?? "gaze");
      else if (prev.eligible && prev.gaze && !gaze) session.current?.finish();
    }
  }, [online, gazeAuto, gaze, press]);

  useLayoutEffect(() => {
    if (!source) return;
    let ducked = false;
    const duck = (active: boolean) => {
      if (ducked === active) return;
      ducked = active;
      engine.setListening(active);
      setRecording(active);
    };
    const disarm = () => {
      duck(false);
      if (source === "manual") setManual(false);
      else if (source !== "always") setWake(null);
    };

    if (useBrowser && BrowserSpeech) {
      const recognition = new BrowserSpeech();
      recognition.lang = "zh-CN";
      recognition.interimResults = false;
      session.current = { source, finish: () => { duck(false); recognition.stop(); } };
      recognition.onresult = event => {
        const transcript = event.results[0]?.[0]?.transcript.trim();
        if (transcript) {
          setMessage("已识别 · " + transcript);
          void submit(transcript, true);
        }
      };
      recognition.onerror = () => { setMessage("未能识别语音，可重试或输入文字。"); disarm(); };
      recognition.onend = disarm;
      try {
        recognition.start();
        duck(true);
      } catch {
        setMessage("浏览器识别暂不可用，可输入文字指令。");
        disarm();
      }
      return () => {
        session.current = null;
        recognition.onresult = recognition.onerror = recognition.onend = null;
        recognition.abort();
        duck(false);
      };
    }

    const segment = new SpeechSegment(source, minDbRef.current);
    let ended = false;
    let feedbackTail = 0;
    const finish = () => {
      if (ended) return;
      ended = source !== "always";
      const wav = segment.takeWav();
      disarm();
      if (wav) upload(wav, source);
    };
    const frame = (pcm: Int16Array, rms: number) => {
      if (ended) return;
      if (source === "always") {
        if (engine.feedbackSounding) feedbackTail = 8; // also discard 160 ms of acoustic echo
        if (engine.feedbackSounding || uploads.current?.tail || feedbackTail > 0) {
          if (!engine.feedbackSounding && feedbackTail > 0) feedbackTail--;
          segment.clear();
          duck(false);
          return;
        }
      } else duck(true);
      const event = segment.push(pcm, rms);
      if (event === "speech") duck(true);
      if (event === "end") finish();
    };
    session.current = { source, finish, frame, setMinDb: db => segment.setMinDb(db) };
    return () => { session.current = null; duck(false); };
  }, [source, engine, useBrowser, upload, submit]);

  // Keep the device open across standby, speech and manual takeover. Gaze-only idle releases it.
  useEffect(() => {
    setReady(false);
    setMicError("");
    if (!needsPcm) {
      paintMeter(null);
      return;
    }
    const controller = new AbortController();
    const { signal } = controller;
    const retry = () => {
      window.removeEventListener("pointerdown", retry);
      window.removeEventListener("keydown", retry);
      void open(false);
    };
    async function open(retryOnGesture: boolean) {
      try {
        await engine.capturePcm(signal, (pcm, rms) => {
          paintMeter(rms);
          session.current?.frame?.(pcm, rms);
        });
        if (!signal.aborted) { setReady(true); setMicError(""); }
      } catch {
        if (signal.aborted) return;
        if (retryOnGesture) {
          setMicError("点击页面并允许麦克风访问");
          if (navigator.userActivation?.hasBeenActive) return retry();
          window.addEventListener("pointerdown", retry, { signal });
          window.addEventListener("keydown", retry, { signal });
        } else {
          setMicError("麦克风暂不可用，请检查浏览器授权。");
          if (BrowserSpeech) setPreferBrowser(true);
        }
      }
    }
    void open(!navigator.userActivation?.hasBeenActive);
    return () => {
      controller.abort();
      paintMeter(null);
    };
  }, [engine, needsPcm, paintMeter]);

  const startManual = () => {
    if (uploads.current?.tail && uploads.current.source === "always") {
      uploads.current.controller.abort();
      activeUpload.current = null;
      setTranscript("");
      setSending(false);
      uploads.current = { controller: new AbortController() };
    }
    setWake(null);
    setManual(true);
    setMessage("");
  };
  const releaseManual = () => {
    if (session.current?.source === "manual") session.current.finish();
    else setManual(false);
  };
  function statusText() {
    if (!online) return "";
    if (sending && transcript) return "已转写 · " + transcript + "（正在执行指令…）";
    if (recording) return manual ? "正在录音，松开发送。" : "正在录音，说完后自动发送。";
    if (sending) return "正在转写语音…";
    if (micError || message) return micError || message;
    if (!source) return gazeAuto ? "等待正脸注视或旋钮按压" : "";
    if (!engine.enabled) return "点击页面激活音频与拾音";
    if (!ready) return "正在打开麦克风…";
    return alwaysOn ? "常开拾音待命" : "等待语音…";
  }
  const hint = statusText();
  const gatePct = gatePercent(minDb);

  return <>
    <form className="command" onSubmit={async e => {
      e.preventDefault();
      if (text.trim() && await submit(text.trim(), true)) setText("");
    }}>
      <Terminal size={15} />
      <input aria-label="快捷文本指令" maxLength={512} value={text} disabled={!online}
        onChange={e => setText(e.target.value)} placeholder="输入指令，如「叠一层雨声」" />
      <button type="button" className="voice-input" disabled={!online} aria-label="按住说话"
        title="按住说话，松开发送" aria-pressed={manual}
        onPointerDown={e => {
          if (e.button !== 0) return;
          e.preventDefault();
          e.currentTarget.setPointerCapture(e.pointerId);
          startManual();
        }}
        onPointerUp={releaseManual} onPointerCancel={() => setManual(false)}
        onKeyDown={e => {
          if (e.key === " " || e.key === "Enter") { e.preventDefault(); if (!e.repeat) startManual(); }
        }}
        onKeyUp={e => { if (e.key === " " || e.key === "Enter") { e.preventDefault(); releaseManual(); } }}
        onClick={e => { if (e.detail === 0) { if (manual) releaseManual(); else startManual(); } }}>
        <Mic size={15} />
      </button>
      <button aria-label="发送指令" disabled={!text.trim() || !online}><Send size={14} /></button>
    </form>
    <label className="gaze-input">
      <input type="checkbox" checked={alwaysOn} disabled={!online || gazeAuto}
        onChange={e => { setMode(e.target.checked ? "always" : "off"); setMessage(""); }} />常开语音拾音
    </label>
    <label className="gaze-input">
      <input type="checkbox" checked={gazeAuto} disabled={!online}
        onChange={e => { setMode(e.target.checked ? "gaze" : "always"); setMessage(""); }} />注视自动拾音（Gaze-to-Talk）
    </label>
    <div className={"voice-gate" + (!online || mode === "off" ? " is-muted" : "")}>
      <div className="voice-gate-head">
        <label htmlFor="voice-db-gate">远场低音过滤</label>
        <span className="voice-gate-readout mono">
          <span ref={meterValueRef} className="voice-gate-live" title="当前麦克风实时电平">-- dB</span>
          <i>/</i>
          <b title={`双击恢复默认 ${DEFAULT_GATE_DB} dB`} onDoubleClick={() => updateMinDb(DEFAULT_GATE_DB)}>
            {minDb <= MIN_GATE_DB ? "不过滤" : `门限 ${minDb} dB`}
          </b>
        </span>
      </div>
      <div className="voice-gate-row">
        <button
          type="button"
          className={"voice-gate-end" + (minDb <= MIN_GATE_DB ? " is-active" : "")}
          disabled={!online}
          title="最灵敏：关闭分贝过滤"
          onClick={() => updateMinDb(MIN_GATE_DB)}
        >
          不过滤
        </button>
        <div className="voice-gate-bar">
          <div className="voice-gate-track" aria-hidden="true">
            <span ref={meterFillRef} className="voice-gate-fill" />
            <span className="voice-gate-mark" style={{ left: `${gatePct}%` }} />
          </div>
          <input
            id="voice-db-gate"
            className="voice-gate-slider"
            type="range"
            min={MIN_GATE_DB}
            max={MAX_GATE_DB}
            step={1}
            value={minDb}
            disabled={!online}
            aria-label="远场低音过滤门限（向左不过滤，向右强过滤）"
            title="向左更灵敏（不过滤），向右过滤更强（仅识别近处清晰人声）"
            onChange={e => updateMinDb(Number(e.target.value))}
          />
        </div>
        <button
          type="button"
          className={"voice-gate-end" + (minDb >= -32 ? " is-active" : "")}
          disabled={!online}
          title="增强过滤：滤除周围交谈，仅识别近处说话"
          onClick={() => updateMinDb(-32)}
        >
          强过滤
        </button>
      </div>
    </div>
    {hint && <p className="voice-status" role="status">{hint}</p>}
  </>;
}
