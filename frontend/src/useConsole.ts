import { useCallback, useEffect, useRef, useState } from "react";
import type { ClientMessage, Library, Log, ServerMessage, Snapshot } from "./contracts";
import { WebAudioEngine } from "./audio/WebAudioEngine";

export function useConsole() {
  const [state, setState] = useState<Snapshot>();
  const [library, setLibrary] = useState<Library>();
  const [logs, setLogs] = useState<Log[]>([]);
  const lastFeedReset = useRef<string | undefined>(undefined);
  const [online, setOnline] = useState(false);
  const [notice, setNotice] = useState("");
  const [engine] = useState(() => new WebAudioEngine());
  const [audioEnabled, setAudioEnabled] = useState(false);
  const [localOutput, setLocalOutput] = useState(false);
  const ownsOutput = useRef(false);
  const socket = useRef<WebSocket | null>(null);
  const latest = useRef<Snapshot | undefined>(undefined);
  const catalog = useRef<Library | undefined>(undefined);
  const pending = useRef<{ requestId: string; playing: boolean } | null>(null);
  const send = useCallback((message: ClientMessage) => {
    if (socket.current?.readyState !== WebSocket.OPEN) return false;
    socket.current.send(JSON.stringify(message));
    return true;
  }, []);

  const reconcile = useCallback(() => {
    const snapshot = latest.current;
    if (!snapshot) return;
    const next = pending.current ? { ...snapshot, playing: pending.current.playing } : snapshot;
    setState(next);
    if (catalog.current) engine.sync(ownsOutput.current ? next : { ...next, playing: false }, catalog.current);
  }, [engine]);

  const togglePlayback = () => {
    if (!latest.current) return;
    const playing = !(pending.current?.playing ?? latest.current.playing);
    const requestId = crypto.getRandomValues(new Uint32Array(4)).join("-");
    if (!send({ type: "SET_PLAYING", payload: { playing }, request_id: requestId })) {
      setNotice("播放控制未送达，正在重新连接");
      return;
    }
    pending.current = { requestId, playing };
    reconcile();
  };

  // All tabs control the instrument, but only one unlocked tab renders the shared music.
  useEffect(() => {
    if (!online || !audioEnabled) return;
    const controller = new AbortController();
    const grant = () => {
      if (controller.signal.aborted) return;
      ownsOutput.current = true;
      setLocalOutput(true);
      reconcile();
      return new Promise<void>(resolve => controller.signal.addEventListener("abort", () => resolve(), { once: true }));
    };
    if (navigator.locks) {
      void navigator.locks.request("synapbox-audio-output", { signal: controller.signal }, grant)
        .catch(() => { if (!controller.signal.aborted) setNotice("浏览器未授予此标签页音频输出权限"); });
    } else void grant();
    return () => {
      ownsOutput.current = false;
      setLocalOutput(false);
      reconcile();
      controller.abort();
    };
  }, [online, audioEnabled, reconcile]);

  useEffect(() => {
    let alive = true,
      retry = 0,
      delay = 400,
      libraryVersion = -1,
      request = 0;
    let libraryRetry = 0;
    const controller = new AbortController();
    engine.onStateChange = () => {
      if (!alive) return;
      setAudioEnabled(engine.enabled);
      reconcile();
    };
    const unlock = () => {
      if (!engine.enabled) void engine.unlock().catch(() => {});
    };
    window.addEventListener("pointerdown", unlock);
    window.addEventListener("keydown", unlock);
    const loadLibrary = async () => {
      const token = ++request;
      clearTimeout(libraryRetry);
      try {
        const res = await fetch("/api/library", { signal: controller.signal });
        if (!res.ok) throw Error();
        const result: Library = await res.json();
        if (!alive || token !== request) return;
        catalog.current = result;
        setLibrary(result);
        reconcile();
      } catch {
        if (alive && token === request) {
          setNotice("曲库暂未就绪，正在重试");
          libraryRetry = window.setTimeout(loadLibrary, 1800);
        }
      }
    };
    const connect = () => {
      const address = new URL("/ws", location.href);
      address.protocol = location.protocol === "https:" ? "wss:" : "ws:";
      const ws = new WebSocket(address);
      socket.current = ws;
      ws.onmessage = (event) => {
        if (!alive) return;
        const message: ServerMessage = JSON.parse(event.data);
        if (message.type === "STATE_SNAPSHOT") {
          const next = message.payload;
          if (libraryVersion !== next.library_revision) {
            libraryVersion = next.library_revision;
            void loadLibrary();
          }
          latest.current = next;
          if (message.request_id === pending.current?.requestId) pending.current = null;
          reconcile();
          setOnline(true);
          delay = 400;
        } else if (message.type === "BRAIN_LOG") {
          const log = message.payload;
          // Older servers replay the reset confirmation inline with their recent logs.
          if (log.feed_reset_id || (log.brain === "SLOW_BRAIN" && log.message === "出厂先验已恢复 · 工作记忆与手势表已清空")) {
            if (!log.feed_reset_id || log.feed_reset_id !== lastFeedReset.current) setLogs([]);
            lastFeedReset.current = log.feed_reset_id;
            return;
          }
          setLogs((previous) =>
            previous.some((l) => l.timestamp === log.timestamp && l.message === log.message)
              ? previous
              : [log, ...previous].slice(0, 100),
          );
        } else if (ownsOutput.current) engine.command(message.payload);
      };
      ws.onerror = () => ws.close();
      ws.onclose = () => {
        if (!alive) return;
        setOnline(false);
        libraryVersion = -1;
        pending.current = null;
        if (latest.current) latest.current = { ...latest.current, playing: false };
        reconcile();
        retry = window.setTimeout(connect, delay);
        delay = Math.min(delay * 2, 4000);
      };
    };
    connect();
    engine.onFinished = (elapsed_s, playback_revision) =>
      send({
        type: "TRACK_EVENT",
        payload: {
          event: "TRACK_FINISHED",
          elapsed_s,
          playback_revision,
        },
      });
    engine.onNotice = setNotice;
    let sentSound = false;
    const timer = window.setInterval(() => {
      if (!ownsOutput.current || !engine.enabled) return;
      if (engine.sounding || sentSound) {
        send({
          type: "SPECTRUM_FRAME",
          payload: { spectrum: engine.sounding ? engine.spectrum() : [0, 0, 0, 0, 0, 0] },
        });
      }
      sentSound = engine.sounding;
    }, 1000 / 12);
    return () => {
      alive = false;
      window.removeEventListener("pointerdown", unlock);
      window.removeEventListener("keydown", unlock);
      engine.onStateChange = () => {};
      clearTimeout(retry);
      clearTimeout(libraryRetry);
      clearInterval(timer);
      controller.abort();
      socket.current?.close();
      pending.current = null;
      engine.dispose();
    };
  }, [engine, send, reconcile]);

  useEffect(() => {
    if (!notice) return;
    const timeout = setTimeout(() => setNotice(""), 4500);
    return () => clearTimeout(timeout);
  }, [notice]);

  const rescan = async () => {
    try {
      const res = await fetch("/api/library/rescan", { method: "POST" });
      if (!res.ok) throw Error();
      setNotice("已刷新本地曲库，并请求网易云同步");
    } catch {
      setNotice("曲库刷新失败，请检查后端连接");
    }
  };
  return { state, library, logs, online, engine, audioEnabled, localOutput, togglePlayback, send, rescan, notice, setNotice };
}
