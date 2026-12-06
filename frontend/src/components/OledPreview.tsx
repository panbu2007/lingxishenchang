import { useEffect, useRef } from "react";
import type { Oled, TaffyExpression } from "../contracts";
import { bitmapTitle, loadDisplayFont } from "./BitmapTitle";
import { decodeTaffy, frameAt, loadTaffyFrames, taffyClips, type TaffyLayout } from "./TaffyFrames";

const INK = "#d7f9d5",
  BLACK = "#0a110e",
  PANEL_X = 66,
  PANEL_W = 60;

export function activeTaffy(face: TaffyExpression | undefined): Exclude<TaffyExpression, "none"> {
  return face && face !== "none" ? face : "standby";
}

function drawPanel(
  ctx: CanvasRenderingContext2D,
  state: Oled,
  time: number,
  text: string,
  strip: HTMLCanvasElement | undefined,
  labelAge: number,
) {
  const rect = (x: number, y: number, w: number, h: number, color = INK) => {
    if (w <= 0 || h <= 0) return;
    ctx.fillStyle = color;
    ctx.fillRect(Math.round(x), Math.round(y), Math.round(w), Math.round(h));
  };
  rect(64, 0, 64, 64, BLACK);

  // 1) Top status icon + progress/volume bar (y = 5..11)
  if (state.focus_progress != null || state.oled_cue === "FOCUS_TIMER") {
    rect(PANEL_X, 5, 7, 1);
    rect(PANEL_X, 11, 7, 1);
    rect(PANEL_X, 6, 1, 5);
    rect(PANEL_X + 6, 6, 1, 5);
    rect(PANEL_X + 3, 6, 1, 3);
    rect(PANEL_X + 3, 8, 3, 1);
  } else if (state.playing) {
    rect(PANEL_X + 1, 5, 1, 7);
    rect(PANEL_X + 2, 6, 1, 5);
    rect(PANEL_X + 3, 7, 1, 3);
    rect(PANEL_X + 4, 8, 1, 1);
  } else {
    rect(PANEL_X + 1, 5, 2, 7);
    rect(PANEL_X + 5, 5, 2, 7);
  }

  const barW = state.rain_overlay ? 42 : 50;
  rect(PANEL_X + 10, 8, barW, 1);
  const ratio = Math.max(0, Math.min(1, state.focus_progress ?? state.vol / 100));
  rect(PANEL_X + 10, 7, Math.round(barW * ratio), 3);

  if (state.rain_overlay) {
    const step = Math.floor(time / 90);
    for (let i = 0; i < 3; i++) {
      rect(120 + i * 2, 5 + ((step + i * 2) % 6), 1, 2);
    }
  }

  // Scrolling 16px song title, or a status message when paused.
  ctx.font = '12px "Microsoft YaHei", sans-serif';
  const width = strip?.width ?? Math.ceil(ctx.measureText(text).width);
  const travel = Math.max(0, width - PANEL_W);
  const offset = travel
    ? Math.min(travel, Math.max(0, (Math.floor(labelAge / 78) % (travel + 22)) - 11))
    : 0;
  ctx.save();
  ctx.beginPath();
  ctx.rect(PANEL_X, 19, PANEL_W, 16);
  ctx.clip();
  if (strip) {
    ctx.drawImage(strip, PANEL_X - offset, 19);
  } else {
    ctx.fillStyle = INK;
    ctx.fillText(text, PANEL_X + 1 - offset, 32);
  }
  ctx.restore();

  if (!strip) {
    const buffer = ctx.getImageData(PANEL_X, 19, PANEL_W, 16);
    for (let i = 0; i < buffer.data.length; i += 4) {
      const on = buffer.data[i + 1] >= 100;
      buffer.data[i] = on ? 215 : 10;
      buffer.data[i + 1] = on ? 249 : 17;
      buffer.data[i + 2] = on ? 213 : 14;
    }
    ctx.putImageData(buffer, PANEL_X, 19);
  }

  // Six spectrum bands below the title.
  state.spectrum.forEach((value, i) => {
    const h = 1 + Math.floor((value * 17) / 100);
    rect(PANEL_X + i * 10, 61 - h, 7, h);
  });
}

export default function OledPreview({ state, revision }: { state: Oled; revision: number }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const current = useRef(state);
  const faceStarted = useRef(performance.now() - (state.taffy_elapsed_ms ?? 0));
  useEffect(() => {
    const prevFace = activeTaffy(current.current.taffy);
    const nextFace = activeTaffy(state.taffy);
    const localElapsed = performance.now() - faceStarted.current;
    const wireElapsed = state.taffy_elapsed_ms ?? 0;
    if (prevFace !== nextFace || Math.abs(localElapsed - wireElapsed) > 60) {
      faceStarted.current = performance.now() - wireElapsed;
    }
    current.current = state;
  }, [state, revision]);
  useEffect(() => {
    const ctx = canvas.current?.getContext("2d", { alpha: false, willReadFrequently: true });
    if (!ctx) return;
    ctx.imageSmoothingEnabled = false;
    ctx.fillStyle = BLACK;
    ctx.fillRect(0, 0, 128, 64);
    const image = ctx.createImageData(128, 64);
    let frames: Uint8Array | undefined,
      font: DataView | undefined,
      strip: HTMLCanvasElement | undefined,
      label = "",
      labelStarted = 0,
      lastFrame = -1,
      lastLayout: TaffyLayout | undefined,
      lastDraw = -100,
      handle = 0,
      retry = 0,
      mounted = true;
    const load = () =>
      void loadTaffyFrames()
        .then((bytes) => {
          frames = bytes;
        })
        .catch(() => {
          if (mounted) retry = window.setTimeout(load, 2000);
        });
    load();
    void loadDisplayFont()
      .then((data) => {
        font = data;
      })
      .catch(() => {});
    const render = (time: number) => {
      const snapshot = current.current;
      const face = activeTaffy(snapshot.taffy);
      const clip = taffyClips.get(face) ?? taffyClips.get("standby")!;
      const index = frames ? frameAt(clip, time - faceStarted.current) : -1;
      const layout: TaffyLayout = face === "standby" ? "standby" : "playing";
      const frameChanged = frames != null && (index !== lastFrame || lastLayout !== layout);
      if (frames && frameChanged) {
        decodeTaffy(frames, index, image, layout);
        lastFrame = index;
        lastLayout = layout;
      }
      if (frameChanged || time - lastDraw >= 38) {
        if (frames) {
          ctx.putImageData(image, 0, 0);
        } else {
          ctx.fillStyle = BLACK;
          ctx.fillRect(0, 0, 128, 64);
        }
        const text = ((snapshot.playing ? snapshot.title : snapshot.toast) || snapshot.title || snapshot.toast || "灵犀声场").slice(0, 96);
        if (label !== text || (font && !strip)) {
          label = text;
          labelStarted = time;
          strip = font ? bitmapTitle(font, text) : undefined;
        }
        drawPanel(ctx, snapshot, time, text, strip, time - labelStarted);
        lastDraw = time;
      }
      handle = requestAnimationFrame(render);
    };
    handle = requestAnimationFrame(render);
    return () => {
      mounted = false;
      clearTimeout(retry);
      cancelAnimationFrame(handle);
    };
  }, []);
  const face = activeTaffy(state.taffy);
  const label = taffyClips.get(face)?.label ?? "待机";
  return (
    <div className="oled-housing">
      <i className="screw tl" />
      <i className="screw tr" />
      <i className="screw bl" />
      <i className="screw br" />
      <canvas
        ref={canvas}
        width="128"
        height="64"
        aria-label={"OLED 镜像 · " + label + (state.title ? " · " + state.title : "")}
      />
    </div>
  );
}
