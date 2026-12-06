import catalog from "../../../firmware_esp32/taffy_catalog.py?raw";
import framesUrl from "../../../firmware_esp32/taffy_frames.bin?url";
import { taffyExpressions, type TaffyExpression } from "../contracts";

const WIDTH = 128, HEIGHT = 64, FRAME_BYTES = WIDTH * HEIGHT / 8;
const INK = [215, 249, 213, 255], BLACK = [10, 17, 14, 255];

interface Clip {
  label: string;
  first: number;
  holds: number[];
  period: number;
}

// Read the board's (name, label, (dwell_ms, ...)) rows in their packed file order.
export const taffyClips = new Map<Exclude<TaffyExpression, "none">, Clip>();
let frameCount = 0;
for (const row of catalog.matchAll(/\(\s*"([a-z_]+)",\s*"([^"]+)",\s*\(([\d,\s]+)\)\s*\)/g)) {
  const holds = row[3].trim().replace(/,$/, "").split(",").map(Number);
  if (holds.some(ms => !Number.isSafeInteger(ms) || ms <= 0)) throw Error("塔菲帧时长无效");
  const name = taffyExpressions.find(expression => expression === row[1]);
  if (name) {
    if (taffyClips.has(name)) throw Error(`塔菲表情名称重复：${name}`);
    taffyClips.set(name, {
      label: row[2], first: frameCount, holds, period: holds.reduce((sum, ms) => sum + ms, 0),
    });
  }
  // Firmware-only clips also occupy space in the shared frame pack.
  frameCount += holds.length;
}
if (!taffyClips.size) throw Error("塔菲表情目录为空");

let source: Promise<Uint8Array> | undefined;
export function loadTaffyFrames() {
  source ??= fetch(framesUrl).then(async response => {
    if (!response.ok) throw Error("塔菲帧包加载失败");
    const bytes = new Uint8Array(await response.arrayBuffer());
    if (bytes.length !== frameCount * FRAME_BYTES) throw Error("塔菲帧包长度错误");
    return bytes;
  }).catch(error => {
    source = undefined;
    throw error;
  });
  return source;
}

export function frameAt(clip: Clip, elapsedMs: number) {
  let phase = Math.max(0, elapsedMs) % clip.period;
  for (let i = 0; i < clip.holds.length; i++) {
    if (phase < clip.holds[i]) return clip.first + i;
    phase -= clip.holds[i];
  }
  return clip.first;
}

export type TaffyLayout = "full" | "standby" | "playing";

export function decodeTaffy(bytes: Uint8Array, frame: number, image: ImageData, layout: TaffyLayout = "full") {
  const base = frame * FRAME_BYTES;
  for (let y = 0; y < HEIGHT; y++) {
    const page = base + (y >> 3) * WIDTH, bit = 1 << (y & 7);
    for (let x = 0; x < WIDTH; x++) {
      // Same source columns as the firmware's 64px playback portrait.
      const sx = layout === "playing" ? 32 + Math.floor((2 * x + 1) * 72 / 128) : x + (layout === "standby" ? 35 : 0);
      const lit = (layout === "full" || x < 64) && sx < WIDTH && (bytes[page + sx] & bit) !== 0;
      image.data.set(lit ? INK : BLACK, (y * WIDTH + x) * 4);
    }
  }
}
