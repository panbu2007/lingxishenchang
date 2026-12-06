export type CaptureSource = "always" | "gaze" | "encoder" | "manual";

const SAMPLE_RATE = 16000;
const FRAME_MS = 20;
const ATTACK_FRAMES = 80 / FRAME_MS;
const WAKE_ATTACK_FRAMES = 60 / FRAME_MS;
const PHONETIC_LEAD_FRAMES = 240 / FRAME_MS;
// At detection time keep both the lead-in before onset and the frames that confirmed speech.
const HISTORY_FRAMES = Math.ceil(360 / FRAME_MS) + ATTACK_FRAMES;

export const MIN_GATE_DB = -65;
export const MAX_GATE_DB = -18;
export const DEFAULT_GATE_DB = -45;
const SUSTAIN_HYSTERESIS_DB = 6.5;
const TARGET_PEAK_PCM = 23000; // ~ -3.1 dBFS after gate passes, optimal for Qwen3-ASR / Whisper
const MAX_NORMALIZE_GAIN = 40;

export function clampGateDb(db: number) {
  if (!Number.isFinite(db)) return DEFAULT_GATE_DB;
  return Math.max(MIN_GATE_DB, Math.min(MAX_GATE_DB, Math.round(db)));
}

export function rmsToDb(rms: number) {
  return rms > 1e-5 ? Math.max(-90, 20 * Math.log10(rms)) : -90;
}

export function dbToRms(db: number) {
  return 10 ** (db / 20);
}

function scaleFrame(frame: Int16Array, gain: number) {
  const out = new Int16Array(frame.length);
  for (let i = 0; i < frame.length; i++) out[i] = Math.round(frame[i] * gain);
  return out;
}

function encodeWav(frames: Int16Array[], samples: number) {
  let peak = 0;
  for (const frame of frames) {
    for (const sample of frame) {
      const abs = sample < 0 ? -sample : sample;
      if (abs > peak) peak = abs;
    }
  }
  // Normalize accepted speech so disabling WebRTC AGC never starves the ASR model with quiet audio.
  const gain = peak > 36 ? Math.min(MAX_NORMALIZE_GAIN, TARGET_PEAK_PCM / peak) : 1;

  const buffer = new ArrayBuffer(44 + samples * 2);
  const view = new DataView(buffer);
  const tag = (offset: number, value: string) => {
    for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i));
  };
  tag(0, "RIFF");
  view.setUint32(4, buffer.byteLength - 8, true);
  tag(8, "WAVE");
  tag(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true);
  view.setUint32(24, SAMPLE_RATE, true);
  view.setUint32(28, SAMPLE_RATE * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  tag(36, "data");
  view.setUint32(40, samples * 2, true);
  let offset = 44;
  for (const frame of frames) {
    for (const sample of frame) {
      const boosted = gain === 1 ? sample : Math.max(-32768, Math.min(32767, Math.round(sample * gain)));
      view.setInt16(offset, boosted, true);
      offset += 2;
    }
  }
  return new Blob([buffer], { type: "audio/wav" });
}

export class SpeechSegment {
  private history: { pcm: Int16Array; rms: number }[] = [];
  private cursor = 0;
  private frames: Int16Array[] = [];
  private samples = 0;
  private idleSamples = 0;
  private attack = 0;
  private strongFrames = 0;
  private quiet = 0;
  private peakRms = 0;
  private heard = false;
  private noise = 0.0003;
  private minDb: number;

  constructor(private source: CaptureSource, minDb = DEFAULT_GATE_DB) {
    this.minDb = clampGateDb(minDb);
  }

  setMinDb(minDb: number) {
    this.minDb = clampGateDb(minDb);
  }

  clear() {
    this.history.length = this.frames.length = 0;
    this.cursor = this.samples = this.idleSamples = this.attack = this.strongFrames = this.quiet = this.peakRms = 0;
    this.heard = false;
  }

  push(frame: Int16Array, rms: number): "speech" | "end" | undefined {
    if (this.source === "manual") {
      this.frames.push(frame);
      this.samples += frame.length;
      this.peakRms = Math.max(this.peakRms, rms);
      if (this.samples >= SAMPLE_RATE * 15) return "end";
      return;
    }

    const bypassGate = this.minDb <= MIN_GATE_DB;
    const onsetFloor = bypassGate ? dbToRms(-65) : dbToRms(this.minDb);
    const sustainFloor = bypassGate ? dbToRms(-70) : dbToRms(this.minDb - SUSTAIN_HYSTERESIS_DB);
    const onsetRms = Math.max(onsetFloor, this.noise * (bypassGate ? 2.0 : 1.5));
    const sustainRms = Math.max(sustainFloor, this.noise * 1.25);

    if (!this.heard && this.attack === 0 && rms < onsetRms * 0.75) {
      this.noise += 0.04 * (rms - this.noise);
    }

    if (!this.heard) {
      this.history[this.cursor] = { pcm: frame, rms };
      this.cursor = (this.cursor + 1) % HISTORY_FRAMES;
      if (rms >= onsetRms) {
        this.attack++;
        this.strongFrames++;
      } else if (this.attack > 0 && rms >= sustainRms) {
        this.attack++;
      } else {
        this.attack = Math.max(0, this.attack - 2);
        if (this.attack === 0) this.strongFrames = 0;
      }

      const requiredAttack = this.source === "always" ? ATTACK_FRAMES : WAKE_ATTACK_FRAMES;
      if (this.attack < requiredAttack || this.strongFrames < 2) {
        if (this.source !== "always") {
          this.idleSamples += frame.length;
          if (this.idleSamples >= SAMPLE_RATE * 4) return "end";
        }
        return;
      }

      this.heard = true;
      const ordered = this.history.slice(this.cursor).concat(this.history.slice(0, this.cursor));
      const cutoff = ordered.length - (this.attack + PHONETIC_LEAD_FRAMES);
      this.frames = ordered.map((entry, index) =>
        !bypassGate && index < cutoff && entry.rms < sustainRms ? scaleFrame(entry.pcm, 0.2) : entry.pcm,
      );
      this.samples = this.frames.reduce((count, block) => count + block.length, 0);
      this.peakRms = ordered.reduce((max, entry) => Math.max(max, entry.rms), 0);
      return "speech";
    }

    const voiced = rms >= sustainRms;
    this.peakRms = Math.max(this.peakRms, rms);
    this.quiet = voiced ? 0 : this.quiet + frame.length;
    const mutedTail = !bypassGate && !voiced && this.quiet > SAMPLE_RATE * 0.22 && rms < sustainRms;
    this.frames.push(mutedTail ? scaleFrame(frame, 0.2) : frame);
    this.samples += frame.length;
    if (this.samples >= SAMPLE_RATE * 15) return "end";
    if (this.quiet >= SAMPLE_RATE * 0.55) return "end";
  }

  takeWav() {
    const minPeak = this.minDb <= MIN_GATE_DB ? dbToRms(-65) : dbToRms(this.minDb);
    const passedGate = this.source === "manual" || (this.heard && this.peakRms >= minPeak);
    const wav = this.samples > 0 && passedGate ? encodeWav(this.frames, this.samples) : undefined;
    this.clear();
    return wav;
  }
}
