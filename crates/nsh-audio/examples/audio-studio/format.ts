import type { SpectrumFrame, WaveformPeaks } from "nsh-audio";
import type { BadgeTone } from "./components";

export interface SpectrumBandMeter {
  name: string;
  rangeLabel: string;
  peakDb: number;
  percent: number;
  tone: BadgeTone;
}

const BAND_DEFS: Array<{ name: string; lowHz: number; highHz: number; rangeLabel: string }> = [
  { name: "Sub-Bass", lowHz: 20, highHz: 80, rangeLabel: "20-80 Hz" },
  { name: "Bass", lowHz: 80, highHz: 250, rangeLabel: "80-250 Hz" },
  { name: "Low-Mid", lowHz: 250, highHz: 500, rangeLabel: "250-500 Hz" },
  { name: "Mid", lowHz: 500, highHz: 1_200, rangeLabel: "0.5-1.2 kHz" },
  { name: "Upper-Mid", lowHz: 1_200, highHz: 2_500, rangeLabel: "1.2-2.5 kHz" },
  { name: "Presence", lowHz: 2_500, highHz: 4_500, rangeLabel: "2.5-4.5 kHz" },
  { name: "Brilliance", lowHz: 4_500, highHz: 8_000, rangeLabel: "4.5-8 kHz" },
  { name: "Air", lowHz: 8_000, highHz: 20_000, rangeLabel: "8-20 kHz" },
];

function writeAscii(view: DataView, offset: number, text: string) {
  for (let i = 0; i < text.length; i += 1) {
    view.setUint8(offset + i, text.charCodeAt(i));
  }
}

export function encodePcm16Wav(samples: number[], sampleRate: number, channels: number): Uint8Array {
  const dataBytes = samples.length * 2;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);

  writeAscii(view, 0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeAscii(view, 8, "WAVE");
  writeAscii(view, 12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, channels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * channels * 2, true);
  view.setUint16(32, channels * 2, true);
  view.setUint16(34, 16, true);
  writeAscii(view, 36, "data");
  view.setUint32(40, dataBytes, true);

  for (let i = 0; i < samples.length; i += 1) {
    const raw = Number.isFinite(samples[i]) ? samples[i] : 0;
    const clamped = Math.max(-1, Math.min(1, raw));
    const pcm = Math.round(clamped * 32_767);
    view.setInt16(44 + i * 2, pcm, true);
  }
  return new Uint8Array(buffer);
}

export function buildSineToneWav(frequencyHz: number, sampleRate: number, durationSec: number): Uint8Array {
  const frameCount = Math.round(sampleRate * durationSec);
  const samples = new Array<number>(frameCount);
  for (let i = 0; i < frameCount; i += 1) {
    samples[i] = Math.sin((2 * Math.PI * frequencyHz * i) / sampleRate) * 0.5;
  }
  return encodePcm16Wav(samples, sampleRate, 1);
}

export function formatError(err: unknown): string {
  if (err && typeof err === "object") {
    const code = "code" in err ? String((err as { code?: unknown }).code ?? "") : "";
    const message = "message" in err ? String((err as { message?: unknown }).message ?? err) : String(err);
    return code ? `[${code}] ${message}` : message;
  }
  return String(err);
}

export function formatSampleRate(hz: number): string {
  if (hz >= 1000) {
    const khz = hz / 1000;
    return `${Number.isInteger(khz) ? khz.toFixed(0) : khz.toFixed(1)} kHz`;
  }
  return `${hz} Hz`;
}

export function formatDurationMs(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return "0 ms";
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
  return `${Math.round(ms)} ms`;
}

export function amplitudeToDbfs(amp: number): number {
  if (!Number.isFinite(amp) || amp <= 1e-6) return -120;
  return 20 * Math.log10(amp);
}

export function formatDbfs(db: number): string {
  if (!Number.isFinite(db) || db <= -119.5) return "-inf dBFS";
  return `${db.toFixed(1)} dBFS`;
}

export function dbfsToPercent(db: number): number {
  if (!Number.isFinite(db)) return 0;
  return Math.max(0, Math.min(100, ((db + 96) / 96) * 100));
}

export function averageRms(wf: WaveformPeaks | null): number {
  if (!wf || wf.rms.length === 0) return 0;
  let sumSq = 0;
  for (let i = 0; i < wf.rms.length; i += 1) {
    const v = Number.isFinite(wf.rms[i]) ? wf.rms[i] : 0;
    sumSq += v * v;
  }
  return Math.sqrt(sumSq / wf.rms.length);
}

export function formatPan(pan: number): string {
  if (pan <= -0.95) return "Hard L";
  if (pan >= 0.95) return "Hard R";
  if (Math.abs(pan) < 0.05) return "Center";
  return pan < 0 ? `L ${Math.round(Math.abs(pan) * 100)}%` : `R ${Math.round(pan * 100)}%`;
}

export function computeBandMeters(frame: SpectrumFrame | null): SpectrumBandMeter[] {
  if (!frame || frame.magnitudesDb.length === 0 || frame.fftSize === 0 || frame.sampleRate <= 0) {
    return [];
  }
  const nyquist = frame.sampleRate / 2;
  const binWidth = frame.sampleRate / frame.fftSize;
  const maxBin = frame.magnitudesDb.length - 1;
  const activeBands = BAND_DEFS.filter((def) => def.lowHz < nyquist);

  return activeBands.map((def, bandIdx) => {
    const isTopBand = bandIdx === activeBands.length - 1 || def.highHz >= nyquist;
    let peakDb = -120;
    for (let bin = 1; bin <= maxBin; bin += 1) {
      const freqHz = bin * binWidth;
      const inBand = isTopBand
        ? freqHz >= def.lowHz && freqHz <= Math.min(def.highHz, nyquist)
        : freqHz >= def.lowHz && freqHz < def.highHz;
      if (!inBand) {
        continue;
      }
      const v = frame.magnitudesDb[bin];
      if (Number.isFinite(v) && v > peakDb) {
        peakDb = v;
      }
    }
    const percent = dbfsToPercent(peakDb);
    const tone: BadgeTone = percent >= 85 ? "danger" : percent >= 65 ? "warn" : percent >= 35 ? "accent" : "good";
    return {
      name: def.name,
      rangeLabel: def.rangeLabel,
      peakDb,
      percent,
      tone,
    };
  });
}
