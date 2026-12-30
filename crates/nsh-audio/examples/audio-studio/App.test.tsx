import process from "process";
import { expect, open, test } from "nsh/test";

const hostPlatform =
  process.platform === "macos" || process.platform === "windows" || process.platform === "linux"
    ? process.platform
    : "linux";

test("decodes WAV, resamples with FFT bands, mixes two tracks, updates progress, and switches tabs", async () => {
  const app = await open("./App.tsx", { platform: hostPlatform });

  await app.press("Decode WAV");
  await app.waitFor("text:Decoded (file): 8000Hz · 1ch · 150ms · 1200 frames");
  expect(app.texts().some((line) => line.includes("Decoded WAV (file) · buckets=64"))).toBe(true);
  expect(app.texts().some((line) => line.includes("8 kHz"))).toBe(true);

  await app.press("Resample 16kHz + FFT");
  await app.waitFor("text:Resampled to 16000Hz and computed 513 FFT bins");
  expect(
    app.texts().some((line) => line.includes("FFT 1024 @ 16000Hz · dominant=438Hz (bin 28,")),
  ).toBe(true);
  expect(app.texts().some((line) => line.includes("513 bins"))).toBe(true);

  await app.press("Spectrum & FFT");
  await app.waitFor("text:Live FFT Spectrum Bars");
  expect(app.texts().some((line) => line.includes("Low-Mid"))).toBe(true);

  await app.press("48 kHz");
  await app.press("512 pt");
  await app.waitFor("text:48 kHz · 512pt");
  // Clicking the header shortcut must sync both targetRate and fftSize back to 16 kHz / 1024pt.
  await app.press("Resample 16kHz + FFT");
  await app.waitFor("text:16 kHz · 1024pt");

  await app.press("Multi-Track Mixer");
  await app.waitFor("text:Stereo Master Bus");
  await app.press("Mix Two Tracks");
  await app.waitFor("text:Mixed 2 tracks (2048 samples)");
  expect(
    app.texts().some((line) => line.includes("Mixed 2 tracks -> 1024 stereo frames · buckets=64")),
  ).toBe(true);

  await app.press("Devices & Info");
  await app.waitFor("text:Host Audio Device Enumeration");

  await app.press("Overview");
  await app.press("Advance Progress");
  await app.waitFor("text:Waveform Visualizer · Progress: 25%");
  expect(app.texts().some((line) => line.includes("Playback cursor advanced to 25%"))).toBe(true);
});
