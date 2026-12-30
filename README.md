# libaudio

Pure-Rust audio decoding (`symphonia`), sinc resampling (`rubato`), Hann-windowed FFT spectrum & waveform peak/RMS analysis (`rustfft`), multi-track stereo mixing, gain/fade/peak-normalization DSP helpers, PCM16 WAV encoding, and optional OS audio device enumeration (`device` feature via `cpal`), shipped with its Native Shell (`nsh`) module wrapper (`nsh-audio`).

Repository: <https://github.com/honsunrise/libaudio>

## Workspace Layout

- Root crate (`libaudio`): Pure-Rust DSP & audio engine (`#![forbid(unsafe_code)]`, `#![deny(missing_docs)]`) with zero `nsh-core` dependency by default (`default = []`), optional `device` feature (`cpal`), and optional `nsh` feature (`nsh-core` `JsObject` derives).
- `crates/nsh-audio` (`nsh-audio`): Native Shell module (`#![forbid(unsafe_code)]`, `#![deny(missing_docs)]`) exposing `AudioEngine`, `AudioBuffer`, `AudioMixer`, and the reactive `<AudioWaveform />` canvas component with NSH capability enforcement.
- `crates/nsh-audio/examples/audio-studio`: Standalone TSX Audio DSP & Waveform Studio application verified headless via `nsh-testing`.

## Features

- **Pure-Rust DSP (`default = []` on `libaudio`, `default = ["nsh"]` on `nsh-audio`)**:
  - Decoding via `symphonia` (`wav`, `flac`, `ogg`, `vorbis`, `mp3`, `pcm`) with non-finite PCM sanitization, WAV/MP3 container edge-case handling, and bounded decoded PCM memory limits (`MAX_DECODED_PCM_BYTES`).
  - Multi-stage sinc resampling via `rubato` with exact zero-phase lead-in trimming and `f64` overflow protection for extreme sample values.
  - Hann-windowed FFT magnitude spectrum (`compute_spectrum`) calibrated to dBFS for DC, AC, and Nyquist bins.
  - Downsampled peak & RMS waveform extraction (`compute_waveform`).
  - Sample-accurate multi-track stereo mixing (`MixerState` / `AudioMixer`) with Shewchuk exact floating-point accumulation, equal-power stereo panning, linear gain, and clamping, plus pure-Rust `normalize_peak`, `apply_gain`, `apply_fade_in`, and `apply_fade_out` helpers.
  - 16-bit PCM RIFF/WAV encoding (`encode_wav_pcm16`).
- **Optional OS Device Enumeration (`device = ["dep:cpal"]`)**:
  - Enumerates host audio input/output devices across Linux (PipeWire/PulseAudio/ALSA), macOS (CoreAudio), Windows (WASAPI), and Android (AAudio).
  - When disabled, `devices_available()` returns `false` and `list_devices()` deterministically returns `ERR_FEATURE_UNAVAILABLE_ON_PLATFORM`.

## NSH Capabilities (`nsh.json`)

```json
{
  "capabilities": {
    "windows": true,
    "audio": true,
    "fs": {
      "read": ["${pluginDir}/samples"]
    }
  }
}
```

- `capabilities.audio`: Required for decoding, mixing, and device enumeration.
- `capabilities.fs.read`: Required for `AudioBuffer.decodeFile` / `AudioEngine.decodeFile`. Paths are authorized via `System::readable_file` and re-verified against the opened file handle (`dev`/`ino` and post-open re-check on Unix) with bounded file-read size limits.

## Usage

### Pure Rust (`libaudio`)

```rust
use libaudio::{compute_spectrum, compute_waveform, decode_audio_bytes, encode_wav_pcm16, resample_interleaved};

let samples: Vec<f32> = (0..16_000)
    .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin() * 0.5)
    .collect();
let wav = encode_wav_pcm16(&samples, 16_000, 1)?;
let decoded = decode_audio_bytes(wav, Some("wav"))?;
let resampled = resample_interleaved(&decoded.samples, 16_000, 48_000, decoded.info.channels)?;
let peaks = compute_waveform(&resampled, decoded.info.channels, 64)?;
let spectrum = compute_spectrum(&resampled, 48_000, decoded.info.channels, 0, 1024)?;
```

### Native Shell TSX (`nsh-audio`)

```tsx
import { AudioBuffer, AudioEngine, AudioMixer, AudioWaveform } from "nsh-audio";

const buf = AudioEngine.decodeFile("${pluginDir}/samples/tone.wav");
const resampled = buf.resample(16000);
const peaks = resampled.waveform(64);
const spectrum = resampled.spectrumAt(0, 1024);

return <AudioWaveform peaks={peaks} spectrum={spectrum} progress={0.5} width={560} height={96} />;
```

## Platform Support

| Platform | Default (Pure Rust) | `device` Feature (`cpal`) |
| --- | --- | --- |
| Linux | Supported | Supported (ALSA via `cpal`, including PipeWire devices via `pipewire-alsa`; native PipeWire/PulseAudio selected automatically when enabled) |
| macOS | Supported | Supported (CoreAudio) |
| Windows | Supported | Supported (WASAPI) |
| iOS / Android | Supported | Metadata keys declared under `package.metadata.nsh.features.device` (Android hosts must initialize `ndk_context` before calling `list_devices()`) |

## Development

```sh
devenv shell -- bash -lc '
  export CARGO_BUILD_JOBS=3
  taplo format --check
  cargo fmt --all -- --check
  cargo clippy --workspace --all-targets -- -D warnings
  cargo clippy -p libaudio --no-default-features --all-targets -- -D warnings
  cargo clippy -p libaudio --features device --all-targets -- -D warnings
  cargo clippy -p nsh-audio --no-default-features --all-targets -- -D warnings
  cargo test --workspace
  cargo test -p libaudio --no-default-features
  cargo test -p nsh-audio --no-default-features
  RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
'
```

## License

Apache-2.0
