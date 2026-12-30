# nsh-audio Examples

Standalone [Native Shell (NSH)](https://nsh.dev) (`0.12.0`) TSX application demonstrating pure-Rust audio decoding, sinc resampling, Hann-windowed FFT spectrum & band metering, multi-track stereo mixing, and reactive `<AudioWaveform />` rendering with `nsh-audio` (backed by `libaudio`).

| Example | APIs Demonstrated | Capabilities |
| --- | --- | --- |
| [`audio-studio`](./audio-studio) | `AudioEngine.devicesAvailable`, `AudioEngine.listDevices`, `AudioEngine.decodeFile`, `AudioEngine.decodeBytes`, `AudioBuffer.resample`, `AudioBuffer.spectrumAt`, `AudioBuffer.waveform`, `AudioMixer`, `<AudioWaveform />` | `windows`, `audio`, `fs.read` |

## Integrating `nsh-audio` into Your NSH App

Add `nsh-audio` to your app's `nsh.json`:

```sh
# Pure-Rust DSP mode (default)
nsh add --path /path/to/libaudio/crates/nsh-audio

# Or enable OS audio device enumeration via cpal
nsh add --path /path/to/libaudio/crates/nsh-audio --features device
```

Declare `capabilities.audio` (and `capabilities.fs.read` when decoding audio files from disk):

```json
{
  "capabilities": {
    "windows": true,
    "audio": true,
    "fs": {
      "read": ["${pluginDir}/samples"]
    }
  },
  "dependencies": {
    "nsh-audio": {
      "path": "../.."
    }
  }
}
```

## Running the Example

A tiny 440 Hz PCM16 sample (`examples/audio-studio/samples/tone.wav`) is included so the app launches immediately without external downloads:

```sh
devenv shell -- nsh run crates/nsh-audio/examples/audio-studio
```

## Automated Headless Verification

The example (`App.tsx`, `components.tsx`, `format.ts`, and `App.test.tsx`) is verified end-to-end by the integration test suite:

```sh
devenv shell -- cargo test -p nsh-audio --test examples_e2e
```
