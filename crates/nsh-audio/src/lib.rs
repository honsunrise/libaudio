//! Pure-Rust audio decoding, resampling, FFT spectrum analysis, multi-track mixing, and
//! reactive waveform visualization for Native Shell (`nshm`), backed by [`libaudio`].

#![deny(missing_docs)]
#![forbid(unsafe_code)]

/// Reactive canvas waveform visualization component.
#[cfg(feature = "nsh")]
pub mod component;
/// Optional OS audio device enumeration (`device` feature).
pub use libaudio::devices;
/// Pure-Rust decoding (`symphonia`), resampling (`rubato`), FFT (`rustfft`), and mixing.
pub use libaudio::dsp;
/// Typed errors and NSH error code mappings.
pub use libaudio::error;
/// Native Shell (`nshm`) classes and module API.
#[cfg(feature = "nsh")]
pub mod nsh_api;
/// Shared metadata, waveform, spectrum, device types, and capability checks.
pub mod types;

#[cfg(feature = "nsh")]
pub use component::{AudioWaveform, AudioWaveformProps, audio_waveform};
pub use libaudio::{
    AudioDeviceInfo, AudioError, AudioInfo, DecodedAudio, MAX_DECODED_PCM_BYTES, MixerState, SpectrumFrame,
    WaveformPeaks, apply_fade_in, apply_fade_out, apply_gain, compute_spectrum, compute_waveform,
    decode_audio_bytes, devices_available, encode_wav_pcm16, list_devices, normalize_peak,
    resample_interleaved, sanitize_pcm_sample,
};
#[cfg(feature = "nsh")]
pub use nsh_api::{AudioBuffer, AudioEngine, AudioMixer};
#[cfg(feature = "nsh")]
pub use types::authorize_audio;

#[cfg(feature = "nsh")]
#[nsh_core::prelude::native_module("nsh-audio")]
fn native(registry: &mut nsh_core::prelude::Registry) {
    registry
        .module::<AudioEngine>()
        .class::<AudioBuffer>()
        .class::<AudioMixer>()
        .register::<AudioWaveform>();
}
