//! Pure-Rust audio decoding, resampling, FFT spectrum analysis, waveform peak/RMS extraction,
//! multi-track stereo mixing, WAV encoding, and optional OS audio device enumeration.

#![deny(missing_docs)]
#![forbid(unsafe_code)]

/// Optional OS audio device enumeration (`device` feature via `cpal`).
pub mod devices;
/// Pure-Rust decoding (`symphonia`), resampling (`rubato`), FFT (`rustfft`), mixing, and WAV encoding.
pub mod dsp;
/// Typed errors and stable machine-readable error codes.
pub mod error;
/// Shared metadata, waveform, spectrum, and device descriptor types.
pub mod types;

pub use devices::{devices_available, list_devices};
pub use dsp::{
    DecodedAudio, MAX_DECODED_PCM_BYTES, MixerState, apply_fade_in, apply_fade_out, apply_gain,
    compute_spectrum, compute_waveform, decode_audio_bytes, encode_wav_pcm16, normalize_peak,
    resample_interleaved, sanitize_pcm_sample,
};
pub use error::AudioError;
pub use types::{AudioDeviceInfo, AudioInfo, SpectrumFrame, WaveformPeaks};
