//! Shared metadata, waveform, spectrum, and device descriptor types for `libaudio`.

use serde::{Deserialize, Serialize};

/// Metadata describing a decoded audio buffer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(nsh_core::prelude::JsObject))]
pub struct AudioInfo {
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Number of interleaved audio channels.
    pub channels: u16,
    /// Duration in milliseconds.
    pub duration_ms: f64,
    /// Short codec identifier (`"pcm_s16le"`, `"vorbis"`, `"mp3"`, `"flac"`, etc.).
    pub codec: String,
    /// Total number of audio frames (samples per channel).
    pub frame_count: u64,
}

/// Downsampled waveform amplitude buckets for visualization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(nsh_core::prelude::JsObject))]
pub struct WaveformPeaks {
    /// Peak absolute amplitude per bucket in `[0.0, 1.0+]`.
    pub buckets: Vec<f32>,
    /// Root-mean-square amplitude per bucket.
    pub rms: Vec<f32>,
    /// Global maximum peak across the entire buffer.
    pub peak: f32,
}

/// Single-frame FFT frequency spectrum snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(nsh_core::prelude::JsObject))]
pub struct SpectrumFrame {
    /// Magnitude spectrum in dBFS for bins `0..=fft_size / 2`.
    pub magnitudes_db: Vec<f32>,
    /// Sample rate in Hz of the analyzed signal.
    pub sample_rate: u32,
    /// FFT window size in samples.
    pub fft_size: u32,
    /// Frequency in Hz of the highest-energy AC bin.
    pub dominant_hz: f32,
}

/// Host audio device descriptor returned when the `device` feature is enabled.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "nsh", derive(nsh_core::prelude::JsObject))]
pub struct AudioDeviceInfo {
    /// Stable device identifier.
    pub id: String,
    /// Human-readable device name.
    pub name: String,
    /// Whether the device supports audio input (capture).
    pub is_input: bool,
    /// Whether the device supports audio output (playback).
    pub is_output: bool,
    /// Whether this device is currently the host default for its direction.
    pub is_default: bool,
}
