//! Native Shell (`nshm`) classes and module API backed by [`libaudio`].

use std::fs::OpenOptions;
use std::io::Read;

use libaudio::devices;
use libaudio::dsp::{
    MixerState, compute_spectrum, compute_waveform, decode_audio_bytes, resample_interleaved,
    sanitize_pcm_sample,
};
use nsh_core::element::{JsError, System};
use nsh_core::prelude::*;

use crate::types::{AudioDeviceInfo, AudioInfo, SpectrumFrame, WaveformPeaks, authorize_audio};

const DEFAULT_TRACK_GAIN: f32 = 1.0;
const DEFAULT_TRACK_PAN: f32 = 0.0;
const MAX_DECODE_INPUT_BYTES: usize = 256 * 1024 * 1024;

/// Decoded interleaved floating-point audio buffer with resampling and DSP analysis.
#[class]
#[derive(Clone)]
pub struct AudioBuffer {
    samples: Vec<f32>,
    info: AudioInfo,
}

impl AudioBuffer {
    /// Creates an [`AudioBuffer`] directly from interleaved `f32` samples and metadata.
    pub fn from_pcm_f32(
        samples: Vec<f32>,
        sample_rate: u32,
        channels: u16,
        codec: String,
    ) -> Result<Self, JsError> {
        if sample_rate == 0 || channels == 0 {
            return Err(JsError::Range("sample_rate and channels must be greater than zero".to_owned()));
        }
        if !samples.len().is_multiple_of(usize::from(channels)) {
            return Err(JsError::Range("samples length must be a multiple of channel count".to_owned()));
        }
        let samples: Vec<f32> = samples.into_iter().map(sanitize_pcm_sample).collect();
        let frame_count = (samples.len() / usize::from(channels)) as u64;
        let duration_ms = (frame_count as f64 * 1000.0) / f64::from(sample_rate);
        Ok(Self {
            samples,
            info: AudioInfo {
                sample_rate,
                channels,
                duration_ms,
                codec,
                frame_count,
            },
        })
    }
}

fn open_authorized_regular_file(resolved: &std::path::Path) -> std::io::Result<std::fs::File> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // FILE_FLAG_OPEN_REPARSE_POINT prevents opening a leaf symlink target; the subsequent
        // handle metadata `is_file()` check then rejects reparse points.
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        opts.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    opts.open(resolved)
}

#[class]
impl AudioBuffer {
    /// Decodes an audio file from disk after verifying `capabilities.audio` and `capabilities.fs.read`.
    pub fn decode_file(path: String, sys: System) -> Result<Self, JsError> {
        authorize_audio(&sys)?;
        let resolved = sys.readable_file(&path)?;
        let pre_meta = std::fs::symlink_metadata(&resolved)?;
        if !pre_meta.is_file() {
            return Err(JsError::access_denied(
                format!("`{path}` is no longer a regular file inside capabilities.fs.read"),
                "fs",
                &path,
            ));
        }

        #[cfg(windows)]
        let pre_handle = same_file::Handle::from_path(&resolved)?;

        let file = open_authorized_regular_file(&resolved)?;
        let opened_meta = file.metadata()?;
        if !opened_meta.is_file() {
            return Err(JsError::access_denied(
                format!("`{path}` changed to a non-regular file during open"),
                "fs",
                &path,
            ));
        }

        // Re-verify authorization and file identity after opening to narrow the TOCTOU window
        // left by `nsh-core 0.11.1`'s `System::readable_file` returning a `PathBuf`.
        let post_resolved = sys.readable_file(&path)?;
        let post_meta = std::fs::symlink_metadata(&post_resolved)?;
        #[cfg(unix)]
        let identity_matches = {
            use std::os::unix::fs::MetadataExt;
            post_resolved == resolved
                && (opened_meta.dev(), opened_meta.ino()) == (pre_meta.dev(), pre_meta.ino())
                && (post_meta.dev(), post_meta.ino()) == (opened_meta.dev(), opened_meta.ino())
        };
        #[cfg(windows)]
        let identity_matches = {
            let opened_handle = same_file::Handle::from_file(file.try_clone()?)?;
            let post_handle = same_file::Handle::from_path(&post_resolved)?;
            post_resolved == resolved
                && post_meta.is_file()
                && opened_handle == pre_handle
                && opened_handle == post_handle
        };
        #[cfg(not(any(unix, windows)))]
        let identity_matches = post_resolved == resolved && post_meta.is_file();
        if !identity_matches {
            return Err(JsError::access_denied(
                format!("`{path}` changed concurrently during filesystem authorization"),
                "fs",
                &path,
            ));
        }

        if opened_meta.len() > MAX_DECODE_INPUT_BYTES as u64 {
            return Err(JsError::Range(format!(
                "audio file exceeds maximum supported input size ({MAX_DECODE_INPUT_BYTES} bytes)"
            ))
            .with_code("EINVAL"));
        }

        let hint = resolved
            .extension()
            .and_then(|ext| ext.to_str())
            .map(ToOwned::to_owned);
        let mut bytes = Vec::new();
        file.take((MAX_DECODE_INPUT_BYTES as u64) + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() > MAX_DECODE_INPUT_BYTES {
            return Err(JsError::Range(format!(
                "audio file exceeds maximum supported input size ({MAX_DECODE_INPUT_BYTES} bytes)"
            ))
            .with_code("EINVAL"));
        }
        let decoded = decode_audio_bytes(bytes, hint.as_deref())?;
        Ok(Self {
            samples: decoded.samples,
            info: decoded.info,
        })
    }

    /// Decodes encoded audio bytes after verifying `capabilities.audio`.
    pub fn decode_bytes(bytes: Vec<u8>, hint: Option<String>, sys: System) -> Result<Self, JsError> {
        authorize_audio(&sys)?;
        if bytes.len() > MAX_DECODE_INPUT_BYTES {
            return Err(JsError::Range(format!(
                "audio byte buffer exceeds maximum supported input size ({MAX_DECODE_INPUT_BYTES} bytes)"
            ))
            .with_code("EINVAL"));
        }
        let decoded = decode_audio_bytes(bytes, hint.as_deref())?;
        Ok(Self {
            samples: decoded.samples,
            info: decoded.info,
        })
    }

    /// Resamples this buffer to `target_rate` Hz using sinc interpolation.
    pub fn resample(&self, target_rate: u32) -> Result<Self, JsError> {
        let resampled: Vec<f32> =
            resample_interleaved(&self.samples, self.info.sample_rate, target_rate, self.info.channels)?
                .into_iter()
                .map(sanitize_pcm_sample)
                .collect();
        let frame_count = (resampled.len() / usize::from(self.info.channels)) as u64;
        let duration_ms = (frame_count as f64 * 1000.0) / f64::from(target_rate);
        Ok(Self {
            samples: resampled,
            info: AudioInfo {
                sample_rate: target_rate,
                channels: self.info.channels,
                duration_ms,
                codec: self.info.codec.clone(),
                frame_count,
            },
        })
    }

    /// Computes downsampled peak and RMS waveform buckets.
    pub fn waveform(&self, bucket_count: u32) -> Result<WaveformPeaks, JsError> {
        let peaks = compute_waveform(&self.samples, self.info.channels, bucket_count)?;
        Ok(peaks)
    }

    /// Computes a Hann-windowed FFT spectrum at `offset_samples` (frame index).
    pub fn spectrum_at(&self, offset_samples: u32, fft_size: u32) -> Result<SpectrumFrame, JsError> {
        let frame = compute_spectrum(
            &self.samples,
            self.info.sample_rate,
            self.info.channels,
            offset_samples,
            fft_size,
        )?;
        Ok(frame)
    }

    /// Audio stream metadata.
    #[getter]
    pub fn info(&self) -> AudioInfo {
        self.info.clone()
    }

    /// Returns interleaved floating-point PCM samples in `[-1.0, 1.0]`.
    pub fn samples_f32(&self) -> Vec<f32> {
        self.samples.clone()
    }
}

/// Real-time sample-accurate multi-track stereo audio mixer.
#[class]
pub struct AudioMixer {
    state: MixerState,
}

#[class]
impl AudioMixer {
    /// Creates a new stereo audio mixer running at `sample_rate` Hz.
    pub fn new(sample_rate: u32, sys: System) -> Result<Self, JsError> {
        authorize_audio(&sys)?;
        let state = MixerState::new(sample_rate)?;
        Ok(Self { state })
    }

    /// Adds a mono or stereo track from `buffer`, resampling if needed, and returns its track identifier.
    pub fn add_track(
        &mut self,
        buffer: &AudioBuffer,
        gain: Option<f32>,
        pan: Option<f32>,
    ) -> Result<u32, JsError> {
        let id = self.state.add_track(
            &buffer.samples,
            buffer.info.sample_rate,
            buffer.info.channels,
            gain.unwrap_or(DEFAULT_TRACK_GAIN),
            pan.unwrap_or(DEFAULT_TRACK_PAN),
        )?;
        Ok(id)
    }

    /// Sets the linear gain multiplier for `track_id`.
    pub fn set_gain(&mut self, track_id: u32, gain: f32) -> Result<(), JsError> {
        self.state.set_gain(track_id, gain)?;
        Ok(())
    }

    /// Sets stereo pan (`-1.0` left .. `1.0` right) for `track_id`.
    pub fn set_pan(&mut self, track_id: u32, pan: f32) -> Result<(), JsError> {
        self.state.set_pan(track_id, pan)?;
        Ok(())
    }

    /// Removes `track_id` from the mixer.
    pub fn remove_track(&mut self, track_id: u32) -> Result<(), JsError> {
        self.state.remove_track(track_id)?;
        Ok(())
    }

    /// Renders `frame_count` interleaved stereo frames.
    pub fn render_frames(&mut self, frame_count: u32) -> Result<Vec<f32>, JsError> {
        let frames = self.state.render_frames(frame_count)?;
        Ok(frames)
    }

    /// Number of tracks currently loaded in the mixer.
    #[getter]
    pub fn track_count(&self) -> u32 {
        self.state.track_count()
    }
}

/// Native Shell module entry point for audio decoding and device enumeration.
#[module]
pub struct AudioEngine;

#[module]
impl AudioEngine {
    /// Returns `true` when compiled with the `device` feature.
    pub fn devices_available() -> bool {
        devices::devices_available()
    }

    /// Lists OS audio devices when `device` is enabled, or fails with
    /// `ERR_FEATURE_UNAVAILABLE_ON_PLATFORM` when disabled.
    pub fn list_devices(sys: System) -> Result<Vec<AudioDeviceInfo>, JsError> {
        #[cfg(not(feature = "device"))]
        {
            let _ = sys;
            let list = devices::list_devices()?;
            Ok(list)
        }
        #[cfg(feature = "device")]
        {
            authorize_audio(&sys)?;
            let list = devices::list_devices()?;
            Ok(list)
        }
    }

    /// Decodes an audio file from disk.
    pub fn decode_file(path: String, sys: System) -> Result<AudioBuffer, JsError> {
        AudioBuffer::decode_file(path, sys)
    }

    /// Decodes audio from encoded bytes.
    pub fn decode_bytes(bytes: Vec<u8>, hint: Option<String>, sys: System) -> Result<AudioBuffer, JsError> {
        AudioBuffer::decode_bytes(bytes, hint, sys)
    }
}
