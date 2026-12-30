//! Integration and E2E tests for `nsh-audio`.

#![cfg(feature = "nsh")]

use std::f32::consts::PI;
use std::sync::Arc;

use nsh_audio::{
    AudioBuffer, AudioEngine, AudioError, AudioMixer, MixerState, audio_waveform, compute_spectrum,
    compute_waveform, decode_audio_bytes, devices_available, encode_wav_pcm16, registry,
    resample_interleaved,
};
use nsh_core::access::{Access, Capabilities, TrustedPaths};
use nsh_core::element::{Quotas, System, codes, declarations};
use nsh_core::prelude::*;
use nsh_engine::EngineConfig;
use tempfile::tempdir;

fn unrestricted_system(data_dir: Option<std::path::PathBuf>) -> System {
    System::new(Arc::new(Access::all()), data_dir, TrustedPaths::default(), Quotas::default())
}

fn stereo_sine_wav(sample_rate: u32, duration_secs: f32, left_hz: f32, right_hz: f32) -> Vec<u8> {
    let frames = (sample_rate as f32 * duration_secs) as usize;
    let mut samples = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let t = (i as f32) / (sample_rate as f32);
        samples.push(0.5 * (2.0 * PI * left_hz * t).sin());
        samples.push(0.5 * (2.0 * PI * right_hz * t).sin());
    }
    encode_wav_pcm16(&samples, sample_rate, 2).expect("encode PCM16 WAV")
}

#[test]
fn wav_decode_resample_fft_and_waveform_work_on_real_sine_waves() {
    let wav_bytes = stereo_sine_wav(48_000, 0.5, 440.0, 880.0);
    let dir = tempdir().unwrap();
    let wav_path = dir.path().join("tone.wav");
    std::fs::write(&wav_path, &wav_bytes).unwrap();

    let mut caps = Capabilities::default();
    caps.audio = true;
    caps.fs.read.push(dir.path().to_string_lossy().into_owned());
    let sys = System::new(
        Arc::new(Access {
            declared: caps,
            granted: None,
        }),
        Some(dir.path().to_path_buf()),
        TrustedPaths::default(),
        Quotas::default(),
    );

    let from_file = AudioBuffer::decode_file(wav_path.to_string_lossy().into_owned(), sys.clone()).unwrap();
    assert_eq!(from_file.info().sample_rate, 48_000);
    assert_eq!(from_file.info().channels, 2);
    assert_eq!(from_file.info().frame_count, 24_000);
    assert!((from_file.info().duration_ms - 500.0).abs() < 1.0);

    let from_bytes = AudioBuffer::decode_bytes(wav_bytes, Some("wav".to_owned()), sys).unwrap();
    assert_eq!(from_bytes.info().frame_count, 24_000);

    let peaks = from_file.waveform(48).unwrap();
    assert_eq!(peaks.buckets.len(), 48);
    assert_eq!(peaks.rms.len(), 48);
    assert!(peaks.peak > 0.45 && peaks.peak <= 0.55, "peak={}", peaks.peak);

    // 440 Hz + 880 Hz mono-summed spectrum: verify 440 Hz is detected in dominant bin
    // when pure 440 Hz stereo WAV is analyzed.
    let pure_440 = stereo_sine_wav(48_000, 0.5, 440.0, 440.0);
    let pure_buf = decode_audio_bytes(pure_440, Some("wav")).unwrap();
    let audio_440 = AudioBuffer::from_pcm_f32(
        pure_buf.samples,
        pure_buf.info.sample_rate,
        pure_buf.info.channels,
        pure_buf.info.codec,
    )
    .unwrap();
    let spec_48k = audio_440.spectrum_at(0, 4096).unwrap();
    let bin_hz_48k = 48_000.0_f32 / 4096.0_f32;
    assert!(
        (spec_48k.dominant_hz - 440.0).abs() <= bin_hz_48k,
        "expected ~440 Hz, got {} Hz (bin={bin_hz_48k})",
        spec_48k.dominant_hz
    );

    let resampled = audio_440.resample(16_000).unwrap();
    assert_eq!(resampled.info().sample_rate, 16_000);
    assert_eq!(resampled.info().channels, 2);
    assert_eq!(resampled.info().frame_count, 8_000);

    let spec_16k = resampled.spectrum_at(0, 2048).unwrap();
    let bin_hz_16k = 16_000.0_f32 / 2048.0_f32;
    assert!(
        (spec_16k.dominant_hz - 440.0).abs() <= bin_hz_16k,
        "expected ~440 Hz after resample, got {} Hz (bin={bin_hz_16k})",
        spec_16k.dominant_hz
    );
}

#[test]
fn audio_mixer_sums_tracks_applies_gain_pan_and_clamps() {
    let sys = unrestricted_system(None);
    let mut mixer = AudioMixer::new(48_000, sys).unwrap();

    let mono_left = vec![0.4_f32; 512];
    let mono_right = vec![0.6_f32; 512];

    let buf_l = AudioBuffer::from_pcm_f32(mono_left, 48_000, 1, "pcm_f32".to_owned()).unwrap();
    let buf_r = AudioBuffer::from_pcm_f32(mono_right, 48_000, 1, "pcm_f32".to_owned()).unwrap();

    let t1 = mixer.add_track(&buf_l, Some(1.0), Some(-1.0)).unwrap();
    let t2 = mixer.add_track(&buf_r, Some(1.0), Some(1.0)).unwrap();
    assert_eq!(mixer.track_count(), 2);

    let mixed = mixer.render_frames(256).unwrap();
    assert_eq!(mixed.len(), 512);
    // Track 1 panned hard left (-1.0) -> left ~0.4, right ~0.0; Track 2 hard right (+1.0) -> right ~0.6.
    assert!((mixed[0] - 0.4).abs() < 1e-4, "left={}", mixed[0]);
    assert!((mixed[1] - 0.6).abs() < 1e-4, "right={}", mixed[1]);

    // Boost gain to force clamping to [-1.0, 1.0].
    mixer.set_gain(t1, 4.0).unwrap();
    mixer.set_pan(t1, 0.0).unwrap();
    let clipped = mixer.render_frames(128).unwrap();
    assert!(clipped.iter().all(|s| (-1.0..=1.0).contains(s)));
    assert!((clipped[0] - 1.0).abs() < 1e-6);

    mixer.remove_track(t2).unwrap();
    assert_eq!(mixer.track_count(), 1);
}

#[test]
fn device_feature_gate_and_system_capabilities_are_enforced() {
    let unrestricted = unrestricted_system(None);
    let no_audio_sys = System::new(
        Arc::new(Access {
            declared: Capabilities::default(),
            granted: None,
        }),
        None,
        TrustedPaths::default(),
        Quotas::default(),
    );

    #[cfg(not(feature = "device"))]
    {
        assert!(!devices_available());
        assert!(!AudioEngine::devices_available());
        let dev_err = AudioEngine::list_devices(unrestricted).unwrap_err();
        assert_eq!(dev_err.code(), Some(codes::UNAVAILABLE));
        let unauth_dev_err = AudioEngine::list_devices(no_audio_sys.clone()).unwrap_err();
        assert_eq!(unauth_dev_err.code(), Some(codes::UNAVAILABLE));
    }
    #[cfg(feature = "device")]
    {
        assert!(devices_available());
        assert!(AudioEngine::devices_available());
        // Standalone Android Rust test binaries do not initialize `ndk_context`, which CPAL's
        // AAudio device enumeration requires before invoking Android's AudioManager.
        #[cfg(not(target_os = "android"))]
        if let Err(err) = AudioEngine::list_devices(unrestricted) {
            assert_ne!(err.code(), Some(codes::UNAVAILABLE));
        }
        #[cfg(target_os = "android")]
        let _ = unrestricted;
        let unauth_dev_err = AudioEngine::list_devices(no_audio_sys.clone()).unwrap_err();
        assert_eq!(unauth_dev_err.code(), Some(codes::ACCESS_DENIED));
    }

    let wav = stereo_sine_wav(16_000, 0.05, 440.0, 440.0);
    let denied = AudioBuffer::decode_bytes(wav.clone(), Some("wav".to_owned()), no_audio_sys.clone())
        .err()
        .unwrap();
    assert_eq!(denied.code(), Some(codes::ACCESS_DENIED));

    let mixer_denied = AudioMixer::new(48_000, no_audio_sys).err().unwrap();
    assert_eq!(mixer_denied.code(), Some(codes::ACCESS_DENIED));

    // Capabilities with audio = true, fs.read = allowed_dir only -> outside file denied.
    let allowed_dir = tempdir().unwrap();
    let outside_dir = tempdir().unwrap();
    let outside_wav = outside_dir.path().join("secret.wav");
    std::fs::write(&outside_wav, &wav).unwrap();

    let mut caps = Capabilities::default();
    caps.audio = true;
    caps.fs
        .read
        .push(allowed_dir.path().to_string_lossy().into_owned());
    let scoped_sys = System::new(
        Arc::new(Access {
            declared: caps,
            granted: None,
        }),
        Some(allowed_dir.path().to_path_buf()),
        TrustedPaths::default(),
        Quotas::default(),
    );
    let outside_err = AudioBuffer::decode_file(outside_wav.to_string_lossy().into_owned(), scoped_sys)
        .err()
        .unwrap();
    assert_eq!(outside_err.code(), Some(codes::ACCESS_DENIED));
}

#[cfg(unix)]
#[test]
fn symlink_escape_is_denied_on_unix() {
    let wav = stereo_sine_wav(16_000, 0.05, 440.0, 440.0);
    let allowed_dir = tempdir().unwrap();
    let outside_dir = tempdir().unwrap();
    let outside_wav = outside_dir.path().join("secret.wav");
    std::fs::write(&outside_wav, &wav).unwrap();
    let symlink_wav = allowed_dir.path().join("escape.wav");
    std::os::unix::fs::symlink(&outside_wav, &symlink_wav).unwrap();

    let mut caps = Capabilities::default();
    caps.audio = true;
    caps.fs
        .read
        .push(allowed_dir.path().to_string_lossy().into_owned());
    let scoped_sys = System::new(
        Arc::new(Access {
            declared: caps,
            granted: None,
        }),
        Some(allowed_dir.path().to_path_buf()),
        TrustedPaths::default(),
        Quotas::default(),
    );
    let symlink_err = AudioBuffer::decode_file(symlink_wav.to_string_lossy().into_owned(), scoped_sys)
        .err()
        .unwrap();
    assert_eq!(symlink_err.code(), Some(codes::ACCESS_DENIED));
}

#[cfg(windows)]
#[test]
fn symlink_escape_is_denied_on_windows() {
    let wav = stereo_sine_wav(16_000, 0.05, 440.0, 440.0);
    let allowed_dir = tempdir().unwrap();
    let outside_dir = tempdir().unwrap();
    let outside_wav = outside_dir.path().join("secret.wav");
    std::fs::write(&outside_wav, &wav).unwrap();
    let symlink_wav = allowed_dir.path().join("escape.wav");
    std::os::windows::fs::symlink_file(&outside_wav, &symlink_wav).unwrap();

    let mut caps = Capabilities::default();
    caps.audio = true;
    caps.fs
        .read
        .push(allowed_dir.path().to_string_lossy().into_owned());
    let scoped_sys = System::new(
        Arc::new(Access {
            declared: caps,
            granted: None,
        }),
        Some(allowed_dir.path().to_path_buf()),
        TrustedPaths::default(),
        Quotas::default(),
    );
    let symlink_err = AudioBuffer::decode_file(symlink_wav.to_string_lossy().into_owned(), scoped_sys)
        .err()
        .unwrap();
    assert_eq!(symlink_err.code(), Some(codes::ACCESS_DENIED));
}

#[test]
fn typescript_declarations_include_audio_exports() {
    let dts = declarations(&registry(), &[]);
    assert!(dts.contains("AudioBuffer"), "{dts}");
    assert!(dts.contains("AudioMixer"), "{dts}");
    assert!(dts.contains("export declare const AudioEngine: AudioEngineModule;"), "{dts}");
    assert!(dts.contains("AudioWaveform"), "{dts}");
    assert!(dts.contains("WaveformPeaks"), "{dts}");
    assert!(dts.contains("SpectrumFrame"), "{dts}");
}

#[component]
fn WaveformTestApp() -> impl IntoElement {
    let wav = stereo_sine_wav(16_000, 0.25, 440.0, 440.0);
    let decoded = decode_audio_bytes(wav, Some("wav")).unwrap();
    let buffer = AudioBuffer::from_pcm_f32(
        decoded.samples,
        decoded.info.sample_rate,
        decoded.info.channels,
        decoded.info.codec,
    )
    .unwrap();
    let peaks = buffer.waveform(32).unwrap();
    let progress = signal(0.25_f32);

    let peaks_for_text = peaks.clone();
    view()
        .child(text(move || {
            format!(
                "Waveform ready: {} buckets ({:.0}%)",
                peaks_for_text.buckets.len(),
                progress.get() * 100.0
            )
        }))
        .child(
            audio_waveform()
                .peaks(peaks)
                .progress(move || progress.get())
                .width(240.0)
                .height(64.0),
        )
        .child(
            view()
                .on_press(move || progress.set(0.75))
                .child(text("Seek 75%")),
        )
}

#[test]
fn short_buffer_resampling_spectrum_bounds_and_nan_sanitization() {
    // Regression [AUDIO-1]: short buffers (1..=63 frames) must resample cleanly.
    for frames in [1usize, 2, 10, 32, 63] {
        let samples = vec![0.25_f32; frames * 2];
        let upsampled = resample_interleaved(&samples, 8_000, 192_000, 2)
            .unwrap_or_else(|e| panic!("upsample failed for {frames} frames: {e}"));
        assert_eq!(upsampled.len(), frames * 24 * 2);

        let downsampled = resample_interleaved(&samples, 48_000, 8_000, 2)
            .unwrap_or_else(|e| panic!("downsample failed for {frames} frames: {e}"));
        assert!(downsampled.iter().all(|s| s.is_finite()));
    }
    // Verify short-clip startup delay is properly trimmed (Rubato >= 5.0.1 / 5.2).
    let short_const = vec![0.5_f32; 16];
    let resampled_const = resample_interleaved(&short_const, 16_000, 32_000, 1).unwrap();
    assert_eq!(resampled_const.len(), 32);
    assert!(
        resampled_const.iter().any(|&s| s > 0.25),
        "short buffer resampling must preserve non-zero signal: {resampled_const:?}"
    );
    let mut short_impulse = vec![0.0_f32; 16];
    short_impulse[8] = 1.0;
    let resampled_impulse = resample_interleaved(&short_impulse, 16_000, 32_000, 1).unwrap();
    assert_eq!(resampled_impulse.len(), 32);
    let (peak_idx, peak_val) = resampled_impulse
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .unwrap();
    assert!(peak_val.abs() > 0.5, "impulse peak missing: {peak_val}");
    assert!(
        (14..=18).contains(&peak_idx),
        "impulse peak shifted unexpectedly (startup delay not trimmed): peak_idx={peak_idx}"
    );

    // Regression [AUDIO-2]: 0-frame buffers reject out-of-bounds offset and silent spectra
    // report dominant_hz == 0.0.
    let buf0 = AudioBuffer::from_pcm_f32(vec![], 48_000, 2, "pcm".to_owned()).unwrap();
    assert!(buf0.spectrum_at(0, 64).is_err());
    assert!(buf0.spectrum_at(100, 64).is_err());

    let silent = vec![0.0_f32; 512];
    let spec_silent = compute_spectrum(&silent, 48_000, 1, 0, 256).unwrap();
    assert_eq!(spec_silent.dominant_hz, 0.0);

    // Regression [AUDIO-3] & [AUDIO-4]: MixerState validates channels/alignment on same rate
    // and sanitizes non-finite PCM samples so render_frames never outputs NaN.
    let mut raw_mixer = MixerState::new(48_000).unwrap();
    assert!(raw_mixer.add_track(&[0.0, 0.0], 48_000, 0, 1.0, 0.0).is_err());
    assert!(
        raw_mixer
            .add_track(&[0.0, 0.0, 0.0], 48_000, 2, 1.0, 0.0)
            .is_err()
    );

    let nan_buf =
        AudioBuffer::from_pcm_f32(vec![f32::NAN, f32::INFINITY, 0.2, -0.2], 48_000, 2, "pcm".to_owned())
            .unwrap();
    let sys = unrestricted_system(None);
    let mut mixer = AudioMixer::new(48_000, sys).unwrap();
    mixer.add_track(&nan_buf, Some(1.0), Some(0.0)).unwrap();
    let rendered = mixer.render_frames(2).unwrap();
    assert!(
        rendered.iter().all(|s| s.is_finite()),
        "rendered contained non-finite samples: {rendered:?}"
    );
}

#[test]
fn headless_ui_renders_audio_waveform_and_updates_progress() {
    let mut app =
        nsh_testing::Headless::start(EngineConfig::new(nsh_testing::windowed_root::<WaveformTestApp>()))
            .expect("start headless NSH engine");
    app.wait_for("Waveform ready: 32 buckets (25%)").unwrap();
    app.press("Seek 75%").unwrap();
    app.wait_for("Waveform ready: 32 buckets (75%)").unwrap();
}

fn encode_wav_f32_ieee(samples: &[f32], sample_rate: u32, channels: u16) -> Vec<u8> {
    let data_len = u32::try_from(samples.len() * 4).expect("data len fits u32");
    let riff_size = data_len + 36;
    let block_align = channels * 4;
    let byte_rate = sample_rate * u32::from(block_align);

    let mut out = Vec::with_capacity((riff_size + 8) as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes());
    out.extend_from_slice(&3_u16.to_le_bytes()); // IEEE float
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&32_u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for &sample in samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

fn mpeg1_layer3_mono_frame(payload_fill: u8) -> Vec<u8> {
    // MPEG1, Layer III, no CRC, 128 kbps, 44.1 kHz, no padding, Mono => 417 bytes/frame.
    let mut frame = vec![payload_fill; 417];
    frame[0] = 0xFF;
    frame[1] = 0xFB;
    frame[2] = 0x90;
    frame[3] = 0xC4;
    frame
}

#[test]
fn waveform_large_frame_count_does_not_overflow_bucket_bounds() {
    let total_frames = 4_194_304usize;
    let mut samples = vec![0.0_f32; total_frames];
    samples[total_frames - 1] = 1.0;

    let buf = AudioBuffer::from_pcm_f32(samples, 48_000, 1, "pcm_f32".to_owned()).unwrap();
    let peaks = buf.waveform(1024).unwrap();
    assert_eq!(peaks.buckets.len(), 1024);
    assert_eq!(peaks.rms.len(), 1024);
    assert_eq!(peaks.peak, 1.0);
    assert_eq!(peaks.buckets[1023], 1.0);
    assert!(peaks.buckets[..1023].iter().all(|&b| b == 0.0));
}

#[cfg(target_pointer_width = "32")]
#[test]
fn mixer_render_frames_rejects_32bit_overflow_without_advancing_cursor() {
    let mut empty = MixerState::new(48_000).unwrap();
    assert!(matches!(empty.render_frames(2_147_483_648), Err(AudioError::InvalidInput(_))));

    let mut mixer = MixerState::new(48_000).unwrap();
    mixer.add_track(&[0.5], 48_000, 1, 1.0, -1.0).unwrap();
    assert!(matches!(mixer.render_frames(2_147_483_648), Err(AudioError::InvalidInput(_))));

    let rendered = mixer.render_frames(1).unwrap();
    assert_eq!(rendered.len(), 2);
    assert!((rendered[0] - 0.5).abs() < 1e-6);
}

#[test]
fn ieee_float_wav_decoding_sanitizes_non_finite_samples() {
    let mut raw = vec![0.25_f32; 2048];
    raw[0] = f32::NAN;
    raw[1] = f32::INFINITY;
    raw[2] = f32::NEG_INFINITY;
    raw[3] = 0.25;
    raw[4] = 1.25;
    raw[5] = -1.25;
    raw[6] = f32::MAX;
    raw[7] = -f32::MAX;
    raw[8] = -0.25;
    raw[9] = 0.25;
    let wav = encode_wav_f32_ieee(&raw, 48_000, 2);

    let dir = tempdir().unwrap();
    let path = dir.path().join("float_non_finite.wav");
    std::fs::write(&path, &wav).unwrap();
    let mut caps = Capabilities::default();
    caps.audio = true;
    caps.fs.read.push(dir.path().to_string_lossy().into_owned());
    let sys = System::new(
        Arc::new(Access {
            declared: caps,
            granted: None,
        }),
        Some(dir.path().to_path_buf()),
        TrustedPaths::default(),
        Quotas::default(),
    );

    let from_bytes = AudioEngine::decode_bytes(wav, Some("wav".to_owned()), sys.clone()).unwrap();
    let from_file = AudioEngine::decode_file(path.to_string_lossy().into_owned(), sys).unwrap();

    for buf in [from_bytes, from_file] {
        let pcm = buf.samples_f32();
        assert_eq!(pcm.len(), 2048);
        assert!(pcm.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
        assert_eq!(pcm[0], 0.0);
        assert_eq!(pcm[1], 0.0);
        assert_eq!(pcm[2], 0.0);
        assert!((pcm[3] - 0.25).abs() < 1e-6);
        assert_eq!(pcm[4], 1.0);
        assert_eq!(pcm[5], -1.0);
        assert_eq!(pcm[6], 1.0);
        assert_eq!(pcm[7], -1.0);
        assert!((pcm[8] + 0.25).abs() < 1e-6);
        assert!((pcm[9] - 0.25).abs() < 1e-6);

        let wf = buf.waveform(16).unwrap();
        assert!(wf.peak.is_finite());
        assert!((wf.peak - 1.0).abs() < 1e-6);
        assert!(wf.buckets.iter().all(|v| v.is_finite()));
        assert!(wf.rms.iter().all(|v| v.is_finite()));

        let spec = buf.spectrum_at(0, 1024).unwrap();
        assert!(spec.dominant_hz.is_finite());
        assert!(spec.magnitudes_db.iter().all(|v| v.is_finite()));
    }

    // Extreme finite PCM via AudioBuffer::from_pcm_f32 and direct DSP functions stays finite.
    let extreme_buf =
        AudioBuffer::from_pcm_f32(vec![f32::MAX; 2048], 48_000, 2, "pcm_f32".to_owned()).unwrap();
    assert!(extreme_buf.samples_f32().iter().all(|&s| s == 1.0));
    let extreme_wf = extreme_buf.waveform(1).unwrap();
    assert!(extreme_wf.rms[0].is_finite());
    let extreme_spec = extreme_buf.spectrum_at(0, 1024).unwrap();
    assert!(extreme_spec.magnitudes_db.iter().all(|v| v.is_finite()));

    let raw_extreme = vec![f32::MAX; 2048];
    let direct_wf = compute_waveform(&raw_extreme, 2, 1).unwrap();
    assert!(direct_wf.peak.is_finite() && direct_wf.rms[0].is_finite());
    let direct_spec = compute_spectrum(&raw_extreme, 48_000, 2, 0, 1024).unwrap();
    assert!(direct_spec.dominant_hz.is_finite());
    assert!(direct_spec.magnitudes_db.iter().all(|v| v.is_finite()));
}

#[test]
fn mp3_all_corrupt_packets_fail_while_partial_corruption_recovers() {
    let sys = unrestricted_system(None);

    let mut all_corrupt = Vec::new();
    for _ in 0..3 {
        all_corrupt.extend_from_slice(&mpeg1_layer3_mono_frame(0xFF));
    }
    let err = AudioEngine::decode_bytes(all_corrupt.clone(), Some("mp3".to_owned()), sys.clone())
        .err()
        .expect("all-corrupt MP3 must fail");
    assert_eq!(err.code(), Some("EIO"));
    assert!(matches!(
        decode_audio_bytes(all_corrupt, Some("mp3")),
        Err(AudioError::Processing(_))
    ));

    let mut recoverable = Vec::new();
    recoverable.extend_from_slice(&mpeg1_layer3_mono_frame(0xFF));
    recoverable.extend_from_slice(&mpeg1_layer3_mono_frame(0x00));
    recoverable.extend_from_slice(&mpeg1_layer3_mono_frame(0x00));
    let decoded = AudioEngine::decode_bytes(recoverable, Some("mp3".to_owned()), sys)
        .expect("recoverable MP3 must succeed");
    assert!(decoded.info().frame_count > 0);
    assert!(decoded.samples_f32().iter().all(|s| s.is_finite()));
}

#[test]
fn resample_interleaved_checks_channel_alignment_and_extreme_downsampling_flush() {
    // Channel alignment check applies to both same-rate and cross-rate calls.
    for (src_rate, dst_rate) in [(48_000_u32, 48_000_u32), (48_000_u32, 24_000_u32)] {
        assert!(resample_interleaved(&[], src_rate, dst_rate, 2).is_ok());
        assert!(resample_interleaved(&[0.1, 0.2], src_rate, dst_rate, 2).is_ok());
        assert!(matches!(
            resample_interleaved(&[0.1, 0.2, 0.3], src_rate, dst_rate, 2),
            Err(AudioError::InvalidInput(_))
        ));
        assert!(resample_interleaved(&[0.1, 0.2, 0.3, 0.4], src_rate, dst_rate, 2).is_ok());
    }

    // 192 kHz -> 1.5 kHz (ratio 1/128): 63 -> 0 frames, 64 -> 1 frame (non-silent), 65 -> 1 frame.
    for (in_frames, expected_frames) in [(63usize, 0usize), (64, 1), (65, 1)] {
        let samples = vec![0.5_f32; in_frames];
        let out = resample_interleaved(&samples, 192_000, 1_500, 1).unwrap();
        assert_eq!(out.len(), expected_frames, "in_frames={in_frames}");
        assert!(out.iter().all(|s| s.is_finite()));
        if expected_frames > 0 {
            assert!(out[0] > 0.0, "expected non-zero energy for 1/128, got {}", out[0]);
        }

        let buf = AudioBuffer::from_pcm_f32(samples, 192_000, 1, "pcm_f32".to_owned()).unwrap();
        let resampled = buf.resample(1_500).unwrap();
        assert_eq!(resampled.info().sample_rate, 1_500);
        assert_eq!(resampled.info().channels, 1);
        assert_eq!(resampled.info().frame_count, expected_frames as u64);
    }

    // Exact half-frame rounding (44.1 kHz -> 450 Hz): 48 -> 0, 49 -> 1 (49 * 450 / 44100 == 0.5), 50 -> 1.
    for (in_frames, expected_frames) in [(48usize, 0usize), (49, 1), (50, 1)] {
        let samples = vec![0.5_f32; in_frames];
        let out = resample_interleaved(&samples, 44_100, 450, 1).unwrap();
        assert_eq!(out.len(), expected_frames, "44.1k->450 in_frames={in_frames}");
        if expected_frames > 0 {
            assert!(out[0] > 0.0, "expected non-zero sample for 44.1k->450, got {}", out[0]);
        }

        let buf = AudioBuffer::from_pcm_f32(samples, 44_100, 1, "pcm_f32".to_owned()).unwrap();
        let resampled = buf.resample(450).unwrap();
        assert_eq!(resampled.info().frame_count, expected_frames as u64);
    }

    // Extreme downsampling (192 kHz -> 750 Hz, ratio 1/256): staged sinc preserves non-zero energy.
    let down_256 = resample_interleaved(&vec![0.5_f32; 128], 192_000, 750, 1).unwrap();
    assert_eq!(down_256.len(), 1);
    assert!(
        down_256[0].is_finite() && down_256[0] > 0.0,
        "1/256 downsampling must preserve non-zero signal, got {:?}",
        down_256
    );
    let silent_256 = resample_interleaved(&vec![0.0_f32; 128], 192_000, 750, 1).unwrap();
    assert_eq!(silent_256, vec![0.0]);
}

#[test]
fn fft_spectrum_dbfs_calibration_for_dc_nyquist_and_sine_bin() {
    let n = 1024usize;
    let sample_rate = 48_000_u32;

    let dc = vec![1.0_f32; n];
    let dc_spec = compute_spectrum(&dc, sample_rate, 1, 0, n as u32).unwrap();
    assert!(
        dc_spec.magnitudes_db[0].abs() < 0.05,
        "DC bin should be ~0 dBFS, got {}",
        dc_spec.magnitudes_db[0]
    );

    let nyquist: Vec<f32> = (0..n).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
    let nyq_spec = compute_spectrum(&nyquist, sample_rate, 1, 0, n as u32).unwrap();
    let nyq_db = nyq_spec.magnitudes_db[n / 2];
    assert!(nyq_db.abs() < 0.05, "Nyquist bin should be ~0 dBFS, got {nyq_db}");
    assert!(
        (nyq_spec.dominant_hz - 24_000.0).abs() < 1e-3,
        "Nyquist dominant_hz should be 24000.0 Hz, got {}",
        nyq_spec.dominant_hz
    );

    let k = 32usize;
    let sine: Vec<f32> = (0..n)
        .map(|i| (2.0 * PI * (k as f32) * (i as f32) / (n as f32)).sin())
        .collect();
    let sine_spec = compute_spectrum(&sine, sample_rate, 1, 0, n as u32).unwrap();
    let sine_db = sine_spec.magnitudes_db[k];
    assert!(sine_db.abs() < 0.05, "Sine bin {k} should be ~0 dBFS, got {sine_db}");
    let expected_hz = (k as f32) * (sample_rate as f32) / (n as f32);
    assert!((sine_spec.dominant_hz - expected_hz).abs() < 1e-3);
}

#[test]
fn mixer_rejects_multichannel_tracks_above_stereo() {
    let sys = unrestricted_system(None);
    let mut mixer = AudioMixer::new(48_000, sys).unwrap();

    let ch3 = AudioBuffer::from_pcm_f32(vec![0.0, 0.0, 1.0], 48_000, 3, "pcm_f32".to_owned()).unwrap();
    let err3 = mixer.add_track(&ch3, Some(1.0), Some(0.0)).unwrap_err();
    assert_eq!(err3.code(), Some("EINVAL"));
    assert_eq!(mixer.track_count(), 0);

    let ch6 = AudioBuffer::from_pcm_f32(vec![0.0; 6], 48_000, 6, "pcm_f32".to_owned()).unwrap();
    let err6 = mixer.add_track(&ch6, Some(1.0), Some(0.0)).unwrap_err();
    assert_eq!(err6.code(), Some("EINVAL"));
    assert_eq!(mixer.track_count(), 0);

    let mono = AudioBuffer::from_pcm_f32(vec![0.5], 48_000, 1, "pcm_f32".to_owned()).unwrap();
    let stereo = AudioBuffer::from_pcm_f32(vec![0.2, 0.3], 48_000, 2, "pcm_f32".to_owned()).unwrap();
    mixer.add_track(&mono, Some(1.0), Some(-1.0)).unwrap();
    mixer.add_track(&stereo, Some(1.0), Some(1.0)).unwrap();
    assert_eq!(mixer.track_count(), 2);

    let rendered = mixer.render_frames(1).unwrap();
    assert!((rendered[0] - 0.5).abs() < 1e-5, "left={}", rendered[0]);
    assert!((rendered[1] - 0.3).abs() < 1e-5, "right={}", rendered[1]);
}

#[test]
fn encode_wav_pcm16_checks_header_arithmetic_overflow() {
    assert!(matches!(
        encode_wav_pcm16(&[0.0], 2_147_483_648, 1),
        Err(AudioError::InvalidInput(_))
    ));
    let wide_frame = vec![0.0_f32; 32_768];
    assert!(matches!(
        encode_wav_pcm16(&wide_frame, 48_000, 32_768),
        Err(AudioError::InvalidInput(_))
    ));

    let valid = encode_wav_pcm16(&[0.0, 0.0, 0.5, -0.5], 48_000, 2).unwrap();
    let byte_rate = u32::from_le_bytes(valid[28..32].try_into().unwrap());
    let block_align = u16::from_le_bytes(valid[32..34].try_into().unwrap());
    assert_eq!(byte_rate, 192_000);
    assert_eq!(block_align, 4);
}

#[test]
fn mixer_f64_accumulation_clamps_extreme_finite_gains() {
    // Two positive full-scale tracks with f32::MAX gain panned hard left -> +1.0, not 0.0.
    let mut pos_mixer = MixerState::new(48_000).unwrap();
    pos_mixer.add_track(&[1.0], 48_000, 1, f32::MAX, -1.0).unwrap();
    pos_mixer.add_track(&[1.0], 48_000, 1, f32::MAX, -1.0).unwrap();
    let pos_out = pos_mixer.render_frames(1).unwrap();
    assert_eq!(pos_out, vec![1.0, 0.0]);

    // Two negative full-scale tracks with f32::MAX gain panned hard left -> -1.0.
    let mut neg_mixer = MixerState::new(48_000).unwrap();
    neg_mixer.add_track(&[-1.0], 48_000, 1, f32::MAX, -1.0).unwrap();
    neg_mixer.add_track(&[-1.0], 48_000, 1, f32::MAX, -1.0).unwrap();
    let neg_out = neg_mixer.render_frames(1).unwrap();
    assert_eq!(neg_out, vec![-1.0, 0.0]);

    // Opposite full-scale tracks with f32::MAX gain cancel cleanly to 0.0.
    let mut cancel_mixer = MixerState::new(48_000).unwrap();
    cancel_mixer.add_track(&[1.0], 48_000, 1, f32::MAX, -1.0).unwrap();
    cancel_mixer
        .add_track(&[-1.0], 48_000, 1, f32::MAX, -1.0)
        .unwrap();
    let cancel_out = cancel_mixer.render_frames(1).unwrap();
    assert_eq!(cancel_out, vec![0.0, 0.0]);

    // Hard-right pan with f32::MAX gain keeps left channel at exact 0.0.
    let mut right_mixer = MixerState::new(48_000).unwrap();
    right_mixer.add_track(&[1.0], 48_000, 1, f32::MAX, 1.0).unwrap();
    let right_out = right_mixer.render_frames(1).unwrap();
    assert_eq!(right_out, vec![0.0, 1.0]);
}

#[test]
fn streaming_wav_with_unknown_lengths_decodes_while_truncated_wav_fails() {
    let fixed_wav = stereo_sine_wav(48_000, 1500.0 / 48_000.0, 440.0, 880.0);
    // Build FFmpeg-style streaming WAV: RIFF size = 0xFFFFFFFF, LIST/INFO chunk, data size = 0xFFFFFFFF.
    let pcm_payload = &fixed_wav[44..];
    assert_eq!(pcm_payload.len(), 1500 * 4);
    let mut streaming = Vec::new();
    streaming.extend_from_slice(b"RIFF");
    streaming.extend_from_slice(&u32::MAX.to_le_bytes());
    streaming.extend_from_slice(b"WAVE");
    streaming.extend_from_slice(&fixed_wav[12..36]); // fmt chunk (24 bytes)
    streaming.extend_from_slice(b"LIST");
    let info_payload = b"INFOISFT\x08\x00\x00\x00Lavf61\x00\x00";
    streaming.extend_from_slice(&(info_payload.len() as u32).to_le_bytes());
    streaming.extend_from_slice(info_payload);
    streaming.extend_from_slice(b"data");
    streaming.extend_from_slice(&u32::MAX.to_le_bytes());
    streaming.extend_from_slice(pcm_payload);

    let dir = tempdir().unwrap();
    let stream_path = dir.path().join("pipe.wav");
    std::fs::write(&stream_path, &streaming).unwrap();
    let mut caps = Capabilities::default();
    caps.audio = true;
    caps.fs.read.push(dir.path().to_string_lossy().into_owned());
    let sys = System::new(
        Arc::new(Access {
            declared: caps,
            granted: None,
        }),
        Some(dir.path().to_path_buf()),
        TrustedPaths::default(),
        Quotas::default(),
    );

    let ref_buf = AudioEngine::decode_bytes(fixed_wav.clone(), Some("wav".to_owned()), sys.clone()).unwrap();
    let from_bytes =
        AudioEngine::decode_bytes(streaming.clone(), Some("wav".to_owned()), sys.clone()).unwrap();
    let from_file =
        AudioEngine::decode_file(stream_path.to_string_lossy().into_owned(), sys.clone()).unwrap();

    for buf in [from_bytes, from_file] {
        assert_eq!(buf.info().sample_rate, 48_000);
        assert_eq!(buf.info().channels, 2);
        assert_eq!(buf.info().frame_count, 1500);
        assert_eq!(buf.samples_f32(), ref_buf.samples_f32());
    }

    // Streaming WAV ending mid-frame must fail with EIO.
    let mut half_frame_streaming = streaming;
    half_frame_streaming.extend_from_slice(&[0x00, 0x01]);
    let half_err = AudioEngine::decode_bytes(half_frame_streaming, Some("wav".to_owned()), sys.clone())
        .err()
        .expect("incomplete streaming WAV frame must fail");
    assert_eq!(half_err.code(), Some("EIO"));

    // Fixed-length WAV truncated before declared data size must still fail with EIO.
    let truncated_fixed = fixed_wav[..fixed_wav.len() - 400].to_vec();
    let trunc_err = AudioEngine::decode_bytes(truncated_fixed, Some("wav".to_owned()), sys)
        .err()
        .expect("truncated fixed-length WAV must fail");
    assert_eq!(trunc_err.code(), Some("EIO"));
}

#[test]
fn wav_with_zero_sample_rate_is_rejected_with_eio() {
    let valid_wav = encode_wav_pcm16(&[0.25, -0.25, 0.5, -0.5], 48_000, 2).unwrap();
    let mut zero_rate_wav = valid_wav.clone();
    zero_rate_wav[24..32].fill(0); // sample_rate = 0, byte_rate = 0

    let dir = tempdir().unwrap();
    let bad_path = dir.path().join("zero_rate.wav");
    std::fs::write(&bad_path, &zero_rate_wav).unwrap();
    let mut caps = Capabilities::default();
    caps.audio = true;
    caps.fs.read.push(dir.path().to_string_lossy().into_owned());
    let sys = System::new(
        Arc::new(Access {
            declared: caps,
            granted: None,
        }),
        Some(dir.path().to_path_buf()),
        TrustedPaths::default(),
        Quotas::default(),
    );

    let bytes_err = AudioEngine::decode_bytes(zero_rate_wav, Some("wav".to_owned()), sys.clone())
        .err()
        .expect("zero sample_rate WAV bytes must fail");
    assert_eq!(bytes_err.code(), Some("EIO"));

    let file_err = AudioEngine::decode_file(bad_path.to_string_lossy().into_owned(), sys.clone())
        .err()
        .expect("zero sample_rate WAV file must fail");
    assert_eq!(file_err.code(), Some("EIO"));

    let ok_buf = AudioEngine::decode_bytes(valid_wav, Some("wav".to_owned()), sys).unwrap();
    assert_eq!(ok_buf.info().sample_rate, 48_000);
    assert_eq!(ok_buf.info().frame_count, 2);
}

struct RtlBitWriter {
    bytes: Vec<u8>,
    bit_pos: usize,
}

impl RtlBitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            bit_pos: 0,
        }
    }

    fn write_bits(&mut self, value: u32, count: usize) {
        for i in 0..count {
            let byte_idx = self.bit_pos / 8;
            let bit_idx = self.bit_pos % 8;
            if byte_idx == self.bytes.len() {
                self.bytes.push(0);
            }
            if ((value >> i) & 1) != 0 {
                self.bytes[byte_idx] |= 1 << bit_idx;
            }
            self.bit_pos += 1;
        }
    }

    fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

fn ogg_crc32(data: &[u8]) -> u32 {
    let mut crc = 0_u32;
    for &byte in data {
        crc ^= u32::from(byte) << 24;
        for _ in 0..8 {
            if (crc & 0x8000_0000) != 0 {
                crc = (crc << 1) ^ 0x04C1_1DB7;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

fn ogg_page(header_type: u8, granule_pos: u64, serial: u32, seq: u32, packets: &[&[u8]]) -> Vec<u8> {
    let mut lacing = Vec::new();
    let mut body = Vec::new();
    for pkt in packets {
        let mut remaining = pkt.len();
        while remaining >= 255 {
            lacing.push(255u8);
            remaining -= 255;
        }
        lacing.push(remaining as u8);
        body.extend_from_slice(pkt);
    }

    let mut page = Vec::with_capacity(27 + lacing.len() + body.len());
    page.extend_from_slice(b"OggS");
    page.push(0); // stream_structure_version
    page.push(header_type);
    page.extend_from_slice(&granule_pos.to_le_bytes());
    page.extend_from_slice(&serial.to_le_bytes());
    page.extend_from_slice(&seq.to_le_bytes());
    page.extend_from_slice(&0_u32.to_le_bytes()); // CRC placeholder
    page.push(lacing.len() as u8);
    page.extend_from_slice(&lacing);
    page.extend_from_slice(&body);

    let crc = ogg_crc32(&page);
    page[22..26].copy_from_slice(&crc.to_le_bytes());
    page
}

fn build_minimal_vorbis_ogg(audio_packets: &[&[u8]]) -> Vec<u8> {
    // Identification header (mono, 48 kHz, bs0=64, bs1=64).
    let mut ident = Vec::new();
    ident.push(1);
    ident.extend_from_slice(b"vorbis");
    ident.extend_from_slice(&0_u32.to_le_bytes());
    ident.push(1); // channels
    ident.extend_from_slice(&48_000_u32.to_le_bytes());
    ident.extend_from_slice(&0_u32.to_le_bytes());
    ident.extend_from_slice(&0_u32.to_le_bytes());
    ident.extend_from_slice(&0_u32.to_le_bytes());
    ident.push(0x66); // bs0 = 2^6 = 64, bs1 = 2^6 = 64
    ident.push(1); // framing

    // Comment header.
    let mut comment = Vec::new();
    comment.push(3);
    comment.extend_from_slice(b"vorbis");
    comment.extend_from_slice(&0_u32.to_le_bytes());
    comment.extend_from_slice(&0_u32.to_le_bytes());
    comment.push(1);

    // Setup header with 1 codebook, 1 Floor1, 1 Residue0, 1 Mapping0, and 3 identical modes (0, 1, 2).
    let mut bw = RtlBitWriter::new();
    // 1 codebook (count - 1 = 0)
    bw.write_bits(0, 8);
    bw.write_bits(0x56_4342, 24); // sync
    bw.write_bits(1, 16); // dimensions = 1
    bw.write_bits(2, 24); // entries = 2
    bw.write_bits(0, 1); // ordered = false
    bw.write_bits(0, 1); // sparse = false
    bw.write_bits(0, 5); // len[0] = 1
    bw.write_bits(0, 5); // len[1] = 1
    bw.write_bits(0, 4); // lookup_type = 0
    // 1 time domain transform
    bw.write_bits(0, 6);
    bw.write_bits(0, 16);
    // 1 floor (Floor1, 0 partitions)
    bw.write_bits(0, 6);
    bw.write_bits(1, 16);
    bw.write_bits(0, 5); // partitions = 0
    bw.write_bits(0, 2); // multiplier = 1
    bw.write_bits(0, 4); // rangebits = 0
    // 1 residue (type 0, 1 classification, no books)
    bw.write_bits(0, 6);
    bw.write_bits(0, 16);
    bw.write_bits(0, 24); // begin
    bw.write_bits(0, 24); // end
    bw.write_bits(0, 24); // partition_size - 1
    bw.write_bits(0, 6); // classifications - 1
    bw.write_bits(0, 8); // classbook = 0
    bw.write_bits(0, 3); // cascade low
    bw.write_bits(0, 1); // cascade high flag = false
    // 1 mapping (type 0)
    bw.write_bits(0, 6);
    bw.write_bits(0, 16);
    bw.write_bits(0, 1); // submaps flag = false (1 submap)
    bw.write_bits(0, 1); // coupling flag = false
    bw.write_bits(0, 2); // reserved
    bw.write_bits(0, 8); // unused
    bw.write_bits(0, 8); // floor = 0
    bw.write_bits(0, 8); // residue = 0
    // 3 modes (count - 1 = 2) so 2 mode bits exist and mode 3 is invalid
    bw.write_bits(2, 6);
    for _ in 0..3 {
        bw.write_bits(0, 1); // block_flag = 0
        bw.write_bits(0, 16); // window_type = 0
        bw.write_bits(0, 16); // transform_type = 0
        bw.write_bits(0, 8); // mapping = 0
    }
    bw.write_bits(1, 1); // framing flag

    let mut setup = Vec::new();
    setup.push(5);
    setup.extend_from_slice(b"vorbis");
    setup.extend_from_slice(&bw.into_bytes());

    let serial = 0x1234_5678;
    let mut ogg = Vec::new();
    ogg.extend_from_slice(&ogg_page(0x02, 0, serial, 0, &[&ident]));
    ogg.extend_from_slice(&ogg_page(0x00, 0, serial, 1, &[&comment, &setup]));
    ogg.extend_from_slice(&ogg_page(0x04, 128, serial, 2, audio_packets));
    ogg
}

#[test]
fn vorbis_zero_output_init_packet_does_not_mask_corrupt_subsequent_packets() {
    let dir = tempdir().unwrap();
    let sys = dir_scoped_system(dir.path());
    // Packet 0x00 = valid audio packet (mode 0, unused floor -> 0 output frames on init).
    // Packet 0x06 = audio packet with undefined mode 3 -> DecodeError.
    // Packet 0x01 = truncated non-audio header packet skipped by Ogg Vorbis mapping -> 0 PCM with granule=128.
    let init_ok = [0x00u8];
    let bad_mode = [0x06u8];
    let bad_header = [0x01u8];

    let all_bad_after_init = build_minimal_vorbis_ogg(&[&init_ok, &bad_mode]);
    let err = AudioEngine::decode_bytes(all_bad_after_init, Some("ogg".to_owned()), sys.clone())
        .err()
        .expect("Vorbis stream with 0 PCM and DecodeError must fail");
    assert_eq!(err.code(), Some("EIO"));

    let skipped_header_only = build_minimal_vorbis_ogg(&[&init_ok, &bad_header]);
    let bad_path = dir.path().join("corrupt_header_vorbis.ogg");
    std::fs::write(&bad_path, &skipped_header_only).unwrap();
    let bytes_err = AudioEngine::decode_bytes(skipped_header_only, Some("ogg".to_owned()), sys.clone())
        .err()
        .expect("Vorbis stream with granule>0 and 0 PCM must fail via bytes");
    assert_eq!(bytes_err.code(), Some("EIO"));
    let file_err = AudioEngine::decode_file(bad_path.to_string_lossy().into_owned(), sys.clone())
        .err()
        .expect("Vorbis stream with granule>0 and 0 PCM must fail via file");
    assert_eq!(file_err.code(), Some("EIO"));

    // Recovery contrast: a valid subsequent audio packet produces real PCM frames.
    let recoverable = build_minimal_vorbis_ogg(&[&init_ok, &bad_mode, &init_ok]);
    let decoded = AudioEngine::decode_bytes(recoverable, Some("ogg".to_owned()), sys.clone())
        .expect("Vorbis stream producing PCM after bad packet must recover");
    assert!(decoded.info().frame_count > 0);

    let recoverable_after_header = build_minimal_vorbis_ogg(&[&init_ok, &bad_header, &init_ok]);
    let decoded_after_header =
        AudioEngine::decode_bytes(recoverable_after_header, Some("ogg".to_owned()), sys.clone())
            .expect("Vorbis stream producing PCM after skipped header packet must recover");
    assert!(decoded_after_header.info().frame_count > 0);

    // Control: valid zero-length PCM WAV still succeeds with 0 frames.
    let empty_wav = encode_wav_pcm16(&[], 48_000, 2).unwrap();
    let decoded_empty = AudioEngine::decode_bytes(empty_wav, Some("wav".to_owned()), sys).unwrap();
    assert_eq!(decoded_empty.info().frame_count, 0);
}

#[test]
fn waveform_and_spectrum_reject_unaligned_samples_and_oversized_fft() {
    assert!(matches!(
        compute_waveform(&[0.0, 0.0, 1.0], 2, 1),
        Err(AudioError::InvalidInput(_))
    ));
    assert!(matches!(
        compute_spectrum(&[0.0, 0.0, 1.0], 48_000, 2, 0, 16),
        Err(AudioError::InvalidInput(_))
    ));

    // Aligned 2-sample and 4-sample stereo buffers succeed.
    let wf2 = compute_waveform(&[0.0, 0.5], 2, 1).unwrap();
    assert!((wf2.peak - 0.5).abs() < 1e-6);
    let wf4 = compute_waveform(&[0.0, 0.25, 0.5, 0.75], 2, 2).unwrap();
    assert!((wf4.peak - 0.75).abs() < 1e-6);
    assert!(compute_spectrum(&[0.0, 0.5], 48_000, 2, 0, 16).is_ok());
    assert!(compute_spectrum(&[0.0, 0.25, 0.5, 0.75], 48_000, 2, 0, 16).is_ok());

    // Empty waveform succeeds with zero buckets; empty spectrum rejects out-of-bounds offset.
    let empty_wf = compute_waveform(&[], 2, 4).unwrap();
    assert_eq!(empty_wf.buckets, vec![0.0; 4]);
    assert_eq!(empty_wf.rms, vec![0.0; 4]);
    assert_eq!(empty_wf.peak, 0.0);
    assert!(matches!(
        compute_spectrum(&[], 48_000, 2, 0, 16),
        Err(AudioError::InvalidInput(_))
    ));

    // Oversized FFT size is deterministically rejected with EINVAL / InvalidInput.
    let one_frame = AudioBuffer::from_pcm_f32(vec![0.5], 48_000, 1, "pcm_f32".to_owned()).unwrap();
    let fft_err = one_frame.spectrum_at(0, 268_435_456).unwrap_err();
    assert_eq!(fft_err.code(), Some("EINVAL"));
    assert!(matches!(
        compute_spectrum(&[0.5], 48_000, 1, 0, 268_435_456),
        Err(AudioError::InvalidInput(_))
    ));
}

#[cfg(target_pointer_width = "32")]
#[test]
fn thirty_two_bit_capacity_overflows_return_invalid_input() {
    assert!(matches!(
        resample_interleaved(&[0.5], 1, 8_388_608, 1),
        Err(AudioError::InvalidInput(_))
    ));

    let mut mixer = MixerState::new(8_388_608).unwrap();
    assert!(matches!(
        mixer.add_track(&[0.5], 1, 1, 1.0, 0.0),
        Err(AudioError::InvalidInput(_))
    ));
    assert_eq!(mixer.track_count(), 0);

    let empty = AudioBuffer::from_pcm_f32(vec![], 48_000, 1, "pcm_f32".to_owned()).unwrap();
    let one = AudioBuffer::from_pcm_f32(vec![0.5], 48_000, 1, "pcm_f32".to_owned()).unwrap();
    assert_eq!(empty.waveform(536_870_912).unwrap_err().code(), Some("EINVAL"));
    assert_eq!(one.waveform(536_870_912).unwrap_err().code(), Some("EINVAL"));
    assert_eq!(one.spectrum_at(0, 268_435_456).unwrap_err().code(), Some("EINVAL"));
}

fn mpeg1_layer3_mono_64kbps_frame(payload_fill: u8) -> Vec<u8> {
    // MPEG1, Layer III, no CRC, 64 kbps (bitrate index 5), 44.1 kHz, no padding, Mono => 208 bytes/frame.
    let mut frame = vec![payload_fill; 208];
    frame[0] = 0xFF;
    frame[1] = 0xFB;
    frame[2] = 0x50;
    frame[3] = 0xC4;
    frame
}

fn mpeg1_layer3_xing_frame(num_mpeg_frames: Option<u32>, lame_delay_padding: Option<(u32, u32)>) -> Vec<u8> {
    // MPEG1, Layer III, 128 kbps, 44.1 kHz, Mono: 4-byte header + 17-byte side_info -> Xing at offset 21.
    let mut frame = mpeg1_layer3_mono_frame(0x00);
    let offset = 21usize;
    frame[offset..offset + 4].copy_from_slice(b"Xing");
    let mut cursor = offset + 8;
    if let Some(frames) = num_mpeg_frames {
        frame[offset + 4..offset + 8].copy_from_slice(&1_u32.to_be_bytes()); // FRAMES_FLAG
        frame[cursor..cursor + 4].copy_from_slice(&frames.to_be_bytes());
        cursor += 4;
    } else {
        frame[offset + 4..offset + 8].copy_from_slice(&0_u32.to_be_bytes());
    }
    if let Some((raw_delay, raw_padding)) = lame_delay_padding {
        frame[cursor..cursor + 9].copy_from_slice(b"LAME3.100");
        let trim = ((raw_delay & 0xFFF) << 12) | (raw_padding & 0xFFF);
        frame[cursor + 21] = ((trim >> 16) & 0xFF) as u8;
        frame[cursor + 22] = ((trim >> 8) & 0xFF) as u8;
        frame[cursor + 23] = (trim & 0xFF) as u8;
        // Tag CRC bytes remain 0x0000, which Symphonia treats as no-CRC / valid.
    }
    frame
}

fn encode_wav_f64_ieee(samples: &[f64], sample_rate: u32, channels: u16) -> Vec<u8> {
    let data_len = u32::try_from(samples.len() * 8).expect("data len fits u32");
    let riff_size = data_len + 36;
    let block_align = channels * 8;
    let byte_rate = sample_rate * u32::from(block_align);

    let mut out = Vec::with_capacity((riff_size + 8) as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes());
    out.extend_from_slice(&3_u16.to_le_bytes()); // IEEE float
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&64_u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for &sample in samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

fn build_pcm24_mono_wav(pcm24_bytes: &[u8], streaming: bool, trailing_byte: Option<u8>) -> Vec<u8> {
    let sample_rate: u32 = 48_000;
    let channels: u16 = 1;
    let block_align: u16 = 3;
    let byte_rate: u32 = sample_rate * u32::from(block_align);
    let data_len = if streaming {
        u32::MAX
    } else {
        u32::try_from(pcm24_bytes.len()).unwrap()
    };
    let extra_pad = usize::from(trailing_byte.is_some());
    let riff_size = if streaming {
        u32::MAX
    } else {
        u32::try_from(36 + pcm24_bytes.len() + extra_pad).unwrap()
    };

    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&24_u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(pcm24_bytes);
    if let Some(pad) = trailing_byte {
        out.push(pad);
    }
    out
}

fn dir_scoped_system(dir: &std::path::Path) -> System {
    let mut caps = Capabilities::default();
    caps.audio = true;
    caps.fs.read.push(dir.to_string_lossy().into_owned());
    System::new(
        Arc::new(Access {
            declared: caps,
            granted: None,
        }),
        Some(dir.to_path_buf()),
        TrustedPaths::default(),
        Quotas::default(),
    )
}

#[test]
fn vbr_mp3_without_xing_preserves_all_frames_while_lame_gapless_trims() {
    let dir = tempdir().unwrap();
    let sys = dir_scoped_system(dir.path());

    // 17 frames @ 128 kbps (417 B) + 17 frames @ 64 kbps (208 B) = 34 MPEG frames = 39,168 PCM frames.
    let mut vbr = Vec::new();
    for _ in 0..17 {
        vbr.extend_from_slice(&mpeg1_layer3_mono_frame(0x00));
    }
    for _ in 0..17 {
        vbr.extend_from_slice(&mpeg1_layer3_mono_64kbps_frame(0x00));
    }
    let vbr_path = dir.path().join("vbr_no_xing.mp3");
    std::fs::write(&vbr_path, &vbr).unwrap();

    let from_bytes = AudioEngine::decode_bytes(vbr, Some("mp3".to_owned()), sys.clone()).unwrap();
    let from_file = AudioEngine::decode_file(vbr_path.to_string_lossy().into_owned(), sys.clone()).unwrap();
    assert_eq!(from_bytes.info().frame_count, 39_168);
    assert_eq!(from_file.info().frame_count, 39_168);

    // Xing + LAME tag with raw_delay=576 -> enc_delay=1105, raw_padding=1000 -> enc_padding=471.
    // 3 MPEG frames = 3456 samples; after gapless trim: 3456 - 1105 - 471 = 1880 frames.
    let mut lame_with_frames = Vec::new();
    lame_with_frames.extend_from_slice(&mpeg1_layer3_xing_frame(Some(3), Some((576, 1000))));
    for _ in 0..3 {
        lame_with_frames.extend_from_slice(&mpeg1_layer3_mono_frame(0x00));
    }
    let decoded_with_frames =
        AudioEngine::decode_bytes(lame_with_frames, Some("mp3".to_owned()), sys.clone()).unwrap();
    assert_eq!(decoded_with_frames.info().frame_count, 1880);

    // Equivalent Xing + LAME tag WITHOUT FRAMES_FLAG must also trim trailing LAME padding -> 1880 frames.
    let mut lame_without_frames = Vec::new();
    lame_without_frames.extend_from_slice(&mpeg1_layer3_xing_frame(None, Some((576, 1000))));
    for _ in 0..3 {
        lame_without_frames.extend_from_slice(&mpeg1_layer3_mono_frame(0x00));
    }
    let decoded_without_frames =
        AudioEngine::decode_bytes(lame_without_frames, Some("mp3".to_owned()), sys.clone()).unwrap();
    assert_eq!(decoded_without_frames.info().frame_count, 1880);

    // When the 3rd packet fails with DecodeError (trailing padding sits inside the corrupt tail),
    // both WITH and WITHOUT FRAMES_FLAG must keep all 2*1152 - 1105 = 1199 valid PCM frames.
    for frames_flag in [Some(3), None] {
        let mut partial_lame = Vec::new();
        partial_lame.extend_from_slice(&mpeg1_layer3_xing_frame(frames_flag, Some((576, 1000))));
        partial_lame.extend_from_slice(&mpeg1_layer3_mono_frame(0x00));
        partial_lame.extend_from_slice(&mpeg1_layer3_mono_frame(0x00));
        partial_lame.extend_from_slice(&mpeg1_layer3_mono_frame(0xFF));
        let partial_decoded =
            AudioEngine::decode_bytes(partial_lame, Some("mp3".to_owned()), sys.clone()).unwrap();
        assert_eq!(
            partial_decoded.info().frame_count,
            1199,
            "frames_flag={frames_flag:?} must preserve 1199 valid frames when trailing packet is corrupt"
        );
    }

    // 4-packet LAME stream with raw_delay=576 (enc_delay=1105), raw_padding=2000 (enc_padding=1471):
    // [ok, ok, corrupt, ok] -> padding spans packet 3 (1152) + 319 frames of corrupt packet 2 -> 1199 frames.
    // [ok, ok, corrupt, corrupt] -> 1199 frames; [ok, ok, ok, ok] -> 4*1152 - 1105 - 1471 = 2032 frames.
    for (pattern, expected_frames) in [
        ([0x00u8, 0x00, 0xFF, 0x00], 1199_u64),
        ([0x00u8, 0x00, 0xFF, 0xFF], 1199_u64),
        ([0x00u8, 0x00, 0x00, 0x00], 2032_u64),
    ] {
        for frames_flag in [Some(4), None] {
            let mut mp3 = mpeg1_layer3_xing_frame(frames_flag, Some((576, 2000)));
            for fill in pattern {
                mp3.extend_from_slice(&mpeg1_layer3_mono_frame(fill));
            }
            let decoded = AudioEngine::decode_bytes(mp3, Some("mp3".to_owned()), sys.clone()).unwrap();
            assert_eq!(
                decoded.info().frame_count,
                expected_frames,
                "pattern={pattern:?}, frames_flag={frames_flag:?}"
            );
        }
    }

    // 3-packet LAME stream [corrupt, corrupt, ok] where enc_padding=1152 (raw_padding=1681) trims the
    // entire 3rd packet -> 0 valid frames left -> must return EIO via both bytes and file for Some(3) & None.
    for (idx, frames_flag) in [Some(3), None].into_iter().enumerate() {
        let mut all_trimmed = mpeg1_layer3_xing_frame(frames_flag, Some((576, 1681)));
        all_trimmed.extend_from_slice(&mpeg1_layer3_mono_frame(0xFF));
        all_trimmed.extend_from_slice(&mpeg1_layer3_mono_frame(0xFF));
        all_trimmed.extend_from_slice(&mpeg1_layer3_mono_frame(0x00));
        let path = dir.path().join(format!("lame_all_trimmed_{idx}.mp3"));
        std::fs::write(&path, &all_trimmed).unwrap();

        let bytes_err = AudioEngine::decode_bytes(all_trimmed, Some("mp3".to_owned()), sys.clone())
            .err()
            .unwrap_or_else(|| {
                panic!("expected EIO when only padding survives (frames_flag={frames_flag:?})")
            });
        assert_eq!(bytes_err.code(), Some("EIO"));
        let file_err = AudioEngine::decode_file(path.to_string_lossy().into_owned(), sys.clone())
            .err()
            .unwrap_or_else(|| {
                panic!("expected file EIO when only padding survives (frames_flag={frames_flag:?})")
            });
        assert_eq!(file_err.code(), Some("EIO"));
    }

    // Recovery contrast: [corrupt, ok, ok] with raw_padding=1681 retains 1152 valid frames from packet 2.
    let mut recovered_mid = mpeg1_layer3_xing_frame(None, Some((576, 1681)));
    recovered_mid.extend_from_slice(&mpeg1_layer3_mono_frame(0xFF));
    recovered_mid.extend_from_slice(&mpeg1_layer3_mono_frame(0x00));
    recovered_mid.extend_from_slice(&mpeg1_layer3_mono_frame(0x00));
    let mid_decoded = AudioEngine::decode_bytes(recovered_mid, Some("mp3".to_owned()), sys.clone()).unwrap();
    assert_eq!(mid_decoded.info().frame_count, 1152);

    // Truncated trailing 3rd frame (missing last byte) with raw_delay=576 (enc_delay=1105),
    // raw_padding=1681 (enc_padding=1152): both Some(3) and None must preserve 1199 valid frames
    // (never subtracting 1152 padding from the first 2 complete frames down to 47), matching
    // complete and corrupt 3rd-frame streams via both bytes and file entry points.
    let mut trunc_frame3 = mpeg1_layer3_mono_frame(0x00);
    trunc_frame3.pop();
    for (f_idx, frames_flag) in [Some(3), None].into_iter().enumerate() {
        for (case_name, tail_bytes) in [
            ("complete", mpeg1_layer3_mono_frame(0x00)),
            ("corrupt", mpeg1_layer3_mono_frame(0xFF)),
            ("truncated_1byte", trunc_frame3.clone()),
        ] {
            let mut mp3 = mpeg1_layer3_xing_frame(frames_flag, Some((576, 1681)));
            mp3.extend_from_slice(&mpeg1_layer3_mono_frame(0x00));
            mp3.extend_from_slice(&mpeg1_layer3_mono_frame(0x00));
            mp3.extend_from_slice(&tail_bytes);

            let path = dir.path().join(format!("lame_tail_{f_idx}_{case_name}.mp3"));
            std::fs::write(&path, &mp3).unwrap();

            let dec_bytes = AudioEngine::decode_bytes(mp3, Some("mp3".to_owned()), sys.clone())
                .unwrap_or_else(|e| panic!("bytes failed for {frames_flag:?}/{case_name}: {e:?}"));
            let dec_file = AudioEngine::decode_file(path.to_string_lossy().into_owned(), sys.clone())
                .unwrap_or_else(|e| panic!("file failed for {frames_flag:?}/{case_name}: {e:?}"));
            assert_eq!(
                dec_bytes.info().frame_count,
                1199,
                "bytes mismatch for {frames_flag:?}/{case_name}"
            );
            assert_eq!(
                dec_file.info().frame_count,
                1199,
                "file mismatch for {frames_flag:?}/{case_name}"
            );
        }
    }

    // Ambiguous 2-byte truncated header tail without FRAMES_FLAG must fail with EIO rather than
    // silently mis-trimming the previous 1199 valid frames down to 47.
    let mut ambiguous_tail = mpeg1_layer3_xing_frame(None, Some((576, 1681)));
    ambiguous_tail.extend_from_slice(&mpeg1_layer3_mono_frame(0x00));
    ambiguous_tail.extend_from_slice(&mpeg1_layer3_mono_frame(0x00));
    ambiguous_tail.extend_from_slice(&[0xFF, 0xFB]);
    assert_eq!(
        AudioEngine::decode_bytes(ambiguous_tail, Some("mp3".to_owned()), sys)
            .err()
            .expect("ambiguous truncated header tail must fail with EIO")
            .code(),
        Some("EIO")
    );
}

#[test]
fn fixed_length_wav_subframe_truncation_returns_eio() {
    let dir = tempdir().unwrap();
    let sys = dir_scoped_system(dir.path());
    let valid_wav = encode_wav_pcm16(&[0.25, -0.25, 0.5, -0.5], 48_000, 2).unwrap();

    for drop_bytes in [1usize, 2, 3, 4] {
        let truncated = valid_wav[..valid_wav.len() - drop_bytes].to_vec();
        let trunc_path = dir.path().join(format!("trunc_{drop_bytes}.wav"));
        std::fs::write(&trunc_path, &truncated).unwrap();

        let bytes_err = AudioEngine::decode_bytes(truncated, Some("wav".to_owned()), sys.clone())
            .err()
            .unwrap_or_else(|| panic!("expected EIO when dropping {drop_bytes} byte(s)"));
        assert_eq!(bytes_err.code(), Some("EIO"));

        let file_err = AudioEngine::decode_file(trunc_path.to_string_lossy().into_owned(), sys.clone())
            .err()
            .unwrap_or_else(|| panic!("expected file EIO when dropping {drop_bytes} byte(s)"));
        assert_eq!(file_err.code(), Some("EIO"));
    }

    // Original WAV and WAV with valid trailing LIST/INFO metadata chunk both succeed.
    let ok_orig = AudioEngine::decode_bytes(valid_wav.clone(), Some("wav".to_owned()), sys.clone()).unwrap();
    assert_eq!(ok_orig.info().frame_count, 2);

    let mut with_trailing = valid_wav.clone();
    let info_chunk = b"LIST\x14\x00\x00\x00INFOISFT\x08\x00\x00\x00nsh\x00\x00\x00\x00\x00";
    with_trailing.extend_from_slice(info_chunk);
    let new_riff_size = u32::try_from(with_trailing.len() - 8).unwrap();
    with_trailing[4..8].copy_from_slice(&new_riff_size.to_le_bytes());
    let ok_trailing = AudioEngine::decode_bytes(with_trailing, Some("wav".to_owned()), sys.clone()).unwrap();
    assert_eq!(ok_trailing.info().frame_count, 2);
    assert_eq!(ok_trailing.samples_f32(), ok_orig.samples_f32());

    // Prefixed WAVs (none, single 0x00 byte, empty ID3v2, ID3v2 + 0x00) enforce identical alignment:
    // 4B (1 frame) and 8B (2 frames) succeed; 6B (1.5 frames with consistent RIFF/data lengths) -> EIO.
    let id3 = b"ID3\x04\x00\x00\x00\x00\x00\x00";
    let mut id3_plus_zero = id3.to_vec();
    id3_plus_zero.push(0x00);
    let prefixes: [&[u8]; 4] = [&[], &[0x00], id3, &id3_plus_zero];

    for (p_idx, prefix) in prefixes.into_iter().enumerate() {
        for data_bytes in [4usize, 6, 8] {
            let mut wav = prefix.to_vec();
            let riff_start = wav.len();
            wav.extend_from_slice(&valid_wav[..44 + data_bytes]);
            let riff_size = u32::try_from(36 + data_bytes).unwrap();
            let data_len = u32::try_from(data_bytes).unwrap();
            wav[riff_start + 4..riff_start + 8].copy_from_slice(&riff_size.to_le_bytes());
            wav[riff_start + 40..riff_start + 44].copy_from_slice(&data_len.to_le_bytes());

            let res = AudioEngine::decode_bytes(wav, Some("wav".to_owned()), sys.clone());
            if data_bytes == 6 {
                let err = res
                    .err()
                    .unwrap_or_else(|| panic!("6-byte stereo WAV must fail for prefix index {p_idx}"));
                assert_eq!(err.code(), Some("EIO"));
            } else {
                let decoded = res.unwrap_or_else(|e| {
                    panic!("{data_bytes}-byte stereo WAV failed for prefix index {p_idx}: {e:?}")
                });
                assert_eq!(decoded.info().frame_count, (data_bytes / 4) as u64);
            }
        }
    }

    // Isolated MPEG frame-header prefix (FF FB 90 C4) followed by 400/402/404-byte zero stereo PCM16
    // WAV must NOT skip WAV validation: 400B -> 100 frames, 402B -> EIO, 404B -> 101 frames (bytes & file).
    let mpeg_hdr_prefix: [u8; 4] = [0xFF, 0xFB, 0x90, 0xC4];
    for data_bytes in [400usize, 402, 404] {
        let mut wav = mpeg_hdr_prefix.to_vec();
        let riff_start = wav.len();
        wav.extend_from_slice(&valid_wav[..44]);
        wav.resize(riff_start + 44 + data_bytes, 0x00);
        let riff_size = u32::try_from(36 + data_bytes).unwrap();
        let data_len = u32::try_from(data_bytes).unwrap();
        wav[riff_start + 4..riff_start + 8].copy_from_slice(&riff_size.to_le_bytes());
        wav[riff_start + 40..riff_start + 44].copy_from_slice(&data_len.to_le_bytes());

        let wav_path = dir.path().join(format!("mpeg_prefix_{data_bytes}.wav"));
        std::fs::write(&wav_path, &wav).unwrap();

        let bytes_res = AudioEngine::decode_bytes(wav, Some("wav".to_owned()), sys.clone());
        let file_res = AudioEngine::decode_file(wav_path.to_string_lossy().into_owned(), sys.clone());
        if data_bytes == 402 {
            assert_eq!(
                bytes_res
                    .err()
                    .expect("402B stereo WAV with MPEG prefix must fail via bytes")
                    .code(),
                Some("EIO")
            );
            assert_eq!(
                file_res
                    .err()
                    .expect("402B stereo WAV with MPEG prefix must fail via file")
                    .code(),
                Some("EIO")
            );
        } else {
            let expected_frames = (data_bytes / 4) as u64;
            assert_eq!(bytes_res.unwrap().info().frame_count, expected_frames);
            assert_eq!(file_res.unwrap().info().frame_count, expected_frames);
        }
    }

    // Control: 0x00-prefixed valid MP3 still probes and decodes cleanly.
    let mut prefixed_mp3 = vec![0x00u8];
    prefixed_mp3.extend_from_slice(&mpeg1_layer3_mono_frame(0x00));
    prefixed_mp3.extend_from_slice(&mpeg1_layer3_mono_frame(0x00));
    let mp3_ok = AudioEngine::decode_bytes(prefixed_mp3, Some("mp3".to_owned()), sys).unwrap();
    assert_eq!(mp3_ok.info().frame_count, 2 * 1152);
}

#[test]
fn single_frame_mp3_decodes_cleanly_while_truncated_and_xing_only_fail() {
    let dir = tempdir().unwrap();
    let sys = dir_scoped_system(dir.path());
    let single_frame = mpeg1_layer3_mono_frame(0x00);
    assert_eq!(single_frame.len(), 417);

    // Complete single-frame MP3 decodes cleanly via both bytes and file entry points.
    let single_path = dir.path().join("single_frame.mp3");
    std::fs::write(&single_path, &single_frame).unwrap();

    for decoded in [
        AudioEngine::decode_bytes(single_frame.clone(), Some("mp3".to_owned()), sys.clone()).unwrap(),
        AudioEngine::decode_bytes(single_frame.clone(), None, sys.clone()).unwrap(),
        AudioEngine::decode_file(single_path.to_string_lossy().into_owned(), sys.clone()).unwrap(),
    ] {
        assert_eq!(decoded.info().frame_count, 1152);
        assert_eq!(decoded.info().sample_rate, 44_100);
        assert_eq!(decoded.info().channels, 1);
    }

    // Deleting the final byte of the single frame must return EIO.
    let truncated = single_frame[..single_frame.len() - 1].to_vec();
    let trunc_path = dir.path().join("truncated_single_frame.mp3");
    std::fs::write(&trunc_path, &truncated).unwrap();
    assert_eq!(
        AudioEngine::decode_bytes(truncated, Some("mp3".to_owned()), sys.clone())
            .err()
            .expect("truncated single MP3 frame must fail")
            .code(),
        Some("EIO")
    );
    assert_eq!(
        AudioEngine::decode_file(trunc_path.to_string_lossy().into_owned(), sys.clone())
            .err()
            .expect("truncated single MP3 frame file must fail")
            .code(),
        Some("EIO")
    );

    // Single Xing-only metadata frame (no audio packets) must still return EIO.
    let xing_only = mpeg1_layer3_xing_frame(Some(1), Some((576, 1152)));
    assert_eq!(
        AudioEngine::decode_bytes(xing_only, Some("mp3".to_owned()), sys.clone())
            .err()
            .expect("Xing-only single MP3 frame must fail")
            .code(),
        Some("EIO")
    );

    // Two complete frames decode to 2,304 frames.
    let mut two_frames = single_frame.clone();
    two_frames.extend_from_slice(&single_frame);
    let decoded_two = AudioEngine::decode_bytes(two_frames, Some("mp3".to_owned()), sys.clone()).unwrap();
    assert_eq!(decoded_two.info().frame_count, 2304);
    assert_eq!(decoded_two.info().sample_rate, 44_100);
    assert_eq!(decoded_two.info().channels, 1);

    // Single complete frame with valid trailing ID3v2.4 footer tag (ID3 header + TIT2 frame + 3DI footer)
    // and valid trailing ID3v1 tag both decode to 1,152 frames via bytes & file entry points.
    let mut tit2_frame = Vec::new();
    tit2_frame.extend_from_slice(b"TIT2");
    tit2_frame.extend_from_slice(&[0x00, 0x00, 0x00, 0x05]); // syncsafe frame size = 5
    tit2_frame.extend_from_slice(&[0x00, 0x00]); // frame flags
    tit2_frame.push(0x03); // UTF-8 encoding
    tit2_frame.extend_from_slice(b"clip");
    let tag_len = tit2_frame.len();
    let syncsafe_size = [
        ((tag_len >> 21) & 0x7F) as u8,
        ((tag_len >> 14) & 0x7F) as u8,
        ((tag_len >> 7) & 0x7F) as u8,
        (tag_len & 0x7F) as u8,
    ];
    let mut id3v24_trailer = Vec::new();
    id3v24_trailer.extend_from_slice(b"ID3");
    id3v24_trailer.extend_from_slice(&[0x04, 0x00, 0x10]); // v2.4.0 + footer flag
    id3v24_trailer.extend_from_slice(&syncsafe_size);
    id3v24_trailer.extend_from_slice(&tit2_frame);
    id3v24_trailer.extend_from_slice(b"3DI");
    id3v24_trailer.extend_from_slice(&[0x04, 0x00, 0x10]);
    id3v24_trailer.extend_from_slice(&syncsafe_size);

    let mut id3v1_trailer = vec![0u8; 128];
    id3v1_trailer[0..3].copy_from_slice(b"TAG");
    id3v1_trailer[3..7].copy_from_slice(b"clip");

    for (label, trailer) in [("id3v24", &id3v24_trailer), ("id3v1", &id3v1_trailer)] {
        let mut with_tag = single_frame.clone();
        with_tag.extend_from_slice(trailer);
        let path = dir.path().join(format!("single_frame_{label}.mp3"));
        std::fs::write(&path, &with_tag).unwrap();

        let dec_bytes = AudioEngine::decode_bytes(with_tag, Some("mp3".to_owned()), sys.clone())
            .unwrap_or_else(|e| panic!("single frame with {label} failed via bytes: {e:?}"));
        let dec_file = AudioEngine::decode_file(path.to_string_lossy().into_owned(), sys.clone())
            .unwrap_or_else(|e| panic!("single frame with {label} failed via file: {e:?}"));
        assert_eq!(dec_bytes.info().frame_count, 1152);
        assert_eq!(dec_file.info().frame_count, 1152);
    }

    // Truncated trailing ID3v2.4 tag (missing final footer byte) must fail with EIO via bytes & file.
    let mut with_trunc_id3v24 = single_frame.clone();
    with_trunc_id3v24.extend_from_slice(&id3v24_trailer[..id3v24_trailer.len() - 1]);
    let trunc_tag_path = dir.path().join("single_frame_trunc_id3v24.mp3");
    std::fs::write(&trunc_tag_path, &with_trunc_id3v24).unwrap();
    assert_eq!(
        AudioEngine::decode_bytes(with_trunc_id3v24, Some("mp3".to_owned()), sys.clone())
            .err()
            .expect("truncated trailing ID3v2.4 tag must fail via bytes")
            .code(),
        Some("EIO")
    );
    assert_eq!(
        AudioEngine::decode_file(trunc_tag_path.to_string_lossy().into_owned(), sys.clone())
            .err()
            .expect("truncated trailing ID3v2.4 tag must fail via file")
            .code(),
        Some("EIO")
    );

    // Trailing ID3v2.4 tag whose PRIV payload contains `TAG` at exactly 128 bytes from EOF
    // must NOT be mistaken for an ID3v1 trailer: both standalone and paired with a real ID3v1
    // trailer must decode to 1,152 frames, while truncating the ID3v2.4 footer must return EIO.
    let mut priv_payload = b"urn:nsh:tagtest\0".to_vec();
    priv_payload.extend_from_slice(b"TAG");
    priv_payload.resize(priv_payload.len() + 115, 0x41); // 3 (TAG) + 115 + 10 (3DI footer) == 128 bytes from EOF
    let syncsafe = |n: usize| -> [u8; 4] {
        [
            ((n >> 21) & 0x7F) as u8,
            ((n >> 14) & 0x7F) as u8,
            ((n >> 7) & 0x7F) as u8,
            (n & 0x7F) as u8,
        ]
    };
    let mut priv_frame = Vec::new();
    priv_frame.extend_from_slice(b"PRIV");
    priv_frame.extend_from_slice(&syncsafe(priv_payload.len()));
    priv_frame.extend_from_slice(&[0x00, 0x00]);
    priv_frame.extend_from_slice(&priv_payload);
    let priv_tag_size = syncsafe(priv_frame.len());
    let mut id3v24_with_tag_at_128 = Vec::new();
    id3v24_with_tag_at_128.extend_from_slice(b"ID3");
    id3v24_with_tag_at_128.extend_from_slice(&[0x04, 0x00, 0x10]);
    id3v24_with_tag_at_128.extend_from_slice(&priv_tag_size);
    id3v24_with_tag_at_128.extend_from_slice(&priv_frame);
    id3v24_with_tag_at_128.extend_from_slice(b"3DI");
    id3v24_with_tag_at_128.extend_from_slice(&[0x04, 0x00, 0x10]);
    id3v24_with_tag_at_128.extend_from_slice(&priv_tag_size);
    assert_eq!(
        &id3v24_with_tag_at_128[id3v24_with_tag_at_128.len() - 128..id3v24_with_tag_at_128.len() - 125],
        b"TAG"
    );

    let mut both_id3v24_and_id3v1 = id3v24_with_tag_at_128.clone();
    both_id3v24_and_id3v1.extend_from_slice(&id3v1_trailer);

    for (label, trailer) in [
        ("id3v24_priv_tag128", &id3v24_with_tag_at_128),
        ("id3v24_priv_tag128_plus_id3v1", &both_id3v24_and_id3v1),
    ] {
        let mut mp3 = single_frame.clone();
        mp3.extend_from_slice(trailer);
        let path = dir.path().join(format!("single_frame_{label}.mp3"));
        std::fs::write(&path, &mp3).unwrap();
        let dec_bytes = AudioEngine::decode_bytes(mp3, Some("mp3".to_owned()), sys.clone())
            .unwrap_or_else(|e| panic!("{label} failed via bytes: {e:?}"));
        let dec_file = AudioEngine::decode_file(path.to_string_lossy().into_owned(), sys.clone())
            .unwrap_or_else(|e| panic!("{label} failed via file: {e:?}"));
        assert_eq!(dec_bytes.info().frame_count, 1152);
        assert_eq!(dec_file.info().frame_count, 1152);
    }

    let mut trunc_priv_mp3 = single_frame;
    trunc_priv_mp3.extend_from_slice(&id3v24_with_tag_at_128[..id3v24_with_tag_at_128.len() - 1]);
    let trunc_priv_path = dir.path().join("single_frame_trunc_priv_tag128.mp3");
    std::fs::write(&trunc_priv_path, &trunc_priv_mp3).unwrap();
    assert_eq!(
        AudioEngine::decode_bytes(trunc_priv_mp3, Some("mp3".to_owned()), sys.clone())
            .err()
            .expect("truncated PRIV ID3v2.4 footer must fail via bytes")
            .code(),
        Some("EIO")
    );
    assert_eq!(
        AudioEngine::decode_file(trunc_priv_path.to_string_lossy().into_owned(), sys)
            .err()
            .expect("truncated PRIV ID3v2.4 footer must fail via file")
            .code(),
        Some("EIO")
    );
}

#[test]
fn wav_validation_resets_scan_budget_across_id3_tags_and_rejects_oversized_channels_without_panic() {
    let dir = tempdir().unwrap();
    let sys = dir_scoped_system(dir.path());
    let valid_wav = encode_wav_pcm16(&[0.25, -0.25, 0.5, -0.5], 48_000, 2).unwrap();

    // 600 KiB zeros + empty ID3v2.4 header + 600 KiB zeros exceeds 1 MiB cumulatively while each
    // segment stays under 1 MiB (matching Symphonia's per-segment probe budget).
    let mut split_prefix = vec![0u8; 600 * 1024];
    split_prefix.extend_from_slice(b"ID3\x04\x00\x00\x00\x00\x00\x00");
    split_prefix.resize(split_prefix.len() + 600 * 1024, 0u8);

    for data_bytes in [4usize, 6, 8] {
        let mut wav = split_prefix.clone();
        let riff_start = wav.len();
        wav.extend_from_slice(&valid_wav[..44 + data_bytes]);
        let riff_size = u32::try_from(36 + data_bytes).unwrap();
        let data_len = u32::try_from(data_bytes).unwrap();
        wav[riff_start + 4..riff_start + 8].copy_from_slice(&riff_size.to_le_bytes());
        wav[riff_start + 40..riff_start + 44].copy_from_slice(&data_len.to_le_bytes());

        let path = dir.path().join(format!("split_id3_wav_{data_bytes}.wav"));
        std::fs::write(&path, &wav).unwrap();

        let bytes_res = AudioEngine::decode_bytes(wav, Some("wav".to_owned()), sys.clone());
        let file_res = AudioEngine::decode_file(path.to_string_lossy().into_owned(), sys.clone());
        if data_bytes == 6 {
            assert_eq!(
                bytes_res
                    .err()
                    .expect("6-byte stereo WAV after >1MiB split ID3 prefix must fail via bytes")
                    .code(),
                Some("EIO")
            );
            assert_eq!(
                file_res
                    .err()
                    .expect("6-byte stereo WAV after >1MiB split ID3 prefix must fail via file")
                    .code(),
                Some("EIO")
            );
        } else {
            let expected = (data_bytes / 4) as u64;
            assert_eq!(bytes_res.unwrap().info().frame_count, expected);
            assert_eq!(file_res.unwrap().info().frame_count, expected);
        }
    }

    // Verify in an isolated child subprocess that a 32,768-channel PCM16 WAV behind the same
    // >1 MiB split ID3 prefix returns EIO cleanly without panicking on u16 overflow.
    let exe = std::env::current_exe().expect("current test binary path");
    let output = std::process::Command::new(exe)
        .args([
            "--exact",
            "child_split_id3_huge_channel_wav_returns_eio",
            "--ignored",
            "--nocapture",
        ])
        .output()
        .expect("spawn child_split_id3_huge_channel_wav_returns_eio");
    assert!(
        output.status.success(),
        "child huge-channel WAV test panicked or failed: status={:?}\nstdout={}\nstderr={}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
#[ignore = "invoked in isolated subprocess by wav_validation_resets_scan_budget_across_id3_tags_and_rejects_oversized_channels_without_panic"]
fn child_split_id3_huge_channel_wav_returns_eio() {
    let sys = unrestricted_system(None);
    let mut payload = vec![0u8; 600 * 1024];
    payload.extend_from_slice(b"ID3\x04\x00\x00\x00\x00\x00\x00");
    payload.resize(payload.len() + 600 * 1024, 0u8);

    // 32,768-channel PCM16 WAV (32768 * 2 overflows u16 if WAV pre-validation is bypassed).
    let mut wav = Vec::with_capacity(48);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&40_u32.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16_u32.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&32_768_u16.to_le_bytes()); // num_channels
    wav.extend_from_slice(&48_000_u32.to_le_bytes()); // sample_rate
    wav.extend_from_slice(&48_000_u32.to_le_bytes()); // byte_rate
    wav.extend_from_slice(&0_u16.to_le_bytes()); // block_align
    wav.extend_from_slice(&16_u16.to_le_bytes()); // bits_per_sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&4_u32.to_le_bytes());
    wav.extend_from_slice(&[0u8; 4]);
    payload.extend_from_slice(&wav);

    let err = AudioEngine::decode_bytes(payload, Some("wav".to_owned()), sys)
        .err()
        .expect("32,768-channel PCM16 WAV behind split ID3 prefix must return EIO");
    assert_eq!(err.code(), Some("EIO"));
}

fn build_ape_tag_with_flags(
    version: u32,
    with_header: bool,
    item_flags: u32,
    key: &str,
    value: &[u8],
) -> Vec<u8> {
    let mut item = Vec::new();
    item.extend_from_slice(&(value.len() as u32).to_le_bytes());
    item.extend_from_slice(&item_flags.to_le_bytes());
    item.extend_from_slice(key.as_bytes());
    item.push(0x00);
    item.extend_from_slice(value);

    let tag_size = (item.len() + 32) as u32;
    let footer_flags: u32 = match version {
        1000 => 0,
        2000 => {
            if with_header {
                0x8000_0000
            } else {
                0
            }
        },
        _ => panic!("unsupported APE version {version}"),
    };
    let build_header_or_footer = |is_header: bool| -> [u8; 32] {
        let mut blk = [0u8; 32];
        blk[0..8].copy_from_slice(b"APETAGEX");
        blk[8..12].copy_from_slice(&version.to_le_bytes());
        blk[12..16].copy_from_slice(&tag_size.to_le_bytes());
        blk[16..20].copy_from_slice(&1_u32.to_le_bytes()); // item_count = 1
        let flags = if is_header {
            footer_flags | 0x2000_0000
        } else {
            footer_flags
        };
        blk[20..24].copy_from_slice(&flags.to_le_bytes());
        blk
    };

    let mut out = Vec::new();
    if with_header {
        out.extend_from_slice(&build_header_or_footer(true));
    }
    out.extend_from_slice(&item);
    out.extend_from_slice(&build_header_or_footer(false));
    out
}

fn build_ape_tag(version: u32, with_header: bool, key: &str, value: &[u8]) -> Vec<u8> {
    build_ape_tag_with_flags(version, with_header, 0, key, value)
}

#[test]
fn multi_frame_mp3_trailing_id3v24_priv_and_ape_tags_are_isolated() {
    let dir = tempdir().unwrap();
    let sys = dir_scoped_system(dir.path());
    let frame = mpeg1_layer3_mono_frame(0x00);

    // Build a valid trailing ID3v2.4 tag with a PRIV frame embedding a full 417-byte MPEG frame.
    let mut priv_payload = Vec::new();
    priv_payload.extend_from_slice(b"urn:nsh:embedded\0");
    priv_payload.extend_from_slice(&frame);
    let priv_size = priv_payload.len();
    let syncsafe = |n: usize| -> [u8; 4] {
        [
            ((n >> 21) & 0x7F) as u8,
            ((n >> 14) & 0x7F) as u8,
            ((n >> 7) & 0x7F) as u8,
            (n & 0x7F) as u8,
        ]
    };
    let mut priv_frame = Vec::new();
    priv_frame.extend_from_slice(b"PRIV");
    priv_frame.extend_from_slice(&syncsafe(priv_size));
    priv_frame.extend_from_slice(&[0x00, 0x00]);
    priv_frame.extend_from_slice(&priv_payload);

    let mut id3v24_priv = Vec::new();
    let tag_syncsafe = syncsafe(priv_frame.len());
    id3v24_priv.extend_from_slice(b"ID3");
    id3v24_priv.extend_from_slice(&[0x04, 0x00, 0x10]);
    id3v24_priv.extend_from_slice(&tag_syncsafe);
    id3v24_priv.extend_from_slice(&priv_frame);
    id3v24_priv.extend_from_slice(b"3DI");
    id3v24_priv.extend_from_slice(&[0x04, 0x00, 0x10]);
    id3v24_priv.extend_from_slice(&tag_syncsafe);

    // 2 main audio frames + trailing ID3v2.4 PRIV containing 1 embedded MPEG frame -> 2,304 frames.
    let mut two_plus_priv = Vec::new();
    two_plus_priv.extend_from_slice(&frame);
    two_plus_priv.extend_from_slice(&frame);
    two_plus_priv.extend_from_slice(&id3v24_priv);
    let priv_path = dir.path().join("two_frames_plus_priv_id3v24.mp3");
    std::fs::write(&priv_path, &two_plus_priv).unwrap();
    for dec in [
        AudioEngine::decode_bytes(two_plus_priv, Some("mp3".to_owned()), sys.clone()).unwrap(),
        AudioEngine::decode_file(priv_path.to_string_lossy().into_owned(), sys.clone()).unwrap(),
    ] {
        assert_eq!(dec.info().frame_count, 2304);
    }

    // Contrast: moving the 3rd MPEG frame before the ID3v2.4 tag produces 3,456 frames.
    let mut three_plus_priv = Vec::new();
    three_plus_priv.extend_from_slice(&frame);
    three_plus_priv.extend_from_slice(&frame);
    three_plus_priv.extend_from_slice(&frame);
    three_plus_priv.extend_from_slice(&id3v24_priv);
    let three_path = dir.path().join("three_frames_plus_priv_id3v24.mp3");
    std::fs::write(&three_path, &three_plus_priv).unwrap();
    for dec in [
        AudioEngine::decode_bytes(three_plus_priv, Some("mp3".to_owned()), sys.clone()).unwrap(),
        AudioEngine::decode_file(three_path.to_string_lossy().into_owned(), sys.clone()).unwrap(),
    ] {
        assert_eq!(dec.info().frame_count, 3456);
    }

    // Trailing APE tags (headerless APEv1, headerless APEv2, APEv2 with header, and APE + ID3v1)
    // on both gapless Xing/LAME MP3 (no FRAMES_FLAG -> 1,880 frames) and single-frame MP3 (1,152 frames).
    let ape_v1_headerless = build_ape_tag(1000, false, "Title", b"x");
    let ape_v2_headerless = build_ape_tag(2000, false, "Title", b"x");
    let ape_v2_with_header = build_ape_tag(2000, true, "Title", b"x");
    let mut id3v1 = vec![0u8; 128];
    id3v1[0..3].copy_from_slice(b"TAG");
    id3v1[3..4].copy_from_slice(b"x");
    let mut ape_v1_plus_id3v1 = ape_v1_headerless.clone();
    ape_v1_plus_id3v1.extend_from_slice(&id3v1);
    let mut ape_v2_plus_id3v1 = ape_v2_headerless.clone();
    ape_v2_plus_id3v1.extend_from_slice(&id3v1);

    let mut gapless_base = mpeg1_layer3_xing_frame(None, Some((576, 1000)));
    for _ in 0..3 {
        gapless_base.extend_from_slice(&frame);
    }

    for (label, trailer) in [
        ("none", Vec::new()),
        ("apev1_headerless", ape_v1_headerless.clone()),
        ("apev2_headerless", ape_v2_headerless.clone()),
        ("apev2_with_header", ape_v2_with_header),
        ("apev1_id3v1", ape_v1_plus_id3v1),
        ("apev2_id3v1", ape_v2_plus_id3v1),
    ] {
        let mut gapless_mp3 = gapless_base.clone();
        gapless_mp3.extend_from_slice(&trailer);
        let gapless_path = dir.path().join(format!("gapless_{label}.mp3"));
        std::fs::write(&gapless_path, &gapless_mp3).unwrap();
        for dec in [
            AudioEngine::decode_bytes(gapless_mp3, Some("mp3".to_owned()), sys.clone())
                .unwrap_or_else(|e| panic!("gapless {label} bytes failed: {e:?}")),
            AudioEngine::decode_file(gapless_path.to_string_lossy().into_owned(), sys.clone())
                .unwrap_or_else(|e| panic!("gapless {label} file failed: {e:?}")),
        ] {
            assert_eq!(dec.info().frame_count, 1880, "gapless {label}");
        }

        let mut single_mp3 = frame.clone();
        single_mp3.extend_from_slice(&trailer);
        let single_path = dir.path().join(format!("single_{label}.mp3"));
        std::fs::write(&single_path, &single_mp3).unwrap();
        for dec in [
            AudioEngine::decode_bytes(single_mp3, Some("mp3".to_owned()), sys.clone())
                .unwrap_or_else(|e| panic!("single {label} bytes failed: {e:?}")),
            AudioEngine::decode_file(single_path.to_string_lossy().into_owned(), sys.clone())
                .unwrap_or_else(|e| panic!("single {label} file failed: {e:?}")),
        ] {
            assert_eq!(dec.info().frame_count, 1152, "single {label}");
        }
    }

    // Truncated APE footer after both gapless and single-frame MP3 must fail with EIO.
    let trunc_ape = &ape_v1_headerless[..ape_v1_headerless.len() - 1];
    for (label, mut mp3) in [("gapless_trunc_ape", gapless_base), ("single_trunc_ape", frame)] {
        mp3.extend_from_slice(trunc_ape);
        let path = dir.path().join(format!("{label}.mp3"));
        std::fs::write(&path, &mp3).unwrap();
        assert_eq!(
            AudioEngine::decode_bytes(mp3, Some("mp3".to_owned()), sys.clone())
                .err()
                .unwrap_or_else(|| panic!("{label} bytes must fail"))
                .code(),
            Some("EIO")
        );
        assert_eq!(
            AudioEngine::decode_file(path.to_string_lossy().into_owned(), sys.clone())
                .err()
                .unwrap_or_else(|| panic!("{label} file must fail"))
                .code(),
            Some("EIO")
        );
    }
}

#[test]
fn streaming_pcm24_wav_with_riff_zero_padding_decodes_cleanly() {
    let sys = unrestricted_system(None);
    // 3 frames of mono PCM24 (9 bytes total = odd length).
    let pcm24 = [0x00u8, 0x00, 0x20, 0x00, 0x00, 0x40, 0x00, 0x00, 0x60];

    let fixed_padded = build_pcm24_mono_wav(&pcm24, false, Some(0x00));
    let stream_unpadded = build_pcm24_mono_wav(&pcm24, true, None);
    let stream_padded = build_pcm24_mono_wav(&pcm24, true, Some(0x00));

    let ref_buf = AudioEngine::decode_bytes(fixed_padded, Some("wav".to_owned()), sys.clone()).unwrap();
    let unpadded_buf =
        AudioEngine::decode_bytes(stream_unpadded, Some("wav".to_owned()), sys.clone()).unwrap();
    let padded_buf = AudioEngine::decode_bytes(stream_padded, Some("wav".to_owned()), sys.clone()).unwrap();

    assert_eq!(ref_buf.info().frame_count, 3);
    assert_eq!(unpadded_buf.info().frame_count, 3);
    assert_eq!(padded_buf.info().frame_count, 3);
    assert_eq!(unpadded_buf.samples_f32(), ref_buf.samples_f32());
    assert_eq!(padded_buf.samples_f32(), ref_buf.samples_f32());

    // Actually missing a sample byte (8 bytes) or carrying non-zero trailing garbage fails with EIO.
    let missing_byte = build_pcm24_mono_wav(&pcm24[..8], true, None);
    let err_missing = AudioEngine::decode_bytes(missing_byte, Some("wav".to_owned()), sys.clone())
        .err()
        .expect("missing PCM24 sample byte must fail");
    assert_eq!(err_missing.code(), Some("EIO"));

    let nonzero_pad = build_pcm24_mono_wav(&pcm24, true, Some(0x42));
    let err_pad = AudioEngine::decode_bytes(nonzero_pad, Some("wav".to_owned()), sys)
        .err()
        .expect("non-zero trailing byte must fail");
    assert_eq!(err_pad.code(), Some("EIO"));
}

#[test]
fn malformed_wav_huge_channel_count_returns_eio_without_panic() {
    let dir = tempdir().unwrap();
    let sys = dir_scoped_system(dir.path());
    let base_wav = encode_wav_pcm16(&[0.0, 0.0, 0.0, 0.0], 48_000, 2).unwrap();
    let empty_id3v2 = b"ID3\x04\x00\x00\x00\x00\x00\x00";

    // PCM16 with 32,768 channels -> 32768_u16 * 2 would overflow u16 inside symphonia-format-riff.
    let mut pcm16_overflow = base_wav.clone();
    pcm16_overflow[22..24].copy_from_slice(&32_768_u16.to_le_bytes());
    let err16 = AudioEngine::decode_bytes(pcm16_overflow.clone(), Some("wav".to_owned()), sys.clone())
        .err()
        .expect("32768-channel PCM16 WAV must fail");
    assert_eq!(err16.code(), Some("EIO"));

    // Same malformed PCM16 WAV preceded by a valid empty ID3v2 tag must also return EIO without panic.
    let mut id3_pcm16_overflow = empty_id3v2.to_vec();
    id3_pcm16_overflow.extend_from_slice(&pcm16_overflow);
    let id3_pcm16_path = dir.path().join("id3_pcm16_overflow.wav");
    std::fs::write(&id3_pcm16_path, &id3_pcm16_overflow).unwrap();
    let id3_err16 = AudioEngine::decode_bytes(id3_pcm16_overflow, Some("wav".to_owned()), sys.clone())
        .err()
        .expect("ID3-prefixed 32768-channel PCM16 WAV must fail");
    assert_eq!(id3_err16.code(), Some("EIO"));
    let id3_file_err16 = AudioEngine::decode_file(id3_pcm16_path.to_string_lossy().into_owned(), sys.clone())
        .err()
        .expect("ID3-prefixed 32768-channel PCM16 WAV file must fail");
    assert_eq!(id3_file_err16.code(), Some("EIO"));

    // PCM32 with 16,384 channels -> 16384_u16 * 4 would overflow u16 inside symphonia-format-riff.
    let mut pcm32_overflow = base_wav.clone();
    pcm32_overflow[22..24].copy_from_slice(&16_384_u16.to_le_bytes());
    pcm32_overflow[34..36].copy_from_slice(&32_u16.to_le_bytes());
    let err32 = AudioEngine::decode_bytes(pcm32_overflow.clone(), Some("wav".to_owned()), sys.clone())
        .err()
        .expect("16384-channel PCM32 WAV must fail");
    assert_eq!(err32.code(), Some("EIO"));

    let mut id3_pcm32_overflow = empty_id3v2.to_vec();
    id3_pcm32_overflow.extend_from_slice(&pcm32_overflow);
    let id3_err32 = AudioEngine::decode_bytes(id3_pcm32_overflow, Some("wav".to_owned()), sys.clone())
        .err()
        .expect("ID3-prefixed 16384-channel PCM32 WAV must fail");
    assert_eq!(id3_err32.code(), Some("EIO"));

    // Control: valid ID3v2-prefixed stereo WAV and valid 6-channel PCM16 WAV decode cleanly.
    let mut id3_valid_wav = empty_id3v2.to_vec();
    id3_valid_wav.extend_from_slice(&base_wav);
    let id3_decoded = AudioEngine::decode_bytes(id3_valid_wav, Some("wav".to_owned()), sys.clone()).unwrap();
    assert_eq!(id3_decoded.info().channels, 2);
    assert_eq!(id3_decoded.info().frame_count, 2);

    let six_ch =
        encode_wav_pcm16(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, -0.1, -0.2, -0.3, -0.4, -0.5, -0.6], 48_000, 6)
            .unwrap();
    let decoded = AudioEngine::decode_bytes(six_ch, Some("wav".to_owned()), sys).unwrap();
    assert_eq!(decoded.info().channels, 6);
    assert_eq!(decoded.info().frame_count, 2);
}

#[test]
fn xing_mp3_with_truncated_audio_frame_returns_eio() {
    let dir = tempdir().unwrap();
    let sys = dir_scoped_system(dir.path());

    // Xing metadata frame (both with and without FRAMES_FLAG) followed by only a 4-byte truncated next header.
    for (idx, frames_flag) in [Some(2), None].into_iter().enumerate() {
        let mut truncated_mp3 = mpeg1_layer3_xing_frame(frames_flag, None);
        truncated_mp3.extend_from_slice(&[0xFF, 0xFB, 0x90, 0xC4]);
        let trunc_path = dir.path().join(format!("xing_truncated_{idx}.mp3"));
        std::fs::write(&trunc_path, &truncated_mp3).unwrap();

        let bytes_err = AudioEngine::decode_bytes(truncated_mp3, Some("mp3".to_owned()), sys.clone())
            .err()
            .unwrap_or_else(|| {
                panic!("Xing-only truncated MP3 bytes must fail (frames_flag={frames_flag:?})")
            });
        assert_eq!(bytes_err.code(), Some("EIO"));

        let file_err = AudioEngine::decode_file(trunc_path.to_string_lossy().into_owned(), sys.clone())
            .err()
            .unwrap_or_else(|| {
                panic!("Xing-only truncated MP3 file must fail (frames_flag={frames_flag:?})")
            });
        assert_eq!(file_err.code(), Some("EIO"));
    }

    // Completing the 2 audio frames succeeds with 2 * 1152 PCM frames (both with and without FRAMES_FLAG).
    for frames_flag in [Some(2), None] {
        let mut complete_mp3 = mpeg1_layer3_xing_frame(frames_flag, None);
        complete_mp3.extend_from_slice(&mpeg1_layer3_mono_frame(0x00));
        complete_mp3.extend_from_slice(&mpeg1_layer3_mono_frame(0x00));
        let decoded = AudioEngine::decode_bytes(complete_mp3, Some("mp3".to_owned()), sys.clone()).unwrap();
        assert_eq!(decoded.info().frame_count, 2 * 1152);
    }
}

#[test]
fn ieee_float64_wav_clamps_extreme_finite_and_sanitizes_non_finite() {
    let dir = tempdir().unwrap();
    let sys = dir_scoped_system(dir.path());

    let raw = [
        f64::MAX,
        -f64::MAX,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.25,
    ];
    let wav = encode_wav_f64_ieee(&raw, 48_000, 1);
    let path = dir.path().join("float64_extreme.wav");
    std::fs::write(&path, &wav).unwrap();

    let expected = vec![1.0_f32, -1.0, 0.0, 0.0, 0.0, 0.25];
    let from_bytes = AudioEngine::decode_bytes(wav, Some("wav".to_owned()), sys.clone()).unwrap();
    let from_file = AudioEngine::decode_file(path.to_string_lossy().into_owned(), sys).unwrap();

    assert_eq!(from_bytes.samples_f32(), expected);
    assert_eq!(from_file.samples_f32(), expected);
}

#[test]
fn mixer_neumaier_summation_is_order_independent_for_canceling_extreme_gains() {
    let huge_gain = (1_u64 << 54) as f32;
    let specs: [(f32, f32); 3] = [(1.0, huge_gain), (0.5, 1.0), (-1.0, huge_gain)];
    let perms: [[usize; 3]; 6] = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];

    let sys = unrestricted_system(None);
    for perm in perms {
        let mut state = MixerState::new(48_000).unwrap();
        let mut mixer = AudioMixer::new(48_000, sys.clone()).unwrap();
        for idx in perm {
            let (sample, gain) = specs[idx];
            state.add_track(&[sample], 48_000, 1, gain, -1.0).unwrap();
            let buf = AudioBuffer::from_pcm_f32(vec![sample], 48_000, 1, "pcm_f32".to_owned()).unwrap();
            mixer.add_track(&buf, Some(gain), Some(-1.0)).unwrap();
        }
        let state_out = state.render_frames(1).unwrap();
        let mixer_out = mixer.render_frames(1).unwrap();
        assert_eq!(state_out, vec![0.5, 0.0], "MixerState failed for perm {perm:?}");
        assert_eq!(mixer_out, vec![0.5, 0.0], "AudioMixer failed for perm {perm:?}");
    }
}

fn build_extensible_wav(
    channels: u16,
    bits_per_sample: u16,
    channel_mask: u32,
    subformat_guid: [u8; 16],
    data: &[u8],
) -> Vec<u8> {
    let sample_rate: u32 = 48_000;
    let block_align = channels * (bits_per_sample / 8);
    let byte_rate = sample_rate * u32::from(block_align);
    let data_len = u32::try_from(data.len()).unwrap();
    let pad = data.len() & 1;
    let riff_size = u32::try_from(4 + 48 + 8 + data.len() + pad).unwrap();

    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&40_u32.to_le_bytes());
    out.extend_from_slice(&0xFFFE_u16.to_le_bytes()); // WAVE_FORMAT_EXTENSIBLE
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());
    out.extend_from_slice(&22_u16.to_le_bytes()); // cbSize
    out.extend_from_slice(&bits_per_sample.to_le_bytes()); // wValidBitsPerSample
    out.extend_from_slice(&channel_mask.to_le_bytes());
    out.extend_from_slice(&subformat_guid);
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(data);
    if pad == 1 {
        out.push(0);
    }
    out
}

#[test]
fn wave_format_extensible_channel_limits_and_ambisonic_alignment() {
    const GUID_PCM: [u8; 16] = [
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
    ];
    const GUID_AMB_PCM: [u8; 16] = [
        0x01, 0x00, 0x00, 0x00, 0x21, 0x07, 0xD3, 0x11, 0x86, 0x44, 0xC8, 0xC1, 0xCA, 0x00, 0x00, 0x00,
    ];
    const GUID_AMB_FLOAT: [u8; 16] = [
        0x03, 0x00, 0x00, 0x00, 0x21, 0x07, 0xD3, 0x11, 0x86, 0x44, 0xC8, 0xC1, 0xCA, 0x00, 0x00, 0x00,
    ];

    let sys = unrestricted_system(None);

    // 18-channel WAVE_FORMAT_EXTENSIBLE PCM with dwChannelMask=0 decodes cleanly.
    let wav_18 = build_extensible_wav(18, 16, 0, GUID_PCM, &[0u8; 18 * 2 * 2]);
    let decoded_18 = AudioEngine::decode_bytes(wav_18, Some("wav".to_owned()), sys.clone()).unwrap();
    assert_eq!(decoded_18.info().channels, 18);
    assert_eq!(decoded_18.info().frame_count, 2);

    // Valid extensible stereo with mask 0x3 decodes cleanly.
    let wav_2 = build_extensible_wav(2, 16, 0x3, GUID_PCM, &[0u8; 2 * 2 * 2]);
    let decoded_2 = AudioEngine::decode_bytes(wav_2, Some("wav".to_owned()), sys.clone()).unwrap();
    assert_eq!(decoded_2.info().channels, 2);
    assert_eq!(decoded_2.info().frame_count, 2);

    // 32-channel & 33-channel extensible PCM with dwChannelMask=0 return EIO without panicking.
    for bad_ch in [32_u16, 33_u16] {
        let wav_bad = build_extensible_wav(bad_ch, 16, 0, GUID_PCM, &vec![0u8; usize::from(bad_ch) * 2]);
        let err = AudioEngine::decode_bytes(wav_bad, Some("wav".to_owned()), sys.clone())
            .err()
            .unwrap_or_else(|| panic!("{bad_ch}-ch extensible WAV must fail"));
        assert_eq!(err.code(), Some("EIO"));
    }

    // High-bit channel mask (bit 31 set) with channel_diff > 0 returns EIO without shift overflow.
    let wav_bad_mask = build_extensible_wav(2, 16, 0x8000_0000, GUID_PCM, &[0u8; 8]);
    let mask_err = AudioEngine::decode_bytes(wav_bad_mask, Some("wav".to_owned()), sys.clone())
        .err()
        .expect("invalid high-bit channel mask must fail");
    assert_eq!(mask_err.code(), Some("EIO"));

    // Ambisonic B-format 4ch PCM16: 8B (1 frame) and 16B (2 frames) succeed; 10B (partial frame) -> EIO.
    let amb_pcm_8 = build_extensible_wav(4, 16, 0, GUID_AMB_PCM, &[0u8; 8]);
    let amb_pcm_10 = build_extensible_wav(4, 16, 0, GUID_AMB_PCM, &[0u8; 10]);
    let amb_pcm_16 = build_extensible_wav(4, 16, 0, GUID_AMB_PCM, &[0u8; 16]);
    assert_eq!(
        AudioEngine::decode_bytes(amb_pcm_8, Some("wav".to_owned()), sys.clone())
            .unwrap()
            .info()
            .frame_count,
        1
    );
    assert_eq!(
        AudioEngine::decode_bytes(amb_pcm_16, Some("wav".to_owned()), sys.clone())
            .unwrap()
            .info()
            .frame_count,
        2
    );
    let amb_pcm_err = AudioEngine::decode_bytes(amb_pcm_10, Some("wav".to_owned()), sys.clone())
        .err()
        .expect("unaligned Ambisonic PCM WAV must fail");
    assert_eq!(amb_pcm_err.code(), Some("EIO"));

    // Ambisonic B-format 4ch IEEE Float32: 16B (1 frame) and 32B (2 frames) succeed; 20B -> EIO.
    let amb_flt_16 = build_extensible_wav(4, 32, 0, GUID_AMB_FLOAT, &[0u8; 16]);
    let amb_flt_20 = build_extensible_wav(4, 32, 0, GUID_AMB_FLOAT, &[0u8; 20]);
    let amb_flt_32 = build_extensible_wav(4, 32, 0, GUID_AMB_FLOAT, &[0u8; 32]);
    assert_eq!(
        AudioEngine::decode_bytes(amb_flt_16, Some("wav".to_owned()), sys.clone())
            .unwrap()
            .info()
            .frame_count,
        1
    );
    assert_eq!(
        AudioEngine::decode_bytes(amb_flt_32, Some("wav".to_owned()), sys.clone())
            .unwrap()
            .info()
            .frame_count,
        2
    );
    let amb_flt_err = AudioEngine::decode_bytes(amb_flt_20, Some("wav".to_owned()), sys)
        .err()
        .expect("unaligned Ambisonic IEEE Float WAV must fail");
    assert_eq!(amb_flt_err.code(), Some("EIO"));
}

#[test]
fn resampling_impulse_alignment_and_mixer_cross_rate_phase() {
    fn peak_index(samples: &[f32]) -> usize {
        samples
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .map(|(i, _)| i)
            .unwrap()
    }

    // 48 kHz -> 24 kHz: impulse at 128 lands at exact output frame 64.
    let mut imp_48 = vec![0.0_f32; 256];
    imp_48[128] = 1.0;
    let out_48_to_24 = resample_interleaved(&imp_48, 48_000, 24_000, 1).unwrap();
    assert_eq!(out_48_to_24.len(), 128);
    assert_eq!(peak_index(&out_48_to_24), 64);

    // 24 kHz -> 48 kHz: impulse at 64 lands at exact output frame 128.
    let mut imp_24 = vec![0.0_f32; 128];
    imp_24[64] = 1.0;
    let out_24_to_48 = resample_interleaved(&imp_24, 24_000, 48_000, 1).unwrap();
    assert_eq!(out_24_to_48.len(), 256);
    assert_eq!(peak_index(&out_24_to_48), 128);

    // 48 kHz -> 16 kHz (ratio 1/3): lead-in alignment places impulses 128, 129, 130, 131 at 43, 43, 43, 44.
    for (imp_pos, expected_peak) in [(128usize, 43usize), (129, 43), (130, 43), (131, 44)] {
        let mut imp_48_16 = vec![0.0_f32; 384];
        imp_48_16[imp_pos] = 1.0;
        let out_48_to_16 = resample_interleaved(&imp_48_16, 48_000, 16_000, 1).unwrap();
        assert_eq!(out_48_to_16.len(), 128);
        assert_eq!(
            peak_index(&out_48_to_16),
            expected_peak,
            "48->16 kHz impulse at {imp_pos} expected peak at {expected_peak}"
        );
    }

    // Opposite-phase 4 kHz sine waves at native 16 kHz vs resampled 48 kHz cancel cleanly in AudioMixer.
    let sys = unrestricted_system(None);
    let sine_16k: Vec<f32> = (0..512)
        .map(|i| 0.5 * (2.0 * PI * 4_000.0 * (i as f32) / 16_000.0).sin())
        .collect();
    let neg_sine_48k: Vec<f32> = (0..1536)
        .map(|i| -0.5 * (2.0 * PI * 4_000.0 * (i as f32) / 48_000.0).sin())
        .collect();
    let mut phase_mixer = AudioMixer::new(16_000, sys.clone()).unwrap();
    let buf_16 = AudioBuffer::from_pcm_f32(sine_16k, 16_000, 1, "pcm_f32".to_owned()).unwrap();
    let buf_48 = AudioBuffer::from_pcm_f32(neg_sine_48k, 48_000, 1, "pcm_f32".to_owned()).unwrap();
    phase_mixer.add_track(&buf_16, Some(1.0), Some(-1.0)).unwrap();
    phase_mixer.add_track(&buf_48, Some(1.0), Some(-1.0)).unwrap();
    let cancel_mixed = phase_mixer.render_frames(512).unwrap();
    let max_residual = cancel_mixed
        .as_chunks::<2>()
        .0
        .iter()
        .skip(64)
        .take(384)
        .map(|f| f[0].abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_residual < 5e-3,
        "opposite-phase 4 kHz 16 kHz + 48 kHz sine waves should cancel cleanly, max_residual={max_residual}"
    );

    // Mixer cross-rate phase alignment: native 24 kHz impulse (left) aligns with resampled 48 kHz impulse (right).
    let mut mixer = AudioMixer::new(24_000, sys.clone()).unwrap();
    let native_buf = AudioBuffer::from_pcm_f32(imp_24, 24_000, 1, "pcm_f32".to_owned()).unwrap();
    let resampled_buf = AudioBuffer::from_pcm_f32(imp_48, 48_000, 1, "pcm_f32".to_owned()).unwrap();
    mixer.add_track(&native_buf, Some(1.0), Some(-1.0)).unwrap();
    mixer.add_track(&resampled_buf, Some(1.0), Some(1.0)).unwrap();
    let mixed = mixer.render_frames(128).unwrap();
    let left: Vec<f32> = mixed.as_chunks::<2>().0.iter().map(|f| f[0]).collect();
    let right: Vec<f32> = mixed.as_chunks::<2>().0.iter().map(|f| f[1]).collect();
    assert_eq!(peak_index(&left), 64);
    assert_eq!(peak_index(&right), 64);

    // Non-integer upsampling 24 kHz -> 32 kHz (ratio 4/3): impulse at 100 lands at round(100 * 4/3) = 133.
    let mut imp_24_32 = vec![0.0_f32; 256];
    imp_24_32[100] = 1.0;
    let out_24_to_32 = resample_interleaved(&imp_24_32, 24_000, 32_000, 1).unwrap();
    assert_eq!(peak_index(&out_24_to_32), 133);

    // Non-integer upsampling 44.1 kHz -> 48 kHz (ratio 160/147): impulse at 147 lands at exact frame 160,
    // and opposite-phase 4 kHz sine waves cancel cleanly in a 48 kHz AudioMixer.
    let mut imp_441 = vec![0.0_f32; 441];
    imp_441[147] = 1.0;
    let out_441_to_48 = resample_interleaved(&imp_441, 44_100, 48_000, 1).unwrap();
    assert_eq!(out_441_to_48.len(), 480);
    assert_eq!(peak_index(&out_441_to_48), 160);

    let sine_48k: Vec<f32> = (0..1024)
        .map(|i| 0.5 * (2.0 * PI * 4_000.0 * (i as f32) / 48_000.0).sin())
        .collect();
    let neg_sine_441k: Vec<f32> = (0..941)
        .map(|i| -0.5 * (2.0 * PI * 4_000.0 * (i as f32) / 44_100.0).sin())
        .collect();
    let mut up_mixer = AudioMixer::new(48_000, sys).unwrap();
    let buf_48_nat = AudioBuffer::from_pcm_f32(sine_48k, 48_000, 1, "pcm_f32".to_owned()).unwrap();
    let buf_441_up = AudioBuffer::from_pcm_f32(neg_sine_441k, 44_100, 1, "pcm_f32".to_owned()).unwrap();
    up_mixer.add_track(&buf_48_nat, Some(1.0), Some(-1.0)).unwrap();
    up_mixer.add_track(&buf_441_up, Some(1.0), Some(-1.0)).unwrap();
    let up_mixed = up_mixer.render_frames(1024).unwrap();
    let up_residual = up_mixed
        .as_chunks::<2>()
        .0
        .iter()
        .skip(128)
        .take(700)
        .map(|f| f[0].abs())
        .fold(0.0_f32, f32::max);
    assert!(
        up_residual < 5e-3,
        "opposite-phase 4 kHz 44.1->48 kHz sine waves should cancel cleanly, up_residual={up_residual}"
    );
}

fn flac_crc8(data: &[u8]) -> u8 {
    let mut crc = 0_u8;
    for &byte in data {
        crc ^= byte;
        for _ in 0..8 {
            if (crc & 0x80) != 0 {
                crc = (crc << 1) ^ 0x07;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

fn flac_crc16(data: &[u8]) -> u16 {
    let mut crc = 0_u16;
    for &byte in data {
        crc ^= u16::from(byte) << 8;
        for _ in 0..8 {
            if (crc & 0x8000) != 0 {
                crc = (crc << 1) ^ 0x8005;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

fn build_constant_flac_frame(frame_number: u8, sample_i16: i16) -> Vec<u8> {
    // Fixed blocksize (16 samples via 0b0110 + 8-bit 15), 48 kHz (0b1010), mono (0b0000), 16-bit (0b100).
    let mut frame = vec![0xFF, 0xF8, 0x6A, 0x08, frame_number, 0x0F];
    let crc8 = flac_crc8(&frame);
    frame.push(crc8);
    // Subframe header: 0 (pad) | 000000 (CONSTANT) | 0 (no wasted bits) = 0x00, then 16-bit BE sample.
    frame.push(0x00);
    frame.extend_from_slice(&sample_i16.to_be_bytes());
    let crc16 = flac_crc16(&frame);
    frame.extend_from_slice(&crc16.to_be_bytes());
    frame
}

fn build_constant_flac(frames: &[(u8, i16, bool)]) -> Vec<u8> {
    let total_samples: u64 = (frames.len() as u64) * 16;
    let mut out = Vec::new();
    out.extend_from_slice(b"fLaC");
    // STREAMINFO block: last block flag (0x80) | type 0, length = 34 (0x000022).
    out.extend_from_slice(&[0x80, 0x00, 0x00, 0x22]);
    out.extend_from_slice(&16_u16.to_be_bytes()); // min block size
    out.extend_from_slice(&16_u16.to_be_bytes()); // max block size
    out.extend_from_slice(&[0, 0, 0]); // min frame size
    out.extend_from_slice(&[0, 0, 0]); // max frame size
    // 20-bit sample_rate (48000) | 3-bit (channels-1 = 0) | 5-bit (bps-1 = 15) | 36-bit total_samples
    let packed: u64 = (48_000_u64 << 44) | (15_u64 << 36) | (total_samples & ((1_u64 << 36) - 1));
    out.extend_from_slice(&packed.to_be_bytes());
    out.extend_from_slice(&[0u8; 16]); // MD5 unset
    for &(frame_num, sample, corrupt_crc) in frames {
        let mut frame = build_constant_flac_frame(frame_num, sample);
        if corrupt_crc {
            *frame.last_mut().unwrap() ^= 0xFF;
        }
        out.extend_from_slice(&frame);
    }
    out
}

#[test]
fn flac_corrupt_crc_returns_eio_and_multi_frame_recovers() {
    let dir = tempdir().unwrap();
    let sys = dir_scoped_system(dir.path());

    // Valid single-frame FLAC decodes to 16 frames with expected constant value.
    let valid_flac = build_constant_flac(&[(0, 8192, false)]);
    let decoded = AudioEngine::decode_bytes(valid_flac, Some("flac".to_owned()), sys.clone()).unwrap();
    assert_eq!(decoded.info().sample_rate, 48_000);
    assert_eq!(decoded.info().channels, 1);
    assert_eq!(decoded.info().frame_count, 16);
    assert!((decoded.samples_f32()[0] - 0.25).abs() < 1e-4);

    // Single-frame FLAC with corrupted CRC-16 must return EIO via both bytes and file.
    let corrupt_flac = build_constant_flac(&[(0, 8192, true)]);
    let corrupt_path = dir.path().join("corrupt.flac");
    std::fs::write(&corrupt_path, &corrupt_flac).unwrap();
    let bytes_err = AudioEngine::decode_bytes(corrupt_flac, Some("flac".to_owned()), sys.clone())
        .err()
        .expect("corrupt single-frame FLAC bytes must fail");
    assert_eq!(bytes_err.code(), Some("EIO"));
    let file_err = AudioEngine::decode_file(corrupt_path.to_string_lossy().into_owned(), sys.clone())
        .err()
        .expect("corrupt single-frame FLAC file must fail");
    assert_eq!(file_err.code(), Some("EIO"));

    // Multi-frame FLAC with one corrupted frame recovers remaining valid frame.
    let partial_flac = build_constant_flac(&[(0, 8192, true), (1, 16384, false)]);
    let recovered = AudioEngine::decode_bytes(partial_flac, Some("flac".to_owned()), sys.clone()).unwrap();
    assert_eq!(recovered.info().frame_count, 16);
    assert!((recovered.samples_f32()[0] - 0.5).abs() < 1e-4);

    // FLAC with STREAMINFO total_samples == 0 (unknown total samples) and corrupt CRC-16 must fail with EIO.
    let mut zero_total_corrupt = build_constant_flac(&[(0, 8192, true)]);
    // Low 36 bits of STREAMINFO packed u64 at bytes 18..26 hold total_samples.
    let packed = u64::from_be_bytes(zero_total_corrupt[18..26].try_into().unwrap()) & !((1_u64 << 36) - 1);
    zero_total_corrupt[18..26].copy_from_slice(&packed.to_be_bytes());
    let zero_corrupt_path = dir.path().join("zero_total_corrupt.flac");
    std::fs::write(&zero_corrupt_path, &zero_total_corrupt).unwrap();
    let zero_bytes_err = AudioEngine::decode_bytes(zero_total_corrupt, Some("flac".to_owned()), sys.clone())
        .err()
        .expect("unknown-total-samples corrupt FLAC bytes must fail");
    assert_eq!(zero_bytes_err.code(), Some("EIO"));
    let zero_file_err =
        AudioEngine::decode_file(zero_corrupt_path.to_string_lossy().into_owned(), sys.clone())
            .err()
            .expect("unknown-total-samples corrupt FLAC file must fail");
    assert_eq!(zero_file_err.code(), Some("EIO"));

    // Control: valid FLAC with STREAMINFO total_samples == 0 decodes its audio frame cleanly.
    let mut zero_total_valid = build_constant_flac(&[(0, 8192, false)]);
    zero_total_valid[18..26].copy_from_slice(&packed.to_be_bytes());
    let zero_ok = AudioEngine::decode_bytes(zero_total_valid, Some("flac".to_owned()), sys).unwrap();
    assert_eq!(zero_ok.info().frame_count, 16);
}

#[test]
fn mixer_exact_summation_handles_multi_tier_cancellation_all_120_permutations() {
    fn permute(items: &mut [usize], start: usize, out: &mut Vec<[usize; 5]>) {
        if start == items.len() {
            out.push(items.try_into().unwrap());
            return;
        }
        for i in start..items.len() {
            items.swap(start, i);
            permute(items, start + 1, out);
            items.swap(start, i);
        }
    }

    let g120 = 2.0_f32.powi(120);
    let g60 = 2.0_f32.powi(60);
    let specs: [(f32, f32); 5] = [(1.0, g120), (1.0, g60), (0.5, 1.0), (-1.0, g60), (-1.0, g120)];
    let mut perms = Vec::with_capacity(120);
    let mut seed = [0usize, 1, 2, 3, 4];
    permute(&mut seed, 0, &mut perms);
    assert_eq!(perms.len(), 120);

    let sys = unrestricted_system(None);
    for perm in perms {
        let mut state = MixerState::new(48_000).unwrap();
        let mut mixer = AudioMixer::new(48_000, sys.clone()).unwrap();
        for idx in perm {
            let (sample, gain) = specs[idx];
            state.add_track(&[sample], 48_000, 1, gain, -1.0).unwrap();
            let buf = AudioBuffer::from_pcm_f32(vec![sample], 48_000, 1, "pcm_f32".to_owned()).unwrap();
            mixer.add_track(&buf, Some(gain), Some(-1.0)).unwrap();
        }
        let state_out = state.render_frames(1).unwrap();
        let mixer_out = mixer.render_frames(1).unwrap();
        assert_eq!(state_out, vec![0.5, 0.0], "MixerState failed for perm {perm:?}");
        assert_eq!(mixer_out, vec![0.5, 0.0], "AudioMixer failed for perm {perm:?}");
    }

    // Centered pan (pan = 0.0) with extreme gain 2^60: exact two_prod prevents pan-gain rounding
    // from leaking a +32 residual when (0.75, -0.5, -0.25) cancel across all 6 permutations.
    let pan_samples: [f32; 3] = [0.75, -0.5, -0.25];
    let perms3: [[usize; 3]; 6] = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
    for perm in perms3 {
        let mut state = MixerState::new(48_000).unwrap();
        let mut mixer = AudioMixer::new(48_000, sys.clone()).unwrap();
        for idx in perm {
            let sample = pan_samples[idx];
            state.add_track(&[sample], 48_000, 1, g60, 0.0).unwrap();
            let buf = AudioBuffer::from_pcm_f32(vec![sample], 48_000, 1, "pcm_f32".to_owned()).unwrap();
            mixer.add_track(&buf, Some(g60), Some(0.0)).unwrap();
        }
        let state_out = state.render_frames(1).unwrap();
        let mixer_out = mixer.render_frames(1).unwrap();
        assert_eq!(state_out, vec![0.0, 0.0], "centered pan MixerState failed for perm {perm:?}");
        assert_eq!(mixer_out, vec![0.0, 0.0], "centered pan AudioMixer failed for perm {perm:?}");
    }
}

fn build_log_pcm_wav(format_tag: u16, channels: u16, data: &[u8]) -> Vec<u8> {
    let sample_rate: u32 = 8_000;
    let block_align: u16 = channels;
    let byte_rate: u32 = sample_rate * u32::from(block_align);
    let data_len = u32::try_from(data.len()).unwrap();
    let pad = data.len() & 1;
    // fmt chunk is 18 bytes (WAVEFORMATEX with cbSize = 0) -> 26 bytes incl header.
    let riff_size = u32::try_from(4 + 26 + 8 + data.len() + pad).unwrap();

    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&18_u32.to_le_bytes());
    out.extend_from_slice(&format_tag.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&8_u16.to_le_bytes()); // bits_per_sample
    out.extend_from_slice(&0_u16.to_le_bytes()); // cbSize
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(data);
    if pad == 1 {
        out.push(0);
    }
    out
}

#[test]
fn alaw_and_mulaw_wav_frame_alignment_is_enforced() {
    const GUID_ALAW: [u8; 16] = [
        0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
    ];
    const GUID_MULAW: [u8; 16] = [
        0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
    ];

    let sys = unrestricted_system(None);
    for (format_tag, ext_guid) in [(0x0006_u16, GUID_ALAW), (0x0007_u16, GUID_MULAW)] {
        // 2-channel: 2 bytes (1 frame) and 4 bytes (2 frames) decode cleanly; 3 bytes -> EIO.
        let wav2 = build_log_pcm_wav(format_tag, 2, &[0x55, 0xD5]);
        let wav3 = build_log_pcm_wav(format_tag, 2, &[0x55, 0xD5, 0x55]);
        let wav4 = build_log_pcm_wav(format_tag, 2, &[0x55, 0xD5, 0x2A, 0xAA]);

        let dec2 = AudioEngine::decode_bytes(wav2, Some("wav".to_owned()), sys.clone()).unwrap();
        assert_eq!(dec2.info().frame_count, 1);
        let dec4 = AudioEngine::decode_bytes(wav4, Some("wav".to_owned()), sys.clone()).unwrap();
        assert_eq!(dec4.info().frame_count, 2);
        let err3 = AudioEngine::decode_bytes(wav3, Some("wav".to_owned()), sys.clone())
            .err()
            .unwrap_or_else(|| panic!("unaligned 3-byte stereo format 0x{format_tag:04x} WAV must fail"));
        assert_eq!(err3.code(), Some("EIO"));

        // Mono odd-length (3 bytes + RIFF 1-byte zero pad) decodes cleanly to 3 frames.
        let mono3 = build_log_pcm_wav(format_tag, 1, &[0x55, 0xD5, 0x2A]);
        let dec_mono3 = AudioEngine::decode_bytes(mono3, Some("wav".to_owned()), sys.clone()).unwrap();
        assert_eq!(dec_mono3.info().frame_count, 3);

        // Equivalent 8-bit WAVE_FORMAT_EXTENSIBLE A-law (0x06) and u-law (0x07) decode identically.
        let ext2 = build_extensible_wav(2, 8, 0x3, ext_guid, &[0x55, 0xD5]);
        let ext3 = build_extensible_wav(2, 8, 0x3, ext_guid, &[0x55, 0xD5, 0x55]);
        let ext4 = build_extensible_wav(2, 8, 0x3, ext_guid, &[0x55, 0xD5, 0x2A, 0xAA]);
        let ext_mono3 = build_extensible_wav(1, 8, 0x4, ext_guid, &[0x55, 0xD5, 0x2A]);

        let ext_dec2 = AudioEngine::decode_bytes(ext2, Some("wav".to_owned()), sys.clone()).unwrap();
        assert_eq!(ext_dec2.info().frame_count, 1);
        assert_eq!(ext_dec2.samples_f32(), dec2.samples_f32());

        let ext_dec4 = AudioEngine::decode_bytes(ext4, Some("wav".to_owned()), sys.clone()).unwrap();
        assert_eq!(ext_dec4.info().frame_count, 2);
        assert_eq!(ext_dec4.samples_f32(), dec4.samples_f32());

        let ext_dec_mono3 =
            AudioEngine::decode_bytes(ext_mono3, Some("wav".to_owned()), sys.clone()).unwrap();
        assert_eq!(ext_dec_mono3.info().frame_count, 3);
        assert_eq!(ext_dec_mono3.samples_f32(), dec_mono3.samples_f32());

        let ext_err3 = AudioEngine::decode_bytes(ext3, Some("wav".to_owned()), sys.clone())
            .err()
            .unwrap_or_else(|| panic!("unaligned extensible format 0x{format_tag:04x} WAV must fail"));
        assert_eq!(ext_err3.code(), Some("EIO"));

        // WAVE_FORMAT_EXTENSIBLE with Samples.wSamplesPerBlock = 1 (offset 38..40) must also decode
        // identically to standard WAVEFORMATEX G.711 and still reject unaligned 3-byte stereo payloads.
        let mut ext_spb1_2 = build_extensible_wav(2, 8, 0x3, ext_guid, &[0x55, 0xD5]);
        ext_spb1_2[38..40].copy_from_slice(&1_u16.to_le_bytes());
        let mut ext_spb1_3 = build_extensible_wav(2, 8, 0x3, ext_guid, &[0x55, 0xD5, 0x55]);
        ext_spb1_3[38..40].copy_from_slice(&1_u16.to_le_bytes());

        let ext_spb1_dec2 = AudioEngine::decode_bytes(ext_spb1_2, Some("wav".to_owned()), sys.clone())
            .unwrap_or_else(|e| panic!("wSamplesPerBlock=1 format 0x{format_tag:04x} failed: {e:?}"));
        assert_eq!(ext_spb1_dec2.info().frame_count, 1);
        assert_eq!(ext_spb1_dec2.samples_f32(), dec2.samples_f32());

        let ext_spb1_err3 = AudioEngine::decode_bytes(ext_spb1_3, Some("wav".to_owned()), sys.clone())
            .err()
            .unwrap_or_else(|| {
                panic!("unaligned 3-byte wSamplesPerBlock=1 format 0x{format_tag:04x} WAV must fail")
            });
        assert_eq!(ext_spb1_err3.code(), Some("EIO"));
    }

    // Streaming mono u-law WAV (RIFF/data = 0xFFFFFFFF) with fact.dwSampleLength = 3 and trailing
    // RIFF zero pad byte must exclude the pad byte (3 silence samples), while fact = 4 must keep
    // the 4th real 0x00 sample (~ -0.98035).
    let build_streaming_mulaw_with_fact = |fact_samples: u32, payload: &[u8]| -> Vec<u8> {
        let base = build_log_pcm_wav(0x0007, 1, &[]);
        // base layout: RIFF(12) + fmt(26) + data(8)
        let mut out = Vec::with_capacity(base.len() + 12 + payload.len());
        out.extend_from_slice(&base[..38]); // RIFF(12) + fmt(26)
        out[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        out.extend_from_slice(b"fact");
        out.extend_from_slice(&4_u32.to_le_bytes());
        out.extend_from_slice(&fact_samples.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&u32::MAX.to_le_bytes());
        out.extend_from_slice(payload);
        out
    };

    let padded_3_silence = build_streaming_mulaw_with_fact(3, &[0xFF, 0xFF, 0xFF, 0x00]);
    let dec_padded_3 = AudioEngine::decode_bytes(padded_3_silence, Some("wav".to_owned()), sys.clone())
        .expect("streaming mono u-law WAV with fact=3 + RIFF zero pad must decode");
    assert_eq!(dec_padded_3.info().frame_count, 3);
    assert!(
        dec_padded_3.samples_f32().iter().all(|&s| s == 0.0),
        "expected 3 silence samples, got {:?}",
        dec_padded_3.samples_f32()
    );

    let real_4_samples = build_streaming_mulaw_with_fact(4, &[0xFF, 0xFF, 0xFF, 0x00]);
    let dec_real_4 = AudioEngine::decode_bytes(real_4_samples, Some("wav".to_owned()), sys.clone())
        .expect("streaming mono u-law WAV with fact=4 must preserve 4th 0x00 sample");
    assert_eq!(dec_real_4.info().frame_count, 4);
    assert_eq!(&dec_real_4.samples_f32()[..3], &[0.0, 0.0, 0.0]);
    assert!(
        (dec_real_4.samples_f32()[3] - (-32124.0_f32 / 32768.0_f32)).abs() < 1e-4,
        "4th u-law 0x00 sample must be preserved, got {:?}",
        dec_real_4.samples_f32()
    );

    // Streaming mono PCM8 WAV (RIFF/data = 0xFFFFFFFF) with [0x80, 0x80, 0x80, 0x00]:
    // fact=3 excludes RIFF zero pad -> 3 silence frames; fact=4 or no fact keeps 4th -1.0 sample.
    let dir = tempdir().unwrap();
    let file_sys = dir_scoped_system(dir.path());
    let build_streaming_pcm8_wav = |fact_samples: Option<u32>, payload: &[u8]| -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&u32::MAX.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16_u32.to_le_bytes());
        out.extend_from_slice(&1_u16.to_le_bytes()); // PCM
        out.extend_from_slice(&1_u16.to_le_bytes()); // mono
        out.extend_from_slice(&8_000_u32.to_le_bytes());
        out.extend_from_slice(&8_000_u32.to_le_bytes());
        out.extend_from_slice(&1_u16.to_le_bytes()); // block_align
        out.extend_from_slice(&8_u16.to_le_bytes()); // bits_per_sample
        if let Some(n) = fact_samples {
            out.extend_from_slice(b"fact");
            out.extend_from_slice(&4_u32.to_le_bytes());
            out.extend_from_slice(&n.to_le_bytes());
        }
        out.extend_from_slice(b"data");
        out.extend_from_slice(&u32::MAX.to_le_bytes());
        out.extend_from_slice(payload);
        out
    };

    for (label, fact_opt, expected_frames, expect_neg_one_tail) in [
        ("fact3", Some(3_u32), 3_u64, false),
        ("fact4", Some(4_u32), 4_u64, true),
        ("no_fact", None, 4_u64, true),
    ] {
        let wav = build_streaming_pcm8_wav(fact_opt, &[0x80, 0x80, 0x80, 0x00]);
        let path = dir.path().join(format!("streaming_pcm8_{label}.wav"));
        std::fs::write(&path, &wav).unwrap();

        for dec in [
            AudioEngine::decode_bytes(wav, Some("wav".to_owned()), file_sys.clone()).unwrap(),
            AudioEngine::decode_file(path.to_string_lossy().into_owned(), file_sys.clone()).unwrap(),
        ] {
            assert_eq!(dec.info().frame_count, expected_frames, "pcm8 {label}");
            assert_eq!(&dec.samples_f32()[..3], &[0.0, 0.0, 0.0], "pcm8 {label}");
            if expect_neg_one_tail {
                assert!(
                    (dec.samples_f32()[3] - (-1.0_f32)).abs() < 1e-6,
                    "pcm8 {label} must keep -1.0 tail sample, got {:?}",
                    dec.samples_f32()
                );
            }
        }
    }

    // Extensible mono PCM8 streaming WAV with fact=3 also strips RIFF zero padding byte.
    const GUID_PCM: [u8; 16] = [
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
    ];
    let mut ext_pcm8 = build_extensible_wav(1, 8, 0x4, GUID_PCM, &[]);
    // Replace data chunk at end with fact(3) + streaming data(0xFFFFFFFF) + [0x80, 0x80, 0x80, 0x00]
    let data_pos = ext_pcm8.len() - 8;
    ext_pcm8.truncate(data_pos);
    ext_pcm8[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    ext_pcm8.extend_from_slice(b"fact");
    ext_pcm8.extend_from_slice(&4_u32.to_le_bytes());
    ext_pcm8.extend_from_slice(&3_u32.to_le_bytes());
    ext_pcm8.extend_from_slice(b"data");
    ext_pcm8.extend_from_slice(&u32::MAX.to_le_bytes());
    ext_pcm8.extend_from_slice(&[0x80, 0x80, 0x80, 0x00]);
    let dec_ext_pcm8 = AudioEngine::decode_bytes(ext_pcm8, Some("wav".to_owned()), sys).unwrap();
    assert_eq!(dec_ext_pcm8.info().frame_count, 3);
    assert_eq!(dec_ext_pcm8.samples_f32(), &[0.0, 0.0, 0.0]);
}

#[test]
fn ima_adpcm_wav_honors_fact_sample_length_within_last_block() {
    let dir = tempdir().unwrap();
    let sys = dir_scoped_system(dir.path());

    // Build a standard 8 kHz mono 4-bit IMA ADPCM WAV with 1 complete 256-byte block (505 samples).
    let mut block = vec![0u8; 256];
    block[0..2].copy_from_slice(&1024_i16.to_le_bytes()); // initial predictor
    block[2] = 10; // valid step index in 0..=88
    block[3] = 0; // reserved
    for (idx, b) in block[4..].iter_mut().enumerate() {
        *b = ((idx % 7) as u8) | (((idx % 5) as u8) << 4);
    }

    let build_ima_adpcm_wav =
        |block_align: u16, samples_per_block: u16, fact_frames: Option<u32>, data: &[u8]| -> Vec<u8> {
            let mut chunks = Vec::new();
            chunks.extend_from_slice(b"fmt ");
            chunks.extend_from_slice(&20_u32.to_le_bytes());
            chunks.extend_from_slice(&0x0011_u16.to_le_bytes()); // WAVE_FORMAT_ADPCM_IMA
            chunks.extend_from_slice(&1_u16.to_le_bytes()); // mono
            chunks.extend_from_slice(&8_000_u32.to_le_bytes());
            chunks.extend_from_slice(&4_055_u32.to_le_bytes()); // avg bytes/sec
            chunks.extend_from_slice(&block_align.to_le_bytes());
            chunks.extend_from_slice(&4_u16.to_le_bytes()); // bits_per_sample
            chunks.extend_from_slice(&2_u16.to_le_bytes()); // cbSize
            chunks.extend_from_slice(&samples_per_block.to_le_bytes());
            if let Some(n) = fact_frames {
                chunks.extend_from_slice(b"fact");
                chunks.extend_from_slice(&4_u32.to_le_bytes());
                chunks.extend_from_slice(&n.to_le_bytes());
            }
            chunks.extend_from_slice(b"data");
            chunks.extend_from_slice(&(data.len() as u32).to_le_bytes());
            chunks.extend_from_slice(data);
            if data.len() % 2 == 1 {
                chunks.push(0);
            }

            let mut out = Vec::with_capacity(12 + chunks.len());
            out.extend_from_slice(b"RIFF");
            out.extend_from_slice(&((4 + chunks.len()) as u32).to_le_bytes());
            out.extend_from_slice(b"WAVE");
            out.extend_from_slice(&chunks);
            out
        };

    // Incomplete fixed-length ADPCM data (200 bytes < block_align 256) with fact=400 must fail with EIO.
    let incomplete_wav = build_ima_adpcm_wav(256, 505, Some(400), &block[..200]);
    let incomplete_path = dir.path().join("ima_adpcm_incomplete_200.wav");
    std::fs::write(&incomplete_path, &incomplete_wav).unwrap();
    assert_eq!(
        AudioEngine::decode_bytes(incomplete_wav, Some("wav".to_owned()), sys.clone())
            .err()
            .expect("200-byte incomplete ADPCM WAV must fail via bytes")
            .code(),
        Some("EIO")
    );
    assert_eq!(
        AudioEngine::decode_file(incomplete_path.to_string_lossy().into_owned(), sys.clone())
            .err()
            .expect("200-byte incomplete ADPCM WAV must fail via file")
            .code(),
        Some("EIO")
    );

    for (label, fact_opt, expected_frames, expected_ms) in [
        ("fact400", Some(400_u32), 400_u64, 50.0_f64),
        ("fact505", Some(505_u32), 505_u64, 63.125_f64),
        ("no_fact", None, 505_u64, 63.125_f64),
    ] {
        let wav = build_ima_adpcm_wav(256, 505, fact_opt, &block);
        let path = dir.path().join(format!("ima_adpcm_{label}.wav"));
        std::fs::write(&path, &wav).unwrap();

        for dec in [
            AudioEngine::decode_bytes(wav, Some("wav".to_owned()), sys.clone()).unwrap(),
            AudioEngine::decode_file(path.to_string_lossy().into_owned(), sys.clone()).unwrap(),
        ] {
            assert_eq!(dec.info().sample_rate, 8_000, "adpcm {label}");
            assert_eq!(dec.info().channels, 1, "adpcm {label}");
            assert_eq!(dec.info().frame_count, expected_frames, "adpcm {label}");
            assert_eq!(dec.samples_f32().len(), expected_frames as usize, "adpcm {label}");
            assert!(
                (dec.info().duration_ms - expected_ms).abs() < 1e-6,
                "adpcm {label}: expected {expected_ms}ms, got {}ms",
                dec.info().duration_ms
            );
        }
    }

    // Two 512-byte IMA ADPCM blocks (1,017 frames/block, fact=1417 -> 400 valid frames in block 2):
    // block1 corrupt (step_index=89) + block2 valid -> 400 frames matching block2[..400] (50.0 ms);
    // block1 valid + block2 corrupt -> 1,017 frames (127.125 ms);
    // both valid -> 1,417 frames (177.125 ms).
    let make_512_block = |predictor: i16, step_index: u8, salt: usize| -> Vec<u8> {
        let mut blk = vec![0u8; 512];
        blk[0..2].copy_from_slice(&predictor.to_le_bytes());
        blk[2] = step_index;
        blk[3] = 0;
        for (idx, b) in blk[4..].iter_mut().enumerate() {
            *b = (((idx + salt) % 7) as u8) | ((((idx + salt) % 5) as u8) << 4);
        }
        blk
    };
    let blk1_ok = make_512_block(512, 8, 1);
    let blk1_bad = make_512_block(512, 89, 1);
    let blk2_ok = make_512_block(1536, 12, 3);
    let blk2_bad = make_512_block(1536, 89, 3);

    let mut both_ok_data = blk1_ok.clone();
    both_ok_data.extend_from_slice(&blk2_ok);
    let both_ok_wav = build_ima_adpcm_wav(512, 1017, Some(1417), &both_ok_data);
    let both_ok_path = dir.path().join("ima_adpcm_2blk_both_ok.wav");
    std::fs::write(&both_ok_path, &both_ok_wav).unwrap();
    let both_ok_dec = AudioEngine::decode_bytes(both_ok_wav, Some("wav".to_owned()), sys.clone()).unwrap();
    let both_ok_file =
        AudioEngine::decode_file(both_ok_path.to_string_lossy().into_owned(), sys.clone()).unwrap();
    assert_eq!(both_ok_dec.info().frame_count, 1417);
    assert_eq!(both_ok_file.info().frame_count, 1417);
    assert!((both_ok_dec.info().duration_ms - 177.125).abs() < 1e-6);

    let mut first_bad_data = blk1_bad;
    first_bad_data.extend_from_slice(&blk2_ok);
    let first_bad_wav = build_ima_adpcm_wav(512, 1017, Some(1417), &first_bad_data);
    let first_bad_path = dir.path().join("ima_adpcm_2blk_first_bad.wav");
    std::fs::write(&first_bad_path, &first_bad_wav).unwrap();
    for dec in [
        AudioEngine::decode_bytes(first_bad_wav, Some("wav".to_owned()), sys.clone()).unwrap(),
        AudioEngine::decode_file(first_bad_path.to_string_lossy().into_owned(), sys.clone()).unwrap(),
    ] {
        assert_eq!(dec.info().frame_count, 400);
        assert!((dec.info().duration_ms - 50.0).abs() < 1e-6);
        assert_eq!(dec.samples_f32(), &both_ok_dec.samples_f32()[1017..1417]);
    }

    let mut second_bad_data = blk1_ok;
    second_bad_data.extend_from_slice(&blk2_bad);
    let second_bad_wav = build_ima_adpcm_wav(512, 1017, Some(1417), &second_bad_data);
    let second_bad_path = dir.path().join("ima_adpcm_2blk_second_bad.wav");
    std::fs::write(&second_bad_path, &second_bad_wav).unwrap();
    for dec in [
        AudioEngine::decode_bytes(second_bad_wav, Some("wav".to_owned()), sys.clone()).unwrap(),
        AudioEngine::decode_file(second_bad_path.to_string_lossy().into_owned(), sys.clone()).unwrap(),
    ] {
        assert_eq!(dec.info().frame_count, 1017);
        assert!((dec.info().duration_ms - 127.125).abs() < 1e-6);
        assert_eq!(dec.samples_f32(), &both_ok_dec.samples_f32()[..1017]);
    }

    // Two 256-byte IMA ADPCM blocks (505 frames/block, fact=905) packed by Symphonia into ONE
    // multi-block packet (1152 / 505 = 2 blocks/packet): verify all 4 combinations via bytes & file.
    let make_256_block = |predictor: i16, step_index: u8, salt: usize| -> Vec<u8> {
        let mut blk = vec![0u8; 256];
        blk[0..2].copy_from_slice(&predictor.to_le_bytes());
        blk[2] = step_index;
        blk[3] = 0;
        for (idx, b) in blk[4..].iter_mut().enumerate() {
            *b = (((idx + salt) % 7) as u8) | ((((idx + salt) % 5) as u8) << 4);
        }
        blk
    };
    let p_blk1_ok = make_256_block(640, 9, 2);
    let p_blk1_bad = make_256_block(640, 89, 2);
    let p_blk2_ok = make_256_block(1920, 14, 5);
    let p_blk2_bad = make_256_block(1920, 89, 5);

    let mut packed_ok_data = p_blk1_ok.clone();
    packed_ok_data.extend_from_slice(&p_blk2_ok);
    let packed_ok_wav = build_ima_adpcm_wav(256, 505, Some(905), &packed_ok_data);
    let packed_ok_path = dir.path().join("ima_adpcm_packed_both_ok.wav");
    std::fs::write(&packed_ok_path, &packed_ok_wav).unwrap();
    let packed_ok_dec =
        AudioEngine::decode_bytes(packed_ok_wav, Some("wav".to_owned()), sys.clone()).unwrap();
    let packed_ok_file =
        AudioEngine::decode_file(packed_ok_path.to_string_lossy().into_owned(), sys.clone()).unwrap();
    assert_eq!(packed_ok_dec.info().frame_count, 905);
    assert_eq!(packed_ok_file.info().frame_count, 905);
    assert_eq!(packed_ok_file.samples_f32(), packed_ok_dec.samples_f32());

    let mut packed_first_bad = p_blk1_bad.clone();
    packed_first_bad.extend_from_slice(&p_blk2_ok);
    let packed_first_bad_wav = build_ima_adpcm_wav(256, 505, Some(905), &packed_first_bad);
    let packed_first_bad_path = dir.path().join("ima_adpcm_packed_first_bad.wav");
    std::fs::write(&packed_first_bad_path, &packed_first_bad_wav).unwrap();
    for dec in [
        AudioEngine::decode_bytes(packed_first_bad_wav, Some("wav".to_owned()), sys.clone()).unwrap(),
        AudioEngine::decode_file(packed_first_bad_path.to_string_lossy().into_owned(), sys.clone()).unwrap(),
    ] {
        assert_eq!(dec.info().frame_count, 400);
        assert!((dec.info().duration_ms - 50.0).abs() < 1e-6);
        assert_eq!(dec.samples_f32(), &packed_ok_dec.samples_f32()[505..905]);
    }

    let mut packed_second_bad = p_blk1_ok;
    packed_second_bad.extend_from_slice(&p_blk2_bad);
    let packed_second_bad_wav = build_ima_adpcm_wav(256, 505, Some(905), &packed_second_bad);
    let packed_second_bad_path = dir.path().join("ima_adpcm_packed_second_bad.wav");
    std::fs::write(&packed_second_bad_path, &packed_second_bad_wav).unwrap();
    for dec in [
        AudioEngine::decode_bytes(packed_second_bad_wav, Some("wav".to_owned()), sys.clone()).unwrap(),
        AudioEngine::decode_file(packed_second_bad_path.to_string_lossy().into_owned(), sys.clone()).unwrap(),
    ] {
        assert_eq!(dec.info().frame_count, 505);
        assert!((dec.info().duration_ms - 63.125).abs() < 1e-6);
        assert_eq!(dec.samples_f32(), &packed_ok_dec.samples_f32()[..505]);
    }

    let mut packed_both_bad = p_blk1_bad;
    packed_both_bad.extend_from_slice(&p_blk2_bad);
    let packed_both_bad_wav = build_ima_adpcm_wav(256, 505, Some(905), &packed_both_bad);
    let packed_both_bad_path = dir.path().join("ima_adpcm_packed_both_bad.wav");
    std::fs::write(&packed_both_bad_path, &packed_both_bad_wav).unwrap();
    assert_eq!(
        AudioEngine::decode_bytes(packed_both_bad_wav, Some("wav".to_owned()), sys.clone())
            .err()
            .expect("all-corrupt packed ADPCM WAV must fail via bytes")
            .code(),
        Some("EIO")
    );
    assert_eq!(
        AudioEngine::decode_file(packed_both_bad_path.to_string_lossy().into_owned(), sys)
            .err()
            .expect("all-corrupt packed ADPCM WAV must fail via file")
            .code(),
        Some("EIO")
    );
}

#[test]
fn waveform_and_spectrum_multichannel_exact_summation_is_order_independent() {
    let a = 2.0_f32.powi(60);
    let frames = 1024usize;
    let sr = 48_000_u32;
    let perms: [[usize; 3]; 6] = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
    let expected_rms = 1.0_f32 / 3.0_f32;
    let expected_nyquist_db = (20.0_f64 * (1.0_f64 / 3.0_f64).log10()) as f32;

    for perm in perms {
        let mut pcm = Vec::with_capacity(frames * 3);
        let mut silent_pcm = Vec::with_capacity(frames * 3);
        for i in 0..frames {
            let sig = if i % 2 == 0 { 1.0_f32 } else { -1.0_f32 };
            let vals = [a, sig, -a];
            let zero_vals = [a, 0.0_f32, -a];
            for &idx in &perm {
                pcm.push(vals[idx]);
                silent_pcm.push(zero_vals[idx]);
            }
        }

        let wf = compute_waveform(&pcm, 3, 8).unwrap();
        for (b_idx, &r) in wf.rms.iter().enumerate() {
            assert!(
                (r - expected_rms).abs() < 1e-5,
                "perm={perm:?} bucket {b_idx}: expected rms~{expected_rms}, got {r}"
            );
        }

        let spec = compute_spectrum(&pcm, sr, 3, 0, frames as u32).unwrap();
        assert!(
            (spec.dominant_hz - 24_000.0).abs() < 1e-3,
            "perm={perm:?}: expected dominant_hz=24000, got {}",
            spec.dominant_hz
        );
        let nyq_db = *spec.magnitudes_db.last().unwrap();
        assert!(
            (nyq_db - expected_nyquist_db).abs() < 0.05,
            "perm={perm:?}: expected nyquist ~{expected_nyquist_db} dBFS, got {nyq_db}"
        );

        // Exact-cancellation silence contrast.
        let silent_wf = compute_waveform(&silent_pcm, 3, 8).unwrap();
        assert!(
            silent_wf.rms.iter().all(|&r| r == 0.0),
            "perm={perm:?}: silent rms must be 0, got {:?}",
            silent_wf.rms
        );
        let silent_spec = compute_spectrum(&silent_pcm, sr, 3, 0, frames as u32).unwrap();
        assert_eq!(silent_spec.dominant_hz, 0.0, "perm={perm:?}: silent dominant_hz must be 0");
    }
}

#[test]
fn resample_and_mixer_handle_extreme_f32_max_without_nan() {
    // Direct 2x upsampling of f32::MAX and -f32::MAX must remain finite without NaN overflow.
    let pos_up = resample_interleaved(&[f32::MAX], 16_000, 32_000, 1).unwrap();
    assert_eq!(pos_up.len(), 2);
    assert!(pos_up.iter().all(|s| s.is_finite()), "pos_up={pos_up:?}");
    assert!(pos_up[0] > 0.0, "pos_up={pos_up:?}");

    let neg_up = resample_interleaved(&[-f32::MAX], 16_000, 32_000, 1).unwrap();
    assert_eq!(neg_up.len(), 2);
    assert!(neg_up.iter().all(|s| s.is_finite()), "neg_up={neg_up:?}");
    assert!(neg_up[0] < 0.0, "neg_up={neg_up:?}");

    // Mixing a normal 32 kHz track with a zero-gain resampled 16 kHz f32::MAX track in either order
    // must preserve the normal track's [0.25, 0.0] output.
    for normal_first in [true, false] {
        let mut mixer = MixerState::new(32_000).unwrap();
        if normal_first {
            mixer.add_track(&[0.25], 32_000, 1, 1.0, -1.0).unwrap();
            mixer.add_track(&[f32::MAX], 16_000, 1, 0.0, -1.0).unwrap();
        } else {
            mixer.add_track(&[f32::MAX], 16_000, 1, 0.0, -1.0).unwrap();
            mixer.add_track(&[0.25], 32_000, 1, 1.0, -1.0).unwrap();
        }
        let out = mixer.render_frames(1).unwrap();
        assert_eq!(out, vec![0.25, 0.0], "normal_first={normal_first}");
    }

    // Per-channel extreme scaling: an f32::MAX left channel must not underflow a quiet 1.0e-8 right
    // channel during resampling when hard-panned right with gain 1.0e8.
    let quiet_only: Vec<f32> = (0..512).flat_map(|_| [0.0_f32, 1.0e-8_f32]).collect();
    let extreme_left: Vec<f32> = (0..512).flat_map(|_| [f32::MAX, 1.0e-8_f32]).collect();

    let mut mixer_ref = MixerState::new(32_000).unwrap();
    mixer_ref.add_track(&quiet_only, 16_000, 2, 1.0e8, 1.0).unwrap();
    let out_ref = mixer_ref.render_frames(1024).unwrap();

    let mut mixer_ext = MixerState::new(32_000).unwrap();
    mixer_ext.add_track(&extreme_left, 16_000, 2, 1.0e8, 1.0).unwrap();
    let out_ext = mixer_ext.render_frames(1024).unwrap();

    for frame_idx in 256..768 {
        let l_ref = out_ref[frame_idx * 2];
        let r_ref = out_ref[frame_idx * 2 + 1];
        let l_ext = out_ext[frame_idx * 2];
        let r_ext = out_ext[frame_idx * 2 + 1];
        assert_eq!(l_ref, 0.0, "reference left channel must be zero at frame {frame_idx}");
        assert_eq!(l_ext, 0.0, "extreme left channel must be zero at frame {frame_idx}");
        assert!(
            r_ext > 0.9,
            "right channel amplitude must exceed 0.9 at frame {frame_idx}, got {r_ext}"
        );
        assert!(
            (r_ext - r_ref).abs() < 1e-6,
            "right channel mismatch at frame {frame_idx}: ext={r_ext}, ref={r_ref}"
        );
    }

    // Same-channel extreme + quiet signal: an f32::MAX first sample in a mono 16 kHz track
    // must not underflow subsequent 1.0e-8 samples during 16 -> 32 kHz resampling via Async<f64>.
    let quiet_mono = vec![1.0e-8_f32; 512];
    let mut extreme_first_mono = vec![1.0e-8_f32; 512];
    extreme_first_mono[0] = f32::MAX;

    let mut mixer_mono_ref = MixerState::new(32_000).unwrap();
    mixer_mono_ref
        .add_track(&quiet_mono, 16_000, 1, 1.0e8, -1.0)
        .unwrap();
    let mono_ref_out = mixer_mono_ref.render_frames(1024).unwrap();

    let mut mixer_mono_ext = MixerState::new(32_000).unwrap();
    mixer_mono_ext
        .add_track(&extreme_first_mono, 16_000, 1, 1.0e8, -1.0)
        .unwrap();
    let mono_ext_out = mixer_mono_ext.render_frames(1024).unwrap();

    for frame_idx in 256..768 {
        let l_ref = mono_ref_out[frame_idx * 2];
        let l_ext = mono_ext_out[frame_idx * 2];
        assert!(
            l_ref > 0.9 && l_ext > 0.9,
            "mono left channel must exceed 0.9 at frame {frame_idx}: ref={l_ref}, ext={l_ext}"
        );
        assert!(
            (l_ext - l_ref).abs() < 1e-5,
            "same-channel extreme resample mismatch at frame {frame_idx}: ext={l_ext}, ref={l_ref}"
        );
    }
}

fn capture_audio_waveform_bars(
    peaks: Option<nsh_audio::WaveformPeaks>,
    spectrum: Option<nsh_audio::SpectrumFrame>,
    progress: f32,
) -> Vec<(f32, nsh_core::Color)> {
    use std::time::Duration;

    use nsh_core::MountItem;
    use nsh_core::canvas::{CanvasOp, Num, Paint};

    let config = EngineConfig::new(nsh_testing::windowed_root_with::<nsh_audio::AudioWaveform>(move || {
        nsh_audio::AudioWaveformProps {
            peaks: peaks.clone().into(),
            spectrum: spectrum.clone().into(),
            progress: progress.into(),
            width: 320.0.into(),
            height: 100.0.into(),
            bar_color: None.into(),
            progress_color: None.into(),
        }
    }));

    let (_engine, rx) = nsh_testing::start(config).expect("start headless engine");
    for _ in 0..16 {
        let batch = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("receive mount batch");
        for item in batch.items {
            if let MountItem::Canvas { drawing, .. } = item {
                let mut current_color = nsh_core::Color::rgba(0, 0, 0, 0);
                let mut bars = Vec::new();
                for op in &drawing.ops {
                    match op {
                        CanvasOp::FillStyle(Paint::Color(color)) => current_color = *color,
                        CanvasOp::FillRect([_, _, Num::Const(_w), Num::Const(h)]) => {
                            bars.push((*h, current_color));
                        },
                        _ => {},
                    }
                }
                // Drop trailing playback cursor rect (height == canvas height 100.0).
                if let Some(_cursor) = bars.pop() {
                    return bars;
                }
            }
        }
    }
    panic!("no Canvas MountItem captured from AudioWaveform");
}

fn capture_audio_waveform_bar_heights(
    peaks: Option<nsh_audio::WaveformPeaks>,
    spectrum: Option<nsh_audio::SpectrumFrame>,
) -> Vec<f32> {
    capture_audio_waveform_bars(peaks, spectrum, 0.0)
        .into_iter()
        .map(|(h, _)| h)
        .collect()
}

#[test]
fn headless_audio_waveform_progress_colors_exact_played_buckets() {
    let idle: nsh_core::Color = nsh_core::prelude::rgba(0x94A3_B8FF).into();
    let active: nsh_core::Color = nsh_core::prelude::rgba(0x38BD_F8FF).into();

    let two_buckets = nsh_audio::WaveformPeaks {
        buckets: vec![0.5, 0.8],
        peak: 0.8,
        rms: vec![0.5, 0.8],
    };
    for (progress, expected_active) in [(0.0_f32, 0usize), (0.5_f32, 1usize), (1.0_f32, 2usize)] {
        let bars = capture_audio_waveform_bars(Some(two_buckets.clone()), None, progress);
        assert_eq!(bars.len(), 2, "progress={progress}");
        let active_count = bars.iter().filter(|(_, c)| *c == active).count();
        let idle_count = bars.iter().filter(|(_, c)| *c == idle).count();
        assert_eq!(active_count, expected_active, "progress={progress}, bars={bars:?}");
        assert_eq!(idle_count, 2 - expected_active, "progress={progress}, bars={bars:?}");
    }

    let one_bucket = nsh_audio::WaveformPeaks {
        buckets: vec![0.9],
        peak: 0.9,
        rms: vec![0.9],
    };
    let bars_zero = capture_audio_waveform_bars(Some(one_bucket), None, 0.0);
    assert_eq!(bars_zero.len(), 1);
    assert_eq!(bars_zero[0].1, idle, "single bucket at progress=0.0 must be idle");
}

#[test]
fn headless_audio_waveform_spectrum_renders_low_mid_and_nyquist_peaks() {
    let n = 1024usize;
    let sr = 48_000_u32;

    // Low frequency (~375 Hz, bin 8 -> early bar).
    let low_pcm: Vec<f32> = (0..n)
        .map(|i| (2.0 * PI * 8.0 * (i as f32) / (n as f32)).sin())
        .collect();
    let low_spec = compute_spectrum(&low_pcm, sr, 1, 0, n as u32).unwrap();
    let low_bars = capture_audio_waveform_bar_heights(None, Some(low_spec));
    assert_eq!(low_bars.len(), 64);
    let low_peak_bar = low_bars
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    assert!(low_peak_bar.0 <= 2, "low peak should be in first bars, got {:?}", low_peak_bar);
    assert!(*low_peak_bar.1 > 80.0, "low peak bar height too small: {}", low_peak_bar.1);

    // Mid frequency (6,000 Hz, bin 128 -> bar 16; previously dropped by .take(64)!).
    let mid_pcm: Vec<f32> = (0..n)
        .map(|i| (2.0 * PI * 128.0 * (i as f32) / (n as f32)).sin())
        .collect();
    let mid_spec = compute_spectrum(&mid_pcm, sr, 1, 0, n as u32).unwrap();
    let mid_bars = capture_audio_waveform_bar_heights(None, Some(mid_spec.clone()));
    assert_eq!(mid_bars.len(), 64);
    let mid_peak_bar = mid_bars
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    assert!(
        (15..=17).contains(&mid_peak_bar.0),
        "6 kHz peak should appear around bar 16, got {:?}",
        mid_peak_bar
    );
    assert!(*mid_peak_bar.1 > 80.0, "6 kHz peak bar height too small: {}", mid_peak_bar.1);

    // Nyquist frequency (24,000 Hz, bin 512 -> last bar 63).
    let nyq_pcm: Vec<f32> = (0..n).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
    let nyq_spec = compute_spectrum(&nyq_pcm, sr, 1, 0, n as u32).unwrap();
    let nyq_bars = capture_audio_waveform_bar_heights(None, Some(nyq_spec));
    assert_eq!(nyq_bars.len(), 64);
    let nyq_peak_bar = nyq_bars
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    assert_eq!(nyq_peak_bar.0, 63, "Nyquist peak should appear in last bar 63");
    assert!(*nyq_peak_bar.1 > 80.0, "Nyquist peak bar height too small: {}", nyq_peak_bar.1);

    // Small spectrum (fft_size = 64 -> 33 bins <= 64) keeps 1-to-1 bar rendering.
    let small_spec = compute_spectrum(&low_pcm, sr, 1, 0, 64).unwrap();
    let small_bars = capture_audio_waveform_bar_heights(None, Some(small_spec));
    assert_eq!(small_bars.len(), 33);

    // Priority check: when both `peaks` and `spectrum` are provided, `peaks` takes precedence.
    let peaks = compute_waveform(&low_pcm, 1, 12).unwrap();
    let priority_bars = capture_audio_waveform_bar_heights(Some(peaks), Some(mid_spec));
    assert_eq!(priority_bars.len(), 12);
}

#[cfg(all(target_os = "linux", feature = "device"))]
mod linux_alsa_device_e2e {
    use std::process::Command;

    use super::*;

    fn run_subprocess_case(case_name: &str, alsa_conf_contents: &str) {
        let dir = tempdir().unwrap();
        let conf_path = dir.path().join("alsa.conf");
        std::fs::write(&conf_path, alsa_conf_contents).unwrap();

        let exe = std::env::current_exe().expect("test binary path");
        let output = Command::new(exe)
            .args([
                "--exact",
                &format!("linux_alsa_device_e2e::{case_name}"),
                "--ignored",
                "--nocapture",
            ])
            .env("ALSA_CONFIG_PATH", &conf_path)
            .output()
            .expect("spawn ALSA subprocess test");
        assert!(
            output.status.success(),
            "subprocess case {case_name} failed (status={:?})\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn broken_alsa_config_returns_eio_without_panicking() {
        run_subprocess_case("child_broken_alsa_config", "pcm.!default { broken syntax");
    }

    #[test]
    #[ignore = "invoked in isolated subprocess with ALSA_CONFIG_PATH"]
    fn child_broken_alsa_config() {
        let sys = unrestricted_system(None);
        let js_err = AudioEngine::list_devices(sys).expect_err("broken ALSA config must return error");
        assert_eq!(js_err.code(), Some("EIO"));

        let err = nsh_audio::list_devices().expect_err("broken ALSA config must return AudioError");
        assert!(matches!(err, AudioError::Processing(_)));
    }

    #[test]
    fn alsa_device_ids_default_matching_and_direction_metadata() {
        let conf_with_alpha = r#"
defaults.namehint.showall off
defaults.namehint.basic on
defaults.namehint.extended off
ctl.hw {
    @args [ CARD ]
    @args.CARD {
        type string
    }
    type hw
    card $CARD
}
pcm.alpha {
    type null
    hint {
        show on
        description "Alpha Device"
    }
}
pcm.default {
    type null
    hint {
        show on
        description "Shared Display Name"
    }
}
pcm.beta {
    type null
    hint {
        show on
        description "Shared Display Name"
    }
}
pcm.unopenable {
    type hw
    card 99
    hint {
        show on
        description "Unopenable Device"
    }
}
namehint.pcm {
    out_only "out_only|Playback Only|IOIDOutput"
}
"#;
        run_subprocess_case("child_alsa_metadata_and_default", conf_with_alpha);

        let conf_without_alpha = r#"
defaults.namehint.showall off
defaults.namehint.basic on
defaults.namehint.extended off
ctl.hw {
    @args [ CARD ]
    @args.CARD {
        type string
    }
    type hw
    card $CARD
}
pcm.default {
    type null
    hint {
        show on
        description "Shared Display Name"
    }
}
pcm.beta {
    type null
    hint {
        show on
        description "Shared Display Name"
    }
}
"#;
        run_subprocess_case("child_alsa_stable_id_after_removal", conf_without_alpha);
    }

    #[test]
    #[ignore = "invoked in isolated subprocess with ALSA_CONFIG_PATH"]
    fn child_alsa_metadata_and_default() {
        let devices = nsh_audio::list_devices().expect("enumerate custom ALSA devices");

        let default_dev = devices
            .iter()
            .find(|d| d.id == "alsa:default")
            .unwrap_or_else(|| panic!("expected alsa:default device in {devices:?}"));
        assert!(
            default_dev.is_default,
            "default device must be marked is_default even with custom display name: {default_dev:?}"
        );

        let beta_dev = devices
            .iter()
            .find(|d| d.id == "alsa:beta")
            .unwrap_or_else(|| panic!("expected alsa:beta device in {devices:?}"));
        assert!(
            !beta_dev.is_default,
            "duplicate-name non-default device must not be marked is_default: {beta_dev:?}"
        );

        let out_only = devices
            .iter()
            .find(|d| d.id == "alsa:out_only")
            .unwrap_or_else(|| panic!("expected alsa:out_only device in {devices:?}"));
        assert!(out_only.is_output, "out_only must report output support");
        assert!(
            !out_only.is_input,
            "out_only must report input=false from ALSA direction metadata: {out_only:?}"
        );

        let unopenable = devices
            .iter()
            .find(|d| d.id == "alsa:unopenable")
            .unwrap_or_else(|| panic!("expected alsa:unopenable device in {devices:?}"));
        assert!(
            unopenable.is_input && unopenable.is_output,
            "unopenable PCM must still report direction from metadata without opening device: {unopenable:?}"
        );
    }

    #[test]
    #[ignore = "invoked in isolated subprocess with ALSA_CONFIG_PATH"]
    fn child_alsa_stable_id_after_removal() {
        let devices = nsh_audio::list_devices().expect("enumerate ALSA devices after removal");
        let beta_dev = devices
            .iter()
            .find(|d| d.id == "alsa:beta")
            .expect("alsa:beta must retain stable ID after preceding device removal");
        assert!(!beta_dev.is_default);
    }
}

#[test]
fn dsp_output_size_caps_reject_u32_max_with_einval_without_advancing_mixer_cursor() {
    let sys = unrestricted_system(None);

    // Empty and non-empty AudioBuffer::waveform(u32::MAX) must fail cleanly with EINVAL.
    let empty_wav = encode_wav_pcm16(&[], 48_000, 1).unwrap();
    let empty_buf = AudioEngine::decode_bytes(empty_wav, Some("wav".to_owned()), sys.clone()).unwrap();
    let err_empty = empty_buf
        .waveform(u32::MAX)
        .expect_err("waveform(u32::MAX) on empty buffer must fail");
    assert_eq!(err_empty.code(), Some("EINVAL"));

    let normal_wav = encode_wav_pcm16(&[0.25, -0.5, 0.75, -0.25], 48_000, 1).unwrap();
    let normal_buf = AudioEngine::decode_bytes(normal_wav, Some("wav".to_owned()), sys.clone()).unwrap();
    let err_normal = normal_buf
        .waveform(u32::MAX)
        .expect_err("waveform(u32::MAX) must fail");
    assert_eq!(err_normal.code(), Some("EINVAL"));
    let ok_wf = normal_buf.waveform(4).unwrap();
    assert_eq!(ok_wf.buckets.len(), 4);

    // Empty and populated AudioMixer::render_frames(u32::MAX) must fail with EINVAL without
    // advancing any track cursor.
    let mut empty_mixer = AudioMixer::new(48_000, sys.clone()).unwrap();
    let err_empty_mix = empty_mixer
        .render_frames(u32::MAX)
        .expect_err("empty mixer render_frames(u32::MAX) must fail");
    assert_eq!(err_empty_mix.code(), Some("EINVAL"));

    let mut mixer = AudioMixer::new(48_000, sys).unwrap();
    let track_buf = AudioBuffer::from_pcm_f32(vec![0.5, -0.25], 48_000, 1, "pcm".to_owned()).unwrap();
    mixer.add_track(&track_buf, Some(1.0), Some(-1.0)).unwrap();
    let err_mix = mixer
        .render_frames(u32::MAX)
        .expect_err("populated mixer render_frames(u32::MAX) must fail");
    assert_eq!(err_mix.code(), Some("EINVAL"));

    // Track cursor must remain at frame 0 after rejected render_frames(u32::MAX).
    let rendered = mixer.render_frames(2).unwrap();
    assert_eq!(rendered, vec![0.5, 0.0, -0.25, 0.0]);
}

#[test]
fn single_frame_mp3_with_apev2_binary_dual_mpeg_attachment_decodes_main_track() {
    let dir = tempdir().unwrap();
    let sys = dir_scoped_system(dir.path());
    let main_frame = mpeg1_layer3_mono_frame(0x00);
    let untagged =
        AudioEngine::decode_bytes(main_frame.clone(), Some("mp3".to_owned()), sys.clone()).unwrap();
    assert_eq!(untagged.info().frame_count, 1152);

    // Headerless APEv2 binary attachment (item_flags = 0x02) embedding TWO consecutive valid MPEG frames.
    let mut embedded_two_frames = main_frame.clone();
    embedded_two_frames.extend_from_slice(&main_frame);
    let ape_binary = build_ape_tag_with_flags(2000, false, 0x02, "Cover Art (Front)", &embedded_two_frames);

    let mut mp3 = main_frame;
    mp3.extend_from_slice(&ape_binary);
    let path = dir
        .path()
        .join("single_frame_with_apev2_dual_mpeg_attachment.mp3");
    std::fs::write(&path, &mp3).unwrap();

    for dec in [
        AudioEngine::decode_bytes(mp3, Some("mp3".to_owned()), sys.clone()).unwrap(),
        AudioEngine::decode_file(path.to_string_lossy().into_owned(), sys).unwrap(),
    ] {
        assert_eq!(dec.info().frame_count, 1152);
        assert_eq!(dec.samples_f32(), untagged.samples_f32());
    }
}

#[test]
fn leading_apev2_containing_flac_magic_does_not_bypass_wav_alignment_validation() {
    let dir = tempdir().unwrap();
    let sys = dir_scoped_system(dir.path());
    let valid_wav = encode_wav_pcm16(&[0.25, -0.25, 0.5, -0.5], 48_000, 2).unwrap();
    let leading_apev2 = build_ape_tag(2000, true, "Title", b"fLaC");

    for data_bytes in [400usize, 402, 404] {
        let mut wav = leading_apev2.clone();
        let riff_start = wav.len();
        wav.extend_from_slice(&valid_wav[..44]);
        wav.resize(riff_start + 44 + data_bytes, 0x00);
        let riff_size = u32::try_from(36 + data_bytes).unwrap();
        let data_len = u32::try_from(data_bytes).unwrap();
        wav[riff_start + 4..riff_start + 8].copy_from_slice(&riff_size.to_le_bytes());
        wav[riff_start + 40..riff_start + 44].copy_from_slice(&data_len.to_le_bytes());

        let path = dir.path().join(format!("leading_apev2_flac_{data_bytes}.wav"));
        std::fs::write(&path, &wav).unwrap();

        let bytes_res = AudioEngine::decode_bytes(wav, Some("wav".to_owned()), sys.clone());
        let file_res = AudioEngine::decode_file(path.to_string_lossy().into_owned(), sys.clone());
        if data_bytes == 402 {
            assert_eq!(
                bytes_res
                    .err()
                    .expect("402B stereo WAV behind APEv2(fLaC) must fail via bytes")
                    .code(),
                Some("EIO")
            );
            assert_eq!(
                file_res
                    .err()
                    .expect("402B stereo WAV behind APEv2(fLaC) must fail via file")
                    .code(),
                Some("EIO")
            );
        } else {
            let expected = (data_bytes / 4) as u64;
            assert_eq!(bytes_res.unwrap().info().frame_count, expected);
            assert_eq!(file_res.unwrap().info().frame_count, expected);
        }
    }
}

fn build_vorbis_tone_ogg_segment(
    serial: u32,
    sample_rate: u32,
    channels: u8,
    active_bin: u32,
    packet_count: usize,
) -> Vec<u8> {
    // Identification header (bs0 = 64, bs1 = 64 -> 32 MDCT bins).
    let mut ident = Vec::new();
    ident.push(1);
    ident.extend_from_slice(b"vorbis");
    ident.extend_from_slice(&0_u32.to_le_bytes());
    ident.push(channels);
    ident.extend_from_slice(&sample_rate.to_le_bytes());
    ident.extend_from_slice(&0_u32.to_le_bytes());
    ident.extend_from_slice(&0_u32.to_le_bytes());
    ident.extend_from_slice(&0_u32.to_le_bytes());
    ident.push(0x66);
    ident.push(1);

    let mut comment = Vec::new();
    comment.push(3);
    comment.extend_from_slice(b"vorbis");
    comment.extend_from_slice(&0_u32.to_le_bytes());
    comment.extend_from_slice(&0_u32.to_le_bytes());
    comment.push(1);

    // Setup header: 2 codebooks (book 0 for residue class, book 1 with VQ lookup_type=1 -> {0.0, 1.0}),
    // 1 Floor1 (0 partitions, multiplier=1, rangebits=8 -> constant floor endpoints),
    // 1 Residue0 exciting `active_bin..active_bin+1` via book 1, 1 Mapping0, 1 mode.
    let mut bw = RtlBitWriter::new();
    bw.write_bits(1, 8); // 2 codebooks (count - 1 = 1)

    // Codebook 0: classification book (dim=1, entries=2, lens=[1,1], lookup_type=0)
    bw.write_bits(0x56_4342, 24);
    bw.write_bits(1, 16);
    bw.write_bits(2, 24);
    bw.write_bits(0, 1);
    bw.write_bits(0, 1);
    bw.write_bits(0, 5);
    bw.write_bits(0, 5);
    bw.write_bits(0, 4);

    // Codebook 1: residue VQ book (dim=1, entries=2, lens=[1,1], lookup_type=1, min=0.0, delta=1.0)
    bw.write_bits(0x56_4342, 24);
    bw.write_bits(1, 16);
    bw.write_bits(2, 24);
    bw.write_bits(0, 1);
    bw.write_bits(0, 1);
    bw.write_bits(0, 5);
    bw.write_bits(0, 5);
    bw.write_bits(1, 4); // lookup_type = 1
    bw.write_bits(0x0000_0000, 32); // min = 0.0
    bw.write_bits(0x6280_0001, 32); // delta = 1.0 (Vorbis float32: exp=788, mant=1)
    bw.write_bits(0, 4); // value_bits - 1 = 0 -> 1 bit per multiplicand
    bw.write_bits(0, 1); // sequence_p = false
    bw.write_bits(0, 1); // multiplicands[0] = 0 -> 0.0
    bw.write_bits(1, 1); // multiplicands[1] = 1 -> 1.0

    // 1 time domain transform
    bw.write_bits(0, 6);
    bw.write_bits(0, 16);

    // 1 Floor1 (0 partitions, multiplier=1, rangebits=8)
    bw.write_bits(0, 6);
    bw.write_bits(1, 16);
    bw.write_bits(0, 5); // partitions = 0
    bw.write_bits(0, 2); // multiplier - 1 = 0 (multiplier = 1 -> range = 256 -> 8-bit endpoints)
    bw.write_bits(8, 4); // rangebits = 8

    // 1 Residue0: excites single bin [active_bin, active_bin + 1)
    bw.write_bits(0, 6);
    bw.write_bits(0, 16);
    bw.write_bits(active_bin, 24); // begin
    bw.write_bits(active_bin + 1, 24); // end
    bw.write_bits(0, 24); // partition_size - 1 = 0 -> partition_size = 1
    bw.write_bits(0, 6); // classifications - 1 = 0 -> 1 class
    bw.write_bits(0, 8); // classbook = 0
    bw.write_bits(1, 3); // cascade low bits = 0b001 (pass 0 active)
    bw.write_bits(0, 1); // cascade high flag = false
    bw.write_bits(1, 8); // pass 0 book = codebook 1

    // 1 Mapping0
    bw.write_bits(0, 6);
    bw.write_bits(0, 16);
    bw.write_bits(0, 1); // 1 submap
    bw.write_bits(0, 1); // no coupling
    bw.write_bits(0, 2); // reserved
    bw.write_bits(0, 8); // unused time domain placeholder
    bw.write_bits(0, 8); // floor = 0
    bw.write_bits(0, 8); // residue = 0

    // 1 mode (count - 1 = 0 -> 0 mode bits in audio packets)
    bw.write_bits(0, 6);
    bw.write_bits(0, 1); // block_flag = 0
    bw.write_bits(0, 16); // window_type = 0
    bw.write_bits(0, 16); // transform_type = 0
    bw.write_bits(0, 8); // mapping = 0
    bw.write_bits(1, 1); // framing flag

    let mut setup = Vec::new();
    setup.push(5);
    setup.extend_from_slice(b"vorbis");
    setup.extend_from_slice(&bw.into_bytes());

    // Build real non-zero Vorbis audio packet exciting `active_bin` on every channel.
    let mut pkt_bw = RtlBitWriter::new();
    pkt_bw.write_bits(0, 1); // packet_type = 0 (audio)
    for _ in 0..channels {
        pkt_bw.write_bits(1, 1); // floor1 nonzero = true
        pkt_bw.write_bits(200, 8); // y0 = 200
        pkt_bw.write_bits(200, 8); // y1 = 200
    }
    for _ in 0..channels {
        pkt_bw.write_bits(0, 1); // classbook 0 -> class 0
    }
    for _ in 0..channels {
        pkt_bw.write_bits(1, 1); // codebook 1 -> value 1.0
    }
    let audio_pkt = pkt_bw.into_bytes();
    let packets: Vec<&[u8]> = vec![audio_pkt.as_slice(); packet_count];
    // Each packet after the first produces bs0 / 2 = 32 frames.
    let granule_pos = ((packet_count.saturating_sub(1)) * 32) as u64;

    let mut ogg = Vec::new();
    ogg.extend_from_slice(&ogg_page(0x02, 0, serial, 0, &[&ident]));
    ogg.extend_from_slice(&ogg_page(0x00, 0, serial, 1, &[&comment, &setup]));
    ogg.extend_from_slice(&ogg_page(0x04, granule_pos, serial, 2, &packets));
    ogg
}

#[test]
fn chained_same_format_ogg_vorbis_decodes_sequentially_while_format_change_fails() {
    let dir = tempdir().unwrap();
    let sys = dir_scoped_system(dir.path());

    let seg1 = build_vorbis_tone_ogg_segment(0x1111_2222, 48_000, 1, 4, 5);
    let seg2 = build_vorbis_tone_ogg_segment(0x3333_4444, 48_000, 1, 12, 6);

    let dec1 = AudioEngine::decode_bytes(seg1.clone(), Some("ogg".to_owned()), sys.clone()).unwrap();
    let dec2 = AudioEngine::decode_bytes(seg2.clone(), Some("ogg".to_owned()), sys.clone()).unwrap();
    assert_eq!(dec1.info().frame_count, 4 * 32);
    assert_eq!(dec2.info().frame_count, 5 * 32);
    assert!(
        dec1.samples_f32().iter().any(|s| s.abs() > 1e-3),
        "segment 1 must produce real non-zero Vorbis PCM"
    );
    assert!(
        dec2.samples_f32().iter().any(|s| s.abs() > 1e-3),
        "segment 2 must produce real non-zero Vorbis PCM"
    );
    assert_ne!(
        &dec1.samples_f32()[..64],
        &dec2.samples_f32()[..64],
        "segments with distinct MDCT bins must decode to distinct waveforms"
    );

    let mut expected_pcm = dec1.samples_f32();
    expected_pcm.extend_from_slice(&dec2.samples_f32());

    let mut chained = seg1.clone();
    chained.extend_from_slice(&seg2);
    let chained_path = dir.path().join("chained_vorbis.ogg");
    std::fs::write(&chained_path, &chained).unwrap();

    for dec in [
        AudioEngine::decode_bytes(chained, Some("ogg".to_owned()), sys.clone()).unwrap(),
        AudioEngine::decode_file(chained_path.to_string_lossy().into_owned(), sys.clone()).unwrap(),
    ] {
        assert_eq!(dec.info().sample_rate, 48_000);
        assert_eq!(dec.info().channels, 1);
        assert_eq!(dec.info().frame_count, dec1.info().frame_count + dec2.info().frame_count);
        assert_eq!(dec.samples_f32(), expected_pcm);
    }

    // Incompatible chained segment (different sample rate) must fail with EIO.
    let seg_44k = build_vorbis_tone_ogg_segment(0x5555_6666, 44_100, 1, 4, 4);
    let mut incompatible_chain = seg1;
    incompatible_chain.extend_from_slice(&seg_44k);
    assert_eq!(
        AudioEngine::decode_bytes(incompatible_chain, Some("ogg".to_owned()), sys)
            .err()
            .expect("chained Ogg with sample-rate switch must fail")
            .code(),
        Some("EIO")
    );
}

#[cfg(unix)]
#[test]
fn unix_decode_file_does_not_block_on_fifo_and_decodes_regular_file() {
    use std::time::{Duration, Instant};

    // Run inside an isolated subprocess with a strict wall-clock timeout so any regression back to
    // blocking `File::open` on a writer-less FIFO fails immediately instead of hanging CI.
    let exe = std::env::current_exe().expect("current test binary path");
    let mut child = std::process::Command::new(exe)
        .args([
            "--exact",
            "child_unix_fifo_nonblocking_decode_file",
            "--ignored",
            "--nocapture",
        ])
        .spawn()
        .expect("spawn child_unix_fifo_nonblocking_decode_file");

    let deadline = Instant::now() + Duration::from_secs(10);
    let status = loop {
        if let Some(status) = child.try_wait().expect("poll child status") {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("child_unix_fifo_nonblocking_decode_file timed out (blocked on FIFO open!)");
        }
        std::thread::sleep(Duration::from_millis(25));
    };
    assert!(
        status.success(),
        "child_unix_fifo_nonblocking_decode_file failed with status {status:?}"
    );
}

#[cfg(unix)]
#[test]
#[ignore = "invoked in isolated timeout-protected subprocess by unix_decode_file_does_not_block_on_fifo_and_decodes_regular_file"]
fn child_unix_fifo_nonblocking_decode_file() {
    let dir = tempdir().unwrap();
    let sys = dir_scoped_system(dir.path());

    let wav_bytes = encode_wav_pcm16(&[0.25, -0.5, 0.75, -0.25], 48_000, 1).unwrap();
    let regular_path = dir.path().join("regular.wav");
    std::fs::write(&regular_path, &wav_bytes).unwrap();

    let fifo_path = dir.path().join("no_writer.wav");
    let mkfifo_status = std::process::Command::new("mkfifo")
        .arg(&fifo_path)
        .status()
        .expect("run mkfifo");
    assert!(mkfifo_status.success(), "mkfifo failed: {mkfifo_status:?}");

    // 1. Direct FIFO without any writer must return an error immediately without blocking.
    let fifo_err = AudioEngine::decode_file(fifo_path.to_string_lossy().into_owned(), sys.clone())
        .err()
        .expect("FIFO without writer must be rejected");
    assert!(
        matches!(fifo_err.code(), Some("EINVAL" | "ERR_ACCESS_DENIED")),
        "unexpected FIFO error code: {:?}",
        fifo_err.code()
    );

    // 2. Concurrent swap between regular WAV and writer-less FIFO at the same path must never
    // block and must only ever either return the authorized WAV's frames or reject cleanly.
    let race_path = dir.path().join("race.wav");
    std::fs::hard_link(&regular_path, &race_path).unwrap();
    let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let done_bg = done.clone();
    let dir_bg = dir.path().to_path_buf();
    let swapper = std::thread::spawn(move || {
        let mut toggle = false;
        while !done_bg.load(std::sync::atomic::Ordering::Relaxed) {
            let tmp = dir_bg.join("swap_tmp.wav");
            let _ = std::fs::remove_file(&tmp);
            let src = if toggle {
                dir_bg.join("regular.wav")
            } else {
                dir_bg.join("no_writer.wav")
            };
            if std::fs::hard_link(&src, &tmp).is_ok() {
                let _ = std::fs::rename(&tmp, dir_bg.join("race.wav"));
            }
            toggle = !toggle;
        }
    });

    for _ in 0..80 {
        if let Ok(decoded) = AudioEngine::decode_file(race_path.to_string_lossy().into_owned(), sys.clone()) {
            assert_eq!(decoded.info().frame_count, 4);
        }
    }
    done.store(true, std::sync::atomic::Ordering::Relaxed);
    swapper.join().unwrap();

    // 3. Normal regular WAV control still decodes cleanly.
    let ok = AudioEngine::decode_file(regular_path.to_string_lossy().into_owned(), sys).unwrap();
    assert_eq!(ok.info().frame_count, 4);
}

#[test]
fn empty_wav_data_with_nonzero_fact_returns_eio_across_formats() {
    let dir = tempdir().unwrap();
    let sys = dir_scoped_system(dir.path());

    let build_wav =
        |fmt_payload: &[u8], fact_samples: Option<u32>, streaming: bool, data: &[u8]| -> Vec<u8> {
            let mut chunks = Vec::new();
            chunks.extend_from_slice(b"fmt ");
            chunks.extend_from_slice(&(fmt_payload.len() as u32).to_le_bytes());
            chunks.extend_from_slice(fmt_payload);
            if let Some(n) = fact_samples {
                chunks.extend_from_slice(b"fact");
                chunks.extend_from_slice(&4_u32.to_le_bytes());
                chunks.extend_from_slice(&n.to_le_bytes());
            }
            chunks.extend_from_slice(b"data");
            let data_hdr_len = if streaming { u32::MAX } else { data.len() as u32 };
            chunks.extend_from_slice(&data_hdr_len.to_le_bytes());
            chunks.extend_from_slice(data);

            let riff_len = if streaming {
                u32::MAX
            } else {
                (4 + chunks.len()) as u32
            };
            let mut out = Vec::with_capacity(12 + chunks.len());
            out.extend_from_slice(b"RIFF");
            out.extend_from_slice(&riff_len.to_le_bytes());
            out.extend_from_slice(b"WAVE");
            out.extend_from_slice(&chunks);
            out
        };

    // PCM16 mono 8 kHz
    let mut fmt_pcm = Vec::new();
    fmt_pcm.extend_from_slice(&1_u16.to_le_bytes());
    fmt_pcm.extend_from_slice(&1_u16.to_le_bytes());
    fmt_pcm.extend_from_slice(&8_000_u32.to_le_bytes());
    fmt_pcm.extend_from_slice(&16_000_u32.to_le_bytes());
    fmt_pcm.extend_from_slice(&2_u16.to_le_bytes());
    fmt_pcm.extend_from_slice(&16_u16.to_le_bytes());

    // u-law mono 8 kHz
    let mut fmt_mulaw = Vec::new();
    fmt_mulaw.extend_from_slice(&0x0007_u16.to_le_bytes());
    fmt_mulaw.extend_from_slice(&1_u16.to_le_bytes());
    fmt_mulaw.extend_from_slice(&8_000_u32.to_le_bytes());
    fmt_mulaw.extend_from_slice(&8_000_u32.to_le_bytes());
    fmt_mulaw.extend_from_slice(&1_u16.to_le_bytes());
    fmt_mulaw.extend_from_slice(&8_u16.to_le_bytes());
    fmt_mulaw.extend_from_slice(&0_u16.to_le_bytes());

    // IMA-ADPCM mono 8 kHz (block_align = 256, wSamplesPerBlock = 505)
    let mut fmt_ima = Vec::new();
    fmt_ima.extend_from_slice(&0x0011_u16.to_le_bytes());
    fmt_ima.extend_from_slice(&1_u16.to_le_bytes());
    fmt_ima.extend_from_slice(&8_000_u32.to_le_bytes());
    fmt_ima.extend_from_slice(&4_055_u32.to_le_bytes());
    fmt_ima.extend_from_slice(&256_u16.to_le_bytes());
    fmt_ima.extend_from_slice(&4_u16.to_le_bytes());
    fmt_ima.extend_from_slice(&2_u16.to_le_bytes());
    fmt_ima.extend_from_slice(&505_u16.to_le_bytes());

    // MS-ADPCM mono 8 kHz (cbSize = 32, wSamplesPerBlock = 500, nNumCoef = 7)
    let mut fmt_ms = Vec::new();
    fmt_ms.extend_from_slice(&0x0002_u16.to_le_bytes());
    fmt_ms.extend_from_slice(&1_u16.to_le_bytes());
    fmt_ms.extend_from_slice(&8_000_u32.to_le_bytes());
    fmt_ms.extend_from_slice(&4_096_u32.to_le_bytes());
    fmt_ms.extend_from_slice(&256_u16.to_le_bytes());
    fmt_ms.extend_from_slice(&4_u16.to_le_bytes());
    fmt_ms.extend_from_slice(&32_u16.to_le_bytes()); // cbSize
    fmt_ms.extend_from_slice(&500_u16.to_le_bytes()); // wSamplesPerBlock
    fmt_ms.extend_from_slice(&7_u16.to_le_bytes()); // nNumCoef
    for &(c1, c2) in &[
        (256_i16, 0_i16),
        (512, -256),
        (0, 0),
        (192, 64),
        (240, 0),
        (460, -208),
        (392, -232),
    ] {
        fmt_ms.extend_from_slice(&c1.to_le_bytes());
        fmt_ms.extend_from_slice(&c2.to_le_bytes());
    }

    for (name, fmt) in [
        ("pcm16", fmt_pcm.as_slice()),
        ("mulaw", fmt_mulaw.as_slice()),
        ("ima_adpcm", fmt_ima.as_slice()),
        ("ms_adpcm", fmt_ms.as_slice()),
    ] {
        for streaming in [false, true] {
            let wav = build_wav(fmt, Some(100), streaming, &[]);
            let path = dir.path().join(format!("empty_fact100_{name}_{streaming}.wav"));
            std::fs::write(&path, &wav).unwrap();

            assert_eq!(
                AudioEngine::decode_bytes(wav, Some("wav".to_owned()), sys.clone())
                    .err()
                    .unwrap_or_else(|| panic!("{name} streaming={streaming} bytes must fail"))
                    .code(),
                Some("EIO")
            );
            assert_eq!(
                AudioEngine::decode_file(path.to_string_lossy().into_owned(), sys.clone())
                    .err()
                    .unwrap_or_else(|| panic!("{name} streaming={streaming} file must fail"))
                    .code(),
                Some("EIO")
            );
        }
    }

    // Controls: fact=0 empty WAV (fixed & streaming) succeeds with 0 frames, and non-empty
    // streaming WAV with fact=4 decodes cleanly.
    for streaming in [false, true] {
        let empty_ok = build_wav(&fmt_pcm, Some(0), streaming, &[]);
        let dec = AudioEngine::decode_bytes(empty_ok, Some("wav".to_owned()), sys.clone()).unwrap();
        assert_eq!(dec.info().frame_count, 0);
    }
    let streaming_non_empty = build_wav(&fmt_mulaw, Some(4), true, &[0xFF, 0xFF, 0xFF, 0xFF]);
    let dec_stream = AudioEngine::decode_bytes(streaming_non_empty, Some("wav".to_owned()), sys).unwrap();
    assert_eq!(dec_stream.info().frame_count, 4);
}

#[test]
fn headless_audio_waveform_sanitizes_non_finite_props_and_narrow_width() {
    use std::time::Duration;

    use nsh_core::MountItem;
    use nsh_core::canvas::{CanvasOp, Num, Paint};

    let capture_rects = |peaks: Option<nsh_audio::WaveformPeaks>,
                         progress: f32,
                         width: f32,
                         height: f32|
     -> Vec<([f32; 4], nsh_core::Color)> {
        let config =
            EngineConfig::new(nsh_testing::windowed_root_with::<nsh_audio::AudioWaveform>(move || {
                nsh_audio::AudioWaveformProps {
                    peaks: peaks.clone().into(),
                    spectrum: None.into(),
                    progress: progress.into(),
                    width: width.into(),
                    height: height.into(),
                    bar_color: None.into(),
                    progress_color: None.into(),
                }
            }));
        let (_engine, rx) = nsh_testing::start(config).expect("start headless engine");
        for _ in 0..16 {
            let batch = rx
                .recv_timeout(Duration::from_secs(5))
                .expect("receive mount batch");
            for item in batch.items {
                if let MountItem::Canvas { drawing, .. } = item {
                    let mut color = nsh_core::Color::rgba(0, 0, 0, 0);
                    let mut rects = Vec::new();
                    for op in &drawing.ops {
                        match op {
                            CanvasOp::FillStyle(Paint::Color(c)) => color = *c,
                            CanvasOp::FillRect(
                                [Num::Const(x), Num::Const(y), Num::Const(w), Num::Const(h)],
                            ) => {
                                rects.push(([*x, *y, *w, *h], color));
                            },
                            _ => {},
                        }
                    }
                    if !rects.is_empty() {
                        return rects;
                    }
                }
            }
        }
        panic!("no Canvas MountItem captured from AudioWaveform");
    };

    let idle: nsh_core::Color = nsh_core::prelude::rgba(0x94A3_B8FF).into();
    let two_buckets = nsh_audio::WaveformPeaks {
        buckets: vec![0.5, 0.8],
        peak: 0.8,
        rms: vec![0.5, 0.8],
    };

    // (a) progress = NaN: all bars must use idle color and cursor x == 0.0.
    let nan_progress_rects = capture_rects(Some(two_buckets.clone()), f32::NAN, 320.0, 100.0);
    assert_eq!(nan_progress_rects.len(), 3);
    assert_eq!(nan_progress_rects[0].1, idle);
    assert_eq!(nan_progress_rects[1].1, idle);
    let cursor = nan_progress_rects[2].0;
    assert_eq!(cursor[0], 0.0, "NaN progress cursor x must be 0.0, got {cursor:?}");

    // (b) narrow width = 1.0: cursor x >= 0.0 and x + cursor_w <= 1.0.
    for p in [0.0_f32, 0.5, 1.0] {
        let narrow_rects = capture_rects(Some(two_buckets.clone()), p, 1.0, 64.0);
        let c = narrow_rects.last().unwrap().0;
        assert!(c[0] >= 0.0 && c[2] > 0.0 && c[0] + c[2] <= 1.0, "narrow cursor invalid: {c:?}");
    }

    // (c) non-finite peaks (NaN/Infinity) + width=Infinity + height=NaN: all FillRect coords must
    // be strictly finite with positive width and height.
    let bad_peaks = nsh_audio::WaveformPeaks {
        buckets: vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.5],
        peak: f32::INFINITY,
        rms: vec![0.0; 4],
    };
    let inf_rects = capture_rects(Some(bad_peaks), f32::INFINITY, f32::INFINITY, f32::NAN);
    assert_eq!(inf_rects.len(), 5);
    for (idx, (rect, _)) in inf_rects.iter().enumerate() {
        assert!(
            rect.iter().all(|v| v.is_finite()),
            "rect {idx} has non-finite coordinate: {rect:?}"
        );
        assert!(rect[2] > 0.0 && rect[3] > 0.0, "rect {idx} must have positive size: {rect:?}");
    }
}

#[test]
fn id3v2_footer_flag_without_footer_does_not_bypass_wav_validation() {
    const GUID_PCM: [u8; 16] = [
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
    ];

    let dir = tempdir().unwrap();
    let sys = dir_scoped_system(dir.path());

    // (a) WAVE_FORMAT_EXTENSIBLE with num_channels=2, channel_mask=0x8000_0000 (triggers shift
    // overflow panic inside symphonia-format-riff if WAV pre-validation is skipped).
    let bad_mask_wav = build_extensible_wav(2, 16, 0x8000_0000, GUID_PCM, &[0u8; 8]);

    // (b) Empty PCM WAV declaring fact.dwSampleLength = 100.
    let mut empty_fact_wav = Vec::new();
    empty_fact_wav.extend_from_slice(b"RIFF");
    empty_fact_wav.extend_from_slice(&48_u32.to_le_bytes());
    empty_fact_wav.extend_from_slice(b"WAVE");
    empty_fact_wav.extend_from_slice(b"fmt ");
    empty_fact_wav.extend_from_slice(&16_u32.to_le_bytes());
    empty_fact_wav.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    empty_fact_wav.extend_from_slice(&1_u16.to_le_bytes()); // mono
    empty_fact_wav.extend_from_slice(&8_000_u32.to_le_bytes());
    empty_fact_wav.extend_from_slice(&16_000_u32.to_le_bytes());
    empty_fact_wav.extend_from_slice(&2_u16.to_le_bytes());
    empty_fact_wav.extend_from_slice(&16_u16.to_le_bytes());
    empty_fact_wav.extend_from_slice(b"fact");
    empty_fact_wav.extend_from_slice(&4_u32.to_le_bytes());
    empty_fact_wav.extend_from_slice(&100_u32.to_le_bytes());
    empty_fact_wav.extend_from_slice(b"data");
    empty_fact_wav.extend_from_slice(&0_u32.to_le_bytes());

    let spoofed_id3_prefixes: [(&str, &[u8]); 2] = [
        ("id3v24_footer_flag_no_footer", b"ID3\x04\x00\x10\x00\x00\x00\x00"),
        ("id3v23_footer_flag_no_footer", b"ID3\x03\x00\x10\x00\x00\x00\x00"),
    ];

    for (prefix_name, prefix) in spoofed_id3_prefixes {
        for (case_name, wav) in [
            ("bad_channel_mask", &bad_mask_wav),
            ("empty_fact100", &empty_fact_wav),
        ] {
            let mut payload = prefix.to_vec();
            payload.extend_from_slice(wav);
            let path = dir.path().join(format!("{prefix_name}_{case_name}.wav"));
            std::fs::write(&path, &payload).unwrap();

            assert_eq!(
                AudioEngine::decode_bytes(payload, Some("wav".to_owned()), sys.clone())
                    .err()
                    .unwrap_or_else(|| panic!("{prefix_name}/{case_name} bytes must return EIO"))
                    .code(),
                Some("EIO")
            );
            assert_eq!(
                AudioEngine::decode_file(path.to_string_lossy().into_owned(), sys.clone())
                    .err()
                    .unwrap_or_else(|| panic!("{prefix_name}/{case_name} file must return EIO"))
                    .code(),
                Some("EIO")
            );
        }
    }

    // Controls: genuine ID3v2.4 header + matching 10-byte `3DI` footer followed by:
    // (a) valid single-frame MP3 -> 1,152 frames; (b) valid PCM16 WAV -> 4 frames (bytes & file).
    let mut genuine_id3_with_footer = Vec::new();
    genuine_id3_with_footer.extend_from_slice(b"ID3\x04\x00\x10\x00\x00\x00\x00");
    genuine_id3_with_footer.extend_from_slice(b"3DI\x04\x00\x10\x00\x00\x00\x00");

    let mut mp3_with_footer_prefix = genuine_id3_with_footer.clone();
    mp3_with_footer_prefix.extend_from_slice(&mpeg1_layer3_mono_frame(0x00));
    let mp3_path = dir.path().join("id3v24_real_footer_single.mp3");
    std::fs::write(&mp3_path, &mp3_with_footer_prefix).unwrap();
    for dec in [
        AudioEngine::decode_bytes(mp3_with_footer_prefix, Some("mp3".to_owned()), sys.clone()).unwrap(),
        AudioEngine::decode_file(mp3_path.to_string_lossy().into_owned(), sys.clone()).unwrap(),
    ] {
        assert_eq!(dec.info().frame_count, 1152);
    }

    let valid_wav = encode_wav_pcm16(&[0.25, -0.5, 0.75, -0.25], 48_000, 1).unwrap();
    let mut wav_with_footer_prefix = genuine_id3_with_footer;
    wav_with_footer_prefix.extend_from_slice(&valid_wav);
    let wav_path = dir.path().join("id3v24_real_footer_valid.wav");
    std::fs::write(&wav_path, &wav_with_footer_prefix).unwrap();
    for dec in [
        AudioEngine::decode_bytes(wav_with_footer_prefix, Some("wav".to_owned()), sys.clone()).unwrap(),
        AudioEngine::decode_file(wav_path.to_string_lossy().into_owned(), sys).unwrap(),
    ] {
        assert_eq!(dec.info().frame_count, 4);
    }
}

#[test]
fn id3v2_msb_set_size_and_offset_headerless_apev2_do_not_bypass_prevalidation() {
    const GUID_PCM: [u8; 16] = [
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
    ];

    let dir = tempdir().unwrap();
    let sys = dir_scoped_system(dir.path());

    // Build shared fixtures:
    // (1) Extensible WAV with channel_mask = 0x8000_0000 (triggers shift overflow panic if unvalidated).
    let bad_mask_wav = build_extensible_wav(2, 16, 0x8000_0000, GUID_PCM, &[0u8; 8]);

    // (2) Empty PCM WAV with fact = 100.
    let mut empty_fact_wav = Vec::new();
    empty_fact_wav.extend_from_slice(b"RIFF");
    empty_fact_wav.extend_from_slice(&48_u32.to_le_bytes());
    empty_fact_wav.extend_from_slice(b"WAVE");
    empty_fact_wav.extend_from_slice(b"fmt ");
    empty_fact_wav.extend_from_slice(&16_u32.to_le_bytes());
    empty_fact_wav.extend_from_slice(&1_u16.to_le_bytes());
    empty_fact_wav.extend_from_slice(&1_u16.to_le_bytes());
    empty_fact_wav.extend_from_slice(&8_000_u32.to_le_bytes());
    empty_fact_wav.extend_from_slice(&16_000_u32.to_le_bytes());
    empty_fact_wav.extend_from_slice(&2_u16.to_le_bytes());
    empty_fact_wav.extend_from_slice(&16_u16.to_le_bytes());
    empty_fact_wav.extend_from_slice(b"fact");
    empty_fact_wav.extend_from_slice(&4_u32.to_le_bytes());
    empty_fact_wav.extend_from_slice(&100_u32.to_le_bytes());
    empty_fact_wav.extend_from_slice(b"data");
    empty_fact_wav.extend_from_slice(&0_u32.to_le_bytes());

    // (3) 6-byte unaligned stereo PCM16 WAV (1.5 frames).
    let valid_stereo_wav = encode_wav_pcm16(&[0.25, -0.25, 0.5, -0.5], 48_000, 2).unwrap();
    let mut unaligned_6b_wav = valid_stereo_wav[..44 + 6].to_vec();
    unaligned_6b_wav[4..8].copy_from_slice(&(36_u32 + 6).to_le_bytes());
    unaligned_6b_wav[40..44].copy_from_slice(&6_u32.to_le_bytes());

    // --- Part 1: ID3v2 header with MSB 0x80 set in syncsafe size byte + `fLaC` body ---
    let msb_id3_prefix = b"ID3\x04\x00\x00\x80\x00\x00\x04fLaC";
    for (case_name, wav) in [
        ("bad_mask", &bad_mask_wav),
        ("empty_fact100", &empty_fact_wav),
        ("unaligned_6b", &unaligned_6b_wav),
    ] {
        let mut payload = msb_id3_prefix.to_vec();
        payload.extend_from_slice(wav);
        let path = dir.path().join(format!("msb_id3_{case_name}.wav"));
        std::fs::write(&path, &payload).unwrap();
        assert_eq!(
            AudioEngine::decode_bytes(payload, Some("wav".to_owned()), sys.clone())
                .err()
                .unwrap_or_else(|| panic!("msb_id3/{case_name} bytes must fail"))
                .code(),
            Some("EIO")
        );
        assert_eq!(
            AudioEngine::decode_file(path.to_string_lossy().into_owned(), sys.clone())
                .err()
                .unwrap_or_else(|| panic!("msb_id3/{case_name} file must fail"))
                .code(),
            Some("EIO")
        );
    }

    // (d) 2 MP3 frames + trailing ID3v2.4 PRIV embedding a 3rd MPEG frame behind msb_id3_prefix -> 2,304 frames.
    let frame = mpeg1_layer3_mono_frame(0x00);
    let mut priv_payload = b"urn:nsh:embedded\0".to_vec();
    priv_payload.extend_from_slice(&frame);
    let syncsafe = |n: usize| -> [u8; 4] {
        [
            ((n >> 21) & 0x7F) as u8,
            ((n >> 14) & 0x7F) as u8,
            ((n >> 7) & 0x7F) as u8,
            (n & 0x7F) as u8,
        ]
    };
    let mut priv_frame = Vec::new();
    priv_frame.extend_from_slice(b"PRIV");
    priv_frame.extend_from_slice(&syncsafe(priv_payload.len()));
    priv_frame.extend_from_slice(&[0x00, 0x00]);
    priv_frame.extend_from_slice(&priv_payload);
    let priv_tag_size = syncsafe(priv_frame.len());
    let mut id3v24_priv = Vec::new();
    id3v24_priv.extend_from_slice(b"ID3");
    id3v24_priv.extend_from_slice(&[0x04, 0x00, 0x10]);
    id3v24_priv.extend_from_slice(&priv_tag_size);
    id3v24_priv.extend_from_slice(&priv_frame);
    id3v24_priv.extend_from_slice(b"3DI");
    id3v24_priv.extend_from_slice(&[0x04, 0x00, 0x10]);
    id3v24_priv.extend_from_slice(&priv_tag_size);

    let mut mp3_msb_id3 = msb_id3_prefix.to_vec();
    mp3_msb_id3.extend_from_slice(&frame);
    mp3_msb_id3.extend_from_slice(&frame);
    mp3_msb_id3.extend_from_slice(&id3v24_priv);
    let mp3_path = dir.path().join("msb_id3_mp3_priv.mp3");
    std::fs::write(&mp3_path, &mp3_msb_id3).unwrap();
    for dec in [
        AudioEngine::decode_bytes(mp3_msb_id3, Some("mp3".to_owned()), sys.clone()).unwrap(),
        AudioEngine::decode_file(mp3_path.to_string_lossy().into_owned(), sys.clone()).unwrap(),
    ] {
        assert_eq!(dec.info().frame_count, 2304);
    }

    // (e) Valid stereo PCM16 WAV behind msb_id3_prefix decodes cleanly to 2 frames.
    let mut msb_valid_wav = msb_id3_prefix.to_vec();
    msb_valid_wav.extend_from_slice(&valid_stereo_wav);
    let msb_valid_path = dir.path().join("msb_id3_valid.wav");
    std::fs::write(&msb_valid_path, &msb_valid_wav).unwrap();
    for dec in [
        AudioEngine::decode_bytes(msb_valid_wav, Some("wav".to_owned()), sys.clone()).unwrap(),
        AudioEngine::decode_file(msb_valid_path.to_string_lossy().into_owned(), sys.clone()).unwrap(),
    ] {
        assert_eq!(dec.info().frame_count, 2);
    }

    // --- Part 2: 600 KiB zeros + headerless APEv2 footer + 600 KiB zeros (> 1 MiB total) ---
    let mut split_ape_prefix = vec![0u8; 600 * 1024];
    split_ape_prefix.extend_from_slice(&build_ape_tag(2000, false, "Title", b"split"));
    split_ape_prefix.resize(split_ape_prefix.len() + 600 * 1024, 0u8);

    for (case_name, wav) in [("bad_mask", &bad_mask_wav), ("unaligned_6b", &unaligned_6b_wav)] {
        let mut payload = split_ape_prefix.clone();
        payload.extend_from_slice(wav);
        let path = dir.path().join(format!("split_headerless_ape_{case_name}.wav"));
        std::fs::write(&path, &payload).unwrap();
        assert_eq!(
            AudioEngine::decode_bytes(payload, Some("wav".to_owned()), sys.clone())
                .err()
                .unwrap_or_else(|| panic!("split_ape/{case_name} bytes must fail"))
                .code(),
            Some("EIO")
        );
        assert_eq!(
            AudioEngine::decode_file(path.to_string_lossy().into_owned(), sys.clone())
                .err()
                .unwrap_or_else(|| panic!("split_ape/{case_name} file must fail"))
                .code(),
            Some("EIO")
        );
    }

    // Control: valid stereo PCM16 WAV behind the same >1 MiB headerless APEv2 prefix decodes cleanly.
    let mut split_ape_valid = split_ape_prefix;
    split_ape_valid.extend_from_slice(&valid_stereo_wav);
    let split_valid_path = dir.path().join("split_headerless_ape_valid.wav");
    std::fs::write(&split_valid_path, &split_ape_valid).unwrap();
    for dec in [
        AudioEngine::decode_bytes(split_ape_valid, Some("wav".to_owned()), sys.clone()).unwrap(),
        AudioEngine::decode_file(split_valid_path.to_string_lossy().into_owned(), sys).unwrap(),
    ] {
        assert_eq!(dec.info().frame_count, 2);
    }
}

fn build_empty_apev2_footer(tag_size: u32) -> [u8; 32] {
    let mut blk = [0u8; 32];
    blk[0..8].copy_from_slice(b"APETAGEX");
    blk[8..12].copy_from_slice(&2000_u32.to_le_bytes());
    blk[12..16].copy_from_slice(&tag_size.to_le_bytes());
    blk[16..20].copy_from_slice(&0_u32.to_le_bytes()); // item_count = 0
    blk[20..24].copy_from_slice(&0_u32.to_le_bytes()); // footer, no header
    blk
}

fn wrap_id3v24(body: &[u8]) -> Vec<u8> {
    let n = body.len();
    let syncsafe = [
        ((n >> 21) & 0x7F) as u8,
        ((n >> 14) & 0x7F) as u8,
        ((n >> 7) & 0x7F) as u8,
        (n & 0x7F) as u8,
    ];
    let mut out = Vec::with_capacity(10 + body.len());
    out.extend_from_slice(b"ID3\x04\x00\x00");
    out.extend_from_slice(&syncsafe);
    out.extend_from_slice(body);
    out
}

#[test]
fn backward_seeking_apev2_footer_returns_eio_without_infinite_loop_or_wav_bypass() {
    use std::time::{Duration, Instant};

    // Run inside an isolated timeout-protected subprocess so any regression into Symphonia's
    // Probe::probe() infinite OOM loop on the 74-byte ID3+APEv2 payload fails immediately.
    let exe = std::env::current_exe().expect("current test binary path");
    let mut child = std::process::Command::new(exe)
        .args([
            "--exact",
            "child_backward_seeking_apev2_footer_cases",
            "--ignored",
            "--nocapture",
        ])
        .spawn()
        .expect("spawn child_backward_seeking_apev2_footer_cases");

    let deadline = Instant::now() + Duration::from_secs(10);
    let status = loop {
        if let Some(status) = child.try_wait().expect("poll child status") {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("child_backward_seeking_apev2_footer_cases timed out (infinite Probe loop!)");
        }
        std::thread::sleep(Duration::from_millis(25));
    };
    assert!(
        status.success(),
        "child_backward_seeking_apev2_footer_cases failed with status {status:?}"
    );
}

#[test]
#[ignore = "invoked in isolated timeout-protected subprocess by backward_seeking_apev2_footer_returns_eio_without_infinite_loop_or_wav_bypass"]
fn child_backward_seeking_apev2_footer_cases() {
    const GUID_PCM: [u8; 16] = [
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
    ];

    let dir = tempdir().unwrap();
    let sys = dir_scoped_system(dir.path());

    // 1. 74-byte self-looping ID3(32)[F(size=64)] + F(size=64) must fail immediately with EIO.
    let f64 = build_empty_apev2_footer(64);
    let mut loop_payload = wrap_id3v24(&f64);
    loop_payload.extend_from_slice(&f64);
    assert_eq!(loop_payload.len(), 74);
    let loop_path = dir.path().join("apev2_loop_74b.mp3");
    std::fs::write(&loop_path, &loop_payload).unwrap();
    assert_eq!(
        AudioEngine::decode_bytes(loop_payload, Some("mp3".to_owned()), sys.clone())
            .err()
            .expect("74-byte looping APEv2 must return EIO via bytes")
            .code(),
        Some("EIO")
    );
    assert_eq!(
        AudioEngine::decode_file(loop_path.to_string_lossy().into_owned(), sys.clone())
            .err()
            .expect("74-byte looping APEv2 must return EIO via file")
            .code(),
        Some("EIO")
    );

    // 2. ID3[F + malformed_wav] + F backward jump bypass attempts must all return EIO without panic.
    let bad_mask_wav = build_extensible_wav(2, 16, 0x8000_0000, GUID_PCM, &[0u8; 8]);
    let valid_stereo_wav = encode_wav_pcm16(&[0.25, -0.25, 0.5, -0.5], 48_000, 2).unwrap();
    let mut unaligned_6b_wav = valid_stereo_wav[..44 + 6].to_vec();
    unaligned_6b_wav[4..8].copy_from_slice(&(36_u32 + 6).to_le_bytes());
    unaligned_6b_wav[40..44].copy_from_slice(&6_u32.to_le_bytes());
    let mut empty_fact_wav = Vec::new();
    empty_fact_wav.extend_from_slice(b"RIFF");
    empty_fact_wav.extend_from_slice(&48_u32.to_le_bytes());
    empty_fact_wav.extend_from_slice(b"WAVE");
    empty_fact_wav.extend_from_slice(b"fmt ");
    empty_fact_wav.extend_from_slice(&16_u32.to_le_bytes());
    empty_fact_wav.extend_from_slice(&1_u16.to_le_bytes());
    empty_fact_wav.extend_from_slice(&1_u16.to_le_bytes());
    empty_fact_wav.extend_from_slice(&8_000_u32.to_le_bytes());
    empty_fact_wav.extend_from_slice(&16_000_u32.to_le_bytes());
    empty_fact_wav.extend_from_slice(&2_u16.to_le_bytes());
    empty_fact_wav.extend_from_slice(&16_u16.to_le_bytes());
    empty_fact_wav.extend_from_slice(b"fact");
    empty_fact_wav.extend_from_slice(&4_u32.to_le_bytes());
    empty_fact_wav.extend_from_slice(&100_u32.to_le_bytes());
    empty_fact_wav.extend_from_slice(b"data");
    empty_fact_wav.extend_from_slice(&0_u32.to_le_bytes());

    for (name, wav) in [
        ("bad_mask", &bad_mask_wav),
        ("unaligned_6b", &unaligned_6b_wav),
        ("empty_fact100", &empty_fact_wav),
    ] {
        let seek_dist = (32 + wav.len() + 32) as u32;
        let f_jump = build_empty_apev2_footer(seek_dist);
        let mut id3_body = f_jump.to_vec();
        id3_body.extend_from_slice(wav);
        let mut payload = wrap_id3v24(&id3_body);
        payload.extend_from_slice(&f_jump);

        let path = dir.path().join(format!("apev2_backjump_{name}.wav"));
        std::fs::write(&path, &payload).unwrap();
        assert_eq!(
            AudioEngine::decode_bytes(payload, Some("wav".to_owned()), sys.clone())
                .err()
                .unwrap_or_else(|| panic!("backjump/{name} bytes must return EIO"))
                .code(),
            Some("EIO")
        );
        assert_eq!(
            AudioEngine::decode_file(path.to_string_lossy().into_owned(), sys.clone())
                .err()
                .unwrap_or_else(|| panic!("backjump/{name} file must return EIO"))
                .code(),
            Some("EIO")
        );
    }

    // 3. Controls: valid leading APEv2 with header & valid offset headerless APEv2 + stereo WAV.
    let mut with_header_ape = build_ape_tag(2000, true, "Title", b"ok");
    with_header_ape.extend_from_slice(&valid_stereo_wav);
    let dec_hdr = AudioEngine::decode_bytes(with_header_ape, Some("wav".to_owned()), sys.clone()).unwrap();
    assert_eq!(dec_hdr.info().frame_count, 2);

    let mut with_offset_ape = vec![0u8; 64];
    with_offset_ape.extend_from_slice(&build_ape_tag(2000, false, "Title", b"ok"));
    with_offset_ape.extend_from_slice(&valid_stereo_wav);
    let dec_off = AudioEngine::decode_bytes(with_offset_ape, Some("wav".to_owned()), sys).unwrap();
    assert_eq!(dec_off.info().frame_count, 2);
}

fn ebml_vint_size(len: usize) -> Vec<u8> {
    if len < 0x7F {
        vec![0x80 | (len as u8)]
    } else if len < 0x3FFF {
        vec![0x40 | ((len >> 8) as u8), (len & 0xFF) as u8]
    } else {
        vec![
            0x20 | ((len >> 16) as u8),
            ((len >> 8) & 0xFF) as u8,
            (len & 0xFF) as u8,
        ]
    }
}

fn ebml_elem(id: &[u8], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(id.len() + 3 + payload.len());
    out.extend_from_slice(id);
    out.extend_from_slice(&ebml_vint_size(payload.len()));
    out.extend_from_slice(payload);
    out
}

fn build_minimal_mka(
    codec_id: &str,
    sample_rate: f64,
    channels: u8,
    bit_depth: Option<u8>,
    blocks: &[(i16, &[u8])],
    tag_binary: Option<&[u8]>,
) -> Vec<u8> {
    // EBML header: DocType="matroska", DocTypeVersion=4, DocTypeReadVersion=2
    let mut ebml_body = Vec::new();
    ebml_body.extend_from_slice(&ebml_elem(&[0x42, 0x82], b"matroska"));
    ebml_body.extend_from_slice(&ebml_elem(&[0x42, 0x87], &[4]));
    ebml_body.extend_from_slice(&ebml_elem(&[0x42, 0x85], &[2]));
    let ebml_hdr = ebml_elem(&[0x1A, 0x45, 0xDF, 0xA3], &ebml_body);

    // Info: TimestampScale = 1_000_000 (1 ms), MuxingApp, WritingApp
    let mut info_body = ebml_elem(&[0x2A, 0xD7, 0xB1], &[0x0F, 0x42, 0x40]);
    info_body.extend_from_slice(&ebml_elem(&[0x4D, 0x80], b"nsh-audio"));
    info_body.extend_from_slice(&ebml_elem(&[0x57, 0x41], b"nsh-audio"));
    let info_elem = ebml_elem(&[0x15, 0x49, 0xA9, 0x66], &info_body);

    // Tracks -> TrackEntry (TrackNumber=1, TrackUID=1, TrackType=2 (audio), CodecID, Audio)
    let mut audio_body = Vec::new();
    audio_body.extend_from_slice(&ebml_elem(&[0xB5], &sample_rate.to_be_bytes()));
    audio_body.extend_from_slice(&ebml_elem(&[0x9F], &[channels]));
    if let Some(bd) = bit_depth {
        audio_body.extend_from_slice(&ebml_elem(&[0x62, 0x64], &[bd]));
    }
    let mut track_entry_body = Vec::new();
    track_entry_body.extend_from_slice(&ebml_elem(&[0xD7], &[1]));
    track_entry_body.extend_from_slice(&ebml_elem(&[0x73, 0xC5], &[1]));
    track_entry_body.extend_from_slice(&ebml_elem(&[0x83], &[2]));
    track_entry_body.extend_from_slice(&ebml_elem(&[0x86], codec_id.as_bytes()));
    track_entry_body.extend_from_slice(&ebml_elem(&[0xE1], &audio_body));
    let tracks_elem = ebml_elem(&[0x16, 0x54, 0xAE, 0x6B], &ebml_elem(&[0xAE], &track_entry_body));

    // Cluster: Timestamp=0 + SimpleBlocks
    let mut cluster_body = ebml_elem(&[0xE7], &[0]);
    for &(rel_ts, data) in blocks {
        let mut sb = Vec::with_capacity(4 + data.len());
        sb.push(0x81); // track number 1 (VINT)
        sb.extend_from_slice(&rel_ts.to_be_bytes());
        sb.push(0x80); // keyframe flag
        sb.extend_from_slice(data);
        cluster_body.extend_from_slice(&ebml_elem(&[0xA3], &sb));
    }
    let cluster_elem = ebml_elem(&[0x1F, 0x43, 0xB6, 0x75], &cluster_body);

    let mut seg_body = Vec::new();
    seg_body.extend_from_slice(&info_elem);
    seg_body.extend_from_slice(&tracks_elem);
    if let Some(bin) = tag_binary {
        // Tags -> Tag -> Targets + SimpleTag (TagName="EMBED", TagBinary=bin)
        let mut simple_tag_body = ebml_elem(&[0x45, 0xA3], b"EMBED");
        simple_tag_body.extend_from_slice(&ebml_elem(&[0x44, 0x85], bin));
        let mut tag_body = ebml_elem(&[0x63, 0xC0], &[]);
        tag_body.extend_from_slice(&ebml_elem(&[0x67, 0xC8], &simple_tag_body));
        let tag_elem = ebml_elem(&[0x73, 0x73], &tag_body);
        seg_body.extend_from_slice(&ebml_elem(&[0x12, 0x54, 0xC3, 0x67], &tag_elem));
    }
    seg_body.extend_from_slice(&cluster_elem);

    let segment = ebml_elem(&[0x18, 0x53, 0x80, 0x67], &seg_body);
    let mut out = ebml_hdr;
    out.extend_from_slice(&segment);
    out
}

#[test]
fn matroska_container_magic_stops_wav_and_mpeg_prescans() {
    let dir = tempdir().unwrap();
    let sys = dir_scoped_system(dir.path());

    // 1. Minimal valid Matroska `.mka` (A_PCM/INT/LIT 16-bit mono) whose Tags + SimpleBlock
    // contain raw `RIFF....WAVE` payloads (both malformed fmt len=0 and streaming 0xFFFFFFFF):
    // must decode cleanly with exact sample fidelity and no in-place mutation.
    let bad_riff_tag = b"RIFF\x00\x00\x00\x00WAVEfmt \x00\x00\x00\x00";
    let streaming_riff_pcm = b"RIFF\xFF\xFF\xFF\xFFWAVEdata\xFF\xFF\xFF\xFF";
    assert_eq!(streaming_riff_pcm.len() % 2, 0);
    let expected_samples: Vec<f32> = streaming_riff_pcm
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| f32::from(i16::from_le_bytes(c)) / 32768.0)
        .collect();
    let mka_pcm = build_minimal_mka(
        "A_PCM/INT/LIT",
        48_000.0,
        1,
        Some(16),
        &[(0, streaming_riff_pcm)],
        Some(bad_riff_tag),
    );
    let mka_pcm_path = dir.path().join("embedded_riff.mka");
    std::fs::write(&mka_pcm_path, &mka_pcm).unwrap();
    for dec in [
        AudioEngine::decode_bytes(mka_pcm, Some("mka".to_owned()), sys.clone()).unwrap(),
        AudioEngine::decode_file(mka_pcm_path.to_string_lossy().into_owned(), sys.clone()).unwrap(),
    ] {
        assert_eq!(dec.info().sample_rate, 48_000);
        assert_eq!(dec.info().channels, 1);
        assert_eq!(dec.info().frame_count, expected_samples.len() as u64);
        assert_eq!(dec.samples_f32(), expected_samples);
    }

    // 2. Minimal valid Matroska `.mka` (A_MPEG/L3 with 2 MP3 frames) whose final 128 bytes begin
    // with `b"TAG"` (inside trailing padding/tag element): must NOT be truncated by MPEG ID3v1
    // stripping and must decode all 2,304 frames cleanly.
    let mp3_frame = mpeg1_layer3_mono_frame(0x00);
    let mut tag_tail = vec![0x41u8; 128];
    tag_tail[0..3].copy_from_slice(b"TAG");
    let mut mka_mp3 =
        build_minimal_mka("A_MPEG/L3", 44_100.0, 1, None, &[(0, &mp3_frame), (26, &mp3_frame)], None);
    // Append a valid top-level Void element (0xEC) so the final 128 bytes of the file start with `TAG`.
    let mut void_payload = vec![0x00u8; 4];
    void_payload.extend_from_slice(&tag_tail);
    let void_elem = ebml_elem(&[0xEC], &void_payload);
    mka_mp3.extend_from_slice(&void_elem);
    assert_eq!(&mka_mp3[mka_mp3.len() - 128..mka_mp3.len() - 125], b"TAG");

    let mka_mp3_path = dir.path().join("mp3_with_tag_tail.mka");
    std::fs::write(&mka_mp3_path, &mka_mp3).unwrap();
    for dec in [
        AudioEngine::decode_bytes(mka_mp3, Some("mka".to_owned()), sys.clone()).unwrap(),
        AudioEngine::decode_file(mka_mp3_path.to_string_lossy().into_owned(), sys.clone()).unwrap(),
    ] {
        assert_eq!(dec.info().sample_rate, 44_100);
        assert_eq!(dec.info().channels, 1);
        assert_eq!(dec.info().frame_count, 2304);
    }

    // 3. Security contrast: EBML magic `\x1A\x45\xDF\xA3` followed immediately by a malformed WAV
    // is rejected by MkvReader::try_new() with EIO (never falls through to unvalidated WAV).
    const GUID_PCM: [u8; 16] = [
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
    ];
    let mut ebml_plus_bad_wav = b"\x1A\x45\xDF\xA3".to_vec();
    ebml_plus_bad_wav.extend_from_slice(&build_extensible_wav(2, 16, 0x8000_0000, GUID_PCM, &[0u8; 8]));
    let bad_path = dir.path().join("ebml_plus_bad_wav.mka");
    std::fs::write(&bad_path, &ebml_plus_bad_wav).unwrap();
    assert_eq!(
        AudioEngine::decode_bytes(ebml_plus_bad_wav, Some("mka".to_owned()), sys.clone())
            .err()
            .expect("EBML magic + malformed WAV must fail via bytes")
            .code(),
        Some("EIO")
    );
    assert_eq!(
        AudioEngine::decode_file(bad_path.to_string_lossy().into_owned(), sys)
            .err()
            .expect("EBML magic + malformed WAV must fail via file")
            .code(),
        Some("EIO")
    );
}

fn build_flac_streaminfo_private(sample_rate: u32, channels: u8, total_samples: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + 4 + 34);
    out.extend_from_slice(b"fLaC");
    // STREAMINFO block: last block flag (0x80) | type 0, length = 34 (0x000022).
    out.extend_from_slice(&[0x80, 0x00, 0x00, 0x22]);
    out.extend_from_slice(&16_u16.to_be_bytes()); // min block size
    out.extend_from_slice(&16_u16.to_be_bytes()); // max block size
    out.extend_from_slice(&[0, 0, 0]); // min frame size
    out.extend_from_slice(&[0, 0, 0]); // max frame size
    let packed: u64 = (u64::from(sample_rate) << 44)
        | (u64::from(channels - 1) << 41)
        | (15_u64 << 36)
        | (total_samples & ((1_u64 << 36) - 1));
    out.extend_from_slice(&packed.to_be_bytes());
    out.extend_from_slice(&[0u8; 16]); // MD5 unset
    out
}

fn build_constant_stereo_44100_flac_frame(frame_number: u8, left: i16, right: i16) -> Vec<u8> {
    // Fixed blocksize (16 samples via 0b0110 + 8-bit 15), 44.1 kHz (0b1001),
    // 2ch independent stereo (0b0001), 16-bit (0b100).
    let mut frame = vec![0xFF, 0xF8, 0x69, 0x18, frame_number, 0x0F];
    let crc8 = flac_crc8(&frame);
    frame.push(crc8);
    // Left subframe: CONSTANT + 16-bit BE sample.
    frame.push(0x00);
    frame.extend_from_slice(&left.to_be_bytes());
    // Right subframe: CONSTANT + 16-bit BE sample.
    frame.push(0x00);
    frame.extend_from_slice(&right.to_be_bytes());
    let crc16 = flac_crc16(&frame);
    frame.extend_from_slice(&crc16.to_be_bytes());
    frame
}

fn build_mka_with_codec_private(
    codec_id: &str,
    sample_rate: Option<f64>,
    channels: Option<u8>,
    codec_private: Option<&[u8]>,
    blocks: &[(i16, &[u8])],
) -> Vec<u8> {
    let mut ebml_body = Vec::new();
    ebml_body.extend_from_slice(&ebml_elem(&[0x42, 0x82], b"matroska"));
    ebml_body.extend_from_slice(&ebml_elem(&[0x42, 0x87], &[4]));
    ebml_body.extend_from_slice(&ebml_elem(&[0x42, 0x85], &[2]));
    let ebml_hdr = ebml_elem(&[0x1A, 0x45, 0xDF, 0xA3], &ebml_body);

    let mut info_body = ebml_elem(&[0x2A, 0xD7, 0xB1], &[0x0F, 0x42, 0x40]);
    info_body.extend_from_slice(&ebml_elem(&[0x4D, 0x80], b"nsh-audio"));
    info_body.extend_from_slice(&ebml_elem(&[0x57, 0x41], b"nsh-audio"));
    let info_elem = ebml_elem(&[0x15, 0x49, 0xA9, 0x66], &info_body);

    let mut audio_body = Vec::new();
    if let Some(sr) = sample_rate {
        audio_body.extend_from_slice(&ebml_elem(&[0xB5], &sr.to_be_bytes()));
    }
    if let Some(ch) = channels {
        audio_body.extend_from_slice(&ebml_elem(&[0x9F], &[ch]));
    }
    let mut track_entry_body = Vec::new();
    track_entry_body.extend_from_slice(&ebml_elem(&[0xD7], &[1]));
    track_entry_body.extend_from_slice(&ebml_elem(&[0x73, 0xC5], &[1]));
    track_entry_body.extend_from_slice(&ebml_elem(&[0x83], &[2]));
    track_entry_body.extend_from_slice(&ebml_elem(&[0x86], codec_id.as_bytes()));
    if let Some(cp) = codec_private {
        track_entry_body.extend_from_slice(&ebml_elem(&[0x63, 0xA2], cp));
    }
    track_entry_body.extend_from_slice(&ebml_elem(&[0xE1], &audio_body));
    let tracks_elem = ebml_elem(&[0x16, 0x54, 0xAE, 0x6B], &ebml_elem(&[0xAE], &track_entry_body));

    let mut cluster_body = ebml_elem(&[0xE7], &[0]);
    for &(rel_ts, data) in blocks {
        let mut sb = Vec::with_capacity(4 + data.len());
        sb.push(0x81);
        sb.extend_from_slice(&rel_ts.to_be_bytes());
        sb.push(0x80);
        sb.extend_from_slice(data);
        cluster_body.extend_from_slice(&ebml_elem(&[0xA3], &sb));
    }
    let cluster_elem = ebml_elem(&[0x1F, 0x43, 0xB6, 0x75], &cluster_body);

    let mut seg_body = Vec::new();
    seg_body.extend_from_slice(&info_elem);
    seg_body.extend_from_slice(&tracks_elem);
    seg_body.extend_from_slice(&cluster_elem);

    let segment = ebml_elem(&[0x18, 0x53, 0x80, 0x67], &seg_body);
    let mut out = ebml_hdr;
    out.extend_from_slice(&segment);
    out
}

fn mpeg1_layer3_stereo_44100_xing_frame(lame_delay_padding: Option<(u32, u32)>) -> Vec<u8> {
    // MPEG1, Layer III, no CRC, 128 kbps (index 9), 44.1 kHz (index 0), no padding, Stereo => 417 bytes.
    // Side info for MPEG-1 stereo is 32 bytes, so Xing starts at byte 36.
    let mut frame = vec![0x00u8; 417];
    frame[0] = 0xFF;
    frame[1] = 0xFB;
    frame[2] = 0x90;
    frame[3] = 0x04;
    let offset = 36usize;
    frame[offset..offset + 4].copy_from_slice(b"Xing");
    frame[offset + 4..offset + 8].copy_from_slice(&0_u32.to_be_bytes());
    if let Some((raw_delay, raw_padding)) = lame_delay_padding {
        let cursor = offset + 8;
        frame[cursor..cursor + 9].copy_from_slice(b"LAME3.100");
        let trim = ((raw_delay & 0xFFF) << 12) | (raw_padding & 0xFFF);
        frame[cursor + 21] = ((trim >> 16) & 0xFF) as u8;
        frame[cursor + 22] = ((trim >> 8) & 0xFF) as u8;
        frame[cursor + 23] = (trim & 0xFF) as u8;
    }
    frame
}

fn mpeg1_layer3_mono_48000_frame(payload_fill: u8) -> Vec<u8> {
    // MPEG1, Layer III, no CRC, 128 kbps (index 9), 48 kHz (index 1), no padding, Mono => 384 bytes.
    let mut frame = vec![payload_fill; 384];
    frame[0] = 0xFF;
    frame[1] = 0xFB;
    frame[2] = 0x94;
    frame[3] = 0xC4;
    frame
}

#[test]
fn decoded_buffer_spec_reconciles_container_metadata_and_rejects_midstream_changes() {
    let dir = tempdir().unwrap();
    let sys = dir_scoped_system(dir.path());

    // 1. Real `.mka` encapsulating real 44.1 kHz stereo FLAC while omitting Matroska
    // `SamplingFrequency` and `Channels` (Matroska defaults to 8000 Hz / 1 ch).
    let flac_stereo_private = build_flac_streaminfo_private(44_100, 2, 16);
    let flac_stereo_frame = build_constant_stereo_44100_flac_frame(0, 16_384, -8_192);
    let mka_default_audio = build_mka_with_codec_private(
        "A_FLAC",
        None,
        None,
        Some(&flac_stereo_private),
        &[(0, &flac_stereo_frame)],
    );
    let mka_default_path = dir.path().join("flac_stereo_mka_defaults.mka");
    std::fs::write(&mka_default_path, &mka_default_audio).unwrap();
    for dec in [
        AudioEngine::decode_bytes(mka_default_audio, Some("mka".to_owned()), sys.clone()).unwrap(),
        AudioEngine::decode_file(mka_default_path.to_string_lossy().into_owned(), sys.clone()).unwrap(),
    ] {
        let info = dec.info();
        assert_eq!(info.sample_rate, 44_100);
        assert_eq!(info.channels, 2);
        assert_eq!(info.frame_count, 16);
        assert_eq!(dec.samples_f32().len(), (info.frame_count as usize) * 2);
        assert_eq!(dec.waveform(8).unwrap().rms.len(), 8);
        assert_eq!(dec.spectrum_at(0, 16).unwrap().fft_size, 16);
        let resampled = dec.resample(48_000).unwrap();
        assert_eq!(resampled.info().sample_rate, 48_000);
        assert_eq!(resampled.info().channels, 2);
        let mut mixer = AudioMixer::new(48_000, sys.clone()).unwrap();
        mixer.add_track(&dec, Some(1.0), Some(0.0)).unwrap();
        let mixed = mixer.render_frames(8).unwrap();
        assert_eq!(mixed.len(), 16);
    }

    // 2. Real `.mka` declaring `Audio.Channels = 3` while encapsulating a real mono 16-sample FLAC.
    let flac_mono_private = build_flac_streaminfo_private(48_000, 1, 16);
    let flac_mono_frame = build_constant_flac_frame(0, 12_288);
    let mka_wrong_ch = build_mka_with_codec_private(
        "A_FLAC",
        Some(48_000.0),
        Some(3),
        Some(&flac_mono_private),
        &[(0, &flac_mono_frame)],
    );
    let mka_wrong_ch_path = dir.path().join("flac_mono_mka_ch3.mka");
    std::fs::write(&mka_wrong_ch_path, &mka_wrong_ch).unwrap();
    for dec in [
        AudioEngine::decode_bytes(mka_wrong_ch, Some("mka".to_owned()), sys.clone()).unwrap(),
        AudioEngine::decode_file(mka_wrong_ch_path.to_string_lossy().into_owned(), sys.clone()).unwrap(),
    ] {
        let info = dec.info();
        assert_eq!(info.sample_rate, 48_000);
        assert_eq!(info.channels, 1);
        assert_eq!(info.frame_count, 16);
        assert_eq!(dec.samples_f32().len(), 16);
        assert_eq!(dec.waveform(8).unwrap().rms.len(), 8);
        assert_eq!(dec.resample(24_000).unwrap().info().channels, 1);
        let wav_bytes = encode_wav_pcm16(&dec.samples_f32(), info.sample_rate, info.channels).unwrap();
        let redecoded = AudioEngine::decode_bytes(wav_bytes, Some("wav".to_owned()), sys.clone()).unwrap();
        assert_eq!(redecoded.info().sample_rate, 48_000);
        assert_eq!(redecoded.info().channels, 1);
        assert_eq!(redecoded.info().frame_count, 16);
    }

    // 3. Real elementary MP3 stream:
    // [44.1 kHz stereo Xing/LAME (delay=529, padding=629 -> enc_padding=100)] + [44.1 kHz stereo Xing]
    // + [48 kHz mono audio frame]. Verifies both decoded spec reconciliation and manual LAME padding
    // trimming using reconciled `channels == 1` instead of container `channels == 2`.
    let mut mp3_spec_switch = Vec::new();
    mp3_spec_switch.extend_from_slice(&mpeg1_layer3_stereo_44100_xing_frame(Some((0, 629))));
    mp3_spec_switch.extend_from_slice(&mpeg1_layer3_stereo_44100_xing_frame(None));
    mp3_spec_switch.extend_from_slice(&mpeg1_layer3_mono_48000_frame(0x00));
    let mp3_spec_switch_path = dir.path().join("xing_stereo_to_48k_mono.mp3");
    std::fs::write(&mp3_spec_switch_path, &mp3_spec_switch).unwrap();
    for dec in [
        AudioEngine::decode_bytes(mp3_spec_switch, Some("mp3".to_owned()), sys.clone()).unwrap(),
        AudioEngine::decode_file(mp3_spec_switch_path.to_string_lossy().into_owned(), sys.clone()).unwrap(),
    ] {
        let info = dec.info();
        assert_eq!(info.sample_rate, 48_000);
        assert_eq!(info.channels, 1);
        // 1152 frame samples - 529 (528 + 1 + 0 enc_delay) - 100 (629 - 529 enc_padding) = 523 frames.
        assert_eq!(info.frame_count, 523);
        assert_eq!(dec.samples_f32().len(), 523);
        assert!(dec.samples_f32().len().is_multiple_of(usize::from(info.channels)));
        assert_eq!(dec.waveform(8).unwrap().rms.len(), 8);
        assert_eq!(dec.resample(44_100).unwrap().info().sample_rate, 44_100);
    }

    // 4. Real Matroska `A_MPEG/L3` omitting `SamplingFrequency`/`Channels` (defaulting to 8000 Hz / 1 ch)
    // while carrying a real 48 kHz mono MP3 frame followed by a mismatched 44.1 kHz frame:
    // the decoded spec reconciles to 48 kHz / 1 ch and the mismatched second frame is not merged.
    let frame_48k = mpeg1_layer3_mono_48000_frame(0x00);
    let frame_44k = mpeg1_layer3_mono_frame(0x00);
    let mka_mp3_reconcile =
        build_mka_with_codec_private("A_MPEG/L3", None, None, None, &[(0, &frame_48k), (24, &frame_44k)]);
    let mka_mp3_path = dir.path().join("mka_mp3_default_audio_reconcile.mka");
    std::fs::write(&mka_mp3_path, &mka_mp3_reconcile).unwrap();
    for dec in [
        AudioEngine::decode_bytes(mka_mp3_reconcile, Some("mka".to_owned()), sys.clone()).unwrap(),
        AudioEngine::decode_file(mka_mp3_path.to_string_lossy().into_owned(), sys).unwrap(),
    ] {
        let info = dec.info();
        assert_eq!(info.sample_rate, 48_000);
        assert_eq!(info.channels, 1);
        assert_eq!(info.frame_count, 1152);
        assert_eq!(dec.samples_f32().len(), 1152);
        assert_eq!(dec.waveform(8).unwrap().rms.len(), 8);
    }
}
