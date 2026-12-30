//! Pure-Rust integration tests for `libaudio` (zero `nsh-core` dependency).

use std::f32::consts::TAU;

use libaudio::{
    AudioError, MixerState, apply_fade_in, apply_fade_out, apply_gain, compute_spectrum, compute_waveform,
    decode_audio_bytes, devices_available, encode_wav_pcm16, list_devices, normalize_peak,
    resample_interleaved, sanitize_pcm_sample,
};

fn sine_mono(sample_rate: u32, frames: usize, hz: f32, amp: f32) -> Vec<f32> {
    (0..frames)
        .map(|i| amp * (TAU * hz * (i as f32) / (sample_rate as f32)).sin())
        .collect()
}

#[test]
fn pure_rust_wav_roundtrip_resample_fft_and_waveform() {
    let samples = sine_mono(48_000, 12_000, 440.0, 0.5);
    let wav = encode_wav_pcm16(&samples, 48_000, 1).expect("encode wav");

    let decoded = decode_audio_bytes(wav, Some("wav")).expect("decode wav");
    assert_eq!(decoded.info.sample_rate, 48_000);
    assert_eq!(decoded.info.channels, 1);
    assert_eq!(decoded.info.frame_count, 12_000);
    assert!((decoded.info.duration_ms - 250.0).abs() < 0.5);

    let wf = compute_waveform(&decoded.samples, 1, 32).expect("waveform");
    assert_eq!(wf.buckets.len(), 32);
    assert_eq!(wf.rms.len(), 32);
    assert!(wf.peak > 0.48 && wf.peak <= 0.52, "peak={}", wf.peak);

    let resampled = resample_interleaved(&decoded.samples, 48_000, 16_000, 1).expect("resample");
    assert_eq!(resampled.len(), 4_000);

    let spec = compute_spectrum(&resampled, 16_000, 1, 0, 2048).expect("spectrum");
    let bin_hz = 16_000.0_f32 / 2048.0_f32;
    assert!(
        (spec.dominant_hz - 440.0).abs() <= bin_hz,
        "expected ~440 Hz, got {} Hz",
        spec.dominant_hz
    );
}

#[test]
fn pure_rust_gain_normalize_and_fade_helpers() {
    let input = vec![0.25, -0.5, f32::NAN, f32::INFINITY];
    let gained = apply_gain(&input, 2.0).expect("apply_gain");
    assert_eq!(gained, vec![0.5, -1.0, 0.0, 0.0]);
    assert!(matches!(apply_gain(&input, -0.1), Err(AudioError::InvalidInput(_))));
    assert!(matches!(apply_gain(&input, f32::NAN), Err(AudioError::InvalidInput(_))));

    let normalized = normalize_peak(&[0.1, -0.2, 0.05, f32::NAN], 0.8).expect("normalize_peak");
    assert!((normalized[0] - 0.4).abs() < 1e-6);
    assert!((normalized[1] + 0.8).abs() < 1e-6);
    assert!((normalized[2] - 0.2).abs() < 1e-6);
    assert_eq!(normalized[3], 0.0);

    // Silent input does not divide by zero.
    let silent_norm = normalize_peak(&[0.0, 0.0, f32::NAN], 1.0).expect("normalize silent");
    assert_eq!(silent_norm, vec![0.0, 0.0, 0.0]);
    assert!(matches!(normalize_peak(&[0.5], 1.5), Err(AudioError::InvalidInput(_))));

    // Fade-in & fade-out over stereo frames.
    let stereo = vec![1.0_f32; 8]; // 4 stereo frames
    let faded_in = apply_fade_in(&stereo, 2, 4).expect("fade_in");
    assert_eq!(faded_in[0], 0.0);
    assert_eq!(faded_in[1], 0.0);
    assert!((faded_in[2] - 0.25).abs() < 1e-6);
    assert!((faded_in[4] - 0.5).abs() < 1e-6);
    assert!((faded_in[6] - 0.75).abs() < 1e-6);

    let faded_out = apply_fade_out(&stereo, 2, 4).expect("fade_out");
    assert!((faded_out[0] - 0.75).abs() < 1e-6);
    assert!((faded_out[2] - 0.5).abs() < 1e-6);
    assert!((faded_out[4] - 0.25).abs() < 1e-6);
    assert_eq!(faded_out[6], 0.0);
    assert_eq!(faded_out[7], 0.0);

    assert!(matches!(apply_fade_in(&stereo, 0, 2), Err(AudioError::InvalidInput(_))));
    assert!(matches!(
        apply_fade_in(&[0.5, 0.5, 0.5], 2, 1),
        Err(AudioError::InvalidInput(_))
    ));
    assert!(matches!(apply_fade_out(&stereo, 0, 2), Err(AudioError::InvalidInput(_))));
    assert!(matches!(
        apply_fade_out(&[0.5, 0.5, 0.5], 2, 1),
        Err(AudioError::InvalidInput(_))
    ));
}

#[test]
fn pure_rust_mixer_and_wav_nan_sanitization() {
    let mut mixer = MixerState::new(48_000).expect("mixer");
    assert_eq!(mixer.sample_rate(), 48_000);

    let t1 = mixer
        .add_track(&[0.5, 0.5], 48_000, 1, 1.0, -1.0)
        .expect("track 1");
    let t2 = mixer
        .add_track(&[0.4, 0.4], 48_000, 1, 1.0, 1.0)
        .expect("track 2");
    assert_eq!(mixer.track_count(), 2);

    let out = mixer.render_frames(2).expect("render");
    assert_eq!(out.len(), 4);
    assert!((out[0] - 0.5).abs() < 1e-6);
    assert!((out[1] - 0.4).abs() < 1e-6);

    mixer.remove_track(t1).expect("remove t1");
    mixer.remove_track(t2).expect("remove t2");
    assert_eq!(mixer.track_count(), 0);

    assert_eq!(sanitize_pcm_sample(f32::NAN), 0.0);
    assert_eq!(sanitize_pcm_sample(f32::INFINITY), 0.0);
    assert_eq!(sanitize_pcm_sample(2.0), 1.0);
    assert_eq!(sanitize_pcm_sample(-2.0), -1.0);

    let wav = encode_wav_pcm16(&[f32::NAN, f32::INFINITY, 1.5, -1.5], 16_000, 2).expect("wav");
    let dec = decode_audio_bytes(wav, Some("wav")).expect("decode");
    assert_eq!(dec.samples[0], 0.0);
    assert_eq!(dec.samples[1], 0.0);
    assert!((dec.samples[2] - 1.0).abs() < 1e-3);
    assert!((dec.samples[3] + 1.0).abs() < 1e-3);
}

#[test]
fn device_feature_behavior_matches_compilation_mode() {
    #[cfg(not(feature = "device"))]
    {
        assert!(!devices_available());
        let err = list_devices().expect_err("device feature disabled");
        assert_eq!(err.code(), "ERR_FEATURE_UNAVAILABLE_ON_PLATFORM");
    }
    #[cfg(feature = "device")]
    {
        assert!(devices_available());
        #[cfg(not(target_os = "android"))]
        if let Err(err) = list_devices() {
            assert_ne!(err.code(), "ERR_FEATURE_UNAVAILABLE_ON_PLATFORM");
        }
    }
}

#[test]
fn wav_alaw_fmt_cbsize_overflow_is_rejected_without_panic_while_valid_alaw_decodes() {
    // Crafted 18-byte A-law fmt chunk with cbSize = 8 followed by a JUNK chunk embedding a fake
    // 32,768-channel PCM16 fmt chunk: must fail cleanly with Processing (EIO), never panic.
    let mut crafted = Vec::new();
    crafted.extend_from_slice(b"RIFF");
    crafted.extend_from_slice(&0_u32.to_le_bytes()); // patched below
    crafted.extend_from_slice(b"WAVE");
    // fmt chunk (len = 18, format = A-law 0x0006, cbSize = 8 -> exceeds 18-byte chunk!)
    crafted.extend_from_slice(b"fmt ");
    crafted.extend_from_slice(&18_u32.to_le_bytes());
    crafted.extend_from_slice(&0x0006_u16.to_le_bytes()); // A-law
    crafted.extend_from_slice(&1_u16.to_le_bytes()); // channels
    crafted.extend_from_slice(&8_000_u32.to_le_bytes()); // sample rate
    crafted.extend_from_slice(&8_000_u32.to_le_bytes()); // byte rate
    crafted.extend_from_slice(&1_u16.to_le_bytes()); // block align
    crafted.extend_from_slice(&8_u16.to_le_bytes()); // bits per sample
    crafted.extend_from_slice(&8_u16.to_le_bytes()); // invalid non-zero cbSize
    // JUNK chunk whose payload starts with a smuggled 32,768-channel PCM16 fmt chunk
    let mut smuggled_fmt = Vec::new();
    smuggled_fmt.extend_from_slice(b"fmt ");
    smuggled_fmt.extend_from_slice(&16_u32.to_le_bytes());
    smuggled_fmt.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    smuggled_fmt.extend_from_slice(&32_768_u16.to_le_bytes()); // 32768 * 2 overflows u16
    smuggled_fmt.extend_from_slice(&8_000_u32.to_le_bytes());
    smuggled_fmt.extend_from_slice(&65_536_u32.to_le_bytes());
    smuggled_fmt.extend_from_slice(&2_u16.to_le_bytes());
    smuggled_fmt.extend_from_slice(&16_u16.to_le_bytes());
    crafted.extend_from_slice(b"JUNK");
    crafted.extend_from_slice(&(smuggled_fmt.len() as u32).to_le_bytes());
    crafted.extend_from_slice(&smuggled_fmt);
    crafted.extend_from_slice(b"data");
    crafted.extend_from_slice(&4_u32.to_le_bytes());
    crafted.extend_from_slice(&[0xD5, 0xD5, 0xD5, 0xD5]);
    let riff_len = (crafted.len() - 8) as u32;
    crafted[4..8].copy_from_slice(&riff_len.to_le_bytes());

    let err = decode_audio_bytes(crafted, Some("wav")).expect_err("cbSize > 0 on 18-byte A-law must fail");
    assert!(matches!(err, AudioError::Processing(_)), "unexpected error: {err:?}");

    // Valid control: 18-byte A-law WAV with cbSize = 0 decodes cleanly.
    let mut valid_alaw = Vec::new();
    valid_alaw.extend_from_slice(b"RIFF");
    valid_alaw.extend_from_slice(&42_u32.to_le_bytes());
    valid_alaw.extend_from_slice(b"WAVE");
    valid_alaw.extend_from_slice(b"fmt ");
    valid_alaw.extend_from_slice(&18_u32.to_le_bytes());
    valid_alaw.extend_from_slice(&0x0006_u16.to_le_bytes());
    valid_alaw.extend_from_slice(&1_u16.to_le_bytes());
    valid_alaw.extend_from_slice(&8_000_u32.to_le_bytes());
    valid_alaw.extend_from_slice(&8_000_u32.to_le_bytes());
    valid_alaw.extend_from_slice(&1_u16.to_le_bytes());
    valid_alaw.extend_from_slice(&8_u16.to_le_bytes());
    valid_alaw.extend_from_slice(&0_u16.to_le_bytes()); // cbSize = 0
    valid_alaw.extend_from_slice(b"data");
    valid_alaw.extend_from_slice(&4_u32.to_le_bytes());
    valid_alaw.extend_from_slice(&[0xD5, 0xD5, 0xD5, 0xD5]);

    let decoded = decode_audio_bytes(valid_alaw, Some("wav")).expect("valid A-law WAV must decode");
    assert_eq!(decoded.info.sample_rate, 8_000);
    assert_eq!(decoded.info.channels, 1);
    assert_eq!(decoded.info.frame_count, 4);
}

#[test]
fn leading_apev2_with_large_nul_text_item_does_not_amplify_memory_and_decodes_wav() {
    let wav = encode_wav_pcm16(&sine_mono(8_000, 64, 440.0, 0.5), 8_000, 1).expect("encode wav");

    // Construct a leading APEv2 tag containing a 1 MiB text item filled with NUL bytes.
    // Symphonia's ApeReader would split this into 1M Strings (~24 MiB+); our structural scanner
    // skips it with zero allocation.
    let val_len = 1_048_576_u32;
    let key = b"Comment\0";
    let items_len = 8 + key.len() + (val_len as usize);
    let tag_size = (items_len + 32) as u32; // items + footer

    let mut payload = Vec::with_capacity(32 + items_len + 32 + wav.len());
    // Header (is_header = 0x2000_0000, has_header = 0x8000_0000, has_footer = 0x4000_0000)
    payload.extend_from_slice(b"APETAGEX");
    payload.extend_from_slice(&2000_u32.to_le_bytes());
    payload.extend_from_slice(&tag_size.to_le_bytes());
    payload.extend_from_slice(&1_u32.to_le_bytes());
    payload.extend_from_slice(&0xE000_0000_u32.to_le_bytes());
    payload.extend_from_slice(&[0u8; 8]);
    // Item (UTF-8 text, item_flags = 0)
    payload.extend_from_slice(&val_len.to_le_bytes());
    payload.extend_from_slice(&0_u32.to_le_bytes());
    payload.extend_from_slice(key);
    payload.resize(payload.len() + (val_len as usize), 0u8);
    // Footer (is_header cleared)
    payload.extend_from_slice(b"APETAGEX");
    payload.extend_from_slice(&2000_u32.to_le_bytes());
    payload.extend_from_slice(&tag_size.to_le_bytes());
    payload.extend_from_slice(&1_u32.to_le_bytes());
    payload.extend_from_slice(&0xC000_0000_u32.to_le_bytes());
    payload.extend_from_slice(&[0u8; 8]);
    payload.extend_from_slice(&wav);

    let decoded = decode_audio_bytes(payload, Some("wav")).expect("WAV after NUL-filled APEv2 must decode");
    assert_eq!(decoded.info.sample_rate, 8_000);
    assert_eq!(decoded.info.frame_count, 64);
}

#[test]
fn resampler_enforces_memory_budget_on_extreme_upsample_ratio() {
    let err = resample_interleaved(&[0.5], 1, 10_000_000, 1)
        .expect_err("1 Hz -> 10 MHz upsample must be rejected by memory budget");
    assert!(matches!(err, AudioError::InvalidInput(_)), "unexpected error: {err:?}");
    assert_eq!(err.code(), "EINVAL");

    let mut mixer = MixerState::new(10_000_000).expect("mixer");
    let mix_err = mixer
        .add_track(&[0.5], 1, 1, 1.0, 0.0)
        .expect_err("cross-rate mixer track exceeding budget must fail with EINVAL");
    assert!(matches!(mix_err, AudioError::InvalidInput(_)));

    // Adjacent valid control: moderate upsampling still succeeds cleanly.
    let valid = resample_interleaved(&vec![0.25_f32; 64], 8_000, 48_000, 1).expect("valid 6x upsample");
    assert_eq!(valid.len(), 64 * 6);
    assert!(valid.iter().all(|s| s.is_finite()));
}

#[cfg(all(feature = "device", target_os = "linux"))]
#[test]
fn alsa_hidden_default_device_is_reported_as_default() {
    if std::env::var_os("LIBAUDIO_RUN_HIDDEN_ALSA_CHILD").is_some() {
        let devices = list_devices().expect("list_devices with custom ALSA_CONFIG_PATH");
        let default_dev = devices
            .iter()
            .find(|d| d.id == "alsa:default")
            .unwrap_or_else(|| panic!("expected alsa:default to be appended: {devices:?}"));
        assert!(
            default_dev.is_default,
            "default device must have is_default=true: {default_dev:?}"
        );
        assert!(
            default_dev.is_input || default_dev.is_output,
            "default device must support at least one direction: {default_dev:?}"
        );
        let beta = devices
            .iter()
            .find(|d| d.id == "alsa:beta")
            .unwrap_or_else(|| panic!("expected alsa:beta in {devices:?}"));
        assert!(!beta.is_default, "non-default device must have is_default=false: {beta:?}");
        return;
    }

    let conf = r#"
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
}
pcm.beta {
    type null
    hint {
        show on
        description "Beta Device"
    }
}
"#;
    let dir = tempfile::tempdir().expect("tempdir");
    let conf_path = dir.path().join("asound.conf");
    std::fs::write(&conf_path, conf).expect("write asound.conf");

    let exe = std::env::current_exe().expect("current_exe");
    let output = std::process::Command::new(exe)
        .arg("--exact")
        .arg("alsa_hidden_default_device_is_reported_as_default")
        .env("ALSA_CONFIG_PATH", &conf_path)
        .env("LIBAUDIO_RUN_HIDDEN_ALSA_CHILD", "1")
        .output()
        .expect("spawn ALSA child test");
    assert!(
        output.status.success(),
        "ALSA hidden default child test failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn adpcm_fmt_with_unconsumed_trailing_smuggled_fmt_is_rejected() {
    // IMA-ADPCM fmt chunk declares chunk_len = 44 while cbSize = 2 (Symphonia only consumes 20 bytes
    // and would parse the remaining 24 bytes as a smuggled 32,768-channel PCM16 fmt chunk).
    let mut smuggled_fmt = Vec::new();
    smuggled_fmt.extend_from_slice(b"fmt ");
    smuggled_fmt.extend_from_slice(&16_u32.to_le_bytes());
    smuggled_fmt.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    smuggled_fmt.extend_from_slice(&32_768_u16.to_le_bytes()); // overflows u16 * 2
    smuggled_fmt.extend_from_slice(&8_000_u32.to_le_bytes());
    smuggled_fmt.extend_from_slice(&65_536_u32.to_le_bytes());
    smuggled_fmt.extend_from_slice(&2_u16.to_le_bytes());
    smuggled_fmt.extend_from_slice(&16_u16.to_le_bytes());

    let mut wav = Vec::new();
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&0_u32.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&((20 + smuggled_fmt.len()) as u32).to_le_bytes());
    wav.extend_from_slice(&0x0011_u16.to_le_bytes()); // IMA-ADPCM
    wav.extend_from_slice(&1_u16.to_le_bytes()); // channels
    wav.extend_from_slice(&8_000_u32.to_le_bytes());
    wav.extend_from_slice(&4_000_u32.to_le_bytes());
    wav.extend_from_slice(&256_u16.to_le_bytes()); // block_align
    wav.extend_from_slice(&4_u16.to_le_bytes()); // bits_per_sample
    wav.extend_from_slice(&2_u16.to_le_bytes()); // cbSize = 2
    wav.extend_from_slice(&505_u16.to_le_bytes()); // samples_per_block
    wav.extend_from_slice(&smuggled_fmt);
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&256_u32.to_le_bytes());
    wav.resize(wav.len() + 256, 0u8);
    let riff_len = (wav.len() - 8) as u32;
    wav[4..8].copy_from_slice(&riff_len.to_le_bytes());

    let err = decode_audio_bytes(wav, Some("wav")).expect_err("ADPCM fmt trailing mismatch must fail");
    assert!(matches!(err, AudioError::Processing(_)), "unexpected error: {err:?}");
}

#[test]
fn junk_plus_large_id3v2_before_wav_skips_structurally_without_metadata_amplification() {
    let wav = encode_wav_pcm16(&sine_mono(8_000, 32, 440.0, 0.5), 8_000, 1).expect("encode wav");
    // Leading junk + ID3v2.4 tag with 512 KiB of NUL bytes + WAV.
    let body_len = 512 * 1024usize;
    let syncsafe = [
        ((body_len >> 21) & 0x7F) as u8,
        ((body_len >> 14) & 0x7F) as u8,
        ((body_len >> 7) & 0x7F) as u8,
        (body_len & 0x7F) as u8,
    ];
    let mut payload = Vec::with_capacity(16 + 10 + body_len + wav.len());
    payload.extend_from_slice(b"JUNK_PREFIX_DATA");
    payload.extend_from_slice(b"ID3\x04\x00\x00");
    payload.extend_from_slice(&syncsafe);
    payload.resize(payload.len() + body_len, 0u8);
    payload.extend_from_slice(&wav);

    let decoded = decode_audio_bytes(payload, Some("wav")).expect("decode WAV after junk+ID3v2");
    assert_eq!(decoded.info.sample_rate, 8_000);
    assert_eq!(decoded.info.frame_count, 32);
}

#[test]
fn repeated_invalid_backward_apev2_footers_are_bounded_by_work_budget() {
    // 1,000 tiny APEv2 items followed by 500 invalid backward-seeking footers all pointing to offset 0.
    let mut payload = Vec::new();
    let item_count = 1_000_u32;
    for _ in 0..item_count {
        payload.extend_from_slice(&0_u32.to_le_bytes()); // val_len = 0
        payload.extend_from_slice(&0_u32.to_le_bytes()); // flags = 0
        payload.extend_from_slice(b"AA\0"); // 2-byte key + NUL = 11 bytes/item
    }
    let items_end = payload.len();
    for i in 0..500usize {
        let footer_pos = items_end + i * 32;
        let seek_back = (footer_pos + 32) as u32;
        payload.extend_from_slice(b"APETAGEX");
        payload.extend_from_slice(&2000_u32.to_le_bytes());
        payload.extend_from_slice(&seek_back.to_le_bytes());
        payload.extend_from_slice(&item_count.to_le_bytes());
        // Footer flag (is_header = 0, has_header = 0) -> triggers backward seek & item rescan, then
        // fails footer verification because `items_end` has a mismatched size.
        payload.extend_from_slice(&0x4000_0000_u32.to_le_bytes());
        payload.extend_from_slice(&[0u8; 8]);
    }

    let err = decode_audio_bytes(payload, Some("mp3")).expect_err("repeated invalid APEv2 footers must fail");
    assert!(matches!(err, AudioError::Processing(_)), "unexpected error: {err:?}");
}

#[test]
fn resampler_enforces_rubato_working_buffer_budget_for_high_channel_f64() {
    // 400 frames * 65,535 channels * 8 bytes (f64) + Rubato internal history exceeds 256 MiB.
    let mut samples = vec![0.0_f32; 400 * 65_535];
    samples[0] = f32::MAX; // force f64 promotion
    let err = resample_interleaved(&samples, 48_000, 3_000, 65_535)
        .expect_err("high-channel f64 resample exceeding total working budget must fail");
    assert!(matches!(err, AudioError::InvalidInput(_)), "unexpected error: {err:?}");
    assert_eq!(err.code(), "EINVAL");
}

#[test]
fn waveform_short_high_channel_many_buckets_completes_in_linear_time() {
    // 1 frame * 65,535 channels with 100,000 buckets must precompute per-frame stats once.
    let mut frame = vec![0.0_f32; 65_535];
    frame[0] = 0.75;
    frame[65_534] = -0.25;
    let wf = compute_waveform(&frame, 65_535, 100_000).expect("waveform");
    assert_eq!(wf.buckets.len(), 100_000);
    assert_eq!(wf.rms.len(), 100_000);
    assert!((wf.peak - 0.75).abs() < 1e-6);
    assert!((wf.buckets[0] - 0.75).abs() < 1e-6);
    assert!((wf.buckets[99_999] - 0.75).abs() < 1e-6);
    let expected_rms = (0.5_f64 / 65_535.0_f64) as f32;
    assert!((wf.rms[0] - expected_rms).abs() < 1e-7);
}
