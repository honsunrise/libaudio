use std::borrow::Cow;
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::io::Cursor;
use std::sync::OnceLock;

use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{
    Async, FixedAsync, Indexing, Resampler, Sample, SincInterpolationParameters, SincInterpolationType,
    WindowFunction,
};
use rustfft::FftPlanner;
use rustfft::num_complex::Complex;
use symphonia::core::audio::{Audio, GenericAudioBufferRef};
use symphonia::core::codecs::CodecParameters;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::codecs::audio::well_known::{
    CODEC_ID_ADPCM_IMA_WAV, CODEC_ID_ADPCM_MS, CODEC_ID_FLAC, CODEC_ID_MP1, CODEC_ID_MP2, CODEC_ID_MP3,
};
use symphonia::core::formats::probe::{Hint, Probe};
use symphonia::core::formats::{FormatOptions, FormatReader, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::packet::PacketBuilder;
use symphonia::core::units::Duration;
use symphonia::default::formats::{FlacReader, MkvReader, MpaReader, OggReader, WavReader};

use crate::error::AudioError;
use crate::types::{AudioInfo, SpectrumFrame, WaveformPeaks};

const MAX_FFT_SIZE: u32 = 1 << 20;
const MAX_DSP_OUTPUT_BYTES: usize = 64 * 1024 * 1024;
/// Maximum decoded PCM buffer size allowed by [`decode_audio_bytes`] (256 MiB of `f32` samples).
pub const MAX_DECODED_PCM_BYTES: usize = 256 * 1024 * 1024;
const MAX_DECODED_PCM_SAMPLES: usize = MAX_DECODED_PCM_BYTES / std::mem::size_of::<f32>();
const MAX_RESAMPLE_BUFFER_BYTES: usize = MAX_DECODED_PCM_BYTES;
const MAX_APE_SCAN_WORK_ITEMS: usize = 262_144;
const MAX_STAGE_DOWNSAMPLE_FACTOR: f64 = 16.0;
const SINC_LEN: usize = 128;

fn audio_probe() -> &'static Probe {
    static PROBE: OnceLock<Probe> = OnceLock::new();
    PROBE.get_or_init(|| {
        let mut probe = Probe::default();
        probe.register_format::<FlacReader<'_>>();
        probe.register_format::<MkvReader<'_>>();
        probe.register_format::<MpaReader<'_>>();
        probe.register_format::<OggReader<'_>>();
        probe.register_format::<WavReader<'_>>();
        probe
    })
}

/// Replaces non-finite samples with `0.0` and clamps finite PCM samples to `[-1.0, 1.0]`.
#[inline]
pub fn sanitize_pcm_sample(sample: f32) -> f32 {
    if sample.is_finite() {
        sample.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn sanitize_pcm_sample_f64(sample: f64) -> f32 {
    if sample.is_finite() {
        sample.clamp(-1.0, 1.0) as f32
    } else {
        0.0
    }
}

fn try_alloc_vec<T>(len: usize, err_msg: &str) -> Result<Vec<T>, AudioError> {
    let bytes = len
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| AudioError::InvalidInput(err_msg.to_owned()))?;
    if bytes > isize::MAX as usize {
        return Err(AudioError::InvalidInput(err_msg.to_owned()));
    }
    let mut vec = Vec::new();
    vec.try_reserve_exact(len)
        .map_err(|_| AudioError::InvalidInput(err_msg.to_owned()))?;
    Ok(vec)
}

const WAVE_FORMAT_PCM: u16 = 0x0001;
const WAVE_FORMAT_ADPCM: u16 = 0x0002;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
const WAVE_FORMAT_ALAW: u16 = 0x0006;
const WAVE_FORMAT_MULAW: u16 = 0x0007;
const WAVE_FORMAT_ADPCM_IMA: u16 = 0x0011;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
const MAX_STD_WAVE_EXTENSIBLE_CHANNELS: u16 = 18;
const KSDATAFORMAT_SUBTYPE_PCM: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];
const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];
const KSDATAFORMAT_SUBTYPE_ALAW: [u8; 16] = [
    0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];
const KSDATAFORMAT_SUBTYPE_MULAW: [u8; 16] = [
    0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];
const KSDATAFORMAT_SUBTYPE_AMBISONIC_B_FORMAT_PCM: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x21, 0x07, 0xD3, 0x11, 0x86, 0x44, 0xC8, 0xC1, 0xCA, 0x00, 0x00, 0x00,
];
const KSDATAFORMAT_SUBTYPE_AMBISONIC_B_FORMAT_IEEE_FLOAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x21, 0x07, 0xD3, 0x11, 0x86, 0x44, 0xC8, 0xC1, 0xCA, 0x00, 0x00, 0x00,
];

fn skip_id3v2_at(bytes: &[u8], start: usize, allow_footer: bool) -> Option<usize> {
    if !start.checked_add(10).is_some_and(|end| end <= bytes.len()) || &bytes[start..start + 3] != b"ID3" {
        return None;
    }
    let major_version = bytes[start + 3];
    let minor_version = bytes[start + 4];
    let flags = bytes[start + 5];
    if !(2..=4).contains(&major_version)
        || minor_version == 0xFF
        || (major_version == 2 && (flags & 0x40) != 0)
    {
        return None;
    }
    let size_bytes = &bytes[start + 6..start + 10];
    if allow_footer && size_bytes.iter().any(|&b| (b & 0x80) != 0) {
        return None;
    }
    let tag_size = (usize::from(size_bytes[0] & 0x7F) << 21)
        | (usize::from(size_bytes[1] & 0x7F) << 14)
        | (usize::from(size_bytes[2] & 0x7F) << 7)
        | usize::from(size_bytes[3] & 0x7F);
    let body_end = start.checked_add(10)?.checked_add(tag_size)?;
    if body_end > bytes.len() {
        return None;
    }
    if allow_footer
        && major_version == 4
        && (flags & 0x10) != 0
        && let Some(footer_end) = body_end.checked_add(10)
        && footer_end <= bytes.len()
        && &bytes[body_end..body_end + 3] == b"3DI"
        && bytes[body_end + 3..footer_end] == bytes[start + 3..start + 10]
    {
        return Some(footer_end);
    }
    Some(body_end)
}

/// Structurally validates and skips `item_count` APEv2 items starting at `cursor` without
/// allocating strings or splitting NUL-delimited text lists, charging each inspected item against
/// a shared per-decode `work_budget`.
fn skip_apev2_items_structural(
    bytes: &[u8],
    mut cursor: usize,
    item_count: u32,
    limit_end: usize,
    work_budget: &mut usize,
) -> Result<Option<usize>, AudioError> {
    let end = limit_end.min(bytes.len());
    for _ in 0..item_count {
        if *work_budget == 0 {
            return Err(AudioError::Processing("APEv2 metadata scan budget exceeded".to_owned()));
        }
        *work_budget -= 1;

        let Some(header_end) = cursor.checked_add(8) else {
            return Ok(None);
        };
        if header_end > end {
            return Ok(None);
        }
        let Ok(val_len) =
            usize::try_from(u32::from_le_bytes(bytes[cursor..cursor + 4].try_into().expect("4 bytes")))
        else {
            return Ok(None);
        };
        let item_flags = u32::from_le_bytes(bytes[cursor + 4..header_end].try_into().expect("4 bytes"));
        if ((item_flags >> 1) & 0x03) == 0x03 {
            return Ok(None);
        }
        let key_search_end = end.min(header_end.saturating_add(256));
        let Some(key_rel_end) = bytes[header_end..key_search_end].iter().position(|&b| b == 0) else {
            return Ok(None);
        };
        if !(2..=255).contains(&key_rel_end)
            || !bytes[header_end..header_end + key_rel_end]
                .iter()
                .all(|&b| (0x20..=0x7E).contains(&b))
        {
            return Ok(None);
        }
        let val_start = header_end + key_rel_end + 1;
        let Some(val_end) = val_start.checked_add(val_len) else {
            return Ok(None);
        };
        if val_end > end {
            return Ok(None);
        }
        cursor = val_end;
    }
    Ok(Some(cursor))
}

/// Structurally validates a leading APEv2 tag at `start` (without materializing tag values or
/// splitting NUL-delimited text lists) and returns the strictly advancing byte offset immediately
/// following the tag. Rejects non-advancing backward-seeking APEv2 footers that would otherwise
/// cause infinite probing loops or bypass container pre-validation.
fn skip_leading_apev2_at(
    bytes: &[u8],
    start: usize,
    work_budget: &mut usize,
) -> Result<Option<usize>, AudioError> {
    let Some(rem) = bytes.get(start..) else {
        return Ok(None);
    };
    if rem.len() < 32 || &rem[0..12] != b"APETAGEX\xd0\x07\x00\x00" {
        return Ok(None);
    }
    if *work_budget == 0 {
        return Err(AudioError::Processing("APEv2 metadata scan budget exceeded".to_owned()));
    }
    *work_budget -= 1;

    let tag_size = u32::from_le_bytes(rem[12..16].try_into().expect("4 bytes"));
    let item_count = u32::from_le_bytes(rem[16..20].try_into().expect("4 bytes"));
    let flags = u32::from_le_bytes(rem[20..24].try_into().expect("4 bytes"));
    let has_header = (flags & 0x8000_0000) != 0;
    let has_footer = (flags & 0x4000_0000) != 0;
    let is_header = (flags & 0x2000_0000) != 0;
    let real_size = u64::from(tag_size) + if has_header { 32 } else { 0 };

    let mut cursor = if !is_header {
        // Mirror Symphonia's footer backward seek from `start + 32` by `real_size`.
        let Some(after_footer) = start.checked_add(32) else {
            return Ok(None);
        };
        let Some(tag_start_u64) = (after_footer as u64).checked_sub(real_size) else {
            return Ok(None);
        };
        let Ok(mut pos) = usize::try_from(tag_start_u64) else {
            return Ok(None);
        };
        if has_header {
            let Some(hdr_end) = pos.checked_add(32) else {
                return Ok(None);
            };
            if hdr_end > bytes.len() {
                return Ok(None);
            }
            let hdr = &bytes[pos..hdr_end];
            if &hdr[0..12] != b"APETAGEX\xd0\x07\x00\x00" {
                return Ok(None);
            }
            let hdr_size = u32::from_le_bytes(hdr[12..16].try_into().expect("4 bytes"));
            let hdr_items = u32::from_le_bytes(hdr[16..20].try_into().expect("4 bytes"));
            let hdr_flags = u32::from_le_bytes(hdr[20..24].try_into().expect("4 bytes"));
            let hdr_has_header = (hdr_flags & 0x8000_0000) != 0;
            let hdr_has_footer = (hdr_flags & 0x4000_0000) != 0;
            let hdr_is_header = (hdr_flags & 0x2000_0000) != 0;
            if hdr_size != tag_size
                || hdr_items != item_count
                || hdr_has_header != has_header
                || hdr_has_footer != has_footer
                || !hdr_is_header
            {
                return Ok(None);
            }
            pos = hdr_end;
        }
        pos
    } else {
        let Some(items_start) = start.checked_add(32) else {
            return Ok(None);
        };
        items_start
    };

    cursor = match skip_apev2_items_structural(bytes, cursor, item_count, bytes.len(), work_budget)? {
        Some(end) => end,
        None => return Ok(None),
    };

    // Mirror Symphonia's `ApeReader::read_all()`: always read and verify the trailing 32-byte footer.
    let Some(footer_end) = cursor.checked_add(32) else {
        return Ok(None);
    };
    if footer_end > bytes.len() {
        return Ok(None);
    }
    let ftr = &bytes[cursor..footer_end];
    if &ftr[0..12] != b"APETAGEX\xd0\x07\x00\x00" {
        return Ok(None);
    }
    let ftr_size = u32::from_le_bytes(ftr[12..16].try_into().expect("4 bytes"));
    let ftr_items = u32::from_le_bytes(ftr[16..20].try_into().expect("4 bytes"));
    let ftr_flags = u32::from_le_bytes(ftr[20..24].try_into().expect("4 bytes"));
    let ftr_has_header = (ftr_flags & 0x8000_0000) != 0;
    let ftr_has_footer = (ftr_flags & 0x4000_0000) != 0;
    if ftr_size != tag_size
        || ftr_items != item_count
        || ftr_has_header != has_header
        || ftr_has_footer != has_footer
    {
        return Ok(None);
    }
    cursor = footer_end;

    if cursor > start && cursor <= bytes.len() {
        Ok(Some(cursor))
    } else {
        Err(AudioError::Processing("invalid non-advancing APEv2 metadata tag".to_owned()))
    }
}

fn skip_leading_metadata_at(
    bytes: &[u8],
    start: usize,
    allow_id3_footer: bool,
    work_budget: &mut usize,
) -> Result<Option<usize>, AudioError> {
    if let Some(end) = skip_id3v2_at(bytes, start, allow_id3_footer) {
        return Ok(Some(end));
    }
    skip_leading_apev2_at(bytes, start, work_budget)
}

#[inline]
fn is_non_wav_non_mpeg_container_magic(rem: &[u8]) -> bool {
    rem.len() >= 4 && (&rem[0..4] == b"fLaC" || &rem[0..4] == b"OggS" || &rem[0..4] == b"\x1A\x45\xDF\xA3")
}

/// Parses a 4-byte MPEG audio frame header (matching Symphonia's `symphonia-bundle-mp3` rules)
/// and returns `(total_frame_bytes, samples_per_frame)` if valid.
fn parse_mpeg_frame_info(slice: &[u8]) -> Option<(usize, u16)> {
    const BIT_RATES_MPEG1_L1: [u32; 15] = [
        0, 32_000, 64_000, 96_000, 128_000, 160_000, 192_000, 224_000, 256_000, 288_000, 320_000, 352_000,
        384_000, 416_000, 448_000,
    ];
    const BIT_RATES_MPEG1_L2: [u32; 15] = [
        0, 32_000, 48_000, 56_000, 64_000, 80_000, 96_000, 112_000, 128_000, 160_000, 192_000, 224_000,
        256_000, 320_000, 384_000,
    ];
    const BIT_RATES_MPEG1_L3: [u32; 15] = [
        0, 32_000, 40_000, 48_000, 56_000, 64_000, 80_000, 96_000, 112_000, 128_000, 160_000, 192_000,
        224_000, 256_000, 320_000,
    ];
    const BIT_RATES_MPEG2_L1: [u32; 15] = [
        0, 32_000, 48_000, 56_000, 64_000, 80_000, 96_000, 112_000, 128_000, 144_000, 160_000, 176_000,
        192_000, 224_000, 256_000,
    ];
    const BIT_RATES_MPEG2_L23: [u32; 15] = [
        0, 8_000, 16_000, 24_000, 32_000, 40_000, 48_000, 56_000, 64_000, 80_000, 96_000, 112_000, 128_000,
        144_000, 160_000,
    ];

    if slice.len() < 4 {
        return None;
    }
    let header = u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]);
    if (header & 0xFFE0_0000) != 0xFFE0_0000 {
        return None;
    }
    let version = (header >> 19) & 0x03;
    let layer = (header >> 17) & 0x03;
    let bitrate_idx = ((header >> 12) & 0x0F) as usize;
    let sample_rate_idx = (header >> 10) & 0x03;
    if version == 0x01 || layer == 0x00 || bitrate_idx == 0 || bitrate_idx == 0x0F || sample_rate_idx == 0x03
    {
        return None;
    }

    let bitrate = match (version, layer) {
        (0x03, 0x03) => BIT_RATES_MPEG1_L1[bitrate_idx],
        (0x03, 0x02) => BIT_RATES_MPEG1_L2[bitrate_idx],
        (0x03, 0x01) => BIT_RATES_MPEG1_L3[bitrate_idx],
        (_, 0x03) => BIT_RATES_MPEG2_L1[bitrate_idx],
        _ => BIT_RATES_MPEG2_L23[bitrate_idx],
    };

    let sample_rate = match (version, sample_rate_idx) {
        (0x03, 0) => 44_100_u32,
        (0x03, 1) => 48_000_u32,
        (0x03, 2) => 32_000_u32,
        (0x02, 0) => 22_050_u32,
        (0x02, 1) => 24_000_u32,
        (0x02, 2) => 16_000_u32,
        (0x00, 0) => 11_025_u32,
        (0x00, 1) => 12_000_u32,
        (0x00, 2) => 8_000_u32,
        _ => return None,
    };

    if layer == 0x02 {
        let is_mono = ((header >> 6) & 0x03) == 0x03;
        if is_mono {
            if matches!(bitrate, 224_000 | 256_000 | 320_000 | 384_000) {
                return None;
            }
        } else if matches!(bitrate, 32_000 | 48_000 | 56_000 | 80_000) {
            return None;
        }
    }

    let factor: u32 = match (version, layer) {
        (_, 0x03) => 12,
        (_, 0x02) | (0x03, 0x01) => 144,
        _ => 72,
    };
    let slot_size: usize = if layer == 0x03 { 4 } else { 1 };
    let samples_per_frame: u16 = match (version, layer) {
        (_, 0x03) => 384,
        (_, 0x02) | (0x03, 0x01) => 1152,
        _ => 576,
    };
    let has_padding = (header & 0x200) != 0;
    let frame_size_slots = (factor * bitrate / sample_rate) as usize + usize::from(has_padding);
    let total_len = frame_size_slots.checked_mul(slot_size)?;
    (total_len >= 4).then_some((total_len, samples_per_frame))
}

fn parse_mpeg_frame_total_len(slice: &[u8]) -> Option<usize> {
    parse_mpeg_frame_info(slice).map(|(len, _)| len)
}

/// Validates a complete trailing ID3v2.4 tag (10-byte `ID3` header + syncsafe payload + matching
/// 10-byte `3DI` footer) ending at the end of `slice` and returns its start offset.
fn parse_trailing_id3v24_start(slice: &[u8]) -> Option<usize> {
    if slice.len() < 20 {
        return None;
    }
    let footer_start = slice.len() - 10;
    let footer = &slice[footer_start..];
    if &footer[0..3] != b"3DI" {
        return None;
    }
    let version = footer[3];
    let revision = footer[4];
    let flags = footer[5];
    if version != 0x04 || revision != 0x00 || (flags & 0x10) == 0 || (flags & 0x0F) != 0 {
        return None;
    }
    let size_bytes = &footer[6..10];
    if size_bytes.iter().any(|&b| (b & 0x80) != 0) {
        return None;
    }
    let tag_size = (usize::from(size_bytes[0]) << 21)
        | (usize::from(size_bytes[1]) << 14)
        | (usize::from(size_bytes[2]) << 7)
        | usize::from(size_bytes[3]);
    let total_len = 20usize.checked_add(tag_size)?;
    if total_len > slice.len() {
        return None;
    }
    let tag_start = slice.len() - total_len;
    let header = &slice[tag_start..tag_start + 10];
    if &header[0..3] != b"ID3" || header[3..10] != footer[3..10] {
        return None;
    }
    Some(tag_start)
}

/// Validates a complete trailing APEv1 or APEv2 tag (headerless or with matching header) ending
/// at the end of `slice` and returns its start offset.
fn parse_trailing_ape_start(slice: &[u8]) -> Option<usize> {
    if slice.len() < 32 {
        return None;
    }
    let footer_start = slice.len() - 32;
    let footer = &slice[footer_start..];
    if &footer[0..8] != b"APETAGEX" || footer[24..32] != [0u8; 8] {
        return None;
    }
    let version = u32::from_le_bytes(footer[8..12].try_into().expect("4 bytes"));
    let tag_size = u32::from_le_bytes(footer[12..16].try_into().expect("4 bytes"));
    let item_count = u32::from_le_bytes(footer[16..20].try_into().expect("4 bytes"));
    let flags = u32::from_le_bytes(footer[20..24].try_into().expect("4 bytes"));

    let has_header = match version {
        1000 => false,
        2000 => {
            if (flags & 0x2000_0000) != 0 {
                return None;
            }
            (flags & 0x8000_0000) != 0
        },
        _ => return None,
    };

    if tag_size < 32 {
        return None;
    }
    let body_and_footer_len = usize::try_from(tag_size).ok()?;
    let header_len = if has_header { 32usize } else { 0usize };
    let total_len = body_and_footer_len.checked_add(header_len)?;
    if total_len > slice.len() {
        return None;
    }
    let tag_start = slice.len() - total_len;
    let items_start = tag_start + header_len;

    if has_header {
        let header = &slice[tag_start..items_start];
        if &header[0..8] != b"APETAGEX" || header[24..32] != [0u8; 8] {
            return None;
        }
        let hdr_version = u32::from_le_bytes(header[8..12].try_into().expect("4 bytes"));
        let hdr_size = u32::from_le_bytes(header[12..16].try_into().expect("4 bytes"));
        let hdr_items = u32::from_le_bytes(header[16..20].try_into().expect("4 bytes"));
        let hdr_flags = u32::from_le_bytes(header[20..24].try_into().expect("4 bytes"));
        let hdr_is_header = (hdr_flags & 0x2000_0000) != 0;
        if hdr_version != version
            || hdr_size != tag_size
            || hdr_items != item_count
            || !hdr_is_header
            || (hdr_flags & !0x2000_0000) != (flags & !0x2000_0000)
        {
            return None;
        }
    }

    let mut cursor = items_start;
    for _ in 0..item_count {
        let header_end = cursor.checked_add(8)?;
        if header_end > footer_start {
            return None;
        }
        let val_len =
            usize::try_from(u32::from_le_bytes(slice[cursor..cursor + 4].try_into().expect("4 bytes")))
                .ok()?;
        let item_flags = u32::from_le_bytes(slice[cursor + 4..header_end].try_into().expect("4 bytes"));
        if version == 2000 && ((item_flags >> 1) & 0x03) == 0x03 {
            return None;
        }
        let key_rel_end = slice[header_end..footer_start].iter().position(|&b| b == 0)?;
        if !(2..=255).contains(&key_rel_end)
            || !slice[header_end..header_end + key_rel_end]
                .iter()
                .all(|&b| (0x20..=0x7E).contains(&b))
        {
            return None;
        }
        let val_start = header_end + key_rel_end + 1;
        let val_end = val_start.checked_add(val_len)?;
        if val_end > footer_start {
            return None;
        }
        cursor = val_end;
    }
    (cursor == footer_start).then_some(tag_start)
}

/// Strips validated trailing MPEG metadata tags (ID3v2.4 `ID3...3DI` footer tags, APEv1/APEv2
/// headerless or with header, and ID3v1 `TAG`) from the end of `slice` and returns the remaining
/// length. Structured tags with length + footer verification are tried before the 3-byte ID3v1
/// `TAG` marker so `TAG` inside a structured tag payload (e.g. ID3v2.4 `PRIV`) is never misread.
fn strip_trailing_mpeg_metadata_end(slice: &[u8]) -> usize {
    let mut end = slice.len();
    let mut stripped_id3v1 = false;
    loop {
        if let Some(tag_start) = parse_trailing_id3v24_start(&slice[..end]) {
            end = tag_start;
            continue;
        }
        if let Some(tag_start) = parse_trailing_ape_start(&slice[..end]) {
            end = tag_start;
            continue;
        }
        if !stripped_id3v1 && end >= 128 && &slice[end - 128..end - 125] == b"TAG" {
            end -= 128;
            stripped_id3v1 = true;
            continue;
        }
        break;
    }
    end
}

/// Returns true if `slice` consists exclusively of valid trailing MPEG metadata tags.
fn is_valid_trailing_mpeg_metadata(slice: &[u8]) -> bool {
    strip_trailing_mpeg_metadata_end(slice) == 0
}

/// Mirrors `MpaReader::score` confirmation: requires a valid MPEG frame header followed at its
/// exact frame boundary by a second valid MPEG frame header.
fn is_confirmed_mpeg_stream_at(slice: &[u8]) -> bool {
    let Some(frame1_len) = parse_mpeg_frame_total_len(slice) else {
        return false;
    };
    let Some(rest) = slice.get(frame1_len..) else {
        return false;
    };
    parse_mpeg_frame_total_len(rest).is_some()
}

/// Scans forward for a confirmed MPEG elementary stream (yielding `Ok(None)` if WAV/FLAC/Ogg/MKV
/// appears earlier) and returns its starting byte offset.
fn find_confirmed_mpeg_stream_start(
    bytes: &[u8],
    work_budget: &mut usize,
) -> Result<Option<usize>, AudioError> {
    const MAX_SCAN_BYTES: usize = 1024 * 1024;
    let mut pos = 0usize;
    let mut scanned = 0usize;
    while pos < bytes.len() && scanned <= MAX_SCAN_BYTES {
        if let Some(after_meta) = skip_leading_metadata_at(bytes, pos, false, work_budget)? {
            pos = after_meta;
            scanned = 0;
            continue;
        }
        let rem = &bytes[pos..];
        if (rem.len() >= 12 && &rem[0..4] == b"RIFF" && &rem[8..12] == b"WAVE")
            || is_non_wav_non_mpeg_container_magic(rem)
        {
            return Ok(None);
        }
        if is_confirmed_mpeg_stream_at(rem) {
            return Ok(Some(pos));
        }
        pos += 1;
        scanned += 1;
    }
    Ok(None)
}

/// Computes the byte end of real MPEG audio for a confirmed MPEG stream, excluding validated
/// trailing metadata (ID3v2.4, APEv1/APEv2, ID3v1) so embedded binary payloads (e.g. ID3 `PRIV`)
/// are never scanned as extra audio frames.
fn mpeg_audio_end_excluding_trailing_metadata(bytes: &[u8], mpeg_start: usize) -> usize {
    let mut pos = mpeg_start;
    while let Some(frame_len) = parse_mpeg_frame_total_len(&bytes[pos..])
        && let Some(next_pos) = pos.checked_add(frame_len)
        && next_pos <= bytes.len()
    {
        pos = next_pos;
    }
    if pos == bytes.len() {
        return bytes.len();
    }
    if is_valid_trailing_mpeg_metadata(&bytes[pos..]) {
        return pos;
    }
    let Some(f1) = parse_mpeg_frame_total_len(&bytes[mpeg_start..]) else {
        return bytes.len();
    };
    let Some(f2) = bytes.get(mpeg_start + f1..).and_then(parse_mpeg_frame_total_len) else {
        return bytes.len();
    };
    let min_audio_end = mpeg_start + f1 + f2;
    if min_audio_end >= bytes.len() {
        return bytes.len();
    }
    min_audio_end + strip_trailing_mpeg_metadata_end(&bytes[min_audio_end..])
}

/// Strict matcher for complete single-frame MPEG elementary streams (`[leading ID3v2/APEv2]* +
/// [1 complete MPEG frame] + [validated trailing ID3v2.4/APE/ID3v1]*`). Run before multi-frame
/// scanning and generic probing so MPEG frames embedded inside trailing APEv2 binary attachments
/// never hijack a real single-frame MP3.
type SingleFrameMpaMatch<'a> = (Box<dyn FormatReader + 'a>, &'a [u8]);

fn try_single_frame_mpa_reader<'a>(
    bytes: &'a [u8],
    work_budget: &mut usize,
) -> Result<Option<SingleFrameMpaMatch<'a>>, AudioError> {
    let mut pos = 0usize;
    while let Some(after_meta) = skip_leading_metadata_at(bytes, pos, true, work_budget)? {
        pos = after_meta;
    }
    let Some(frame_len) = parse_mpeg_frame_total_len(&bytes[pos..]) else {
        return Ok(None);
    };
    let Some(frame_end) = pos.checked_add(frame_len) else {
        return Ok(None);
    };
    if frame_end > bytes.len() {
        return Ok(None);
    }
    if !is_valid_trailing_mpeg_metadata(&bytes[frame_end..]) {
        return Ok(None);
    }
    let frame_slice = &bytes[pos..frame_end];
    let mss = MediaSourceStream::new(Box::new(Cursor::new(frame_slice)), Default::default());
    let Ok(reader) = MpaReader::try_new(mss, FormatOptions::default()) else {
        return Ok(None);
    };
    Ok(Some((Box::new(reader), frame_slice)))
}

/// Inspects an MPEG stream when manual LAME trailing-padding trimming is active (no `FRAMES_FLAG`)
/// to detect a truncated trailing MPEG frame that `MpaReader::next_packet` silently turned into
/// EOF. Returns the declared sample duration of a truncated trailing frame with a complete header,
/// `Ok(0)` for a clean stream end, or `Err` when the trailing bytes are ambiguous/truncated.
fn detect_truncated_trailing_mpeg_frames(bytes: &[u8], work_budget: &mut usize) -> Result<u64, AudioError> {
    let Some(mut pos) = find_confirmed_mpeg_stream_start(bytes, work_budget)? else {
        return Ok(0);
    };

    while pos < bytes.len() {
        let rem = &bytes[pos..];
        if is_valid_trailing_mpeg_metadata(rem) {
            return Ok(0);
        }
        if let Some((frame_len, frame_samples)) = parse_mpeg_frame_info(rem) {
            if let Some(next_pos) = pos.checked_add(frame_len)
                && next_pos <= bytes.len()
            {
                pos = next_pos;
                continue;
            }
            return Ok(u64::from(frame_samples));
        }

        // Scan forward for a subsequent complete MPEG frame in case of mid-stream resync junk.
        let mut resync_pos = None;
        for candidate in (pos + 1)..bytes.len() {
            if let Some((len, _)) = parse_mpeg_frame_info(&bytes[candidate..])
                && candidate.checked_add(len).is_some_and(|end| end <= bytes.len())
            {
                resync_pos = Some(candidate);
                break;
            }
        }
        if let Some(next_pos) = resync_pos {
            pos = next_pos;
        } else {
            return Err(AudioError::Processing(
                "truncated or ambiguous trailing data in gapless MPEG stream".to_owned(),
            ));
        }
    }

    Ok(0)
}

/// Scans forward from the start of the byte stream (mirroring Symphonia's probe scan across
/// leading ID3v2/APEv2 tags and junk bytes) and returns the offset of a WAV container if
/// `RIFF....WAVE` is the first recognized audio container.
fn find_wav_container_offset(bytes: &[u8], work_budget: &mut usize) -> Result<Option<usize>, AudioError> {
    const MAX_SCAN_BYTES: usize = 1024 * 1024;
    let mut pos = 0usize;
    let mut scanned = 0usize;
    while pos < bytes.len() && scanned <= MAX_SCAN_BYTES {
        if let Some(after_meta) = skip_leading_metadata_at(bytes, pos, false, work_budget)? {
            pos = after_meta;
            scanned = 0;
            continue;
        }
        let rem = &bytes[pos..];
        if rem.len() >= 12 && &rem[0..4] == b"RIFF" && &rem[8..12] == b"WAVE" {
            return Ok(Some(pos));
        }
        if is_non_wav_non_mpeg_container_magic(rem) {
            return Ok(None);
        }
        if is_confirmed_mpeg_stream_at(rem) {
            return Ok(None);
        }
        pos += 1;
        scanned += 1;
    }
    Ok(None)
}

/// Scans forward across leading junk and ID3v2/APEv2 tags to locate a non-WAV, non-MPEG audio
/// container (`fLaC`, `OggS`, or Matroska) so probing never invokes Symphonia's metadata readers.
fn find_non_wav_non_mpeg_container_offset(
    bytes: &[u8],
    work_budget: &mut usize,
) -> Result<Option<usize>, AudioError> {
    const MAX_SCAN_BYTES: usize = 1024 * 1024;
    let mut pos = 0usize;
    let mut scanned = 0usize;
    while pos < bytes.len() && scanned <= MAX_SCAN_BYTES {
        if let Some(after_meta) = skip_leading_metadata_at(bytes, pos, false, work_budget)? {
            pos = after_meta;
            scanned = 0;
            continue;
        }
        let rem = &bytes[pos..];
        if is_non_wav_non_mpeg_container_magic(rem) {
            return Ok(Some(pos));
        }
        if (rem.len() >= 12 && &rem[0..4] == b"RIFF" && &rem[8..12] == b"WAVE")
            || is_confirmed_mpeg_stream_at(rem)
        {
            return Ok(None);
        }
        pos += 1;
        scanned += 1;
    }
    Ok(None)
}

#[derive(Default)]
struct WavPreprocessInfo {
    wav_offset: Option<usize>,
    adpcm_fact_frames: Option<u32>,
    adpcm_block_align: Option<u16>,
}

fn validate_and_patch_wav(
    raw_bytes: &mut Vec<u8>,
    work_budget: &mut usize,
) -> Result<WavPreprocessInfo, AudioError> {
    let Some(wav_offset) = find_wav_container_offset(raw_bytes, work_budget)? else {
        return Ok(WavPreprocessInfo::default());
    };

    let mut rewrite_ext_log_pcm: Option<(usize, usize, u16)> = None;
    let mut info = WavPreprocessInfo {
        wav_offset: Some(wav_offset),
        ..Default::default()
    };
    {
        let bytes = &mut raw_bytes[wav_offset..];
        let riff_len = u32::from_le_bytes(bytes[4..8].try_into().expect("4 bytes"));
        let mut block_align: u16 = 0;
        let mut uncompressed_frame_bytes: Option<u16> = None;
        let mut is_adpcm_fmt = false;
        let mut fact_sample_length: Option<u32> = None;
        let mut pos: usize = 12;

        while pos.checked_add(8).is_some_and(|end| end <= bytes.len()) {
            let tag = [bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]];
            let chunk_len = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().expect("4 bytes"));
            let payload_start = pos + 8;

            if &tag == b"fmt " {
                if chunk_len < 16
                    || !payload_start
                        .checked_add(16)
                        .is_some_and(|end| end <= bytes.len())
                {
                    return Err(AudioError::Processing("malformed WAV fmt chunk".to_owned()));
                }
                let format_tag = u16::from_le_bytes(
                    bytes[payload_start..payload_start + 2]
                        .try_into()
                        .expect("2 bytes"),
                );
                let num_channels = u16::from_le_bytes(
                    bytes[payload_start + 2..payload_start + 4]
                        .try_into()
                        .expect("2 bytes"),
                );
                block_align = u16::from_le_bytes(
                    bytes[payload_start + 12..payload_start + 14]
                        .try_into()
                        .expect("2 bytes"),
                );
                let bits_per_sample = u16::from_le_bytes(
                    bytes[payload_start + 14..payload_start + 16]
                        .try_into()
                        .expect("2 bytes"),
                );

                let is_log_pcm = matches!(format_tag, WAVE_FORMAT_ALAW | WAVE_FORMAT_MULAW);
                // Enforce exact `fmt ` byte consumption matching Symphonia 0.6.1's WaveFormatChunk
                // parsers so `cbSize` over-reads or unconsumed trailing bytes can never desync
                // chunk boundaries into a smuggled `fmt ` chunk.
                match format_tag {
                    WAVE_FORMAT_ALAW | WAVE_FORMAT_MULAW => {
                        if chunk_len != 18
                            || !payload_start
                                .checked_add(18)
                                .is_some_and(|end| end <= bytes.len())
                        {
                            return Err(AudioError::Processing(
                                "malformed A-law/u-law WAV fmt chunk".to_owned(),
                            ));
                        }
                        let cb_size = u16::from_le_bytes(
                            bytes[payload_start + 16..payload_start + 18]
                                .try_into()
                                .expect("2 bytes"),
                        );
                        if cb_size != 0 {
                            return Err(AudioError::Processing(
                                "malformed WAV fmt cbSize exceeds chunk length".to_owned(),
                            ));
                        }
                    },
                    WAVE_FORMAT_ADPCM | WAVE_FORMAT_ADPCM_IMA => {
                        if chunk_len < 20
                            || !payload_start
                                .checked_add(chunk_len as usize)
                                .is_some_and(|end| end <= bytes.len())
                        {
                            return Err(AudioError::Processing("malformed ADPCM WAV fmt chunk".to_owned()));
                        }
                        let cb_size = u16::from_le_bytes(
                            bytes[payload_start + 16..payload_start + 18]
                                .try_into()
                                .expect("2 bytes"),
                        );
                        if 18_u32.saturating_add(u32::from(cb_size)) != chunk_len {
                            return Err(AudioError::Processing(
                                "malformed ADPCM WAV fmt cbSize does not match chunk length".to_owned(),
                            ));
                        }
                    },
                    WAVE_FORMAT_EXTENSIBLE => {
                        if chunk_len != 40
                            || !payload_start
                                .checked_add(40)
                                .is_some_and(|end| end <= bytes.len())
                        {
                            return Err(AudioError::Processing(
                                "malformed extensible WAV fmt chunk".to_owned(),
                            ));
                        }
                        let cb_size = u16::from_le_bytes(
                            bytes[payload_start + 16..payload_start + 18]
                                .try_into()
                                .expect("2 bytes"),
                        );
                        if cb_size != 22 {
                            return Err(AudioError::Processing(
                                "malformed extensible WAV fmt cbSize".to_owned(),
                            ));
                        }
                    },
                    WAVE_FORMAT_IEEE_FLOAT => {
                        if !matches!(chunk_len, 16 | 18 | 40)
                            || !payload_start
                                .checked_add(chunk_len as usize)
                                .is_some_and(|end| end <= bytes.len())
                        {
                            return Err(AudioError::Processing(
                                "malformed IEEE float WAV fmt chunk".to_owned(),
                            ));
                        }
                        if chunk_len == 18 {
                            let cb_size = u16::from_le_bytes(
                                bytes[payload_start + 16..payload_start + 18]
                                    .try_into()
                                    .expect("2 bytes"),
                            );
                            if cb_size != 0 {
                                return Err(AudioError::Processing(
                                    "malformed IEEE float WAV fmt cbSize".to_owned(),
                                ));
                            }
                        }
                    },
                    WAVE_FORMAT_PCM
                        if !matches!(chunk_len, 16 | 18 | 40)
                            || !payload_start
                                .checked_add(chunk_len as usize)
                                .is_some_and(|end| end <= bytes.len()) =>
                    {
                        return Err(AudioError::Processing("malformed PCM WAV fmt chunk".to_owned()));
                    },
                    _ => {},
                }
                if matches!(format_tag, WAVE_FORMAT_ADPCM | WAVE_FORMAT_ADPCM_IMA) {
                    is_adpcm_fmt = true;
                }
                let is_uncompressed = match format_tag {
                    WAVE_FORMAT_PCM | WAVE_FORMAT_IEEE_FLOAT => true,
                    WAVE_FORMAT_EXTENSIBLE
                        if chunk_len >= 40
                            && payload_start
                                .checked_add(40)
                                .is_some_and(|end| end <= bytes.len()) =>
                    {
                        let cb_size = u16::from_le_bytes(
                            bytes[payload_start + 16..payload_start + 18]
                                .try_into()
                                .expect("2 bytes"),
                        );
                        let valid_bits = u16::from_le_bytes(
                            bytes[payload_start + 18..payload_start + 20]
                                .try_into()
                                .expect("2 bytes"),
                        );
                        let channel_mask = u32::from_le_bytes(
                            bytes[payload_start + 20..payload_start + 24]
                                .try_into()
                                .expect("4 bytes"),
                        );
                        let subformat = &bytes[payload_start + 24..payload_start + 40];
                        let is_ambisonic = subformat == KSDATAFORMAT_SUBTYPE_AMBISONIC_B_FORMAT_PCM
                            || subformat == KSDATAFORMAT_SUBTYPE_AMBISONIC_B_FORMAT_IEEE_FLOAT;
                        if !is_ambisonic {
                            // Guard against shift overflow in symphonia-format-riff's
                            // fix_wave_channel_mask (1 << channel_diff / << shift) and unsupported
                            // channel counts exceeding the 18 standard positioned WAVE channels.
                            if num_channels == 0 || num_channels > MAX_STD_WAVE_EXTENSIBLE_CHANNELS {
                                return Err(AudioError::Processing(format!(
                                    "unsupported WAVE_FORMAT_EXTENSIBLE channel count {num_channels}"
                                )));
                            }
                            let mask_ones = channel_mask.count_ones();
                            if u32::from(num_channels) > mask_ones {
                                let shift = 32 - (!channel_mask).leading_ones();
                                let channel_diff = u32::from(num_channels) - mask_ones;
                                if channel_diff >= 32
                                    || shift >= 32
                                    || shift + channel_diff > u32::from(MAX_STD_WAVE_EXTENSIBLE_CHANNELS)
                                {
                                    return Err(AudioError::Processing(
                                        "unsupported WAVE_FORMAT_EXTENSIBLE channel mask".to_owned(),
                                    ));
                                }
                            }
                        }
                        let ext_log_tag = if subformat == KSDATAFORMAT_SUBTYPE_ALAW {
                            Some(WAVE_FORMAT_ALAW)
                        } else if subformat == KSDATAFORMAT_SUBTYPE_MULAW {
                            Some(WAVE_FORMAT_MULAW)
                        } else {
                            None
                        };
                        if let Some(log_tag) = ext_log_tag
                            && cb_size == 22
                            && bits_per_sample == 8
                            && matches!(valid_bits, 0 | 1 | 8)
                        {
                            let fmt_padded = (chunk_len as usize).saturating_add((chunk_len as usize) & 1);
                            if payload_start
                                .checked_add(fmt_padded)
                                .is_some_and(|end| end <= bytes.len())
                            {
                                rewrite_ext_log_pcm = Some((pos, fmt_padded, log_tag));
                            }
                        }
                        is_ambisonic
                            || subformat == KSDATAFORMAT_SUBTYPE_PCM
                            || subformat == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT
                            || ext_log_tag.is_some()
                    },
                    _ => false,
                };

                if is_log_pcm {
                    if num_channels > 0 {
                        uncompressed_frame_bytes = Some(num_channels);
                    }
                } else if is_uncompressed && bits_per_sample >= 8 && bits_per_sample.is_multiple_of(8) {
                    let bytes_per_sample = bits_per_sample / 8;
                    let frame_bytes = num_channels
                        .checked_mul(bytes_per_sample)
                        .ok_or_else(|| AudioError::Processing("WAV frame width overflow".to_owned()))?;
                    if frame_bytes > 0 {
                        uncompressed_frame_bytes = Some(frame_bytes);
                    }
                }
            } else if &tag == b"fact" {
                if chunk_len >= 4 && payload_start.checked_add(4).is_some_and(|end| end <= bytes.len()) {
                    fact_sample_length = Some(u32::from_le_bytes(
                        bytes[payload_start..payload_start + 4]
                            .try_into()
                            .expect("4 bytes"),
                    ));
                }
            } else if &tag == b"data" {
                let frame_bytes = uncompressed_frame_bytes.unwrap_or(block_align);
                if chunk_len == u32::MAX {
                    let raw_data_len = bytes.len() - payload_start;
                    let actual_data_len =
                        if frame_bytes > 0 && !raw_data_len.is_multiple_of(usize::from(frame_bytes)) {
                            // RIFF requires odd-sized chunks to carry a single trailing zero padding byte.
                            if frame_bytes % 2 == 1
                                && raw_data_len >= 2
                                && bytes.last() == Some(&0)
                                && (raw_data_len - 1) % 2 == 1
                                && (raw_data_len - 1).is_multiple_of(usize::from(frame_bytes))
                            {
                                raw_data_len - 1
                            } else {
                                return Err(AudioError::Processing(
                                    "streaming WAV data ends with incomplete audio frame".to_owned(),
                                ));
                            }
                        } else if uncompressed_frame_bytes == Some(1)
                            && fact_sample_length.is_some_and(|n| {
                                n % 2 == 1
                                    && usize::try_from(n).ok().and_then(|frames| frames.checked_add(1))
                                        == Some(raw_data_len)
                            })
                            && bytes.last() == Some(&0)
                        {
                            raw_data_len - 1
                        } else {
                            raw_data_len
                        };

                    if actual_data_len == 0 && fact_sample_length.is_some_and(|n| n > 0 && n != u32::MAX) {
                        return Err(AudioError::Processing(
                            "WAV data chunk is empty despite non-zero fact sample length".to_owned(),
                        ));
                    }

                    let patched_data_len = u32::try_from(actual_data_len)
                        .ok()
                        .filter(|&n| n < u32::MAX)
                        .ok_or_else(|| {
                            AudioError::Processing("WAV data chunk exceeds RIFF limit".to_owned())
                        })?;
                    bytes[pos + 4..pos + 8].copy_from_slice(&patched_data_len.to_le_bytes());

                    if riff_len == u32::MAX {
                        let patched_riff_len = u32::try_from(bytes.len() - 8)
                            .ok()
                            .filter(|&n| n < u32::MAX)
                            .ok_or_else(|| {
                                AudioError::Processing("WAV RIFF size exceeds limit".to_owned())
                            })?;
                        bytes[4..8].copy_from_slice(&patched_riff_len.to_le_bytes());
                    }
                } else {
                    let declared_len = chunk_len as usize;
                    let Some(data_end) = payload_start.checked_add(declared_len) else {
                        return Err(AudioError::Processing("WAV data chunk length overflow".to_owned()));
                    };
                    if data_end > bytes.len() {
                        return Err(AudioError::Processing("WAV data chunk is truncated".to_owned()));
                    }
                    if let Some(frame_w) = uncompressed_frame_bytes
                        && !declared_len.is_multiple_of(usize::from(frame_w))
                    {
                        return Err(AudioError::Processing(
                            "WAV data chunk length is not aligned to audio frame size".to_owned(),
                        ));
                    }
                    if is_adpcm_fmt {
                        if block_align == 0 {
                            return Err(AudioError::Processing("malformed ADPCM WAV block_align".to_owned()));
                        }
                        if !declared_len.is_multiple_of(usize::from(block_align)) {
                            return Err(AudioError::Processing(
                                "ADPCM WAV data chunk contains an incomplete block".to_owned(),
                            ));
                        }
                    }
                    if declared_len == 0 && fact_sample_length.is_some_and(|n| n > 0 && n != u32::MAX) {
                        return Err(AudioError::Processing(
                            "WAV data chunk is empty despite non-zero fact sample length".to_owned(),
                        ));
                    }
                }
                break;
            }

            if chunk_len == u32::MAX {
                break;
            }
            let chunk_len_usize = chunk_len as usize;
            let Some(padded_len) = chunk_len_usize.checked_add(chunk_len_usize & 1) else {
                break;
            };
            let Some(next_pos) = payload_start.checked_add(padded_len) else {
                break;
            };
            pos = next_pos;
        }
        if is_adpcm_fmt {
            info.adpcm_fact_frames = fact_sample_length.filter(|&n| n != u32::MAX);
            info.adpcm_block_align = (block_align > 0).then_some(block_align);
        }
    }

    // Normalize standard 8-bit WAVE_FORMAT_EXTENSIBLE A-law / u-law into WAVEFORMATEX (len=18)
    // because symphonia-format-riff 0.6.1 uses a non-standard u-law GUID (0x04 instead of 0x07)
    // and maps extensible A-law valid_bits=8 into bits_per_sample=8 (rejected by its G.711 decoder).
    if let Some((fmt_pos, old_padded_payload_len, log_tag)) = rewrite_ext_log_pcm {
        let abs_fmt_start = wav_offset + fmt_pos;
        let abs_fmt_end = abs_fmt_start + 8 + old_padded_payload_len;
        let mut new_fmt = Vec::with_capacity(26);
        new_fmt.extend_from_slice(b"fmt ");
        new_fmt.extend_from_slice(&18_u32.to_le_bytes());
        new_fmt.extend_from_slice(&log_tag.to_le_bytes());
        new_fmt.extend_from_slice(&raw_bytes[abs_fmt_start + 10..abs_fmt_start + 24]);
        new_fmt.extend_from_slice(&0_u16.to_le_bytes()); // cbSize = 0
        let old_total = 8 + old_padded_payload_len;
        let delta = old_total.saturating_sub(new_fmt.len());
        raw_bytes.splice(abs_fmt_start..abs_fmt_end, new_fmt);
        let riff_len = u32::from_le_bytes(
            raw_bytes[wav_offset + 4..wav_offset + 8]
                .try_into()
                .expect("4 bytes"),
        );
        if riff_len != u32::MAX {
            let updated_riff_len = riff_len.saturating_sub(delta as u32);
            raw_bytes[wav_offset + 4..wav_offset + 8].copy_from_slice(&updated_riff_len.to_le_bytes());
        }
    }

    Ok(info)
}

/// Decoded interleaved PCM `f32` audio buffer and metadata.
#[derive(Debug, Clone)]
pub struct DecodedAudio {
    /// Interleaved `f32` samples in `[-1.0, 1.0]`.
    pub samples: Vec<f32>,
    /// Audio metadata.
    pub info: AudioInfo,
}

/// Truncates trailing decoded PCM frames whose raw packet timeline spans overlap
/// `[cutoff_frame, ..)`, preserving frames decoded before `cutoff_frame`.
fn trim_decoded_tail_from_cutoff(
    samples: &mut Vec<f32>,
    decoded_spans: &[(u64, u64, u64)],
    cutoff_frame: u64,
    channels: u16,
) {
    let mut trim_frames = 0_u64;
    for &(raw_start, raw_end, decoded_frames) in decoded_spans.iter().rev() {
        if raw_end <= cutoff_frame {
            break;
        }
        let overlap = raw_end.saturating_sub(raw_start.max(cutoff_frame));
        trim_frames = trim_frames.saturating_add(overlap.min(decoded_frames));
    }
    if trim_frames > 0 {
        let trim_samples = usize::try_from(trim_frames)
            .ok()
            .and_then(|frames| frames.checked_mul(usize::from(channels)))
            .unwrap_or(samples.len());
        samples.truncate(samples.len().saturating_sub(trim_samples));
    }
}

fn record_decoded_spec(
    decoded: &GenericAudioBufferRef<'_>,
    decoded_spec: &mut Option<(u32, u16)>,
) -> Result<(), AudioError> {
    if decoded.frames() == 0 {
        return Ok(());
    }
    let spec = decoded.spec();
    let pkt_rate = spec.rate();
    let pkt_ch_count = spec.channels().count();
    if pkt_rate == 0 || pkt_ch_count == 0 {
        return Err(AudioError::Processing(
            "decoded audio packet has invalid signal spec".to_owned(),
        ));
    }
    let pkt_channels = u16::try_from(pkt_ch_count)
        .map_err(|_| AudioError::InvalidInput(format!("unsupported channel count {pkt_ch_count}")))?;
    match *decoded_spec {
        None => *decoded_spec = Some((pkt_rate, pkt_channels)),
        Some((rate, ch)) if rate != pkt_rate || ch != pkt_channels => {
            return Err(AudioError::Processing(
                "audio stream changed sample rate or channel count mid-stream".to_owned(),
            ));
        },
        Some(_) => {},
    }
    Ok(())
}

fn append_decoded_audio_buffer(
    decoded: GenericAudioBufferRef<'_>,
    samples: &mut Vec<f32>,
    scratch: &mut Vec<f32>,
    scratch_f64: &mut Vec<f64>,
) -> Result<(), AudioError> {
    let incoming_samples = decoded
        .frames()
        .checked_mul(decoded.spec().channels().count())
        .ok_or_else(|| AudioError::Processing("decoded audio sample count overflow".to_owned()))?;
    let next_len = samples
        .len()
        .checked_add(incoming_samples)
        .ok_or_else(|| AudioError::Processing("decoded audio sample count overflow".to_owned()))?;
    if next_len > MAX_DECODED_PCM_SAMPLES {
        return Err(AudioError::Processing(format!(
            "decoded audio exceeds maximum buffer size ({MAX_DECODED_PCM_BYTES} bytes)"
        )));
    }
    samples
        .try_reserve(incoming_samples)
        .map_err(|_| AudioError::Processing("decoded audio exceeds available memory".to_owned()))?;

    match decoded {
        GenericAudioBufferRef::F64(buf) => {
            scratch_f64.clear();
            buf.copy_to_vec_interleaved::<f64>(scratch_f64);
            samples.extend(scratch_f64.iter().map(|&s| sanitize_pcm_sample_f64(s)));
        },
        other => {
            scratch.clear();
            other.copy_to_vec_interleaved::<f32>(scratch);
            samples.extend(scratch.iter().map(|&s| sanitize_pcm_sample(s)));
        },
    }
    Ok(())
}

/// Decodes encoded audio bytes using Symphonia (`wav`, `flac`, `ogg`, `vorbis`, `mp3`, `pcm`).
pub fn decode_audio_bytes(mut bytes: Vec<u8>, hint_ext: Option<&str>) -> Result<DecodedAudio, AudioError> {
    if bytes.is_empty() {
        return Err(AudioError::InvalidInput("audio byte buffer must not be empty".to_owned()));
    }

    let mut ape_work_budget = MAX_APE_SCAN_WORK_ITEMS;
    let wav_info = validate_and_patch_wav(&mut bytes, &mut ape_work_budget)?;
    let adpcm_fact_frames = wav_info.adpcm_fact_frames;

    let (mut format, decode_slice): (Box<dyn FormatReader + '_>, &[u8]) =
        if let Some(single_frame) = try_single_frame_mpa_reader(&bytes, &mut ape_work_budget)? {
            single_frame
        } else {
            let mut leading_meta_end = 0usize;
            while let Some(after_meta) =
                skip_leading_metadata_at(&bytes, leading_meta_end, true, &mut ape_work_budget)?
            {
                leading_meta_end = after_meta;
            }

            let decode_slice: &[u8] = if let Some(wav_offset) = wav_info.wav_offset {
                &bytes[wav_offset..]
            } else if let Some(mpeg_start) = find_confirmed_mpeg_stream_start(&bytes, &mut ape_work_budget)? {
                let audio_end = mpeg_audio_end_excluding_trailing_metadata(&bytes, mpeg_start);
                &bytes[mpeg_start..audio_end]
            } else if let Some(container_offset) =
                find_non_wav_non_mpeg_container_offset(&bytes, &mut ape_work_budget)?
            {
                &bytes[container_offset..]
            } else {
                &bytes[leading_meta_end..]
            };

            let mss = MediaSourceStream::new(Box::new(Cursor::new(decode_slice)), Default::default());
            let mut hint = Hint::new();
            if let Some(ext) = hint_ext.map(str::trim).filter(|s| !s.is_empty()) {
                hint.with_extension(ext);
            }

            let format = audio_probe()
                .probe(&hint, mss, FormatOptions::default(), MetadataOptions::default())
                .map_err(|err| AudioError::Processing(format!("failed to probe audio stream: {err}")))?;
            (format, decode_slice)
        };

    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| AudioError::Processing("no audio track found in stream".to_owned()))?;
    let mut track_id = track.id;
    let mut declared_num_frames = track.num_frames;
    let declared_padding = track.padding;
    let has_gapless_trim_metadata = track.delay.is_some() || track.padding.is_some();

    let Some(CodecParameters::Audio(audio_params)) = track.codec_params.as_ref() else {
        return Err(AudioError::Processing(
            "default track does not contain audio codec parameters".to_owned(),
        ));
    };

    let initial_codec = audio_params.codec;
    let initial_channels = audio_params.channels.clone();
    let is_mpeg_audio = matches!(initial_codec, CODEC_ID_MP1 | CODEC_ID_MP2 | CODEC_ID_MP3);
    let is_adpcm_audio = matches!(initial_codec, CODEC_ID_ADPCM_MS | CODEC_ID_ADPCM_IMA_WAV);
    let adpcm_frames_per_block = audio_params.frames_per_block.filter(|&fpb| fpb > 0);
    let requires_packets_when_empty = is_mpeg_audio || initial_codec == CODEC_ID_FLAC;
    let sample_rate = audio_params
        .sample_rate
        .filter(|&rate| rate > 0)
        .ok_or_else(|| AudioError::Processing("audio stream missing or invalid sample_rate".to_owned()))?;
    let channels_count = audio_params
        .channels
        .as_ref()
        .map(|c| c.count())
        .filter(|&c| c > 0)
        .ok_or_else(|| AudioError::Processing("audio stream missing channel count".to_owned()))?;
    let channels = u16::try_from(channels_count)
        .map_err(|_| AudioError::InvalidInput(format!("unsupported channel count {channels_count}")))?;

    let codecs = symphonia::default::get_codecs();
    let codec_name = codecs
        .get_audio_decoder(audio_params.codec)
        .map(|reg| reg.codec.info.short_name.to_owned())
        .unwrap_or_else(|| format!("{}", audio_params.codec));
    let mut decoder_opts = AudioDecoderOptions::default();
    if is_mpeg_audio && !has_gapless_trim_metadata {
        // Without explicit Xing/LAME delay & padding metadata, Symphonia's bitrate-based
        // frame estimate can truncate trailing VBR MP3 audio when gapless trimming is enabled.
        decoder_opts.gapless = false;
    }
    let mut decoder = codecs
        .make_audio_decoder(audio_params, &decoder_opts)
        .map_err(|err| AudioError::Processing(format!("failed to create audio decoder: {err}")))?;

    let needs_manual_mp3_padding_trim = is_mpeg_audio
        && decoder_opts.gapless
        && declared_num_frames.is_none()
        && declared_padding.is_some_and(|p| p > 0);
    let track_decoded_spans =
        needs_manual_mp3_padding_trim || (is_adpcm_audio && adpcm_fact_frames.is_some());

    let mut samples = Vec::new();
    let mut scratch = Vec::new();
    let mut scratch_f64 = Vec::new();
    let mut seen_packets: u64 = 0;
    let mut decode_errors: u64 = 0;
    let mut last_decode_err: Option<&'static str> = None;
    let mut total_pkt_frames: u64 = 0;
    let mut decoded_spans: Vec<(u64, u64, u64)> = Vec::new();
    let mut decoded_spec: Option<(u32, u16)> = None;
    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            Err(symphonia::core::errors::Error::ResetRequired) => {
                // Chained Ogg streams emit ResetRequired when a new logical bitstream begins.
                // Continue seamlessly when codec, sample rate, and channel layout match.
                let next_track = format.default_track(TrackType::Audio).ok_or_else(|| {
                    AudioError::Processing("chained stream missing audio track after reset".to_owned())
                })?;
                let Some(CodecParameters::Audio(next_params)) = next_track.codec_params.as_ref() else {
                    return Err(AudioError::Processing(
                        "chained stream track missing audio codec parameters".to_owned(),
                    ));
                };
                if next_params.codec != initial_codec
                    || next_params.sample_rate != Some(sample_rate)
                    || next_params.channels != initial_channels
                {
                    return Err(AudioError::Processing(
                        "stream reset with incompatible audio format is not supported".to_owned(),
                    ));
                }
                decoder = codecs
                    .make_audio_decoder(next_params, &decoder_opts)
                    .map_err(|err| {
                        AudioError::Processing(format!("failed to recreate audio decoder after reset: {err}"))
                    })?;
                track_id = next_track.id;
                if let Some(next_frames) = next_track.num_frames {
                    declared_num_frames = Some(declared_num_frames.unwrap_or(0).saturating_add(next_frames));
                }
                continue;
            },
            Err(err) => {
                return Err(AudioError::Processing(format!("failed reading audio packet: {err}")));
            },
        };

        if packet.track_id != track_id {
            continue;
        }
        seen_packets += 1;
        let pkt_raw_start = total_pkt_frames;
        let raw_pkt_frames = packet
            .dur
            .get()
            .saturating_add(packet.trim_start.get())
            .saturating_add(packet.trim_end.get());
        total_pkt_frames = total_pkt_frames.saturating_add(raw_pkt_frames);
        let pkt_raw_end = total_pkt_frames;

        match decoder.decode(&packet) {
            Ok(decoded) => {
                record_decoded_spec(&decoded, &mut decoded_spec)?;
                let decoded_frames = decoded.frames() as u64;
                if track_decoded_spans {
                    decoded_spans.push((pkt_raw_start, pkt_raw_end, decoded_frames));
                }
                append_decoded_audio_buffer(decoded, &mut samples, &mut scratch, &mut scratch_f64)?;
            },
            Err(symphonia::core::errors::Error::DecodeError(msg)) => {
                // Symphonia's WAV reader packs multiple independent ADPCM blocks into one packet,
                // and AdpcmDecoder discards the whole packet if any block fails. Retry block-by-block
                // so valid blocks in the same packet are recovered with exact raw timeline spans.
                if is_adpcm_audio
                    && let Some(block_align) = wav_info.adpcm_block_align
                    && let Some(frames_per_block) = adpcm_frames_per_block
                    && packet.data.len() > usize::from(block_align)
                    && packet.data.len().is_multiple_of(usize::from(block_align))
                {
                    let ba = usize::from(block_align);
                    for (block_idx, block_bytes) in packet.data.chunks_exact(ba).enumerate() {
                        let blk_raw_start =
                            pkt_raw_start.saturating_add((block_idx as u64).saturating_mul(frames_per_block));
                        let blk_raw_end = blk_raw_start.saturating_add(frames_per_block);
                        let block_pkt = PacketBuilder::new()
                            .track_id(packet.track_id)
                            .pts(packet.pts)
                            .dts(packet.dts)
                            .dur(Duration::from(frames_per_block))
                            .data_by_ref(block_bytes)
                            .build_packet_ref();
                        match decoder.decode_ref(&block_pkt) {
                            Ok(decoded) => {
                                record_decoded_spec(&decoded, &mut decoded_spec)?;
                                let decoded_frames = decoded.frames() as u64;
                                if track_decoded_spans {
                                    decoded_spans.push((blk_raw_start, blk_raw_end, decoded_frames));
                                }
                                append_decoded_audio_buffer(
                                    decoded,
                                    &mut samples,
                                    &mut scratch,
                                    &mut scratch_f64,
                                )?;
                            },
                            Err(symphonia::core::errors::Error::DecodeError(blk_msg)) => {
                                decode_errors += 1;
                                last_decode_err = Some(blk_msg);
                            },
                            Err(err) => {
                                return Err(AudioError::Processing(format!(
                                    "failed decoding audio packet: {err}"
                                )));
                            },
                        }
                    }
                } else {
                    decode_errors += 1;
                    last_decode_err = Some(msg);
                }
            },
            Err(err) => {
                return Err(AudioError::Processing(format!("failed decoding audio packet: {err}")));
            },
        }
    }

    let (sample_rate, channels) = decoded_spec.unwrap_or((sample_rate, channels));

    if needs_manual_mp3_padding_trim && let Some(padding_frames) = declared_padding.filter(|&p| p > 0) {
        // When Xing/LAME omits FRAMES_FLAG (num_frames == None), Symphonia trims start delay
        // but does not compute packet.trim_end for trailing padding. Account for any truncated
        // trailing MPEG frame (which Symphonia turns into EOF) in the raw timeline before
        // trimming only the overlap between decoded spans and the trailing padding window.
        let truncated_tail_frames =
            detect_truncated_trailing_mpeg_frames(decode_slice, &mut ape_work_budget)?;
        let effective_total_frames = total_pkt_frames.saturating_add(truncated_tail_frames);
        let pad_start = effective_total_frames.saturating_sub(u64::from(padding_frames));
        trim_decoded_tail_from_cutoff(&mut samples, &decoded_spans, pad_start, channels);
    }

    if is_adpcm_audio
        && let Some(fact_frames) = adpcm_fact_frames
        && let Some(frames_per_block) = adpcm_frames_per_block
    {
        let fact_u64 = u64::from(fact_frames);
        if fact_u64 < total_pkt_frames && (total_pkt_frames - fact_u64) < frames_per_block {
            trim_decoded_tail_from_cutoff(&mut samples, &decoded_spans, fact_u64, channels);
        }
    }

    if samples.is_empty() && decode_errors > 0 {
        let detail = last_decode_err.unwrap_or("all audio packets failed to decode");
        return Err(AudioError::Processing(format!(
            "failed decoding audio stream ({decode_errors} packet decode error(s)): {detail}"
        )));
    }
    if samples.is_empty() && declared_num_frames.is_some_and(|n| n > 0) {
        return Err(AudioError::Processing(
            "audio stream declared non-zero frames but produced no decodable PCM".to_owned(),
        ));
    }
    if requires_packets_when_empty && samples.is_empty() && seen_packets == 0 {
        return Err(AudioError::Processing(
            "audio stream produced no decodable PCM packets".to_owned(),
        ));
    }

    let frame_count = (samples.len() / usize::from(channels)) as u64;
    let duration_ms = (frame_count as f64 * 1000.0) / f64::from(sample_rate);

    Ok(DecodedAudio {
        samples,
        info: AudioInfo {
            sample_rate,
            channels,
            duration_ms,
            codec: codec_name,
            frame_count,
        },
    })
}

fn rounded_output_frames(
    input_frames: usize,
    source_rate: u32,
    target_rate: u32,
) -> Result<usize, AudioError> {
    let numerator = (input_frames as u128) * u128::from(target_rate) + (u128::from(source_rate) / 2);
    let frames_u128 = numerator / u128::from(source_rate);
    usize::try_from(frames_u128)
        .map_err(|_| AudioError::InvalidInput("resampled frame count exceeds usize".to_owned()))
}

fn check_resample_stage_capacity<T>(
    input_frames: usize,
    chunk_size: usize,
    ratio: f64,
    ch: usize,
    trim_frames: usize,
) -> Result<(), AudioError> {
    let input_samples = input_frames
        .checked_mul(ch)
        .ok_or_else(|| AudioError::InvalidInput("resample input sample count overflow".to_owned()))?;
    let input_bytes = input_samples
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| AudioError::InvalidInput("resample input byte size overflow".to_owned()))?;
    if input_bytes > MAX_RESAMPLE_BUFFER_BYTES {
        return Err(AudioError::InvalidInput(format!(
            "resample input buffer exceeds maximum supported size ({MAX_RESAMPLE_BUFFER_BYTES} bytes)"
        )));
    }

    let max_chunk_est = ((chunk_size as f64) * ratio * 1.1).ceil() + 10.0;
    let expected_est = ((input_frames as f64) * ratio).ceil();
    let total_frames_est = (trim_frames as f64) + max_chunk_est + expected_est;
    if !total_frames_est.is_finite() || total_frames_est < 0.0 || total_frames_est > (usize::MAX as f64) {
        return Err(AudioError::InvalidInput(
            "resample output buffer exceeds supported capacity".to_owned(),
        ));
    }
    let frames = total_frames_est as usize;
    let samples = frames
        .checked_mul(ch)
        .ok_or_else(|| AudioError::InvalidInput("resample output sample count overflow".to_owned()))?;
    let bytes = samples
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| AudioError::InvalidInput("resample output byte size overflow".to_owned()))?;
    // Account for Rubato's internal per-channel history & chunk ring buffers `(chunk_size + 2 * SINC_LEN)`
    // alongside the stage input and output allocations.
    let rubato_work_frames = chunk_size
        .checked_add(2 * SINC_LEN)
        .ok_or_else(|| AudioError::InvalidInput("resample working buffer overflow".to_owned()))?;
    let rubato_work_bytes = rubato_work_frames
        .checked_mul(ch)
        .and_then(|s| s.checked_mul(std::mem::size_of::<T>()))
        .and_then(|b| b.checked_mul(2))
        .ok_or_else(|| AudioError::InvalidInput("resample working buffer overflow".to_owned()))?;
    let total_stage_bytes = input_bytes
        .checked_add(bytes)
        .and_then(|b| b.checked_add(rubato_work_bytes))
        .ok_or_else(|| AudioError::InvalidInput("resample buffer size overflow".to_owned()))?;
    if bytes > MAX_RESAMPLE_BUFFER_BYTES || total_stage_bytes > MAX_RESAMPLE_BUFFER_BYTES {
        return Err(AudioError::InvalidInput(format!(
            "resample working buffer exceeds maximum supported size ({MAX_RESAMPLE_BUFFER_BYTES} bytes)"
        )));
    }
    Ok(())
}

fn choose_lead_in_and_trim(ratio: f64) -> Result<(usize, usize), AudioError> {
    // Rubato's Async sinc resampler starts at -(SINC_LEN - 1) and steps by 1/ratio before
    // computing each output frame, placing input frame 0 (after `lead_in` prepended zeros) at
    // output frame `(SINC_LEN / 2 + lead_in) * ratio - 1`. Searching `0..=256` finds exact
    // zero-phase alignment for standard rational up/downsampling ratios (e.g. 4/3 -> lead_in=2,
    // 1/3 -> lead_in=2, 160/147 -> lead_in=83, 147/160 -> lead_in=96).
    const MAX_LEAD_IN_FRAMES: usize = 256;
    let half_sinc = (SINC_LEN as f64) * 0.5;

    let mut best_lead_in = 0usize;
    let exact0 = half_sinc * ratio - 1.0;
    let mut best_trim_f64 = exact0.round().max(0.0);
    let mut best_err = (exact0 - best_trim_f64).abs();

    if best_err > 1e-12 {
        for lead_in in 1..=MAX_LEAD_IN_FRAMES {
            let exact_trim = (half_sinc + (lead_in as f64)) * ratio - 1.0;
            let rounded_trim = exact_trim.round().max(0.0);
            let err = (exact_trim - rounded_trim).abs();
            if err + 1e-12 < best_err {
                best_err = err;
                best_lead_in = lead_in;
                best_trim_f64 = rounded_trim;
                if best_err <= 1e-12 {
                    break;
                }
            }
        }
    }

    if !best_trim_f64.is_finite() || best_trim_f64 > (usize::MAX as f64) {
        return Err(AudioError::InvalidInput(
            "resample output buffer exceeds supported capacity".to_owned(),
        ));
    }
    Ok((best_lead_in, best_trim_f64 as usize))
}

fn resample_stage<T: Sample + Default>(input: &[T], ratio: f64, ch: usize) -> Result<Vec<T>, AudioError> {
    let input_frames = input.len() / ch;
    let stage_out_frames = ((input_frames as f64) * ratio).ceil() as usize;
    if stage_out_frames == 0 {
        return Ok(Vec::new());
    }
    let (lead_in, trim_frames) = choose_lead_in_and_trim(ratio)?;
    let padded_input_frames = input_frames
        .checked_add(lead_in)
        .ok_or_else(|| AudioError::InvalidInput("resample input frame count overflow".to_owned()))?;
    let chunk_size = 1024usize.min(padded_input_frames.max(64));
    check_resample_stage_capacity::<T>(padded_input_frames, chunk_size, ratio, ch, trim_frames)?;

    let stage_input: Cow<'_, [T]> = if lead_in == 0 {
        Cow::Borrowed(input)
    } else {
        let padded_samples = padded_input_frames
            .checked_mul(ch)
            .ok_or_else(|| AudioError::InvalidInput("resample input sample count overflow".to_owned()))?;
        let mut buf = try_alloc_vec::<T>(padded_samples, "resample input buffer exceeds available memory")?;
        buf.resize(lead_in * ch, T::default());
        buf.extend_from_slice(input);
        Cow::Owned(buf)
    };

    let sinc_params = SincInterpolationParameters::new(SINC_LEN, WindowFunction::Blackman2)
        .oversampling_factor(256)
        .interpolation(SincInterpolationType::Quadratic);
    let mut resampler = Async::<T>::new_sinc(ratio, 1.1, &sinc_params, chunk_size, ch, FixedAsync::Input)
        .map_err(|err| AudioError::Processing(format!("failed to construct resampler: {err}")))?;

    let target_total_frames = trim_frames
        .checked_add(stage_out_frames)
        .ok_or_else(|| AudioError::InvalidInput("resample output frame count overflow".to_owned()))?;
    let needed_output_frames = target_total_frames
        .checked_add(resampler.output_frames_max())
        .ok_or_else(|| AudioError::InvalidInput("resample output frame count overflow".to_owned()))?;
    let needed_samples = needed_output_frames
        .checked_mul(ch)
        .ok_or_else(|| AudioError::InvalidInput("resample output sample count overflow".to_owned()))?;
    let needed_bytes = needed_samples
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| AudioError::InvalidInput("resample output byte size overflow".to_owned()))?;
    if needed_bytes > MAX_RESAMPLE_BUFFER_BYTES {
        return Err(AudioError::InvalidInput(format!(
            "resample output buffer exceeds maximum supported size ({MAX_RESAMPLE_BUFFER_BYTES} bytes)"
        )));
    }
    let mut out_buffer =
        try_alloc_vec::<T>(needed_samples, "resample output buffer exceeds available memory")?;
    out_buffer.resize(needed_samples, T::default());

    let input_adapter = InterleavedSlice::new(&stage_input, ch, padded_input_frames)
        .map_err(|err| AudioError::Processing(format!("invalid input adapter: {err}")))?;
    let mut output_adapter = InterleavedSlice::new_mut(&mut out_buffer, ch, needed_output_frames)
        .map_err(|err| AudioError::Processing(format!("invalid output adapter: {err}")))?;

    let mut indexing = Indexing::new();
    let mut frames_left = padded_input_frames;
    while frames_left > resampler.input_frames_next() {
        let (nbr_in, nbr_out) = resampler
            .process_into_buffer(&input_adapter, &mut output_adapter, Some(&indexing))
            .map_err(|err| AudioError::Processing(format!("resample error: {err}")))?;
        frames_left -= nbr_in;
        indexing.input_offset += nbr_in;
        indexing.output_offset += nbr_out;
    }
    if frames_left > 0 {
        indexing.partial_len = Some(frames_left);
        let (_nbr_in, nbr_out) = resampler
            .process_into_buffer(&input_adapter, &mut output_adapter, Some(&indexing))
            .map_err(|err| AudioError::Processing(format!("resample error: {err}")))?;
        indexing.output_offset += nbr_out;
    }
    indexing.partial_len = Some(0);
    while indexing.output_offset < target_total_frames {
        let (_nbr_in, nbr_out) = resampler
            .process_into_buffer(&input_adapter, &mut output_adapter, Some(&indexing))
            .map_err(|err| AudioError::Processing(format!("resample flush error: {err}")))?;
        indexing.output_offset += nbr_out;
    }

    let start_sample = trim_frames * ch;
    let end_sample = target_total_frames * ch;
    out_buffer.copy_within(start_sample..end_sample, 0);
    out_buffer.truncate(stage_out_frames * ch);
    Ok(out_buffer)
}

fn resample_stages<T: Sample + Default>(
    initial_input: &[T],
    source_rate: u32,
    target_rate: u32,
    ch: usize,
    expected_output_frames: usize,
) -> Result<Vec<T>, AudioError> {
    let mut remaining_ratio = f64::from(target_rate) / f64::from(source_rate);
    let min_stage_ratio = 1.0 / MAX_STAGE_DOWNSAMPLE_FACTOR;
    let mut current: Option<Vec<T>> = None;

    while remaining_ratio < min_stage_ratio {
        let stage_input = current.as_deref().unwrap_or(initial_input);
        current = Some(resample_stage(stage_input, min_stage_ratio, ch)?);
        remaining_ratio /= min_stage_ratio;
    }

    let final_input = current.as_deref().unwrap_or(initial_input);
    let mut out_buffer = resample_stage(final_input, remaining_ratio, ch)?;
    let produced_frames = out_buffer.len() / ch;
    let keep_frames = expected_output_frames.min(produced_frames);
    out_buffer.truncate(keep_frames * ch);
    Ok(out_buffer)
}

/// Resamples interleaved `f32` audio from `source_rate` to `target_rate` using sinc interpolation.
pub fn resample_interleaved(
    samples: &[f32],
    source_rate: u32,
    target_rate: u32,
    channels: u16,
) -> Result<Vec<f32>, AudioError> {
    if source_rate == 0 || target_rate == 0 {
        return Err(AudioError::InvalidInput("sample rates must be greater than zero".to_owned()));
    }
    if channels == 0 {
        return Err(AudioError::InvalidInput("channel count must be greater than zero".to_owned()));
    }
    let ch = usize::from(channels);
    if !samples.len().is_multiple_of(ch) {
        return Err(AudioError::InvalidInput(
            "sample buffer length must be a multiple of channel count".to_owned(),
        ));
    }
    let input_f32_bytes = samples
        .len()
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| AudioError::InvalidInput("resample input byte size overflow".to_owned()))?;
    if input_f32_bytes > MAX_RESAMPLE_BUFFER_BYTES {
        return Err(AudioError::InvalidInput(format!(
            "resample input buffer exceeds maximum supported size ({MAX_RESAMPLE_BUFFER_BYTES} bytes)"
        )));
    }
    if source_rate == target_rate || samples.is_empty() {
        let mut out = try_alloc_vec::<f32>(samples.len(), "resample output exceeds available memory")?;
        out.extend_from_slice(samples);
        return Ok(out);
    }

    let nbr_input_frames = samples.len() / ch;
    let expected_output_frames = rounded_output_frames(nbr_input_frames, source_rate, target_rate)?;
    if expected_output_frames == 0 {
        return Ok(Vec::new());
    }
    let expected_samples = expected_output_frames
        .checked_mul(ch)
        .ok_or_else(|| AudioError::InvalidInput("resampled sample count overflow".to_owned()))?;
    let expected_bytes = expected_samples
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| AudioError::InvalidInput("resampled byte size overflow".to_owned()))?;
    if expected_bytes > MAX_RESAMPLE_BUFFER_BYTES {
        return Err(AudioError::InvalidInput(format!(
            "resampled output buffer exceeds maximum supported size ({MAX_RESAMPLE_BUFFER_BYTES} bytes)"
        )));
    }

    // Extreme finite inputs (e.g. f32::MAX) can overflow intermediate polynomial terms in Rubato's
    // f32 sinc interpolator, while scaling down in f32 underflows quiet signals in the same
    // channel. Promote such inputs to Rubato's Async<f64> path and clamp back to finite f32.
    const SAFE_RESAMPLE_PEAK: f32 = 1.0e6;
    let mut has_extreme = false;
    let mut has_non_finite = false;
    for &s in samples {
        if !s.is_finite() {
            has_non_finite = true;
        } else if s.abs() > SAFE_RESAMPLE_PEAK {
            has_extreme = true;
        }
    }

    if has_extreme {
        let input_f64_bytes = samples
            .len()
            .checked_mul(std::mem::size_of::<f64>())
            .ok_or_else(|| AudioError::InvalidInput("resample input byte size overflow".to_owned()))?;
        if input_f64_bytes > MAX_RESAMPLE_BUFFER_BYTES {
            return Err(AudioError::InvalidInput(format!(
                "resample input buffer exceeds maximum supported size ({MAX_RESAMPLE_BUFFER_BYTES} bytes)"
            )));
        }
        let mut input_f64 =
            try_alloc_vec::<f64>(samples.len(), "resample input buffer exceeds available memory")?;
        for &s in samples {
            input_f64.push(if s.is_finite() { f64::from(s) } else { 0.0 });
        }
        let out_f64 =
            resample_stages::<f64>(&input_f64, source_rate, target_rate, ch, expected_output_frames)?;
        let max_f32 = f64::from(f32::MAX);
        let mut out_f32 =
            try_alloc_vec::<f32>(out_f64.len(), "resample output buffer exceeds available memory")?;
        for s in out_f64 {
            out_f32.push(if s.is_finite() {
                s.clamp(-max_f32, max_f32) as f32
            } else {
                0.0
            });
        }
        return Ok(out_f32);
    }

    let sanitized: Option<Vec<f32>> = if has_non_finite {
        let mut buf = try_alloc_vec::<f32>(samples.len(), "resample input buffer exceeds available memory")?;
        buf.extend(samples.iter().map(|&s| if s.is_finite() { s } else { 0.0 }));
        Some(buf)
    } else {
        None
    };
    let initial_input = sanitized.as_deref().unwrap_or(samples);
    resample_stages::<f32>(initial_input, source_rate, target_rate, ch, expected_output_frames)
}

/// Computes downsampled peak and RMS waveform buckets for interleaved samples.
pub fn compute_waveform(
    samples: &[f32],
    channels: u16,
    bucket_count: u32,
) -> Result<WaveformPeaks, AudioError> {
    if channels == 0 {
        return Err(AudioError::InvalidInput("channel count must be greater than zero".to_owned()));
    }
    if bucket_count == 0 {
        return Err(AudioError::InvalidInput("bucket_count must be greater than zero".to_owned()));
    }

    let ch = usize::from(channels);
    if !samples.len().is_multiple_of(ch) {
        return Err(AudioError::InvalidInput(
            "sample buffer length must be a multiple of channel count".to_owned(),
        ));
    }
    let total_frames = samples.len() / ch;
    let count = usize::try_from(bucket_count)
        .map_err(|_| AudioError::InvalidInput("bucket_count exceeds usize".to_owned()))?;
    let total_output_bytes = count
        .checked_mul(2 * std::mem::size_of::<f32>())
        .ok_or_else(|| AudioError::InvalidInput("bucket_count exceeds supported capacity".to_owned()))?;
    if total_output_bytes > MAX_DSP_OUTPUT_BYTES {
        return Err(AudioError::InvalidInput(format!(
            "bucket_count ({bucket_count}) exceeds maximum single-call output limit ({MAX_DSP_OUTPUT_BYTES} bytes)"
        )));
    }

    let mut buckets = try_alloc_vec::<f32>(count, "bucket_count exceeds supported capacity")?;
    let mut rms = try_alloc_vec::<f32>(count, "bucket_count exceeds supported capacity")?;

    if total_frames == 0 {
        buckets.resize(count, 0.0);
        rms.resize(count, 0.0);
        return Ok(WaveformPeaks {
            buckets,
            rms,
            peak: 0.0,
        });
    }

    let mut global_peak = 0.0_f64;
    let mut channel_sum_scratch = Vec::with_capacity(ch.min(8));

    let total_frames_u128 = total_frames as u128;
    let count_u128 = count as u128;
    if count > total_frames {
        // Precompute each frame's peak and RMS once so high-bucket requests on short multichannel
        // buffers stay O(total_frames * ch + count) instead of O(count * ch).
        let mut frame_peaks = try_alloc_vec::<f32>(total_frames, "waveform frame cache exceeds memory")?;
        let mut frame_rms = try_alloc_vec::<f32>(total_frames, "waveform frame cache exceeds memory")?;
        for frame_idx in 0..total_frames {
            let base = frame_idx * ch;
            let (mono_sum, frame_peak) =
                exact_frame_channel_sum_and_peak(&samples[base..base + ch], &mut channel_sum_scratch);
            global_peak = global_peak.max(frame_peak);
            let mono_avg = (mono_sum / (ch as f64)).abs();
            frame_peaks.push(frame_peak as f32);
            frame_rms.push(mono_avg as f32);
        }
        for bucket_idx in 0..count {
            let frame_idx = (((bucket_idx as u128) * total_frames_u128) / count_u128) as usize;
            buckets.push(frame_peaks[frame_idx]);
            rms.push(frame_rms[frame_idx]);
        }
    } else {
        for bucket_idx in 0..count {
            let idx_u128 = bucket_idx as u128;
            let start_frame = ((idx_u128 * total_frames_u128) / count_u128) as usize;
            let end_frame = ((((idx_u128 + 1) * total_frames_u128) / count_u128) as usize)
                .max(start_frame + 1)
                .min(total_frames);

            let mut bucket_peak = 0.0_f64;
            let mut sum_sq = 0.0_f64;
            let mut sample_count = 0usize;

            for frame_idx in start_frame..end_frame {
                let base = frame_idx * ch;
                let (mono_sum, frame_peak) =
                    exact_frame_channel_sum_and_peak(&samples[base..base + ch], &mut channel_sum_scratch);
                bucket_peak = bucket_peak.max(frame_peak);
                let mono_avg = mono_sum / (ch as f64);
                sum_sq += mono_avg * mono_avg;
                sample_count += 1;
            }

            global_peak = global_peak.max(bucket_peak);
            let bucket_rms = if sample_count > 0 {
                (sum_sq / (sample_count as f64)).sqrt() as f32
            } else {
                0.0
            };
            buckets.push(bucket_peak as f32);
            rms.push(bucket_rms);
        }
    }

    Ok(WaveformPeaks {
        buckets,
        rms,
        peak: global_peak as f32,
    })
}

/// Computes a Hann-windowed FFT magnitude spectrum at `offset_samples` (frame offset).
pub fn compute_spectrum(
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    offset_samples: u32,
    fft_size: u32,
) -> Result<SpectrumFrame, AudioError> {
    if sample_rate == 0 {
        return Err(AudioError::InvalidInput("sample_rate must be greater than zero".to_owned()));
    }
    if channels == 0 {
        return Err(AudioError::InvalidInput("channel count must be greater than zero".to_owned()));
    }
    if !(16..=MAX_FFT_SIZE).contains(&fft_size) || !fft_size.is_power_of_two() {
        return Err(AudioError::InvalidInput(format!(
            "fft_size must be a power of two within 16..={MAX_FFT_SIZE}"
        )));
    }

    let ch = usize::from(channels);
    if !samples.len().is_multiple_of(ch) {
        return Err(AudioError::InvalidInput(
            "sample buffer length must be a multiple of channel count".to_owned(),
        ));
    }
    let total_frames = samples.len() / ch;
    let offset = usize::try_from(offset_samples)
        .map_err(|_| AudioError::InvalidInput("offset_samples exceeds usize".to_owned()))?;
    if offset >= total_frames {
        return Err(AudioError::InvalidInput(format!(
            "offset_samples ({offset}) exceeds total frame count ({total_frames})"
        )));
    }

    let n = usize::try_from(fft_size)
        .map_err(|_| AudioError::InvalidInput("fft_size exceeds usize".to_owned()))?;
    let mut complex_buf = try_alloc_vec::<Complex<f64>>(n, "fft_size exceeds supported capacity")?;
    complex_buf.resize(n, Complex::new(0.0_f64, 0.0_f64));
    let denom = (n - 1) as f64;

    let mut channel_sum_scratch = Vec::with_capacity(ch.min(8));
    for (i, slot) in complex_buf.iter_mut().enumerate() {
        let frame_idx = offset + i;
        if frame_idx >= total_frames {
            break;
        }
        let base = frame_idx * ch;
        let (mono_sum, _) =
            exact_frame_channel_sum_and_peak(&samples[base..base + ch], &mut channel_sum_scratch);
        let mono = mono_sum / (ch as f64);
        let hann = 0.5 * (1.0 - ((2.0 * PI * (i as f64)) / denom).cos());
        slot.re = mono * hann;
    }

    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n);
    fft.process(&mut complex_buf);

    let bin_count = n / 2 + 1;
    let dc_nyquist_scale = denom * 0.5;
    let ac_scale = denom * 0.25;
    let nyquist_bin = bin_count - 1;
    let mut magnitudes_db = try_alloc_vec::<f32>(bin_count, "fft_size exceeds supported capacity")?;
    let mut best_bin = 0usize;
    let mut best_power = 0.0_f64;

    for (bin, value) in complex_buf.iter().take(bin_count).enumerate() {
        let scale = if bin == 0 || bin == nyquist_bin {
            dc_nyquist_scale
        } else {
            ac_scale
        };
        let mag = value.norm() / scale.max(1.0);
        if bin > 0 {
            let power = if bin == nyquist_bin {
                value.norm_sqr()
            } else {
                2.0 * value.norm_sqr()
            };
            if power > best_power {
                best_power = power;
                best_bin = bin;
            }
        }
        let db = (20.0 * mag.max(1e-7).log10()) as f32;
        magnitudes_db.push(db);
    }

    let dominant_hz = if best_power > 0.0 {
        ((best_bin as f64) * f64::from(sample_rate) / (n as f64)) as f32
    } else {
        0.0
    };

    Ok(SpectrumFrame {
        magnitudes_db,
        sample_rate,
        fft_size,
        dominant_hz,
    })
}

#[derive(Debug, Clone)]
struct MixerTrack {
    samples: Vec<f32>,
    channels: u16,
    gain: f32,
    pan: f32,
    cursor: usize,
}

/// Multi-track sample-accurate stereo audio mixer state.
#[derive(Debug, Clone)]
pub struct MixerState {
    sample_rate: u32,
    next_id: u32,
    tracks: BTreeMap<u32, MixerTrack>,
}

impl MixerState {
    /// Creates a new mixer running at `sample_rate` Hz.
    pub fn new(sample_rate: u32) -> Result<Self, AudioError> {
        if sample_rate == 0 {
            return Err(AudioError::InvalidInput("sample_rate must be greater than zero".to_owned()));
        }
        Ok(Self {
            sample_rate,
            next_id: 1,
            tracks: BTreeMap::new(),
        })
    }

    /// Returns the mixer output sample rate in Hz.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Returns the number of active tracks in the mixer.
    pub fn track_count(&self) -> u32 {
        self.tracks.len() as u32
    }

    /// Adds a mono or stereo track, resampling if `source_rate != self.sample_rate`, and returns its track ID.
    pub fn add_track(
        &mut self,
        samples: &[f32],
        source_rate: u32,
        channels: u16,
        gain: f32,
        pan: f32,
    ) -> Result<u32, AudioError> {
        if channels == 0 || channels > 2 {
            return Err(AudioError::InvalidInput(format!(
                "AudioMixer supports mono (1) or stereo (2) tracks, got {channels} channels"
            )));
        }
        if !samples.len().is_multiple_of(usize::from(channels)) {
            return Err(AudioError::InvalidInput(
                "sample buffer length must be a multiple of channel count".to_owned(),
            ));
        }
        validate_gain_pan(gain, pan)?;
        let sanitized: Vec<f32> = samples
            .iter()
            .map(|&s| if s.is_finite() { s } else { 0.0 })
            .collect();
        let aligned = if source_rate != self.sample_rate {
            resample_interleaved(&sanitized, source_rate, self.sample_rate, channels)?
        } else {
            sanitized
        };

        let id = self.next_id;
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or_else(|| AudioError::Processing("track ID overflow".to_owned()))?;
        self.tracks.insert(
            id,
            MixerTrack {
                samples: aligned,
                channels,
                gain,
                pan,
                cursor: 0,
            },
        );
        Ok(id)
    }

    /// Updates the linear gain multiplier for `track_id`.
    pub fn set_gain(&mut self, track_id: u32, gain: f32) -> Result<(), AudioError> {
        if !gain.is_finite() || gain < 0.0 {
            return Err(AudioError::InvalidInput("gain must be a finite non-negative number".to_owned()));
        }
        let track = self
            .tracks
            .get_mut(&track_id)
            .ok_or_else(|| AudioError::NotFound(format!("track {track_id} not found")))?;
        track.gain = gain;
        Ok(())
    }

    /// Updates stereo pan in `[-1.0, 1.0]` for `track_id`.
    pub fn set_pan(&mut self, track_id: u32, pan: f32) -> Result<(), AudioError> {
        if !pan.is_finite() || !(-1.0..=1.0).contains(&pan) {
            return Err(AudioError::InvalidInput("pan must be finite and within [-1.0, 1.0]".to_owned()));
        }
        let track = self
            .tracks
            .get_mut(&track_id)
            .ok_or_else(|| AudioError::NotFound(format!("track {track_id} not found")))?;
        track.pan = pan;
        Ok(())
    }

    /// Removes `track_id` from the mixer.
    pub fn remove_track(&mut self, track_id: u32) -> Result<(), AudioError> {
        self.tracks
            .remove(&track_id)
            .map(|_| ())
            .ok_or_else(|| AudioError::NotFound(format!("track {track_id} not found")))
    }

    /// Renders `frame_count` interleaved stereo frames from all tracks with gain, pan, and clamping.
    pub fn render_frames(&mut self, frame_count: u32) -> Result<Vec<f32>, AudioError> {
        const MIX_CHUNK_FRAMES: usize = 256;

        let frames = usize::try_from(frame_count)
            .map_err(|_| AudioError::InvalidInput("frame_count exceeds usize".to_owned()))?;
        let sample_count = frames
            .checked_mul(2)
            .ok_or_else(|| AudioError::InvalidInput("frame_count stereo sample count overflow".to_owned()))?;
        let total_output_bytes = sample_count
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| AudioError::InvalidInput("frame_count exceeds supported capacity".to_owned()))?;
        if total_output_bytes > MAX_DSP_OUTPUT_BYTES {
            return Err(AudioError::InvalidInput(format!(
                "frame_count ({frame_count}) exceeds maximum single-call output limit ({MAX_DSP_OUTPUT_BYTES} bytes)"
            )));
        }

        let mut out = try_alloc_vec::<f32>(sample_count, "frame_count exceeds available memory")?;
        if frames == 0 {
            return Ok(out);
        }

        let chunk_samples = frames.min(MIX_CHUNK_FRAMES) * 2;
        let mut accum: Vec<Vec<f64>> = (0..chunk_samples).map(|_| Vec::with_capacity(4)).collect();

        let mut remaining = frames;
        while remaining > 0 {
            let step = remaining.min(MIX_CHUNK_FRAMES);
            let step_samples = step * 2;
            for slot in &mut accum[..step_samples] {
                slot.clear();
            }

            for track in self.tracks.values_mut() {
                let ch = usize::from(track.channels);
                let total_frames = track.samples.len() / ch;
                if track.cursor >= total_frames {
                    continue;
                }

                let gain = f64::from(track.gain);
                let (left_pan, right_pan) = if track.pan == -1.0 {
                    (1.0, 0.0)
                } else if track.pan == 1.0 {
                    (0.0, 1.0)
                } else {
                    let angle = (f64::from(track.pan) + 1.0) * 0.25 * std::f64::consts::PI;
                    (angle.cos(), angle.sin())
                };
                let available = (total_frames - track.cursor).min(step);
                if track.gain == 0.0 {
                    track.cursor += available;
                    continue;
                }

                for i in 0..available {
                    let src = (track.cursor + i) * ch;
                    let (l, r) = if ch == 1 {
                        let s = f64::from(track.samples[src]);
                        (s, s)
                    } else {
                        (f64::from(track.samples[src]), f64::from(track.samples[src + 1]))
                    };
                    // `f32 * f32` is bit-exact in `f64` (<= 48 significand bits); use FMA `two_prod`
                    // when multiplying by the pan coefficient so no rounding error enters the sum.
                    exact_add_prod(&mut accum[i * 2], l * gain, left_pan);
                    exact_add_prod(&mut accum[i * 2 + 1], r * gain, right_pan);
                }
                track.cursor += available;
            }

            for slot in &mut accum[..step_samples] {
                out.push(exact_sum_to_clamped_f32(slot));
            }
            remaining -= step;
        }
        Ok(out)
    }
}

#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let b_virtual = sum - a;
    let a_virtual = sum - b_virtual;
    let err = (a - a_virtual) + (b - b_virtual);
    (sum, err)
}

#[inline]
fn exact_add_prod(expansion: &mut Vec<f64>, a: f64, b: f64) {
    let prod = a * b;
    if prod == 0.0 {
        return;
    }
    let err = a.mul_add(b, -prod);
    exact_add(expansion, prod);
    exact_add(expansion, err);
}

/// Exact Shewchuk floating-point expansion addition (`grow_expansion`).
#[inline]
fn exact_add(expansion: &mut Vec<f64>, mut q: f64) {
    if q == 0.0 {
        return;
    }
    let mut write = 0usize;
    for read in 0..expansion.len() {
        let (sum, err) = two_sum(q, expansion[read]);
        q = sum;
        if err != 0.0 {
            expansion[write] = err;
            write += 1;
        }
    }
    expansion.truncate(write);
    if q != 0.0 {
        expansion.push(q);
    }
}

#[inline]
fn exact_frame_channel_sum_and_peak(frame: &[f32], scratch: &mut Vec<f64>) -> (f64, f64) {
    scratch.clear();
    let mut peak = 0.0_f64;
    for &s in frame {
        if s.is_finite() {
            let val = f64::from(s);
            peak = peak.max(val.abs());
            exact_add(scratch, val);
        }
    }
    (exact_expansion_sum(scratch), peak)
}

fn exact_expansion_sum(expansion: &mut Vec<f64>) -> f64 {
    if expansion.is_empty() {
        return 0.0;
    }
    let mut q = *expansion.last().expect("non-empty");
    let mut bottom = expansion.len() - 1;
    for i in (0..expansion.len() - 1).rev() {
        let (sum, err) = two_sum(q, expansion[i]);
        if err != 0.0 {
            expansion[bottom] = sum;
            bottom -= 1;
            q = err;
        } else {
            q = sum;
        }
    }
    expansion[bottom] = q;
    let mut top = 0usize;
    for i in (bottom + 1)..expansion.len() {
        let (sum, err) = two_sum(expansion[i], q);
        if err != 0.0 {
            expansion[top] = err;
            top += 1;
        }
        q = sum;
    }
    expansion[top] = q;
    expansion.truncate(top + 1);

    let mut total = 0.0_f64;
    for &part in expansion.iter() {
        total += part;
    }
    total
}

fn exact_sum_to_clamped_f32(expansion: &mut Vec<f64>) -> f32 {
    let total = exact_expansion_sum(expansion);
    if total.is_finite() {
        total.clamp(-1.0, 1.0) as f32
    } else if total.is_nan() {
        0.0
    } else if total.is_sign_positive() {
        1.0
    } else {
        -1.0
    }
}

fn validate_gain_pan(gain: f32, pan: f32) -> Result<(), AudioError> {
    if !gain.is_finite() || gain < 0.0 {
        return Err(AudioError::InvalidInput("gain must be a finite non-negative number".to_owned()));
    }
    if !pan.is_finite() || !(-1.0..=1.0).contains(&pan) {
        return Err(AudioError::InvalidInput("pan must be finite and within [-1.0, 1.0]".to_owned()));
    }
    Ok(())
}

/// Encodes interleaved `f32` samples into a standard 16-bit PCM RIFF/WAV byte stream.
pub fn encode_wav_pcm16(samples: &[f32], sample_rate: u32, channels: u16) -> Result<Vec<u8>, AudioError> {
    if sample_rate == 0 || channels == 0 {
        return Err(AudioError::InvalidInput(
            "sample_rate and channels must be greater than zero".to_owned(),
        ));
    }
    if !samples.len().is_multiple_of(usize::from(channels)) {
        return Err(AudioError::InvalidInput(
            "samples length must be a multiple of channel count".to_owned(),
        ));
    }

    let data_bytes = samples
        .len()
        .checked_mul(2)
        .ok_or_else(|| AudioError::InvalidInput("WAV data size overflow".to_owned()))?;
    let data_len = u32::try_from(data_bytes)
        .map_err(|_| AudioError::InvalidInput("WAV data size exceeds 4 GiB RIFF limit".to_owned()))?;
    let riff_size = data_len
        .checked_add(36)
        .ok_or_else(|| AudioError::InvalidInput("WAV RIFF size overflow".to_owned()))?;
    let total_len = riff_size
        .checked_add(8)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| AudioError::InvalidInput("WAV total size overflow".to_owned()))?;
    let block_align = channels
        .checked_mul(2)
        .ok_or_else(|| AudioError::InvalidInput("WAV block_align overflow".to_owned()))?;
    let byte_rate = sample_rate
        .checked_mul(u32::from(block_align))
        .ok_or_else(|| AudioError::InvalidInput("WAV byte_rate overflow".to_owned()))?;

    let mut out = Vec::new();
    out.try_reserve_exact(total_len)
        .map_err(|_| AudioError::InvalidInput("WAV output size exceeds available memory".to_owned()))?;
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16_u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());

    for &sample in samples {
        let clamped = sanitize_pcm_sample(sample);
        let pcm = (clamped * 32_767.0).round() as i16;
        out.extend_from_slice(&pcm.to_le_bytes());
    }
    Ok(out)
}

/// Applies a finite non-negative linear gain multiplier to `samples`, sanitizing non-finite values
/// and clamping the output to `[-1.0, 1.0]`.
pub fn apply_gain(samples: &[f32], gain: f32) -> Result<Vec<f32>, AudioError> {
    if !gain.is_finite() || gain < 0.0 {
        return Err(AudioError::InvalidInput("gain must be a finite non-negative number".to_owned()));
    }
    let gain_f64 = f64::from(gain);
    let mut out = try_alloc_vec::<f32>(samples.len(), "gain output exceeds available memory")?;
    for &sample in samples {
        let clean = if sample.is_finite() {
            f64::from(sample)
        } else {
            0.0
        };
        out.push(sanitize_pcm_sample_f64(clean * gain_f64));
    }
    Ok(out)
}

/// Peak-normalizes `samples` so the maximum absolute amplitude equals `target_peak` (in `[0.0, 1.0]`).
/// Silent or empty buffers are returned as sanitized zeros without dividing by zero.
pub fn normalize_peak(samples: &[f32], target_peak: f32) -> Result<Vec<f32>, AudioError> {
    if !target_peak.is_finite() || !(0.0..=1.0).contains(&target_peak) {
        return Err(AudioError::InvalidInput(
            "target_peak must be finite and within [0.0, 1.0]".to_owned(),
        ));
    }
    let mut max_abs = 0.0_f64;
    for &sample in samples {
        if sample.is_finite() {
            max_abs = max_abs.max(f64::from(sample).abs());
        }
    }
    let mut out = try_alloc_vec::<f32>(samples.len(), "normalized output exceeds available memory")?;
    if max_abs == 0.0 || target_peak == 0.0 {
        out.resize(samples.len(), 0.0);
        return Ok(out);
    }
    let scale = f64::from(target_peak) / max_abs;
    for &sample in samples {
        let clean = if sample.is_finite() {
            f64::from(sample)
        } else {
            0.0
        };
        out.push(sanitize_pcm_sample_f64(clean * scale));
    }
    Ok(out)
}

/// Applies a linear fade-in over the first `fade_frames` audio frames of interleaved `samples`.
pub fn apply_fade_in(samples: &[f32], channels: u16, fade_frames: usize) -> Result<Vec<f32>, AudioError> {
    if channels == 0 {
        return Err(AudioError::InvalidInput("channel count must be greater than zero".to_owned()));
    }
    let ch = usize::from(channels);
    if !samples.len().is_multiple_of(ch) {
        return Err(AudioError::InvalidInput(
            "sample buffer length must be a multiple of channel count".to_owned(),
        ));
    }
    let total_frames = samples.len() / ch;
    let effective_fade = fade_frames.min(total_frames);
    let mut out = try_alloc_vec::<f32>(samples.len(), "fade-in output exceeds available memory")?;
    for (frame_idx, frame) in samples.chunks_exact(ch).enumerate() {
        let factor = if effective_fade > 0 && frame_idx < effective_fade {
            (frame_idx as f64) / (effective_fade as f64)
        } else {
            1.0
        };
        for &sample in frame {
            let clean = if sample.is_finite() {
                f64::from(sample)
            } else {
                0.0
            };
            out.push(sanitize_pcm_sample_f64(clean * factor));
        }
    }
    Ok(out)
}

/// Applies a linear fade-out over the last `fade_frames` audio frames of interleaved `samples`.
pub fn apply_fade_out(samples: &[f32], channels: u16, fade_frames: usize) -> Result<Vec<f32>, AudioError> {
    if channels == 0 {
        return Err(AudioError::InvalidInput("channel count must be greater than zero".to_owned()));
    }
    let ch = usize::from(channels);
    if !samples.len().is_multiple_of(ch) {
        return Err(AudioError::InvalidInput(
            "sample buffer length must be a multiple of channel count".to_owned(),
        ));
    }
    let total_frames = samples.len() / ch;
    let effective_fade = fade_frames.min(total_frames);
    let fade_start = total_frames.saturating_sub(effective_fade);
    let mut out = try_alloc_vec::<f32>(samples.len(), "fade-out output exceeds available memory")?;
    for (frame_idx, frame) in samples.chunks_exact(ch).enumerate() {
        let factor = if effective_fade > 0 && frame_idx >= fade_start {
            let remaining = total_frames - 1 - frame_idx;
            (remaining as f64) / (effective_fade as f64)
        } else {
            1.0
        };
        for &sample in frame {
            let clean = if sample.is_finite() {
                f64::from(sample)
            } else {
                0.0
            };
            out.push(sanitize_pcm_sample_f64(clean * factor));
        }
    }
    Ok(out)
}
