//! Reactive canvas waveform and FFT spectrum visualizer component for Native Shell (`nshm`).

use nsh_core::Color;
use nsh_core::prelude::*;

use crate::types::{SpectrumFrame, WaveformPeaks};

const DEFAULT_CANVAS_WIDTH: f32 = 320.0;
const DEFAULT_CANVAS_HEIGHT: f32 = 96.0;
const MAX_CANVAS_DIMENSION: f32 = 16_384.0;
const MAX_WAVEFORM_BARS: usize = 512;
const MAX_SPECTRUM_BARS: usize = 64;

/// Props for the [`AudioWaveform`] component.
#[derive(Clone, PartialEq, Props)]
pub struct AudioWaveformProps {
    /// Precomputed waveform peaks to draw.
    pub peaks: Prop<Option<WaveformPeaks>>,
    /// Optional FFT spectrum frame drawn when `peaks` is `None`.
    pub spectrum: Prop<Option<SpectrumFrame>>,
    /// Normalized playback cursor position in `0.0..=1.0`.
    #[prop(default = 0.0)]
    pub progress: Prop<f32>,
    /// Canvas width in points.
    #[prop(default = 320.0)]
    pub width: Prop<f32>,
    /// Canvas height in points.
    #[prop(default = 96.0)]
    pub height: Prop<f32>,
    /// Color used for unplayed bars.
    pub bar_color: Prop<Option<Color>>,
    /// Color used for played bars and playback cursor.
    pub progress_color: Prop<Option<Color>>,
}

#[inline]
fn finite_dimension(value: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.clamp(1.0, MAX_CANVAS_DIMENSION)
    } else {
        fallback
    }
}

#[inline]
fn finite_progress(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Reactive canvas waveform and spectrum visualizer component.
#[component]
pub fn AudioWaveform(props: AudioWaveformProps, _cx: Scope<NoEvent>) -> impl IntoElement {
    let peaks = props.peaks;
    let spectrum = props.spectrum;
    let progress = props.progress;
    let width = props.width;
    let height = props.height;
    let bar_color = props.bar_color;
    let progress_color = props.progress_color;

    canvas(move || {
        let w = finite_dimension(width.get(), DEFAULT_CANVAS_WIDTH);
        let h = finite_dimension(height.get(), DEFAULT_CANVAS_HEIGHT);
        let progress_clamped = finite_progress(progress.get());
        let idle = bar_color.get().unwrap_or_else(|| rgba(0x94A3_B8FF).into());
        let active = progress_color.get().unwrap_or_else(|| rgba(0x38BD_F8FF).into());

        let mut painter = Painter::new();
        if let Some(wf) = peaks.get() {
            let buckets = &wf.buckets;
            if !buckets.is_empty() {
                let count = buckets.len().min(MAX_WAVEFORM_BARS);
                let step = w / (count as f32);
                let bar_w = (step * 0.72).max(1.0).min(w);
                let norm = if wf.peak.is_finite() && wf.peak > 0.0 {
                    wf.peak.max(1e-4)
                } else {
                    1.0
                };
                let len_u128 = buckets.len() as u128;
                let count_u128 = count as u128;
                for idx in 0..count {
                    let amp = if buckets.len() <= MAX_WAVEFORM_BARS {
                        buckets[idx]
                    } else {
                        let start = ((idx as u128) * len_u128 / count_u128) as usize;
                        let end = ((((idx as u128) + 1) * len_u128) / count_u128)
                            .max((start + 1) as u128)
                            .min(len_u128) as usize;
                        buckets[start..end]
                            .iter()
                            .copied()
                            .filter(|v| v.is_finite())
                            .map(f32::abs)
                            .fold(0.0_f32, f32::max)
                    };
                    let amp_clean = if amp.is_finite() { amp.abs() } else { 0.0 };
                    let ratio = (amp_clean / norm).clamp(0.05, 1.0);
                    let bar_h = ratio * h * 0.9;
                    let x = (idx as f32) * step;
                    let y = (h - bar_h) * 0.5;
                    let bar_progress = (idx as f32) / (count as f32);
                    let color = if bar_progress < progress_clamped {
                        active
                    } else {
                        idle
                    };
                    painter = painter.fill_color(color).fill_rect(x, y, bar_w, bar_h);
                }
            }
        } else if let Some(spec) = spectrum.get() {
            let bins = &spec.magnitudes_db;
            if !bins.is_empty() {
                let count = bins.len().min(MAX_SPECTRUM_BARS);
                let step = w / (count as f32);
                let bar_w = (step * 0.72).max(1.0).min(w);
                let len_u128 = bins.len() as u128;
                let count_u128 = count as u128;
                for idx in 0..count {
                    let db = if bins.len() <= MAX_SPECTRUM_BARS {
                        bins[idx]
                    } else {
                        let start = ((idx as u128) * len_u128 / count_u128) as usize;
                        let end = ((((idx as u128) + 1) * len_u128) / count_u128)
                            .max((start + 1) as u128)
                            .min(len_u128) as usize;
                        bins[start..end]
                            .iter()
                            .copied()
                            .filter(|v| v.is_finite())
                            .fold(f32::NEG_INFINITY, f32::max)
                    };
                    let db_clamped = if db.is_finite() { db } else { -96.0 };
                    let ratio = ((db_clamped + 96.0) / 96.0).clamp(0.04, 1.0);
                    let bar_h = ratio * h * 0.9;
                    let x = (idx as f32) * step;
                    let y = h - bar_h;
                    painter = painter.fill_color(active).fill_rect(x, y, bar_w, bar_h);
                }
            }
        }

        let cursor_w = 1.5_f32.min(w);
        let cursor_x = (progress_clamped * w).clamp(0.0, (w - cursor_w).max(0.0));
        painter = painter
            .fill_color(active)
            .fill_rect(cursor_x, 0.0_f32, cursor_w, h);
        painter.finish()
    })
    .w(move || px(finite_dimension(width.get(), DEFAULT_CANVAS_WIDTH)))
    .h(move || px(finite_dimension(height.get(), DEFAULT_CANVAS_HEIGHT)))
}
