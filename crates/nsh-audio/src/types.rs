//! Shared audio data types and Native Shell capability authorization helpers.

pub use libaudio::types::{AudioDeviceInfo, AudioInfo, SpectrumFrame, WaveformPeaks};

/// Enforces `capabilities.audio` on the active NSH [`nsh_core::element::System`].
#[cfg(feature = "nsh")]
pub fn authorize_audio(sys: &nsh_core::element::System) -> Result<(), nsh_core::element::JsError> {
    if sys.access.allows_audio() {
        return Ok(());
    }
    Err(nsh_core::element::JsError::access_denied(
        "audio access is not granted by capabilities.audio",
        "audio",
        "",
    ))
}
