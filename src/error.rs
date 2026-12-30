//! Error types and stable error codes for `libaudio`.

use std::fmt;

/// Stable error code for capability or access denials.
pub const ERR_ACCESS_DENIED: &str = "ERR_ACCESS_DENIED";
/// Stable error code when an optional feature or backend is unavailable on this platform.
pub const ERR_FEATURE_UNAVAILABLE_ON_PLATFORM: &str = "ERR_FEATURE_UNAVAILABLE_ON_PLATFORM";

/// Errors returned by `libaudio` operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioError {
    /// Audio or filesystem capability was denied.
    AccessDenied {
        /// Human-readable denial reason.
        message: String,
        /// Capability category (`"audio"` or `"fs"`).
        permission: &'static str,
        /// Target resource path or identifier.
        resource: String,
    },
    /// Optional OS audio device feature is disabled or unsupported on this platform.
    FeatureUnavailable(String),
    /// Input parameters are invalid or out of range.
    InvalidInput(String),
    /// Requested file or track identifier was not found.
    NotFound(String),
    /// Decoding, resampling, or device I/O failed.
    Processing(String),
}

impl AudioError {
    /// Returns the stable machine-readable error code for this error.
    pub fn code(&self) -> &'static str {
        match self {
            Self::AccessDenied { .. } => ERR_ACCESS_DENIED,
            Self::FeatureUnavailable(_) => ERR_FEATURE_UNAVAILABLE_ON_PLATFORM,
            Self::InvalidInput(_) => "EINVAL",
            Self::NotFound(_) => "ENOENT",
            Self::Processing(_) => "EIO",
        }
    }
}

impl fmt::Display for AudioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AccessDenied { message, .. }
            | Self::FeatureUnavailable(message)
            | Self::InvalidInput(message)
            | Self::NotFound(message)
            | Self::Processing(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for AudioError {}

#[cfg(feature = "nsh")]
impl From<AudioError> for nsh_core::element::JsError {
    fn from(err: AudioError) -> Self {
        use nsh_core::element::{JsError, codes};

        match err {
            AudioError::AccessDenied {
                message,
                permission,
                resource,
            } => JsError::access_denied(message, permission, resource),
            AudioError::FeatureUnavailable(msg) => JsError::Error(msg).with_code(codes::UNAVAILABLE),
            AudioError::InvalidInput(msg) => JsError::Range(msg).with_code("EINVAL"),
            AudioError::NotFound(msg) => JsError::Error(msg).with_code("ENOENT"),
            AudioError::Processing(msg) => JsError::Error(msg).with_code("EIO"),
        }
    }
}
