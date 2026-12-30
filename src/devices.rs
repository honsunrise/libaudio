use crate::error::AudioError;
use crate::types::AudioDeviceInfo;

/// Returns `true` when compiled with the `device` feature (`cpal` host audio I/O).
pub fn devices_available() -> bool {
    cfg!(feature = "device")
}

#[cfg(feature = "device")]
fn open_default_host() -> Result<cpal::Host, AudioError> {
    #[cfg(any(
        target_os = "linux",
        target_os = "dragonfly",
        target_os = "freebsd",
        target_os = "netbsd"
    ))]
    let res = {
        // When a downstream build unifies `cpal/pipewire` (or `cpal/pulseaudio`), prefer that
        // host if available and fall back to ALSA if the daemon is unreachable.
        let mut preferred = None;
        for host_id in cpal::available_hosts() {
            if matches!(host_id.name(), "PipeWire" | "PulseAudio")
                && let Ok(host) = cpal::host_from_id(host_id)
            {
                preferred = Some(host);
                break;
            }
        }
        match preferred {
            Some(host) => Ok(host),
            None => cpal::host_from_id(cpal::HostId::Alsa),
        }
    };

    #[cfg(target_vendor = "apple")]
    let res = cpal::host_from_id(cpal::HostId::CoreAudio);

    #[cfg(windows)]
    let res = cpal::host_from_id(cpal::HostId::Wasapi);

    #[cfg(target_os = "android")]
    let res = cpal::host_from_id(cpal::HostId::AAudio);

    #[cfg(not(any(
        target_os = "linux",
        target_os = "dragonfly",
        target_os = "freebsd",
        target_os = "netbsd",
        target_vendor = "apple",
        windows,
        target_os = "android",
    )))]
    let res: Result<cpal::Host, cpal::Error> = Ok(cpal::default_host());

    res.map_err(|err| AudioError::Processing(format!("failed to initialize audio host: {err}")))
}

#[cfg(feature = "device")]
fn append_missing_defaults(
    out: &mut Vec<AudioDeviceInfo>,
    default_in_dev: Option<cpal::Device>,
    default_out_dev: Option<cpal::Device>,
) -> Result<(), AudioError> {
    use cpal::traits::DeviceTrait;

    let enumerated_len = out.len();
    for (device, is_in_role, is_out_role) in [(default_in_dev, true, false), (default_out_dev, false, true)] {
        let Some(device) = device else {
            continue;
        };
        let device_id = device
            .id()
            .map_err(|err| AudioError::Processing(format!("failed to query audio device id: {err}")))?;
        let id = device_id.to_string();
        if let Some(existing) = out[..enumerated_len].iter_mut().find(|d| d.id == id) {
            if (is_in_role && existing.is_input) || (is_out_role && existing.is_output) {
                existing.is_default = true;
            }
            continue;
        }
        // Only probe stream configs when the default device was absent from `host.devices()`
        // and static metadata reported Unknown direction (for example ALSA's virtual `default` PCM).
        let supports_in = is_in_role && (device.supports_input() || device.default_input_config().is_ok());
        let supports_out =
            is_out_role && (device.supports_output() || device.default_output_config().is_ok());
        if !supports_in && !supports_out {
            continue;
        }
        if let Some(existing) = out[enumerated_len..].iter_mut().find(|d| d.id == id) {
            existing.is_input |= supports_in;
            existing.is_output |= supports_out;
            existing.is_default = true;
        } else {
            let name = device
                .description()
                .map(|desc| desc.name().to_owned())
                .unwrap_or_else(|_| id.clone());
            out.push(AudioDeviceInfo {
                id,
                name,
                is_input: supports_in,
                is_output: supports_out,
                is_default: true,
            });
        }
    }
    Ok(())
}

/// Enumerates host audio input/output devices when the `device` feature is enabled.
///
/// On Android, the host application must initialize `ndk_context` (for example via
/// `ndk_context::initialize_android_context` inside the Activity host) before calling this
/// function.
#[cfg(feature = "device")]
pub fn list_devices() -> Result<Vec<AudioDeviceInfo>, AudioError> {
    use cpal::traits::{DeviceTrait, HostTrait};

    let host = open_default_host()?;
    let default_in_dev = host.default_input_device();
    let default_out_dev = host.default_output_device();
    let default_in = default_in_dev.as_ref().and_then(|d| d.id().ok());
    let default_out = default_out_dev.as_ref().and_then(|d| d.id().ok());

    let devices = host
        .devices()
        .map_err(|err| AudioError::Processing(format!("failed to enumerate audio devices: {err}")))?;

    let mut out = Vec::new();
    for device in devices {
        let device_id = device
            .id()
            .map_err(|err| AudioError::Processing(format!("failed to query audio device id: {err}")))?;
        let id = device_id.to_string();
        let name = device
            .description()
            .map(|desc| desc.name().to_owned())
            .unwrap_or_else(|_| id.clone());
        let is_input = device.supports_input();
        let is_output = device.supports_output();
        let is_default = (is_input && default_in.as_ref() == Some(&device_id))
            || (is_output && default_out.as_ref() == Some(&device_id));
        out.push(AudioDeviceInfo {
            id,
            name,
            is_input,
            is_output,
            is_default,
        });
    }

    append_missing_defaults(&mut out, default_in_dev, default_out_dev)?;

    Ok(out)
}

/// Returns `ERR_FEATURE_UNAVAILABLE_ON_PLATFORM` when the `device` feature is disabled.
#[cfg(not(feature = "device"))]
pub fn list_devices() -> Result<Vec<AudioDeviceInfo>, AudioError> {
    Err(AudioError::FeatureUnavailable(
        "audio device enumeration requires the `device` Cargo feature".to_owned(),
    ))
}
