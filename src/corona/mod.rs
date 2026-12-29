pub mod calibrate;
pub mod chroma;
pub mod detect;
pub mod fuse;
pub mod interpolate;

pub use calibrate::{calibrate_corona, CoronaCalibration};
pub use chroma::{smooth_chroma_rgb, ChromaSmoothMode};
pub use detect::{detect_corona, CoronaDetection};
pub use fuse::{fuse_corona_bayer, CoronaFuseConfig};
pub use interpolate::{build_interpolated_fields, InterpolationMethod};

use serde::{Deserialize, Serialize};

use crate::error::{MeissaError, Result};
use crate::image::BayerFrame;

/// Configuration for the Magic Lantern Corona Bayer reconstruction stage.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CoronaConfig {
    pub interpolation: InterpolationMethod,
    pub chroma_smooth: ChromaSmoothMode,
    pub fuse: CoronaFuseConfig,
    /// Proceed even if automatic detector confidence falls below threshold.
    pub force: bool,
    /// Optional explicit bright-row phase override (`0..=3`).
    pub phase_override: Option<u8>,
    /// Optional explicit EV gap override (e.g. `3.0` for ISO 100/800).
    pub ev_override: Option<f32>,
}

impl Default for CoronaConfig {
    fn default() -> Self {
        Self {
            interpolation: InterpolationMethod::EdgeDirected,
            chroma_smooth: ChromaSmoothMode::Off,
            fuse: CoronaFuseConfig::default(),
            force: false,
            phase_override: None,
            ev_override: None,
        }
    }
}

/// Output of Corona reconstruction in normalized Low-ISO Bayer linear space.
#[derive(Debug, Clone)]
pub struct CoronaBayerOutput {
    pub data: Vec<f32>,
    pub detection: CoronaDetection,
    pub calibration: CoronaCalibration,
}

/// Runs detection, per-ISO calibration, missing-row interpolation, and 3-zone HDR fusion.
pub fn reconstruct_corona_bayer(
    frame: &BayerFrame,
    cfg: &CoronaConfig,
) -> Result<CoronaBayerOutput> {
    let detection = detect_corona(frame);
    if !detection.is_corona && !cfg.force && cfg.phase_override.is_none() {
        return Err(MeissaError::CoronaNotDetected {
            confidence: detection.confidence,
            estimated_ev: detection.estimated_ev,
        });
    }

    let phase = cfg.phase_override.unwrap_or(detection.phase) & 3;
    let calibration = calibrate_corona(frame, phase, cfg.ev_override)?;
    let (high_field, low_field, is_bright_row) =
        build_interpolated_fields(frame, &calibration, cfg.interpolation);
    let data = fuse_corona_bayer(frame, &calibration, &high_field, &low_field, &is_bright_row, &cfg.fuse);

    Ok(CoronaBayerOutput {
        data,
        detection,
        calibration,
    })
}
