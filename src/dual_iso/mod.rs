pub mod calibrate;
pub mod chroma;
pub mod detect;
pub mod fuse;
pub mod interpolate;

pub use calibrate::{calibrate_dual_iso, DualIsoCalibration};
pub use chroma::{smooth_chroma_rgb, ChromaSmoothMode};
pub use detect::{detect_dual_iso, DualIsoDetection};
pub use fuse::{fuse_dual_iso_bayer, DualIsoFuseConfig};
pub use interpolate::{build_interpolated_fields, InterpolationMethod};

use serde::{Deserialize, Serialize};

use crate::error::{MeissaError, Result};
use crate::image::BayerFrame;

/// Configuration for the Magic Lantern Dual ISO Bayer reconstruction stage.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DualIsoConfig {
    pub interpolation: InterpolationMethod,
    pub chroma_smooth: ChromaSmoothMode,
    pub fuse: DualIsoFuseConfig,
    /// Proceed even if automatic detector confidence falls below threshold.
    pub force: bool,
    /// Optional explicit bright-row phase override (`0..=3`).
    pub phase_override: Option<u8>,
    /// Optional explicit EV gap override (e.g. `3.0` for ISO 100/800).
    pub ev_override: Option<f32>,
}

impl Default for DualIsoConfig {
    fn default() -> Self {
        Self {
            interpolation: InterpolationMethod::EdgeDirected,
            chroma_smooth: ChromaSmoothMode::Off,
            fuse: DualIsoFuseConfig::default(),
            force: false,
            phase_override: None,
            ev_override: None,
        }
    }
}

/// Output of Dual ISO reconstruction in normalized Low-ISO Bayer linear space.
#[derive(Debug, Clone)]
pub struct DualIsoBayerOutput {
    pub data: Vec<f32>,
    pub detection: DualIsoDetection,
    pub calibration: DualIsoCalibration,
}

/// Runs detection, per-ISO calibration, missing-row interpolation, and 3-zone HDR fusion.
pub fn reconstruct_dual_iso_bayer(
    frame: &BayerFrame,
    cfg: &DualIsoConfig,
) -> Result<DualIsoBayerOutput> {
    let detection = detect_dual_iso(frame);
    if !detection.is_dual_iso && !cfg.force && cfg.phase_override.is_none() {
        return Err(MeissaError::DualIsoNotDetected {
            confidence: detection.confidence,
            estimated_ev: detection.estimated_ev,
        });
    }

    let phase = cfg.phase_override.unwrap_or(detection.phase) & 3;
    let calibration = calibrate_dual_iso(frame, phase, cfg.ev_override)?;
    let (high_field, low_field, is_bright_row) =
        build_interpolated_fields(frame, &calibration, cfg.interpolation);
    let data = fuse_dual_iso_bayer(frame, &calibration, &high_field, &low_field, &is_bright_row, &cfg.fuse);

    Ok(DualIsoBayerOutput {
        data,
        detection,
        calibration,
    })
}
