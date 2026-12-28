pub mod highlight;
pub mod malvar;
pub mod rcd;

use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::image::{BayerPattern, CameraMetadata, LinearRgbImage};

pub use highlight::reconstruct_highlights;
pub use malvar::demosaic_malvar_f32;
pub use rcd::demosaic_rcd_f32;

/// Classical Bayer demosaicing algorithm selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum DemosaicAlgorithm {
    /// Ratio Corrected Demosaicing (Luis Sanz Rodríguez) with checkerboard debias.
    #[default]
    Rcd,
    /// Malvar-He-Cutler (2004) 5x5 gradient-corrected linear demosaicing.
    Malvar,
}

/// Dispatches Bayer demosaicing using the configured [`DemosaicAlgorithm`].
pub fn demosaic_bayer_f32(
    algo: DemosaicAlgorithm,
    width: usize,
    height: usize,
    pattern: BayerPattern,
    bayer: &[f32],
    wb_coeffs: [f32; 3],
    metadata: CameraMetadata,
) -> Result<LinearRgbImage> {
    match algo {
        DemosaicAlgorithm::Rcd => demosaic_rcd_f32(width, height, pattern, bayer, wb_coeffs, metadata),
        DemosaicAlgorithm::Malvar => demosaic_malvar_f32(width, height, pattern, bayer, metadata),
    }
}

/// Reflects an out-of-bounds index while preserving Bayer parity when `len` is even.
#[inline]
pub(crate) fn reflect_parity(idx: isize, len: usize) -> usize {
    if idx >= 0 && (idx as usize) < len {
        return idx as usize;
    }
    if len <= 2 {
        return idx.clamp(0, (len as isize) - 1) as usize;
    }
    let mut cur = if idx < 0 {
        -idx
    } else {
        2 * (len as isize) - 2 - idx
    };
    let max = (len as isize) - 1;
    while cur < 0 || cur > max {
        if cur < 0 {
            cur = -cur;
        } else {
            cur = 2 * max - cur;
        }
    }
    cur as usize
}
