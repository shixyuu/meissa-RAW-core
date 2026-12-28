use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::dual_iso::calibrate::DualIsoCalibration;
use crate::image::BayerFrame;

/// Configuration for 3-zone Dual ISO HDR fusion.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DualIsoFuseConfig {
    /// Start of highlight blend transition as a fraction of High-ISO clip ceiling.
    pub highlight_start: f32,
    /// End of highlight blend transition as a fraction of High-ISO clip ceiling.
    pub highlight_end: f32,
    /// When true, recover native Low-ISO vertical detail on Dark rows in clean midtones.
    pub fullres_midtone_recovery: bool,
}

impl Default for DualIsoFuseConfig {
    fn default() -> Self {
        Self {
            highlight_start: 0.65,
            highlight_end: 0.92,
            fullres_midtone_recovery: true,
        }
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge1 <= edge0 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Fuses normalized High-ISO and Low-ISO fields into a single HDR Bayer plane
/// in Low-ISO linear units (`1.0 = white_low - black_low`).
pub fn fuse_dual_iso_bayer(
    frame: &BayerFrame,
    cal: &DualIsoCalibration,
    high_field: &[f32],
    low_field: &[f32],
    is_bright_row: &[bool],
    cfg: &DualIsoFuseConfig,
) -> Vec<f32> {
    let w = frame.width;
    let h = frame.height;

    let mut clip_hi = [0.0_f32; 4];
    for pos in 0..4 {
        let range_lo = cal.white_low[pos] - cal.black_low[pos];
        clip_hi[pos] = ((cal.white_high[pos] - cal.black_high[pos]) / (range_lo * cal.gain[pos]))
            .max(1e-4);
    }

    // Local 3x3 max saturation fraction protects neighboring Bayer channels when one clips first.
    let mut sat_frac = vec![0.0_f32; w * h];
    sat_frac
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            let ry = (y & 1) << 1;
            let row = &high_field[y * w..(y + 1) * w];
            for x in 0..w {
                let pos = ry | (x & 1);
                out_row[x] = (row[x] / clip_hi[pos]).clamp(0.0, 1.5);
            }
        });

    let mut high_clip_map = vec![0.0_f32; w * h];
    high_clip_map
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            for (x, dst) in out_row.iter_mut().enumerate() {
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                let mut m = 0.0_f32;
                for ny in y0..=y1 {
                    let srow = &sat_frac[ny * w..(ny + 1) * w];
                    for &v in &srow[x0..=x1] {
                        if v > m {
                            m = v;
                        }
                    }
                }
                *dst = m;
            }
        });

    let sigma = cal.shadow_sigma_low.max(1e-5);
    let mut fused = vec![0.0_f32; w * h];

    fused
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            let ry = (y & 1) << 1;
            let hi_row = &high_field[y * w..(y + 1) * w];
            let lo_row = &low_field[y * w..(y + 1) * w];
            let clip_row = &high_clip_map[y * w..(y + 1) * w];
            let native_high = is_bright_row[y];

            for x in 0..w {
                let pos = ry | (x & 1);
                let h_val = hi_row[x];
                let l_val = lo_row[x];
                let c_hi = clip_hi[pos];

                let t0 = cfg.highlight_start * c_hi;
                let t1 = cfg.highlight_end * c_hi;
                let level = h_val.max(l_val).max(clip_row[x] * c_hi);
                let alpha = smoothstep(t0, t1, level);

                out_row[x] = if native_high {
                    (1.0 - alpha) * h_val + alpha * l_val
                } else if cfg.fullres_midtone_recovery {
                    let sig = l_val.max(h_val);
                    let snr_w = smoothstep(4.0 * sigma, 16.0 * sigma, sig);
                    let alias_diff = (l_val - h_val).abs();
                    let alias_thresh = 4.0 * sigma + 0.02 * l_val.max(0.0);
                    let alias_w = smoothstep(alias_thresh, 2.0 * alias_thresh, alias_diff)
                        * smoothstep(2.0 * sigma, 6.0 * sigma, sig);
                    let w_low = alpha.max(snr_w).max(alias_w);
                    (1.0 - w_low) * h_val + w_low * l_val
                } else {
                    (1.0 - alpha) * h_val + alpha * l_val
                };
            }
        });

    fused
}
