use std::path::PathBuf;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::image::LinearRgbImage;
use crate::lensfun::model::{
    compute_auto_scale, eval_distortion_scale, eval_tca_scales, eval_vignetting_gain,
    ResolvedLensCorrection,
};

/// Sub-pixel resampling kernel for combined Distortion + TCA warping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ResampleKernel {
    #[default]
    Lanczos3,
    Bicubic,
}

/// Configuration for pure-Rust Lensfun optical lens correction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LensfunConfig {
    pub enabled: bool,
    /// Path to a Lensfun XML file or directory (`None` auto-discovers system Lensfun paths).
    pub db_path: Option<PathBuf>,
    pub correct_vignetting: bool,
    pub correct_distortion: bool,
    pub correct_tca: bool,
    pub auto_scale: bool,
    pub vignetting_strength: f32,
    pub distortion_strength: f32,
    pub kernel: ResampleKernel,
    pub lens_model_override: Option<String>,
    pub focal_length_override: Option<f32>,
    pub aperture_override: Option<f32>,
    pub crop_factor_override: Option<f32>,
}

impl Default for LensfunConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            db_path: None,
            correct_vignetting: true,
            correct_distortion: true,
            correct_tca: true,
            auto_scale: true,
            vignetting_strength: 1.0,
            distortion_strength: 1.0,
            kernel: ResampleKernel::Lanczos3,
            lens_model_override: None,
            focal_length_override: None,
            aperture_override: None,
            crop_factor_override: None,
        }
    }
}

/// Diagnostic summary of applied Lensfun optical corrections.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LensfunReport {
    pub matched_camera: Option<String>,
    pub matched_lens: String,
    pub focal_mm: f64,
    pub aperture: f64,
    pub crop_scale: f64,
    pub vignetting_applied: bool,
    pub distortion_applied: bool,
    pub tca_applied: bool,
    pub auto_scale_factor: f64,
}

/// Applies Lensfun corrections in physically correct linear order:
/// 1. Radial **vignetting** (`pa` model, half-diagonal radius) in-place on distorted coordinates.
/// 2. Single-pass resampling combining **distortion** and **TCA** (Hugin half-short-side radius).
pub fn apply_lens_correction(
    img: &mut LinearRgbImage,
    resolved: &ResolvedLensCorrection,
    cfg: &LensfunConfig,
) -> LensfunReport {
    let w = img.width;
    let h = img.height;
    let cx = (w as f64 - 1.0) * 0.5;
    let cy = (h as f64 - 1.0) * 0.5;

    let mut vignetting_applied = false;
    let vig_strength = cfg.vignetting_strength.clamp(0.0, 2.0) as f64;
    if cfg.correct_vignetting && vig_strength > 0.0 {
        if let Some(k) = resolved.vignetting {
            let diag_norm = (cx * cx + cy * cy).sqrt().max(1.0);
            img.data
                .par_chunks_mut(w * 3)
                .enumerate()
                .for_each(|(y, row)| {
                    let dy = y as f64 - cy;
                    for (x, p) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                        let dx = x as f64 - cx;
                        let r_v = ((dx * dx + dy * dy).sqrt() / diag_norm * resolved.crop_scale)
                            .min(1.0);
                        let raw_gain = eval_vignetting_gain(k, r_v);
                        let gain = (1.0 + (raw_gain - 1.0) * vig_strength).max(0.0) as f32;
                        p[0] *= gain;
                        p[1] *= gain;
                        p[2] *= gain;
                    }
                });
            vignetting_applied = true;
        }
    }

    let dist_strength = cfg.distortion_strength.clamp(0.0, 2.0) as f64;
    let active_dist = if cfg.correct_distortion && dist_strength > 0.0 {
        resolved.distortion
    } else {
        None
    };
    let active_tca = if cfg.correct_tca { resolved.tca } else { None };

    let mut auto_scale_factor = 1.0_f64;
    if active_dist.is_some() || active_tca.is_some() {
        let hugin_norm = w.min(h) as f64 * 0.5;
        if let (true, Some(dist_model)) = (cfg.auto_scale, active_dist) {
            auto_scale_factor = compute_auto_scale(
                w,
                h,
                dist_model,
                resolved.crop_scale,
                dist_strength,
            );
        }

        let src = img.data.clone();
        let kernel = cfg.kernel;

        img.data
            .par_chunks_mut(w * 3)
            .enumerate()
            .for_each(|(y, out_row)| {
                let dy = y as f64 - cy;
                for (x, p) in out_row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    let dx = x as f64 - cx;
                    let scaled_dx = dx * auto_scale_factor;
                    let scaled_dy = dy * auto_scale_factor;

                    let (gx_off, gy_off) = if let Some(dist_model) = active_dist {
                        let r_u = (scaled_dx * scaled_dx + scaled_dy * scaled_dy).sqrt()
                            / hugin_norm
                            * resolved.crop_scale;
                        let m_raw = eval_distortion_scale(dist_model, r_u);
                        let m = 1.0 + (m_raw - 1.0) * dist_strength;
                        (scaled_dx * m, scaled_dy * m)
                    } else {
                        (scaled_dx, scaled_dy)
                    };

                    let (mr, mb) = if let Some(tca_model) = active_tca {
                        let r_g = (gx_off * gx_off + gy_off * gy_off).sqrt()
                            / hugin_norm
                            * resolved.crop_scale;
                        eval_tca_scales(tca_model, r_g)
                    } else {
                        (1.0, 1.0)
                    };

                    let g = sample_channel(&src, w, h, 1, cx + gx_off, cy + gy_off, kernel);
                    let r = sample_channel(&src, w, h, 0, cx + gx_off * mr, cy + gy_off * mr, kernel);
                    let b = sample_channel(&src, w, h, 2, cx + gx_off * mb, cy + gy_off * mb, kernel);

                    p[0] = r.max(0.0);
                    p[1] = g.max(0.0);
                    p[2] = b.max(0.0);
                }
            });
    }

    LensfunReport {
        matched_camera: resolved.camera_name.clone(),
        matched_lens: resolved.lens_name.clone(),
        focal_mm: resolved.focal_mm,
        aperture: resolved.aperture,
        crop_scale: resolved.crop_scale,
        vignetting_applied,
        distortion_applied: active_dist.is_some(),
        tca_applied: active_tca.is_some(),
        auto_scale_factor,
    }
}

#[inline]
fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-8 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    }
}

#[inline]
fn lanczos3_weight(x: f64) -> f64 {
    let ax = x.abs();
    if ax >= 3.0 {
        0.0
    } else {
        sinc(ax) * sinc(ax / 3.0)
    }
}

#[inline]
fn catmull_rom_weight(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1.0 {
        1.5 * ax * ax * ax - 2.5 * ax * ax + 1.0
    } else if ax < 2.0 {
        -0.5 * ax * ax * ax + 2.5 * ax * ax - 4.0 * ax + 2.0
    } else {
        0.0
    }
}

#[inline]
fn sample_channel(
    src: &[f32],
    w: usize,
    h: usize,
    ch: usize,
    sx: f64,
    sy: f64,
    kernel: ResampleKernel,
) -> f32 {
    if sx < 0.0 || sy < 0.0 || sx > (w as f64 - 1.0) || sy > (h as f64 - 1.0) {
        let cx = sx.round().clamp(0.0, (w - 1) as f64) as usize;
        let cy = sy.round().clamp(0.0, (h - 1) as f64) as usize;
        return src[(cy * w + cx) * 3 + ch];
    }

    let ix = sx.floor() as isize;
    let iy = sy.floor() as isize;
    let fx = sx - ix as f64;
    let fy = sy - iy as f64;

    let max_x = (w as isize) - 1;
    let max_y = (h as isize) - 1;

    match kernel {
        ResampleKernel::Lanczos3 => {
            let mut wx = [0.0_f64; 6];
            let mut wy = [0.0_f64; 6];
            let mut sum_wx = 0.0_f64;
            let mut sum_wy = 0.0_f64;
            for k in 0..6 {
                let d = (k as f64 - 2.0) - fx;
                wx[k] = lanczos3_weight(d);
                sum_wx += wx[k];
                let dy = (k as f64 - 2.0) - fy;
                wy[k] = lanczos3_weight(dy);
                sum_wy += wy[k];
            }
            if sum_wx.abs() < 1e-8 || sum_wy.abs() < 1e-8 {
                let cx = sx.round().clamp(0.0, max_x as f64) as usize;
                let cy = sy.round().clamp(0.0, max_y as f64) as usize;
                return src[(cy * w + cx) * 3 + ch];
            }

            let mut acc = 0.0_f64;
            let mut local_min = f32::INFINITY;
            let mut local_max = f32::NEG_INFINITY;
            for (ky, &w_y) in wy.iter().enumerate() {
                let py = (iy + ky as isize - 2).clamp(0, max_y) as usize;
                let mut row_acc = 0.0_f64;
                for (kx, &w_x) in wx.iter().enumerate() {
                    let px = (ix + kx as isize - 2).clamp(0, max_x) as usize;
                    let v = src[(py * w + px) * 3 + ch];
                    row_acc += w_x * v as f64;
                    if (ky == 2 || ky == 3) && (kx == 2 || kx == 3) {
                        if v < local_min {
                            local_min = v;
                        }
                        if v > local_max {
                            local_max = v;
                        }
                    }
                }
                acc += w_y * row_acc;
            }
            let val = (acc / (sum_wx * sum_wy)) as f32;
            // Guard against ringing overshoot beyond the 2x2 bilinear neighborhood.
            val.clamp(local_min, local_max)
        }
        ResampleKernel::Bicubic => {
            let mut wx = [0.0_f64; 4];
            let mut wy = [0.0_f64; 4];
            let mut sum_wx = 0.0_f64;
            let mut sum_wy = 0.0_f64;
            for k in 0..4 {
                wx[k] = catmull_rom_weight((k as f64 - 1.0) - fx);
                sum_wx += wx[k];
                wy[k] = catmull_rom_weight((k as f64 - 1.0) - fy);
                sum_wy += wy[k];
            }
            let mut acc = 0.0_f64;
            let mut local_min = f32::INFINITY;
            let mut local_max = f32::NEG_INFINITY;
            for (ky, &w_y) in wy.iter().enumerate() {
                let py = (iy + ky as isize - 1).clamp(0, max_y) as usize;
                let mut row_acc = 0.0_f64;
                for (kx, &w_x) in wx.iter().enumerate() {
                    let px = (ix + kx as isize - 1).clamp(0, max_x) as usize;
                    let v = src[(py * w + px) * 3 + ch];
                    row_acc += w_x * v as f64;
                    if (ky == 1 || ky == 2) && (kx == 1 || kx == 2) {
                        if v < local_min {
                            local_min = v;
                        }
                        if v > local_max {
                            local_max = v;
                        }
                    }
                }
                acc += w_y * row_acc;
            }
            (acc / (sum_wx * sum_wy)).clamp(local_min as f64, local_max as f64) as f32
        }
    }
}
