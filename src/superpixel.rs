use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{MeissaError, Result};
use crate::image::{BayerFrame, BayerPattern, CameraMetadata, LinearRgbImage};

/// Sub-pixel phase alignment mode for 2x2 Bayer Super Pixel collapse.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SuperPixelAlignment {
    /// Direct 2x2 collapse: `[R, (G1 + G2) / 2, B]`.
    Exact,
    /// Bilinear 9/16-3/16-3/16-1/16 phase alignment shifting R and B to the G centroid.
    #[default]
    CentroidAligned,
    /// Luminance-guided color-difference centroid alignment: interpolates white-balanced
    /// `(wb*R - G_local, wb*B - G_local)` with `(9, 3, 3, 1)/16` weights and adds back
    /// the cell's measured green centroid `(G1 + G2) / 2`.
    LumaGuided,
}

/// Configuration for Bayer Super Pixel processing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SuperPixelConfig {
    pub alignment: SuperPixelAlignment,
    /// Match G2 (Gb) sensitivity to G1 (Gr) using the robust median midtone ratio.
    pub green_balance: bool,
    /// Replace isolated single-pixel hot spikes using same-color 4-neighbors.
    pub hot_pixel_filter: bool,
    /// Gaussian sigma (in output pixels) for optional opponent-chroma lowpass applied
    /// after collapse. Defaults to `0.0` (disabled) so each output pixel is a strict,
    /// zero-blur readout from its own 2x2 Bayer cell (Foveon X3-style: no cross-pixel
    /// interpolation or color bleeding). Set `> 0.0` only if you want to trade chroma
    /// sharpness to suppress half-rate R/B aliasing.
    #[serde(default = "default_chroma_lowpass")]
    pub chroma_lowpass: f32,
}

fn default_chroma_lowpass() -> f32 {
    0.0
}

impl Default for SuperPixelConfig {
    fn default() -> Self {
        Self {
            alignment: SuperPixelAlignment::CentroidAligned,
            green_balance: false,
            hot_pixel_filter: false,
            chroma_lowpass: default_chroma_lowpass(),
        }
    }
}

/// Converts an unscaled [`BayerFrame`] into a half-resolution [`LinearRgbImage`] via Super Pixel.
pub fn superpixel_bayer(frame: &BayerFrame, cfg: &SuperPixelConfig) -> Result<LinearRgbImage> {
    if frame.width < 2 || frame.height < 2 || !frame.width.is_multiple_of(2) || !frame.height.is_multiple_of(2) {
        return Err(MeissaError::InvalidDimensions {
            width: frame.width,
            height: frame.height,
            reason: "Super Pixel requires even dimensions >= 2x2".to_string(),
        });
    }

    let mut inv_range = [0.0_f32; 4];
    for pos in 0..4 {
        let range = frame.white_level[pos] - frame.black_level[pos];
        if !range.is_finite() || range <= 0.0 {
            return Err(MeissaError::CalibrationFailed(format!(
                "invalid black/white range at Bayer position {pos}: black={}, white={}",
                frame.black_level[pos], frame.white_level[pos]
            )));
        }
        inv_range[pos] = 1.0 / range;
    }

    let width = frame.width;
    let mut normalized = vec![0.0_f32; frame.data.len()];
    normalized
        .par_chunks_mut(width)
        .enumerate()
        .for_each(|(y, out_row)| {
            let src_row = &frame.data[y * width..(y + 1) * width];
            let ry = (y & 1) << 1;
            for (x, dst) in out_row.iter_mut().enumerate() {
                let pos = ry | (x & 1);
                *dst = (src_row[x] - frame.black_level[pos]) * inv_range[pos];
            }
        });

    superpixel_normalized_bayer(
        frame.width,
        frame.height,
        frame.pattern,
        &normalized,
        frame.metadata.clone(),
        cfg,
    )
}

/// Converts a normalized Bayer plane (nominal range `0.0..=1.0`, small negatives allowed)
/// into a half-resolution `(H/2, W/2)` [`LinearRgbImage`] via Super Pixel.
pub fn superpixel_normalized_bayer(
    width: usize,
    height: usize,
    pattern: BayerPattern,
    data: &[f32],
    metadata: CameraMetadata,
    cfg: &SuperPixelConfig,
) -> Result<LinearRgbImage> {
    if width < 2 || height < 2 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(MeissaError::InvalidDimensions {
            width,
            height,
            reason: "Super Pixel requires even dimensions >= 2x2".to_string(),
        });
    }
    if data.len() != width * height {
        return Err(MeissaError::InvalidDimensions {
            width,
            height,
            reason: format!("buffer length {} does not match {}x{}", data.len(), width, height),
        });
    }

    let owned_filtered: Option<Vec<f32>> = if cfg.hot_pixel_filter {
        Some(filter_hot_pixels(width, height, data))
    } else {
        None
    };
    let src = owned_filtered.as_deref().unwrap_or(data);

    let [r_off, g1_off, g2_off, b_off] = pattern.rggb_offsets();
    let g2_scale = if cfg.green_balance {
        estimate_green_balance(width, height, src, g1_off, g2_off)
    } else {
        1.0
    };

    let out_w = width / 2;
    let out_h = height / 2;
    let mut out = vec![0.0_f32; out_w * out_h * 3];

    out.par_chunks_mut(out_w * 3)
        .enumerate()
        .for_each(|(by, out_row)| {
            let y0 = by * 2;
            for bx in 0..out_w {
                let x0 = bx * 2;
                let g1 = src[(y0 + g1_off.0) * width + (x0 + g1_off.1)];
                let g2 = src[(y0 + g2_off.0) * width + (x0 + g2_off.1)] * g2_scale;
                let g = 0.5 * (g1 + g2);

                let (r, b) = match cfg.alignment {
                    SuperPixelAlignment::Exact => {
                        let r = src[(y0 + r_off.0) * width + (x0 + r_off.1)];
                        let b = src[(y0 + b_off.0) * width + (x0 + b_off.1)];
                        (r, b)
                    }
                    SuperPixelAlignment::CentroidAligned => {
                        let r = sample_centroid_aligned(src, width, height, y0, x0, r_off);
                        let b = sample_centroid_aligned(src, width, height, y0, x0, b_off);
                        (r, b)
                    }
                    SuperPixelAlignment::LumaGuided => {
                        let wb_r = if metadata.wb_coeffs[0].is_finite() && metadata.wb_coeffs[0] > 1e-4 {
                            metadata.wb_coeffs[0]
                        } else {
                            1.0
                        };
                        let wb_b = if metadata.wb_coeffs[2].is_finite() && metadata.wb_coeffs[2] > 1e-4 {
                            metadata.wb_coeffs[2]
                        } else {
                            1.0
                        };
                        let r = sample_luma_guided_aligned(
                            src, width, height, y0, x0, r_off, g2_off.0, g2_scale, g, wb_r,
                        );
                        let b = sample_luma_guided_aligned(
                            src, width, height, y0, x0, b_off, g2_off.0, g2_scale, g, wb_b,
                        );
                        (r, b)
                    }
                };

                let o = bx * 3;
                out_row[o] = r;
                out_row[o + 1] = g;
                out_row[o + 2] = b;
            }
        });

    if cfg.chroma_lowpass > 0.0 {
        apply_chroma_lowpass(&mut out, out_w, out_h, cfg.chroma_lowpass, metadata.wb_coeffs);
    }

    Ok(LinearRgbImage {
        width: out_w,
        height: out_h,
        data: out,
        metadata,
    })
}

/// Shifts a single Bayer sub-pixel at `(y0 + off.0, x0 + off.1)` to the 2x2 cell centroid
/// `(y0 + 0.5, x0 + 0.5)` using exact `(9/16, 3/16, 3/16, 1/16)` bilinear interpolation
/// across same-color neighbors spaced by 2 pixels.
#[inline]
fn sample_centroid_aligned(
    src: &[f32],
    width: usize,
    height: usize,
    y0: usize,
    x0: usize,
    off: (usize, usize),
) -> f32 {
    let y = y0 + off.0;
    let x = x0 + off.1;

    let ny = if off.0 == 0 {
        if y + 2 < height { y + 2 } else { y }
    } else if y >= 2 {
        y - 2
    } else {
        y
    };

    let nx = if off.1 == 0 {
        if x + 2 < width { x + 2 } else { x }
    } else if x >= 2 {
        x - 2
    } else {
        x
    };

    let p00 = src[y * width + x];
    let p01 = src[y * width + nx];
    let p10 = src[ny * width + x];
    let p11 = src[ny * width + nx];

    (9.0 * p00 + 3.0 * p01 + 3.0 * p10 + p11) * (1.0 / 16.0)
}

/// Shifts a single Bayer R/B sub-pixel to the 2x2 cell centroid `(y0 + 0.5, x0 + 0.5)`
/// in the white-balanced color-difference domain `(wb_c * C - G_local)` using
/// `(9/16, 3/16, 3/16, 1/16)` bilinear weights, then adds back the cell's measured
/// green centroid `g_center`. On neutral sharp edges `wb_c * C - G_local == 0`, so
/// luminance sharpness comes purely from `g_center` without phase color fringing.
#[allow(clippy::too_many_arguments)]
#[inline]
fn sample_luma_guided_aligned(
    src: &[f32],
    width: usize,
    height: usize,
    y0: usize,
    x0: usize,
    off: (usize, usize),
    g2_row: usize,
    g2_scale: f32,
    g_center: f32,
    wb_c: f32,
) -> f32 {
    let y = y0 + off.0;
    let x = x0 + off.1;

    let ny = if off.0 == 0 {
        if y + 2 < height { y + 2 } else { y }
    } else if y >= 2 {
        y - 2
    } else {
        y
    };

    let nx = if off.1 == 0 {
        if x + 2 < width { x + 2 } else { x }
    } else if x >= 2 {
        x - 2
    } else {
        x
    };

    let g_diff = |sy: usize, sx: usize| -> f32 {
        let up = if sy > 0 { sy - 1 } else { sy + 1 };
        let dn = if sy + 1 < height { sy + 1 } else { sy - 1 };
        let lt = if sx > 0 { sx - 1 } else { sx + 1 };
        let rt = if sx + 1 < width { sx + 1 } else { sx - 1 };

        let v_scale = if (up & 1) == g2_row { g2_scale } else { 1.0 };
        let h_scale = if (sy & 1) == g2_row { g2_scale } else { 1.0 };

        let g_up = src[up * width + sx] * v_scale;
        let g_dn = src[dn * width + sx] * v_scale;
        let g_lt = src[sy * width + lt] * h_scale;
        let g_rt = src[sy * width + rt] * h_scale;

        let dh = g_lt - g_rt;
        let dv = g_up - g_dn;
        let eps = 1e-4_f32;
        let wh = 1.0 / (eps + dh * dh);
        let wv = 1.0 / (eps + dv * dv);
        let g_local = 0.5 * (wh * (g_lt + g_rt) + wv * (g_up + g_dn)) / (wh + wv);

        src[sy * width + sx] * wb_c - g_local
    };

    let d00 = g_diff(y, x);
    let d01 = g_diff(y, nx);
    let d10 = g_diff(ny, x);
    let d11 = g_diff(ny, nx);

    let dc = (9.0 * d00 + 3.0 * d01 + 3.0 * d10 + d11) * (1.0 / 16.0);
    (g_center + dc) / wb_c
}

/// Separable Gaussian lowpass on white-balanced opponent chroma
/// (`R*wb_r - G`, `B*wb_b - G`); G is untouched, so luma detail from the
/// measured green average is preserved exactly. WB normalization matters:
/// in raw camera space a neutral has `R-G ~= -0.6*G`, and blurring that
/// would leak luma into chroma and tint edges green.
fn apply_chroma_lowpass(data: &mut [f32], width: usize, height: usize, sigma: f32, wb: [f32; 3]) {
    let wb_r = if wb[0].is_finite() && wb[0] > 1e-4 { wb[0] } else { 1.0 };
    let wb_b = if wb[2].is_finite() && wb[2] > 1e-4 { wb[2] } else { 1.0 };
    let sigma = sigma.clamp(0.05, 4.0);
    if width < 3 || height < 3 {
        return;
    }
    let radius = ((3.0 * sigma).ceil() as isize).max(1);
    let mut kernel = Vec::with_capacity((2 * radius + 1) as usize);
    let mut sum = 0.0_f32;
    for i in -radius..=radius {
        let w = (-0.5 * (i as f32 / sigma).powi(2)).exp();
        kernel.push(w);
        sum += w;
    }
    for w in &mut kernel {
        *w /= sum;
    }

    let n = width * height;
    let mut c1 = vec![0.0_f32; n];
    let mut c2 = vec![0.0_f32; n];
    for (i, p) in data.as_chunks::<3>().0.iter().enumerate() {
        c1[i] = p[0] * wb_r - p[1];
        c2[i] = p[2] * wb_b - p[1];
    }

    let blur_pass = |src: &[f32], horizontal: bool| -> Vec<f32> {
        let mut dst = vec![0.0_f32; n];
        dst.par_chunks_mut(width)
            .enumerate()
            .for_each(|(y, out_row)| {
                for (x, dst_px) in out_row.iter_mut().enumerate() {
                    let mut acc = 0.0_f32;
                    for (ki, &kw) in kernel.iter().enumerate() {
                        let off = ki as isize - radius;
                        let (sx, sy) = if horizontal {
                            ((x as isize + off).clamp(0, (width - 1) as isize) as usize, y)
                        } else {
                            (x, (y as isize + off).clamp(0, (height - 1) as isize) as usize)
                        };
                        acc += kw * src[sy * width + sx];
                    }
                    *dst_px = acc;
                }
            });
        dst
    };

    let c1 = blur_pass(&blur_pass(&c1, true), false);
    let c2 = blur_pass(&blur_pass(&c2, true), false);

    data.par_chunks_mut(width * 3)
        .enumerate()
        .for_each(|(y, out_row)| {
            for x in 0..width {
                let i = y * width + x;
                let o = x * 3;
                let g = out_row[o + 1];
                out_row[o] = (g + c1[i]) / wb_r;
                out_row[o + 2] = (g + c2[i]) / wb_b;
            }
        });
}

fn filter_hot_pixels(width: usize, height: usize, src: &[f32]) -> Vec<f32> {
    let mut dst = vec![0.0_f32; src.len()];
    dst.par_chunks_mut(width)
        .enumerate()
        .for_each(|(y, out_row)| {
            let row = &src[y * width..(y + 1) * width];
            let has_up = y >= 2;
            let has_dn = y + 2 < height;
            for (x, out) in out_row.iter_mut().enumerate() {
                let v = row[x];
                let has_lt = x >= 2;
                let has_rt = x + 2 < width;
                if has_up && has_dn && has_lt && has_rt {
                    let n0 = src[(y - 2) * width + x];
                    let n1 = src[(y + 2) * width + x];
                    let n2 = row[x - 2];
                    let n3 = row[x + 2];
                    let max_n = n0.max(n1).max(n2).max(n3);
                    if v > max_n * 1.5 + 0.05 {
                        let mut arr = [n0, n1, n2, n3];
                        arr.sort_by(|a, b| a.total_cmp(b));
                        *out = 0.5 * (arr[1] + arr[2]);
                        continue;
                    }
                }
                *out = v;
            }
        });
    dst
}

fn estimate_green_balance(
    width: usize,
    height: usize,
    src: &[f32],
    g1_off: (usize, usize),
    g2_off: (usize, usize),
) -> f32 {
    let out_w = width / 2;
    let out_h = height / 2;
    let stride = ((out_w * out_h) / 32_768).max(1);
    let mut ratios = Vec::new();

    let mut idx = 0usize;
    for by in 0..out_h {
        let y0 = by * 2;
        for bx in 0..out_w {
            if idx.is_multiple_of(stride) {
                let x0 = bx * 2;
                let g1 = src[(y0 + g1_off.0) * width + (x0 + g1_off.1)];
                let g2 = src[(y0 + g2_off.0) * width + (x0 + g2_off.1)];
                if g1 > 0.05 && g1 < 0.85 && g2 > 0.05 && g2 < 0.85 {
                    ratios.push(g1 / g2);
                }
            }
            idx += 1;
        }
    }

    if ratios.len() < 16 {
        return 1.0;
    }
    let mid = ratios.len() / 2;
    let (_, &mut m, _) = ratios.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let med = if ratios.len() % 2 == 1 {
        m
    } else {
        let (_, &mut m_prev, _) = ratios[..mid].select_nth_unstable_by(mid - 1, |a, b| a.total_cmp(b));
        0.5 * (m + m_prev)
    };

    if med.is_finite() {
        med.clamp(0.85, 1.18)
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn make_frame(width: usize, height: usize, pattern: BayerPattern, data: Vec<f32>) -> BayerFrame {
        BayerFrame {
            width,
            height,
            pattern,
            data,
            black_level: [100.0; 4],
            white_level: [1100.0; 4],
            optical_black_by_phase: None,
            sensor_bps: 12,
            metadata: CameraMetadata::default(),
        }
    }

    #[test]
    fn exact_recovers_uniform_colors_all_patterns() {
        let target = [0.75_f32, 0.40_f32, 0.25_f32];
        for pat in [
            BayerPattern::Rggb,
            BayerPattern::Bggr,
            BayerPattern::Grbg,
            BayerPattern::Gbrg,
        ] {
            let (w, h) = (16, 16);
            let mut data = vec![0.0_f32; w * h];
            for y in 0..h {
                for x in 0..w {
                    let c = target[pat.color_at(y, x).rgb_index()];
                    data[y * w + x] = 100.0 + c * 1000.0;
                }
            }
            let frame = make_frame(w, h, pat, data);
            let rgb = superpixel_bayer(&frame, &SuperPixelConfig::default()).unwrap();
            assert_eq!(rgb.width, w / 2);
            assert_eq!(rgb.height, h / 2);
            for p in rgb.data.as_chunks::<3>().0 {
                assert_relative_eq!(p[0], target[0], epsilon = 1e-5);
                assert_relative_eq!(p[1], target[1], epsilon = 1e-5);
                assert_relative_eq!(p[2], target[2], epsilon = 1e-5);
            }
        }
    }

    #[test]
    fn centroid_aligned_reconstructs_linear_ramp_exactly() {
        let (w, h) = (32, 32);
        let ramp = |y: usize, x: usize| 0.1 + 0.01 * y as f32 + 0.015 * x as f32;
        for pat in [
            BayerPattern::Rggb,
            BayerPattern::Bggr,
            BayerPattern::Grbg,
            BayerPattern::Gbrg,
        ] {
            let mut data = vec![0.0_f32; w * h];
            for y in 0..h {
                for x in 0..w {
                    data[y * w + x] = 100.0 + ramp(y, x) * 1000.0;
                }
            }
            let frame = make_frame(w, h, pat, data);
            let cfg = SuperPixelConfig {
                alignment: SuperPixelAlignment::CentroidAligned,
                green_balance: false,
                hot_pixel_filter: false,
                chroma_lowpass: 0.0,
            };
            let rgb = superpixel_bayer(&frame, &cfg).unwrap();
            // Interior 2x2 cells have valid +/-2 neighbors in all directions.
            for by in 1..(rgb.height - 1) {
                for bx in 1..(rgb.width - 1) {
                    let p = rgb.pixel(by, bx);
                    let expected = 0.1 + 0.01 * (2 * by) as f32 + 0.015 * (2 * bx) as f32 + 0.005 + 0.0075;
                    assert_relative_eq!(p[0], expected, epsilon = 1e-5);
                    assert_relative_eq!(p[1], expected, epsilon = 1e-5);
                    assert_relative_eq!(p[2], expected, epsilon = 1e-5);
                }
            }
        }
    }

    #[test]
    fn green_balance_corrects_gr_gb_mismatch() {
        let (w, h) = (32, 32);
        let ratio = 1.08_f32;
        let mut data = vec![0.0_f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let v = match BayerPattern::Rggb.color_at(y, x) {
                    crate::image::ColorChannel::Red => 0.4,
                    crate::image::ColorChannel::Green1 => 0.5,
                    crate::image::ColorChannel::Green2 => 0.5 / ratio,
                    crate::image::ColorChannel::Blue => 0.3,
                };
                data[y * w + x] = 100.0 + v * 1000.0;
            }
        }
        let frame = make_frame(w, h, BayerPattern::Rggb, data);
        let cfg = SuperPixelConfig {
            alignment: SuperPixelAlignment::Exact,
            green_balance: true,
            hot_pixel_filter: false,
            chroma_lowpass: 0.0,
        };
        let rgb = superpixel_bayer(&frame, &cfg).unwrap();
        let p = rgb.pixel(4, 4);
        assert_relative_eq!(p[1], 0.5, epsilon = 1e-4);
    }

    #[test]
    fn chroma_lowpass_attenuates_checkerboard_chroma_keeps_green() {
        // Alternating red/blue 2x2 cells: pure high-frequency chroma, constant G.
        let (w, h) = (32, 32);
        let mut data = vec![0.0_f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let cell_red = ((x / 2) + (y / 2)) % 2 == 0;
                let v = match BayerPattern::Rggb.color_at(y, x) {
                    crate::image::ColorChannel::Red => if cell_red { 0.8 } else { 0.2 },
                    crate::image::ColorChannel::Blue => if cell_red { 0.2 } else { 0.8 },
                    _ => 0.5,
                };
                data[y * w + x] = 100.0 + v * 1000.0;
            }
        }
        let frame = make_frame(w, h, BayerPattern::Rggb, data);
        let base = SuperPixelConfig {
            alignment: SuperPixelAlignment::Exact,
            green_balance: false,
            hot_pixel_filter: false,
            chroma_lowpass: 0.0,
        };
        let raw = superpixel_bayer(&frame, &base).unwrap();
        let lp = superpixel_bayer(
            &frame,
            &SuperPixelConfig { chroma_lowpass: 1.0, ..base },
        )
        .unwrap();
        let chroma = |img: &LinearRgbImage| {
            img.data
                .as_chunks::<3>()
                .0
                .iter()
                .map(|p| (p[0] - p[1]).abs() + (p[2] - p[1]).abs())
                .sum::<f32>()
        };
        assert!(chroma(&lp) < chroma(&raw) * 0.35, "chroma not attenuated");
        for (a, b) in raw.data.as_chunks::<3>().0.iter().zip(lp.data.as_chunks::<3>().0) {
            assert_eq!(a[1].to_bits(), b[1].to_bits(), "green channel mutated");
        }
    }

    #[test]
    fn chroma_lowpass_preserves_uniform_color() {
        let (w, h) = (16, 16);
        let target = [0.75_f32, 0.40_f32, 0.25_f32];
        let mut data = vec![0.0_f32; w * h];
        for y in 0..h {
            for x in 0..w {
                data[y * w + x] = 100.0 + target[BayerPattern::Rggb.color_at(y, x).rgb_index()] * 1000.0;
            }
        }
        let frame = make_frame(w, h, BayerPattern::Rggb, data);
        let cfg = SuperPixelConfig {
            chroma_lowpass: 1.0,
            ..Default::default()
        };
        let rgb = superpixel_bayer(&frame, &cfg).unwrap();
        for p in rgb.data.as_chunks::<3>().0 {
            assert_relative_eq!(p[0], target[0], epsilon = 1e-5);
            assert_relative_eq!(p[1], target[1], epsilon = 1e-5);
            assert_relative_eq!(p[2], target[2], epsilon = 1e-5);
        }
    }

    #[test]
    fn exact_is_strict_per_cell_no_cross_pixel_bleed() {
        assert_eq!(SuperPixelConfig::default().alignment, SuperPixelAlignment::CentroidAligned);
        assert_eq!(SuperPixelConfig::default().chroma_lowpass, 0.0);

        let (w, h) = (16, 16);
        let base = [0.10_f32, 0.20_f32, 0.30_f32];
        let mut data = vec![0.0_f32; w * h];
        for y in 0..h {
            for x in 0..w {
                data[y * w + x] = 100.0 + base[BayerPattern::Rggb.color_at(y, x).rgb_index()] * 1000.0;
            }
        }
        // Bright colored impulse strictly inside 2x2 cell (by=4, bx=4) -> rows 8..10, cols 8..10.
        data[8 * w + 8] = 100.0 + 0.90 * 1000.0; // R
        data[8 * w + 9] = 100.0 + 0.40 * 1000.0; // G1
        data[9 * w + 8] = 100.0 + 0.60 * 1000.0; // G2
        data[9 * w + 9] = 100.0 + 0.15 * 1000.0; // B

        let frame = make_frame(w, h, BayerPattern::Rggb, data);
        let cfg = SuperPixelConfig {
            alignment: SuperPixelAlignment::Exact,
            ..Default::default()
        };
        let rgb = superpixel_bayer(&frame, &cfg).unwrap();

        for by in 0..rgb.height {
            for bx in 0..rgb.width {
                let p = rgb.pixel(by, bx);
                if by == 4 && bx == 4 {
                    assert_relative_eq!(p[0], 0.90, epsilon = 1e-5);
                    assert_relative_eq!(p[1], 0.50, epsilon = 1e-5);
                    assert_relative_eq!(p[2], 0.15, epsilon = 1e-5);
                } else {
                    assert_relative_eq!(p[0], base[0], epsilon = 1e-5);
                    assert_relative_eq!(p[1], base[1], epsilon = 1e-5);
                    assert_relative_eq!(p[2], base[2], epsilon = 1e-5);
                }
            }
        }
    }

    #[test]
    fn default_preserves_negative_shadow_noise() {
        let (w, h) = (4, 4);
        let mut data = vec![90.0_f32; w * h]; // -0.01 after black_level=100, range=1000
        for y in 0..h {
            for x in 0..w {
                if BayerPattern::Rggb.color_at(y, x) == crate::image::ColorChannel::Red {
                    data[y * w + x] = 85.0; // -0.015
                }
            }
        }
        let frame = make_frame(w, h, BayerPattern::Rggb, data);
        let rgb = superpixel_bayer(&frame, &SuperPixelConfig::default()).unwrap();
        for p in rgb.data.as_chunks::<3>().0 {
            assert_relative_eq!(p[0], -0.015, epsilon = 1e-5);
            assert_relative_eq!(p[1], -0.010, epsilon = 1e-5);
            assert_relative_eq!(p[2], -0.010, epsilon = 1e-5);
        }
    }

    #[test]
    fn hot_pixel_filter_suppresses_isolated_spike() {
        let (w, h) = (16, 16);
        let mut data = vec![100.0 + 0.3 * 1000.0; w * h];
        data[8 * w + 8] = 100.0 + 0.99 * 1000.0;
        let frame = make_frame(w, h, BayerPattern::Rggb, data);
        let cfg = SuperPixelConfig {
            alignment: SuperPixelAlignment::Exact,
            green_balance: false,
            hot_pixel_filter: true,
            chroma_lowpass: 0.0,
        };
        let rgb = superpixel_bayer(&frame, &cfg).unwrap();
        for p in rgb.data.as_chunks::<3>().0 {
            assert_relative_eq!(p[0], 0.3, epsilon = 1e-5);
            assert_relative_eq!(p[1], 0.3, epsilon = 1e-5);
            assert_relative_eq!(p[2], 0.3, epsilon = 1e-5);
        }
    }

    #[test]
    fn luma_guided_recovers_uniform_colors_all_patterns() {
        let target = [0.35_f32, 0.55_f32, 0.25_f32];
        let wb = [2.2_f32, 1.0_f32, 1.6_f32];
        for pat in [
            BayerPattern::Rggb,
            BayerPattern::Bggr,
            BayerPattern::Grbg,
            BayerPattern::Gbrg,
        ] {
            let (w, h) = (16, 16);
            let mut data = vec![0.0_f32; w * h];
            for y in 0..h {
                for x in 0..w {
                    let c = target[pat.color_at(y, x).rgb_index()];
                    data[y * w + x] = 100.0 + c * 1000.0;
                }
            }
            let mut frame = make_frame(w, h, pat, data);
            frame.metadata.wb_coeffs = wb;
            let cfg = SuperPixelConfig {
                alignment: SuperPixelAlignment::LumaGuided,
                green_balance: false,
                hot_pixel_filter: false,
                chroma_lowpass: 0.0,
            };
            let rgb = superpixel_bayer(&frame, &cfg).unwrap();
            for p in rgb.data.as_chunks::<3>().0 {
                assert_relative_eq!(p[0], target[0], epsilon = 1e-5);
                assert_relative_eq!(p[1], target[1], epsilon = 1e-5);
                assert_relative_eq!(p[2], target[2], epsilon = 1e-5);
            }
        }
    }

    #[test]
    fn luma_guided_reduces_neutral_edge_chroma_fringe() {
        let (w, h) = (32, 16);
        let wb = [2.0_f32, 1.0_f32, 1.5_f32];
        let mut data = vec![0.0_f32; w * h];
        // Neutral step edge aligned to x=16 (left: luma 0.1, right: luma 0.8)
        for y in 0..h {
            for x in 0..w {
                let luma = if x < 16 { 0.1_f32 } else { 0.8_f32 };
                let ch = BayerPattern::Rggb.color_at(y, x).rgb_index();
                let raw = luma / wb[ch];
                data[y * w + x] = 100.0 + raw * 1000.0;
            }
        }
        let mut frame = make_frame(w, h, BayerPattern::Rggb, data);
        frame.metadata.wb_coeffs = wb;

        let chroma_err = |alignment: SuperPixelAlignment| -> f32 {
            let cfg = SuperPixelConfig {
                alignment,
                green_balance: false,
                hot_pixel_filter: false,
                chroma_lowpass: 0.0,
            };
            let rgb = superpixel_bayer(&frame, &cfg).unwrap();
            rgb.data
                .as_chunks::<3>()
                .0
                .iter()
                .map(|p| (p[0] * wb[0] - p[1]).abs() + (p[2] * wb[2] - p[1]).abs())
                .sum()
        };

        let err_cen = chroma_err(SuperPixelAlignment::CentroidAligned);
        let err_lg = chroma_err(SuperPixelAlignment::LumaGuided);
        assert!(
            err_lg < err_cen,
            "expected LumaGuided neutral edge chroma error ({err_lg}) < CentroidAligned ({err_cen})"
        );
    }
}
