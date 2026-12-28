use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{MeissaError, Result};
use crate::image::{BayerFrame, BayerPattern, CameraMetadata, LinearRgbImage};

/// Sub-pixel phase alignment mode for 2x2 Bayer Super Pixel collapse.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SuperPixelAlignment {
    /// Direct 2x2 collapse: `[R, (G1 + G2) / 2, B]`.
    #[default]
    Exact,
    /// Bilinear 9/16-3/16-3/16-1/16 phase alignment shifting R and B to the G centroid.
    CentroidAligned,
}

/// Configuration for Bayer Super Pixel processing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SuperPixelConfig {
    pub alignment: SuperPixelAlignment,
    /// Match G2 (Gb) sensitivity to G1 (Gr) using the robust median midtone ratio.
    pub green_balance: bool,
    /// Replace isolated single-pixel hot spikes using same-color 4-neighbors.
    pub hot_pixel_filter: bool,
    /// Gaussian sigma (in output pixels) for opponent-chroma lowpass applied after
    /// collapse. R and B are sampled at half rate with no anti-alias filter, so
    /// high-frequency chroma folds into false color; lowpassing `R-G` / `B-G`
    /// while keeping G untouched removes that aliasing at negligible perceived
    /// cost (chroma acuity is far below luma acuity). `0.0` disables.
    #[serde(default = "default_chroma_lowpass")]
    pub chroma_lowpass: f32,
}

fn default_chroma_lowpass() -> f32 {
    1.0
}

impl Default for SuperPixelConfig {
    fn default() -> Self {
        Self {
            alignment: SuperPixelAlignment::Exact,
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
                };

                let o = bx * 3;
                out_row[o] = r.max(0.0);
                out_row[o + 1] = g.max(0.0);
                out_row[o + 2] = b.max(0.0);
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
                out_row[o] = ((g + c1[i]) / wb_r).max(0.0);
                out_row[o + 2] = ((g + c2[i]) / wb_b).max(0.0);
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
        let rgb = superpixel_bayer(&frame, &SuperPixelConfig::default()).unwrap();
        for p in rgb.data.as_chunks::<3>().0 {
            assert_relative_eq!(p[0], target[0], epsilon = 1e-5);
            assert_relative_eq!(p[1], target[1], epsilon = 1e-5);
            assert_relative_eq!(p[2], target[2], epsilon = 1e-5);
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
}
