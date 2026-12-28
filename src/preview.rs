use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::image::{BayerFrame, CameraMetadata, LinearRgbImage};

/// Color rendering look applied after camera-to-linear-sRGB color matching.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PreviewLook {
    /// Standard linear sRGB with highlight roll-off (no tone curve or density shift).
    Standard,
    /// Foveon X3 / film-inspired OkLab subtractive color density (`L' = L - k·C²`)
    /// combined with a gentle S-curve and highlight desaturation.
    #[default]
    SubtractiveFilmic,
}

/// Display-ready 8-bit sRGB RGBA buffer for GUI rendering and histogram analysis.
#[derive(Debug, Clone)]
pub struct SrgbPreview {
    pub width: usize,
    pub height: usize,
    /// Interleaved RGBA8 pixel data (`width * height * 4`).
    pub rgba: Vec<u8>,
}

/// 256-bin RGB + luminance histogram computed from an [`SrgbPreview`].
#[derive(Debug, Clone)]
pub struct RgbHistogram {
    pub r: [u32; 256],
    pub g: [u32; 256],
    pub b: [u32; 256],
    pub luma: [u32; 256],
    pub max_count: u32,
}

impl Default for RgbHistogram {
    fn default() -> Self {
        Self {
            r: [0; 256],
            g: [0; 256],
            b: [0; 256],
            luma: [0; 256],
            max_count: 1,
        }
    }
}

/// Renders a [`LinearRgbImage`] into an 8-bit sRGB RGBA preview using camera WB,
/// `baseline_exposure + extra_ev`, the camera's D65 `ColorMatrix`, and the default
/// [`PreviewLook::SubtractiveFilmic`] look.
pub fn render_srgb_preview(
    img: &LinearRgbImage,
    max_dim: Option<usize>,
    extra_ev: f32,
) -> SrgbPreview {
    render_srgb_preview_with_look(img, max_dim, extra_ev, PreviewLook::default())
}

/// Renders a [`LinearRgbImage`] into an 8-bit sRGB RGBA preview with an explicit [`PreviewLook`].
pub fn render_srgb_preview_with_look(
    img: &LinearRgbImage,
    max_dim: Option<usize>,
    extra_ev: f32,
    look: PreviewLook,
) -> SrgbPreview {
    if img.width == 0 || img.height == 0 {
        return SrgbPreview {
            width: 0,
            height: 0,
            rgba: Vec::new(),
        };
    }

    let (pw, ph) = match max_dim {
        Some(limit) if limit > 0 => {
            let scale = (limit as f32 / img.width.max(img.height) as f32).min(1.0);
            (
                ((img.width as f32 * scale).round() as usize).max(1),
                ((img.height as f32 * scale).round() as usize).max(1),
            )
        }
        _ => (img.width, img.height),
    };

    let cam_to_srgb = build_cam_to_srgb_matrix(&img.metadata);
    let wb = img.metadata.wb_coeffs;
    let exp_mul = 2.0_f32.powf(img.metadata.baseline_exposure + extra_ev);

    let mut rgba = vec![0u8; pw * ph * 4];
    rgba.par_chunks_mut(pw * 4)
        .enumerate()
        .for_each(|(py, out_row)| {
            let sy0 = (py * img.height) / ph;
            let sy1 = (((py + 1) * img.height) / ph).max(sy0 + 1).min(img.height);
            for (px, dst) in out_row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let sx0 = (px * img.width) / pw;
                let sx1 = (((px + 1) * img.width) / pw).max(sx0 + 1).min(img.width);

                let mut acc = [0.0_f32; 3];
                let mut cnt = 0.0_f32;
                for sy in sy0..sy1 {
                    for sx in sx0..sx1 {
                        let p = img.pixel(sy, sx);
                        acc[0] += p[0];
                        acc[1] += p[1];
                        acc[2] += p[2];
                        cnt += 1.0;
                    }
                }
                let r = (acc[0] / cnt) * wb[0] * exp_mul;
                let g = (acc[1] / cnt) * wb[1] * exp_mul;
                let b = (acc[2] / cnt) * wb[2] * exp_mul;

                let sr = cam_to_srgb[0] * r + cam_to_srgb[1] * g + cam_to_srgb[2] * b;
                let sg = cam_to_srgb[3] * r + cam_to_srgb[4] * g + cam_to_srgb[5] * b;
                let sb = cam_to_srgb[6] * r + cam_to_srgb[7] * g + cam_to_srgb[8] * b;

                let [or, og, ob] = linear_rgb_to_srgb_u8_with_look([sr, sg, sb], look);
                dst[0] = or;
                dst[1] = og;
                dst[2] = ob;
                dst[3] = 255;
            }
        });

    SrgbPreview {
        width: pw,
        height: ph,
        rgba,
    }
}

/// Fast 2×2 Bayer preview generated directly from a raw [`BayerFrame`] for instant thumbnails
/// and Before comparisons without running full demosaicing or denoising.
pub fn quick_bayer_preview(frame: &BayerFrame, max_dim: usize, extra_ev: f32) -> SrgbPreview {
    let cell_w = frame.width / 2;
    let cell_h = frame.height / 2;
    if cell_w == 0 || cell_h == 0 {
        return SrgbPreview {
            width: 0,
            height: 0,
            rgba: Vec::new(),
        };
    }

    let limit = max_dim.max(1);
    let scale = (limit as f32 / cell_w.max(cell_h) as f32).min(1.0);
    let pw = ((cell_w as f32 * scale).round() as usize).max(1);
    let ph = ((cell_h as f32 * scale).round() as usize).max(1);

    let [r_off, g1_off, g2_off, b_off] = frame.pattern.rggb_offsets();
    let mut inv_range = [0.0_f32; 4];
    for pos in 0..4 {
        let range = frame.white_level[pos] - frame.black_level[pos];
        inv_range[pos] = if range.is_finite() && range > 0.0 {
            1.0 / range
        } else {
            1.0
        };
    }

    let norm = |y: usize, x: usize| -> f32 {
        let pos = ((y & 1) << 1) | (x & 1);
        ((frame.data[y * frame.width + x] - frame.black_level[pos]) * inv_range[pos]).max(0.0)
    };

    let cam_to_srgb = build_cam_to_srgb_matrix(&frame.metadata);
    let wb = frame.metadata.wb_coeffs;
    let exp_mul = 2.0_f32.powf(frame.metadata.baseline_exposure + extra_ev);

    let mut rgba = vec![0u8; pw * ph * 4];
    rgba.par_chunks_mut(pw * 4)
        .enumerate()
        .for_each(|(py, out_row)| {
            let cy0 = (py * cell_h) / ph;
            let cy1 = (((py + 1) * cell_h) / ph).max(cy0 + 1).min(cell_h);
            for (px, dst) in out_row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let cx0 = (px * cell_w) / pw;
                let cx1 = (((px + 1) * cell_w) / pw).max(cx0 + 1).min(cell_w);

                let mut acc = [0.0_f32; 3];
                let mut cnt = 0.0_f32;
                for cy in cy0..cy1 {
                    let y0 = cy * 2;
                    for cx in cx0..cx1 {
                        let x0 = cx * 2;
                        let r = norm(y0 + r_off.0, x0 + r_off.1);
                        let g1 = norm(y0 + g1_off.0, x0 + g1_off.1);
                        let g2 = norm(y0 + g2_off.0, x0 + g2_off.1);
                        let b = norm(y0 + b_off.0, x0 + b_off.1);
                        acc[0] += r;
                        acc[1] += 0.5 * (g1 + g2);
                        acc[2] += b;
                        cnt += 1.0;
                    }
                }
                let r = (acc[0] / cnt) * wb[0] * exp_mul;
                let g = (acc[1] / cnt) * wb[1] * exp_mul;
                let b = (acc[2] / cnt) * wb[2] * exp_mul;

                let sr = cam_to_srgb[0] * r + cam_to_srgb[1] * g + cam_to_srgb[2] * b;
                let sg = cam_to_srgb[3] * r + cam_to_srgb[4] * g + cam_to_srgb[5] * b;
                let sb = cam_to_srgb[6] * r + cam_to_srgb[7] * g + cam_to_srgb[8] * b;

                let [or, og, ob] = linear_rgb_to_srgb_u8_with_look([sr, sg, sb], PreviewLook::default());
                dst[0] = or;
                dst[1] = og;
                dst[2] = ob;
                dst[3] = 255;
            }
        });

    SrgbPreview {
        width: pw,
        height: ph,
        rgba,
    }
}

/// Computes a 256-bin RGB + luminance histogram from an [`SrgbPreview`].
pub fn compute_histogram(preview: &SrgbPreview) -> RgbHistogram {
    let mut r = [0u32; 256];
    let mut g = [0u32; 256];
    let mut b = [0u32; 256];
    let mut luma = [0u32; 256];

    for px in preview.rgba.as_chunks::<4>().0 {
        let rv = px[0];
        let gv = px[1];
        let bv = px[2];
        let lv = (0.2126 * rv as f32 + 0.7152 * gv as f32 + 0.0722 * bv as f32)
            .round()
            .clamp(0.0, 255.0) as usize;
        r[rv as usize] += 1;
        g[gv as usize] += 1;
        b[bv as usize] += 1;
        luma[lv] += 1;
    }

    // Ignore pure black/white spike bins when computing display normalization scale
    // so clipping doesn't crush the midtone histogram curve.
    let mut max_count = 1u32;
    for i in 1..255 {
        max_count = max_count.max(r[i]).max(g[i]).max(b[i]).max(luma[i]);
    }
    if max_count == 1 {
        for i in 0..256 {
            max_count = max_count.max(r[i]).max(g[i]).max(b[i]).max(luma[i]);
        }
    }

    RgbHistogram {
        r,
        g,
        b,
        luma,
        max_count,
    }
}

/// Builds a camera-to-linear-sRGB 3×3 matrix from camera metadata.
///
/// The row normalization must be applied to the sRGB→camera matrix *before*
/// inverting it (the dcraw/rawler construction):
///
/// ```text
/// rgb2cam = row_normalize(xyz2cam × sRGB→XYZ)
/// cam2rgb = invert(rgb2cam)
/// ```
///
/// Normalizing the final cam→sRGB matrix instead also keeps neutral
/// `[1, 1, 1]` neutral, so gray patches look correct, but it badly distorts
/// saturated colors: with a Nikon D7100 D65 matrix the green row becomes
/// `[-0.31, 1.92, -0.61]`, which drives the green channel of orange
/// subjects negative (clamped to zero, rendering them pure red).
pub(crate) fn build_cam_to_srgb_matrix(meta: &CameraMetadata) -> [f32; 9] {
    // Prefer D65 matrix (code 21) for preview rendering.
    let mat = meta
        .color_matrices
        .iter()
        .find(|m| m.illuminant_code == 21)
        .or_else(|| meta.color_matrices.first())
        .map(|m| m.matrix);

    let Some(xyz_to_cam) = mat else {
        return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    };

    const SRGB_TO_XYZ_D65: [f32; 9] = [
        0.412_456_4, 0.357_576_1, 0.180_437_5,
        0.212_672_9, 0.715_152_2, 0.072_175_0,
        0.019_333_9, 0.119_192, 0.950_304_1,
    ];

    let mut rgb_to_cam = mul_3x3(&xyz_to_cam, &SRGB_TO_XYZ_D65);
    // Row-normalize so that sRGB neutral [1,1,1] maps to camera neutral
    // [1,1,1]; the inverse then maps white-balanced camera neutral back to
    // sRGB neutral without further scaling.
    for row in 0..3 {
        let sum = rgb_to_cam[row * 3] + rgb_to_cam[row * 3 + 1] + rgb_to_cam[row * 3 + 2];
        if sum.abs() > 1e-4 {
            rgb_to_cam[row * 3] /= sum;
            rgb_to_cam[row * 3 + 1] /= sum;
            rgb_to_cam[row * 3 + 2] /= sum;
        }
    }

    invert_3x3(&rgb_to_cam).unwrap_or([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
}

fn invert_3x3(m: &[f32; 9]) -> Option<[f32; 9]> {
    let c00 = m[4] * m[8] - m[5] * m[7];
    let c01 = -(m[3] * m[8] - m[5] * m[6]);
    let c02 = m[3] * m[7] - m[4] * m[6];
    let det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    if !det.is_finite() || det.abs() < 1e-6 {
        return None;
    }
    let inv_det = 1.0 / det;
    Some([
        c00 * inv_det,
        -(m[1] * m[8] - m[2] * m[7]) * inv_det,
        (m[1] * m[5] - m[2] * m[4]) * inv_det,
        c01 * inv_det,
        (m[0] * m[8] - m[2] * m[6]) * inv_det,
        -(m[0] * m[5] - m[2] * m[3]) * inv_det,
        c02 * inv_det,
        -(m[0] * m[7] - m[1] * m[6]) * inv_det,
        (m[0] * m[4] - m[1] * m[3]) * inv_det,
    ])
}

fn mul_3x3(a: &[f32; 9], b: &[f32; 9]) -> [f32; 9] {
    let mut out = [0.0_f32; 9];
    for r in 0..3 {
        for c in 0..3 {
            out[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
        }
    }
    out
}

#[inline]
pub(crate) fn linear_to_srgb_u8(v: f32) -> u8 {
    let c = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
    let s = if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Rolls over-range linear sRGB values toward white using rawler's
/// `clip_euclidean_norm_avg` formula so saturated neutral highlights never turn magenta.
#[inline]
fn roll_highlights_linear(rgb: [f32; 3]) -> [f32; 3] {
    let clipped = rgb.map(|v| if v.is_finite() { v.max(0.0) } else { 0.0 });
    let max_val = clipped[0].max(clipped[1]).max(clipped[2]);
    if max_val > 1.0 {
        let eucl = (clipped[0] * clipped[0]
            + clipped[1] * clipped[1]
            + clipped[2] * clipped[2])
            .sqrt()
            / 3.0_f32.sqrt();
        clipped.map(|v| (v / max_val + eucl) * 0.5)
    } else {
        clipped
    }
}

/// Applies Foveon X3 / film-inspired subtractive color density (`L' = L - k·C²`)
/// and a gentle S-curve in OkLab space to a linear sRGB pixel in `[0.0, 1.0]`.
///
/// Neutrals (`C == 0`), pure black `[0, 0, 0]`, and pure white `[1, 1, 1]` stay
/// strictly neutral and anchored, while rich midtone colors gain depth and density.
#[inline]
pub fn apply_subtractive_filmic(rgb: [f32; 3]) -> [f32; 3] {
    let [r, g, b] = rgb.map(|v| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 });

    // Linear sRGB -> LMS -> OkLab (Björn Ottosson)
    let l = 0.412_221_47 * r + 0.536_332_55 * g + 0.051_445_99 * b;
    let m = 0.211_903_50 * r + 0.680_699_55 * g + 0.107_396_96 * b;
    let s = 0.088_302_46 * r + 0.281_718_84 * g + 0.629_978_70 * b;

    let l_ = l.cbrt();
    let m_ = m.cbrt();
    let s_ = s.cbrt();

    let cap_l = 0.210_454_26 * l_ + 0.793_617_80 * m_ - 0.004_072_05 * s_;
    let a = 1.977_998_50 * l_ - 2.428_592_20 * m_ + 0.450_593_70 * s_;
    let bb = 0.025_904_04 * l_ + 0.782_771_77 * m_ - 0.808_675_77 * s_;

    let c = (a * a + bb * bb).sqrt();
    let highlight_guard = 1.0 - ((cap_l - 0.68) / 0.32).clamp(0.0, 1.0);
    let c_boost = 1.0 + 0.42 * highlight_guard;
    let hi_desat = 1.0 - 0.35 * ((cap_l - 0.80) / 0.20).clamp(0.0, 1.0);
    let new_c = c * c_boost * hi_desat;

    // Subtractive dye darkening proportional to chroma squared.
    const K_DENSITY: f32 = 1.85;
    let l_dark = (cap_l - K_DENSITY * new_c * new_c * (0.30 + 0.70 * highlight_guard)).clamp(0.0, 1.0);

    // Gentle S-curve blending linear lightness with smoothstep.
    let l_smooth = l_dark * l_dark * (3.0 - 2.0 * l_dark);
    let l_out = (0.58 * l_dark + 0.42 * l_smooth).clamp(0.0, 1.0);

    let scale = if c > 1e-6 { new_c / c } else { 1.0 };
    let a_out = a * scale;
    let b_out = bb * scale;

    // OkLab -> LMS -> linear sRGB
    let lo = l_out + 0.396_337_78 * a_out + 0.215_803_76 * b_out;
    let mo = l_out - 0.105_561_35 * a_out - 0.063_854_17 * b_out;
    let so = l_out - 0.089_484_18 * a_out - 1.291_485_55 * b_out;

    let l3 = lo * lo * lo;
    let m3 = mo * mo * mo;
    let s3 = so * so * so;

    [
        (4.076_741_66 * l3 - 3.307_711_59 * m3 + 0.230_969_93 * s3).clamp(0.0, 1.0),
        (-1.268_438_00 * l3 + 2.609_757_40 * m3 - 0.341_319_40 * s3).clamp(0.0, 1.0),
        (-0.004_196_09 * l3 - 0.703_418_61 * m3 + 1.707_614_70 * s3).clamp(0.0, 1.0),
    ]
}

/// Converts one linear sRGB pixel to 8-bit sRGB with highlight roll-off and an optional [`PreviewLook`].
#[inline]
pub(crate) fn linear_rgb_to_srgb_u8_with_look(rgb: [f32; 3], look: PreviewLook) -> [u8; 3] {
    let rolled = roll_highlights_linear(rgb);
    let graded = match look {
        PreviewLook::Standard => rolled,
        PreviewLook::SubtractiveFilmic => apply_subtractive_filmic(rolled),
    };
    [
        linear_to_srgb_u8(graded[0]),
        linear_to_srgb_u8(graded[1]),
        linear_to_srgb_u8(graded[2]),
    ]
}

/// Converts one linear sRGB pixel to 8-bit sRGB with standard highlight handling.
#[inline]
pub(crate) fn linear_rgb_to_srgb_u8(rgb: [f32; 3]) -> [u8; 3] {
    linear_rgb_to_srgb_u8_with_look(rgb, PreviewLook::Standard)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::IlluminantMatrix;

    /// Nikon D7100 D65 XYZ→camera matrix and as-shot WB from DSC_6286.NEF,
    /// the frame that exposed the preview color bugs.
    fn d7100_metadata() -> CameraMetadata {
        CameraMetadata {
            wb_coeffs: [2.28125, 1.0, 1.5898438],
            color_matrices: vec![IlluminantMatrix {
                illuminant_code: 21,
                matrix: [
                    0.8322, -0.3112, -0.1047,
                    -0.6367, 1.4342, 0.2179,
                    -0.0988, 0.1638, 0.6394,
                ],
            }],
            ..CameraMetadata::default()
        }
    }

    fn apply(m: &[f32; 9], v: [f32; 3]) -> [f32; 3] {
        [
            m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
            m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
            m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
        ]
    }

    #[test]
    fn cam_matrix_keeps_neutral_neutral() {
        let m = build_cam_to_srgb_matrix(&d7100_metadata());
        let out = apply(&m, [0.25, 0.25, 0.25]);
        for v in out {
            assert!((v - 0.25).abs() < 1e-4, "neutral drifted: {out:?}");
        }
    }

    #[test]
    fn cam_matrix_keeps_orange_green_positive() {
        // White-balanced camera RGB of the orange construction sign in
        // DSC_6286.NEF. The old final-matrix row normalization drove the
        // green channel negative, rendering the sign pure red.
        let m = build_cam_to_srgb_matrix(&d7100_metadata());
        let out = apply(&m, [0.157, 0.026, 0.010]);
        assert!(out[1] > 0.0, "orange lost its green channel: {out:?}");
        assert!(out[0] > out[1] && out[1] > out[2], "not orange: {out:?}");
    }

    #[test]
    fn saturated_neutral_highlight_rolls_to_white_not_magenta() {
        // Sensor-saturated neutral after WB + matrix: green lags because
        // its WB gain is 1.0. Per-channel clamping gave (255, 220, 255).
        let m = build_cam_to_srgb_matrix(&d7100_metadata());
        let wb = d7100_metadata().wb_coeffs;
        let linear = apply(&m, wb);
        let out = linear_rgb_to_srgb_u8(linear);
        assert_eq!(out, [255, 255, 255], "highlight not white: {out:?}");
    }

    #[test]
    fn in_range_pixel_is_unchanged_by_highlight_rolloff() {
        let out = linear_rgb_to_srgb_u8([0.18, 0.18, 0.18]);
        assert_eq!(out, [linear_to_srgb_u8(0.18); 3]);
    }

    #[test]
    fn subtractive_filmic_is_default_and_preserves_anchors_and_neutrals() {
        assert_eq!(PreviewLook::default(), PreviewLook::SubtractiveFilmic);

        let black = linear_rgb_to_srgb_u8_with_look([0.0, 0.0, 0.0], PreviewLook::default());
        assert_eq!(black, [0, 0, 0]);

        let white = linear_rgb_to_srgb_u8_with_look([1.0, 1.0, 1.0], PreviewLook::default());
        assert_eq!(white, [255, 255, 255]);

        // Neutral gray stays strictly neutral (R == G == B within 1 LSB).
        let gray = linear_rgb_to_srgb_u8_with_look([0.25, 0.25, 0.25], PreviewLook::default());
        assert!((gray[0] as i32 - gray[1] as i32).abs() <= 1);
        assert!((gray[1] as i32 - gray[2] as i32).abs() <= 1);
    }

    #[test]
    fn subtractive_filmic_deepens_saturated_midtone() {
        let std_lin = [0.65_f32, 0.15_f32, 0.12_f32];
        let sub_lin = apply_subtractive_filmic(std_lin);
        let luma = |p: [f32; 3]| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
        assert!(
            luma(sub_lin) < luma(std_lin),
            "expected subtractive density to darken saturated red: std={} sub={}",
            luma(std_lin),
            luma(sub_lin)
        );
    }
}
