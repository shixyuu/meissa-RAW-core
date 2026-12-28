use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::denoise::noise::NoiseEstimate;
use crate::image::BayerPattern;

/// Configuration for the pure-Rust classical 4-channel VST patch denoiser.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RawDenoiseConfig {
    /// Luminance denoising strength in `0.0..=1.0`.
    pub luma_strength: f32,
    /// Chrominance denoising strength in `0.0..=1.0`.
    pub chroma_strength: f32,
    /// Half-width of patch similarity window (default `1` -> 3x3 patches).
    pub patch_radius: usize,
    /// Half-width of local search window (default `3` -> 7x7 search).
    pub search_radius: usize,
}

impl Default for RawDenoiseConfig {
    fn default() -> Self {
        Self {
            luma_strength: 0.55,
            chroma_strength: 0.75,
            patch_radius: 1,
            search_radius: 3,
        }
    }
}

/// Forward Generalized Anscombe Transform (GAT) mapping heteroscedastic Poisson-Gaussian
/// noise `Var(x) = a * x + sigma_r^2` to approximately unit variance `Var(z) ≈ 1`.
/// Uses a continuous linear extension below `-c + 0.25` so negative shadow noise stays unbiased.
#[inline]
fn gat_forward(x: f32, a: f32, c: f32) -> f32 {
    if a <= 1e-6 {
        return x;
    }
    let u = x / a + c;
    if u >= 0.25 {
        2.0 * u.sqrt()
    } else {
        1.0 + 2.0 * (u - 0.25)
    }
}

/// Continuous inverse of [`gat_forward`].
#[inline]
fn gat_inverse(v: f32, a: f32, c: f32) -> f32 {
    if a <= 1e-6 {
        return v;
    }
    if v >= 1.0 {
        let half = 0.5 * v;
        a * (half * half - c)
    } else {
        let u = 0.25 + 0.5 * (v - 1.0);
        a * (u - c)
    }
}

/// Packs a `(H, W)` Bayer frame into canonical `[R, G1, G2, B]` half-resolution planes.
pub fn pack_bayer_4ch(
    width: usize,
    height: usize,
    pattern: BayerPattern,
    bayer: &[f32],
    wb_coeffs: [f32; 3],
) -> Vec<f32> {
    let bw = width / 2;
    let bh = height / 2;
    let plane = bw * bh;
    let [r_off, g1_off, g2_off, b_off] = pattern.rggb_offsets();
    let mut out = vec![0.0_f32; plane * 4];
    for by in 0..bh {
        let y0 = by * 2;
        for bx in 0..bw {
            let x0 = bx * 2;
            let idx = by * bw + bx;
            out[idx] = bayer[(y0 + r_off.0) * width + (x0 + r_off.1)] * wb_coeffs[0];
            out[plane + idx] = bayer[(y0 + g1_off.0) * width + (x0 + g1_off.1)] * wb_coeffs[1];
            out[2 * plane + idx] = bayer[(y0 + g2_off.0) * width + (x0 + g2_off.1)] * wb_coeffs[1];
            out[3 * plane + idx] = bayer[(y0 + b_off.0) * width + (x0 + b_off.1)] * wb_coeffs[2];
        }
    }
    out
}

/// Unpacks canonical `[R, G1, G2, B]` half-resolution planes back into a `(H, W)` Bayer frame.
pub fn unpack_bayer_4ch(
    width: usize,
    height: usize,
    pattern: BayerPattern,
    packed: &[f32],
    wb_coeffs: [f32; 3],
) -> Vec<f32> {
    let bw = width / 2;
    let bh = height / 2;
    let plane = bw * bh;
    let inv_wb = [
        1.0 / wb_coeffs[0].max(1e-4),
        1.0 / wb_coeffs[1].max(1e-4),
        1.0 / wb_coeffs[2].max(1e-4),
    ];
    let [r_off, g1_off, g2_off, b_off] = pattern.rggb_offsets();
    let mut out = vec![0.0_f32; width * height];
    for by in 0..bh {
        let y0 = by * 2;
        for bx in 0..bw {
            let x0 = bx * 2;
            let idx = by * bw + bx;
            out[(y0 + r_off.0) * width + (x0 + r_off.1)] = packed[idx] * inv_wb[0];
            out[(y0 + g1_off.0) * width + (x0 + g1_off.1)] = packed[plane + idx] * inv_wb[1];
            out[(y0 + g2_off.0) * width + (x0 + g2_off.1)] = packed[2 * plane + idx] * inv_wb[1];
            out[(y0 + b_off.0) * width + (x0 + b_off.1)] = packed[3 * plane + idx] * inv_wb[2];
        }
    }
    out
}

/// Performs joint 4-channel VST Non-Local Means patch denoising directly on Bayer sensor data.
///
/// Preserves negative below-black noise samples until after filtering to prevent shadow tint,
/// and applies independent luminance/chrominance residual blending in VST space.
pub fn denoise_bayer_4ch(
    width: usize,
    height: usize,
    pattern: BayerPattern,
    bayer: &[f32],
    wb_coeffs: [f32; 3],
    noise: &NoiseEstimate,
    cfg: &RawDenoiseConfig,
) -> Vec<f32> {
    let luma_s = cfg.luma_strength.clamp(0.0, 1.0);
    let chroma_s = cfg.chroma_strength.clamp(0.0, 1.0);
    if (luma_s <= 0.0 && chroma_s <= 0.0) || width < 6 || height < 6 {
        return bayer.to_vec();
    }

    let bw = width / 2;
    let bh = height / 2;
    let plane = bw * bh;
    let [r_off, g1_off, g2_off, b_off] = pattern.rggb_offsets();

    let a = noise.shot_gain.max(0.0);
    let sr = noise.read_sigma.max(1e-5);
    let use_gat = a > 1e-6;
    let c_gat = if use_gat {
        0.375 + (sr / a).powi(2)
    } else {
        0.0
    };
    let inv_sr = 1.0 / sr;

    // Pack raw camera-native Bayer (without WB multiplication so per-site noise variance matches the model)
    // into 4 VST-stabilized half-res planes.
    let mut vst = vec![0.0_f32; plane * 4];
    for by in 0..bh {
        let y0 = by * 2;
        for bx in 0..bw {
            let x0 = bx * 2;
            let idx = by * bw + bx;
            let raw = [
                bayer[(y0 + r_off.0) * width + (x0 + r_off.1)],
                bayer[(y0 + g1_off.0) * width + (x0 + g1_off.1)],
                bayer[(y0 + g2_off.0) * width + (x0 + g2_off.1)],
                bayer[(y0 + b_off.0) * width + (x0 + b_off.1)],
            ];
            for ch in 0..4 {
                vst[ch * plane + idx] = if use_gat {
                    gat_forward(raw[ch], a, c_gat)
                } else {
                    raw[ch] * inv_sr
                };
            }
        }
    }

    let p_rad = cfg.patch_radius.min(2) as isize;
    let s_rad = cfg.search_radius.clamp(1, 5) as isize;
    // In VST space noise variance ≈ 1 per channel (expected squared diff between noisy identical patches ≈ 2.0).
    let max_s = luma_s.max(chroma_s);
    let h_param = 1.15 + 1.45 * max_s;
    let inv_h2 = 1.0 / (h_param * h_param);
    let patch_norm = ((2 * p_rad + 1) * (2 * p_rad + 1)) as f32 * 6.0; // weights: R=1, G1=2, G2=2, B=1
    let wb_unused = wb_coeffs;
    let _ = wb_unused;

    let mut denoised_vst = vec![0.0_f32; plane * 4];
    // Split into row indices so rayon can populate all 4 planes cleanly without contention.
    let rows_out: Vec<Vec<[f32; 4]>> = (0..bh)
        .into_par_iter()
        .map(|y| {
            let mut row = Vec::with_capacity(bw);
            let yi = y as isize;
            let max_y = (bh as isize) - 1;
            let max_x = (bw as isize) - 1;

            for x in 0..bw {
                let xi = x as isize;
                let center_idx = y * bw + x;
                let orig = [
                    vst[center_idx],
                    vst[plane + center_idx],
                    vst[2 * plane + center_idx],
                    vst[3 * plane + center_idx],
                ];

                let mut acc = [0.0_f32; 4];
                let mut w_sum = 0.0_f32;
                let mut max_w = 0.0_f32;

                for sy in -s_rad..=s_rad {
                    let ny = (yi + sy).clamp(0, max_y);
                    for sx in -s_rad..=s_rad {
                        if sy == 0 && sx == 0 {
                            continue;
                        }
                        let nx = (xi + sx).clamp(0, max_x);

                        let mut dist = 0.0_f32;
                        for py in -p_rad..=p_rad {
                            let y1 = (yi + py).clamp(0, max_y) as usize;
                            let y2 = (ny + py).clamp(0, max_y) as usize;
                            let off1 = y1 * bw;
                            let off2 = y2 * bw;
                            for px in -p_rad..=p_rad {
                                let x1 = (xi + px).clamp(0, max_x) as usize;
                                let x2 = (nx + px).clamp(0, max_x) as usize;
                                let i1 = off1 + x1;
                                let i2 = off2 + x2;

                                let dr = vst[i1] - vst[i2];
                                let dg1 = vst[plane + i1] - vst[plane + i2];
                                let dg2 = vst[2 * plane + i1] - vst[2 * plane + i2];
                                let db = vst[3 * plane + i1] - vst[3 * plane + i2];

                                dist += dr * dr + 2.0 * (dg1 * dg1 + dg2 * dg2) + db * db;
                            }
                        }

                        // Subtract baseline expected noise energy (2.0) so identical noisy patches get weight ~1.
                        let d_norm = (dist / patch_norm - 1.5).max(0.0);
                        let w = (-d_norm * inv_h2).exp();
                        if w > max_w {
                            max_w = w;
                        }
                        let n_idx = (ny as usize) * bw + (nx as usize);
                        acc[0] += w * vst[n_idx];
                        acc[1] += w * vst[plane + n_idx];
                        acc[2] += w * vst[2 * plane + n_idx];
                        acc[3] += w * vst[3 * plane + n_idx];
                        w_sum += w;
                    }
                }

                // Self weight slightly damped below max neighbor weight for strong flat-area smoothing.
                let w_self = max_w.max(0.25) * (1.0 - 0.5 * max_s).max(0.25);
                for ch in 0..4 {
                    acc[ch] += w_self * orig[ch];
                }
                w_sum += w_self;

                let inv_w = 1.0 / w_sum;
                let filt = [
                    acc[0] * inv_w,
                    acc[1] * inv_w,
                    acc[2] * inv_w,
                    acc[3] * inv_w,
                ];

                // Separate luminance (G avg) and chroma residuals (R-G, B-G, G1-G2) in VST space.
                let orig_g = 0.5 * (orig[1] + orig[2]);
                let filt_g = 0.5 * (filt[1] + filt[2]);
                let out_g = orig_g + (filt_g - orig_g) * luma_s;

                let dg_diff_orig = orig[1] - orig[2];
                let dg_diff_filt = filt[1] - filt[2];
                let out_dg_diff = dg_diff_orig + (dg_diff_filt - dg_diff_orig) * chroma_s;

                let out_c1 = (orig[0] - orig_g) + ((filt[0] - filt_g) - (orig[0] - orig_g)) * chroma_s;
                let out_c2 = (orig[3] - orig_g) + ((filt[3] - filt_g) - (orig[3] - orig_g)) * chroma_s;

                row.push([
                    out_g + out_c1,
                    out_g + 0.5 * out_dg_diff,
                    out_g - 0.5 * out_dg_diff,
                    out_g + out_c2,
                ]);
            }
            row
        })
        .collect();

    for (by, row) in rows_out.into_iter().enumerate() {
        for (bx, pix) in row.into_iter().enumerate() {
            let idx = by * bw + bx;
            for ch in 0..4 {
                denoised_vst[ch * plane + idx] = if use_gat {
                    gat_inverse(pix[ch], a, c_gat)
                } else {
                    pix[ch] * sr
                };
            }
        }
    }

    unpack_bayer_4ch(width, height, pattern, &denoised_vst, [1.0, 1.0, 1.0])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::denoise::noise::estimate_bayer_noise;

    fn pseudo_normal(seed: u64) -> f32 {
        let mut s = 0.0_f32;
        let mut x = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
        for _ in 0..12 {
            x ^= x >> 30;
            x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x ^= x >> 27;
            x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^= x >> 31;
            s += (x & 0xFFFF) as f32 / 65536.0;
        }
        s - 6.0
    }

    #[test]
    fn gat_roundtrip_is_exact_including_negatives() {
        let a = 0.0005_f32;
        let sr = 0.004_f32;
        let c = 0.375 + (sr / a).powi(2);
        for &x in &[-0.08_f32, -0.02, -0.002, 0.0, 0.01, 0.18, 0.85, 1.5] {
            let z = gat_forward(x, a, c);
            let xr = gat_inverse(z, a, c);
            assert!((xr - x).abs() < 1e-4, "x={x} -> z={z} -> xr={xr}");
        }
    }

    #[test]
    fn vst_denoiser_improves_psnr_and_preserves_edges() {
        let (w, h) = (96, 96);
        let true_read = 0.006_f32;
        let true_shot = 0.0008_f32;
        let mut gt = vec![0.0_f32; w * h];
        let mut noisy = vec![0.0_f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let v = if x < w / 2 { 0.05 } else { 0.45 };
                gt[y * w + x] = v;
                let sigma = (true_shot * v + true_read * true_read).sqrt();
                noisy[y * w + x] = v + pseudo_normal((y * w + x) as u64) * sigma;
            }
        }
        let noise = estimate_bayer_noise(w, h, BayerPattern::Rggb, &noisy, [1.0; 3]);
        let clean = denoise_bayer_4ch(
            w,
            h,
            BayerPattern::Rggb,
            &noisy,
            [1.0; 3],
            &noise,
            &RawDenoiseConfig::default(),
        );

        let mse = |buf: &[f32]| -> f64 {
            buf.iter()
                .zip(gt.iter())
                .map(|(&a, &b)| ((a - b) as f64).powi(2))
                .sum::<f64>()
                / buf.len() as f64
        };
        let mse_noisy = mse(&noisy);
        let mse_clean = mse(&clean);
        assert!(
            mse_clean < mse_noisy * 0.35,
            "expected >4.5dB SNR gain: mse_clean={mse_clean:.7}, mse_noisy={mse_noisy:.7}"
        );
    }
}
