use rayon::prelude::*;

use crate::demosaic::reflect_parity;
use crate::error::{MeissaError, Result};
use crate::image::{BayerPattern, CameraMetadata, ColorChannel, LinearRgbImage};

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge1 <= edge0 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn sanitize_wb(wb: [f32; 3]) -> [f32; 3] {
    [
        if wb[0].is_finite() && wb[0] > 1e-4 { wb[0] } else { 1.0 },
        if wb[1].is_finite() && wb[1] > 1e-4 { wb[1] } else { 1.0 },
        if wb[2].is_finite() && wb[2] > 1e-4 { wb[2] } else { 1.0 },
    ]
}

/// Ratio Corrected Demosaicing (RCD, Luis Sanz Rodríguez) for 2x2 RGB Bayer mosaics.
///
/// Applies temporary `wb_coeffs` scaling so neutral edges stay achromatic (`R ≈ G ≈ B`),
/// keeps negative noise samples intact during interpolation to avoid shadow bias, performs
/// mild green checkerboard debiasing on flat regions, and divides `wb_coeffs` back out so
/// the output stays in camera-native linear RGB space.
pub fn demosaic_rcd_f32(
    width: usize,
    height: usize,
    pattern: BayerPattern,
    bayer: &[f32],
    wb_coeffs: [f32; 3],
    metadata: CameraMetadata,
) -> Result<LinearRgbImage> {
    if width < 2 || height < 2 {
        return Err(MeissaError::InvalidDimensions {
            width,
            height,
            reason: "RCD demosaic requires dimensions >= 2x2".to_string(),
        });
    }
    if bayer.len() != width * height {
        return Err(MeissaError::InvalidDimensions {
            width,
            height,
            reason: format!("buffer length {} does not match {}x{}", bayer.len(), width, height),
        });
    }

    let wb = sanitize_wb(wb_coeffs);
    let inv_wb = [1.0 / wb[0], 1.0 / wb[1], 1.0 / wb[2]];
    let n = width * height;

    // 1. Apply white balance multipliers to mosaic (unclamped to preserve zero-mean noise).
    let mut cfa = vec![0.0_f32; n];
    cfa.par_chunks_mut(width)
        .enumerate()
        .for_each(|(y, out_row)| {
            let src_row = &bayer[y * width..(y + 1) * width];
            for (x, dst) in out_row.iter_mut().enumerate() {
                *dst = src_row[x] * wb[pattern.color_at(y, x).rgb_index()];
            }
        });

    // 2. 3x3 binomial low-pass mosaic L = [1,2,1; 2,4,2; 1,2,1] / 16.
    //    On any uniform RGB color (even saturated), L == (R + 2G + B) / 4 at every Bayer site.
    let mut lpf = vec![0.0_f32; n];
    lpf.par_chunks_mut(width)
        .enumerate()
        .for_each(|(y, out_row)| {
            let yi = y as isize;
            let ym1 = reflect_parity(yi - 1, height) * width;
            let y0 = y * width;
            let yp1 = reflect_parity(yi + 1, height) * width;
            for (x, dst) in out_row.iter_mut().enumerate() {
                let xi = x as isize;
                let xm1 = reflect_parity(xi - 1, width);
                let xp1 = reflect_parity(xi + 1, width);
                *dst = (4.0 * cfa[y0 + x]
                    + 2.0 * (cfa[ym1 + x] + cfa[yp1 + x] + cfa[y0 + xm1] + cfa[y0 + xp1])
                    + (cfa[ym1 + xm1] + cfa[ym1 + xp1] + cfa[yp1 + xm1] + cfa[yp1 + xp1]))
                    * (1.0 / 16.0);
            }
        });

    // 3. 7-tap same-color high-pass directional energies V_raw, H_raw.
    let mut v_raw = vec![0.0_f32; n];
    let mut h_raw = vec![0.0_f32; n];
    v_raw
        .par_chunks_mut(width)
        .zip(h_raw.par_chunks_mut(width))
        .enumerate()
        .for_each(|(y, (vr_row, hr_row))| {
            let yi = y as isize;
            let ym3 = reflect_parity(yi - 3, height) * width;
            let ym2 = reflect_parity(yi - 2, height) * width;
            let ym1 = reflect_parity(yi - 1, height) * width;
            let y0 = y * width;
            let yp1 = reflect_parity(yi + 1, height) * width;
            let yp2 = reflect_parity(yi + 2, height) * width;
            let yp3 = reflect_parity(yi + 3, height) * width;

            for x in 0..width {
                let xi = x as isize;
                let xm3 = reflect_parity(xi - 3, width);
                let xm2 = reflect_parity(xi - 2, width);
                let xm1 = reflect_parity(xi - 1, width);
                let xp1 = reflect_parity(xi + 1, width);
                let xp2 = reflect_parity(xi + 2, width);
                let xp3 = reflect_parity(xi + 3, width);

                let c = cfa[y0 + x];

                let v_hp = cfa[ym2 + x] - 2.0 * c + cfa[yp2 + x];
                let v_lp = cfa[ym3 + x] - 3.0 * cfa[ym1 + x] + 3.0 * cfa[yp1 + x] - cfa[yp3 + x];
                vr_row[x] = v_hp * v_hp + 0.25 * v_lp * v_lp;

                let h_hp = cfa[y0 + xm2] - 2.0 * c + cfa[y0 + xp2];
                let h_lp = cfa[y0 + xm3] - 3.0 * cfa[y0 + xm1] + 3.0 * cfa[y0 + xp1] - cfa[y0 + xp3];
                hr_row[x] = h_hp * h_hp + 0.25 * h_lp * h_lp;
            }
        });

    // Smooth V and H over 3x3 neighborhoods to compute directional blend factor d = V / (V + H).
    let mut vh_dir = vec![0.5_f32; n];
    vh_dir
        .par_chunks_mut(width)
        .enumerate()
        .for_each(|(y, out_row)| {
            let yi = y as isize;
            let ym1 = reflect_parity(yi - 1, height) * width;
            let y0 = y * width;
            let yp1 = reflect_parity(yi + 1, height) * width;
            for (x, dst) in out_row.iter_mut().enumerate() {
                let xi = x as isize;
                let xm1 = reflect_parity(xi - 1, width);
                let xp1 = reflect_parity(xi + 1, width);
                let v_sum = v_raw[ym1 + xm1]
                    + v_raw[ym1 + x]
                    + v_raw[ym1 + xp1]
                    + v_raw[y0 + xm1]
                    + v_raw[y0 + x]
                    + v_raw[y0 + xp1]
                    + v_raw[yp1 + xm1]
                    + v_raw[yp1 + x]
                    + v_raw[yp1 + xp1];
                let h_sum = h_raw[ym1 + xm1]
                    + h_raw[ym1 + x]
                    + h_raw[ym1 + xp1]
                    + h_raw[y0 + xm1]
                    + h_raw[y0 + x]
                    + h_raw[y0 + xp1]
                    + h_raw[yp1 + xm1]
                    + h_raw[yp1 + x]
                    + h_raw[yp1 + xp1];
                *dst = (v_sum + 1e-10) / (v_sum + h_sum + 2e-10);
            }
        });

    // 4. Interpolate green at R and B sites using ratio-corrected directional estimators.
    let mut green = cfa.clone();
    green
        .par_chunks_mut(width)
        .enumerate()
        .for_each(|(y, out_row)| {
            let yi = y as isize;
            let ym3 = reflect_parity(yi - 3, height) * width;
            let ym2 = reflect_parity(yi - 2, height) * width;
            let ym1 = reflect_parity(yi - 1, height) * width;
            let y0 = y * width;
            let yp1 = reflect_parity(yi + 1, height) * width;
            let yp2 = reflect_parity(yi + 2, height) * width;
            let yp3 = reflect_parity(yi + 3, height) * width;

            for (x, dst) in out_row.iter_mut().enumerate() {
                if matches!(pattern.color_at(y, x), ColorChannel::Green1 | ColorChannel::Green2) {
                    continue;
                }
                let xi = x as isize;
                let xm3 = reflect_parity(xi - 3, width);
                let xm2 = reflect_parity(xi - 2, width);
                let xm1 = reflect_parity(xi - 1, width);
                let xp1 = reflect_parity(xi + 1, width);
                let xp2 = reflect_parity(xi + 2, width);
                let xp3 = reflect_parity(xi + 3, width);

                let c = cfa[y0 + x];
                let lc = lpf[y0 + x];

                let estimate = |g_n: f32, l_n: f32| -> f32 {
                    const EPS_R: f32 = 1e-4;
                    let additive = g_n + (lc - l_n);
                    let min_l = lc.min(l_n);
                    let w_ratio = smoothstep(0.0, 2e-3, min_l);
                    if w_ratio <= 0.0 {
                        return additive;
                    }
                    let ratio = ((lc + EPS_R) / (l_n + EPS_R)).clamp(0.25, 4.0);
                    let ratio_est = (g_n + EPS_R) * ratio - EPS_R;
                    additive + (ratio_est - additive) * w_ratio
                };

                let gn_est = estimate(cfa[ym1 + x], lpf[ym1 + x]);
                let gs_est = estimate(cfa[yp1 + x], lpf[yp1 + x]);
                let gw_est = estimate(cfa[y0 + xm1], lpf[y0 + xm1]);
                let ge_est = estimate(cfa[y0 + xp1], lpf[y0 + xp1]);

                const EPS_G: f32 = 1e-6;
                let grad_n = (c - cfa[ym2 + x]).abs() + (cfa[ym1 + x] - cfa[ym3 + x]).abs() + EPS_G;
                let grad_s = (c - cfa[yp2 + x]).abs() + (cfa[yp1 + x] - cfa[yp3 + x]).abs() + EPS_G;
                let grad_w = (c - cfa[y0 + xm2]).abs() + (cfa[y0 + xm1] - cfa[y0 + xm3]).abs() + EPS_G;
                let grad_e = (c - cfa[y0 + xp2]).abs() + (cfa[y0 + xp1] - cfa[y0 + xp3]).abs() + EPS_G;

                let gv = (gn_est * grad_s + gs_est * grad_n) / (grad_n + grad_s);
                let gh = (gw_est * grad_e + ge_est * grad_w) / (grad_w + grad_e);
                let d = vh_dir[y0 + x];
                *dst = d * gh + (1.0 - d) * gv;
            }
        });

    // 5. Mild checkerboard debias on interpolated green pixels in flat areas.
    let green_pre = green.clone();
    green
        .par_chunks_mut(width)
        .enumerate()
        .for_each(|(y, out_row)| {
            let yi = y as isize;
            let ym2 = reflect_parity(yi - 2, height) * width;
            let ym1 = reflect_parity(yi - 1, height) * width;
            let y0 = y * width;
            let yp1 = reflect_parity(yi + 1, height) * width;
            let yp2 = reflect_parity(yi + 2, height) * width;

            for (x, dst) in out_row.iter_mut().enumerate() {
                if matches!(pattern.color_at(y, x), ColorChannel::Green1 | ColorChannel::Green2) {
                    continue;
                }
                let d = vh_dir[y0 + x];
                // Only apply in relatively isotropic (flat) regions so crisp edges remain untouched.
                let flat_w = 1.0 - smoothstep(0.12, 0.35, (d - 0.5).abs());
                if flat_w <= 0.0 {
                    continue;
                }
                let xi = x as isize;
                let xm2 = reflect_parity(xi - 2, width);
                let xm1 = reflect_parity(xi - 1, width);
                let xp1 = reflect_parity(xi + 1, width);
                let xp2 = reflect_parity(xi + 2, width);

                // 5x5 binomial alternating-sign high-pass filter (weights 1, 4, 6, 4, 1 / 256).
                const B: [f32; 5] = [1.0, 4.0, 6.0, 4.0, 1.0];
                let rows = [ym2, ym1, y0, yp1, yp2];
                let cols = [xm2, xm1, x, xp1, xp2];
                let mut cb = 0.0_f32;
                for (ry, &row_off) in rows.iter().enumerate() {
                    let wy = B[ry];
                    for (cx, &col) in cols.iter().enumerate() {
                        let sign = if (ry + cx).is_multiple_of(2) { 1.0 } else { -1.0 };
                        cb += sign * wy * B[cx] * green_pre[row_off + col];
                    }
                }
                cb *= 1.0 / 256.0;
                *dst = green_pre[y0 + x] - 0.5 * flat_w * cb;
            }
        });

    // 6. Initialize R and B planes with native samples; interpolate R at B and B at R diagonally.
    let mut red = vec![0.0_f32; n];
    let mut blue = vec![0.0_f32; n];

    red.par_chunks_mut(width)
        .zip(blue.par_chunks_mut(width))
        .enumerate()
        .for_each(|(y, (r_row, b_row))| {
            let yi = y as isize;
            let ym1 = reflect_parity(yi - 1, height) * width;
            let y0 = y * width;
            let yp1 = reflect_parity(yi + 1, height) * width;

            for x in 0..width {
                let xi = x as isize;
                let xm1 = reflect_parity(xi - 1, width);
                let xp1 = reflect_parity(xi + 1, width);

                match pattern.color_at(y, x) {
                    ColorChannel::Red => {
                        r_row[x] = cfa[y0 + x];
                        let nw = cfa[ym1 + xm1] - green[ym1 + xm1];
                        let ne = cfa[ym1 + xp1] - green[ym1 + xp1];
                        let sw = cfa[yp1 + xm1] - green[yp1 + xm1];
                        let se = cfa[yp1 + xp1] - green[yp1 + xp1];
                        const EPS_PQ: f32 = 1e-6;
                        let gp = (cfa[ym1 + xm1] - cfa[yp1 + xp1]).abs() + (green[ym1 + xm1] - green[yp1 + xp1]).abs() + EPS_PQ;
                        let gq = (cfa[ym1 + xp1] - cfa[yp1 + xm1]).abs() + (green[ym1 + xp1] - green[yp1 + xm1]).abs() + EPS_PQ;
                        let diff = (0.5 * (nw + se) * gq + 0.5 * (ne + sw) * gp) / (gp + gq);
                        b_row[x] = green[y0 + x] + diff;
                    }
                    ColorChannel::Blue => {
                        b_row[x] = cfa[y0 + x];
                        let nw = cfa[ym1 + xm1] - green[ym1 + xm1];
                        let ne = cfa[ym1 + xp1] - green[ym1 + xp1];
                        let sw = cfa[yp1 + xm1] - green[yp1 + xm1];
                        let se = cfa[yp1 + xp1] - green[yp1 + xp1];
                        const EPS_PQ: f32 = 1e-6;
                        let gp = (cfa[ym1 + xm1] - cfa[yp1 + xp1]).abs() + (green[ym1 + xm1] - green[yp1 + xp1]).abs() + EPS_PQ;
                        let gq = (cfa[ym1 + xp1] - cfa[yp1 + xm1]).abs() + (green[ym1 + xp1] - green[yp1 + xm1]).abs() + EPS_PQ;
                        let diff = (0.5 * (nw + se) * gq + 0.5 * (ne + sw) * gp) / (gp + gq);
                        r_row[x] = green[y0 + x] + diff;
                    }
                    ColorChannel::Green1 | ColorChannel::Green2 => {}
                }
            }
        });

    // 7. Interpolate R and B at G sites using axial color-difference weighting by V/H direction,
    //    then undo temporary white balance multipliers.
    let mut out = vec![0.0_f32; n * 3];
    out.par_chunks_mut(width * 3)
        .enumerate()
        .for_each(|(y, out_row)| {
            let yi = y as isize;
            let ym1 = reflect_parity(yi - 1, height) * width;
            let y0 = y * width;
            let yp1 = reflect_parity(yi + 1, height) * width;

            for x in 0..width {
                let (r_wb, g_wb, b_wb) = match pattern.color_at(y, x) {
                    ColorChannel::Red | ColorChannel::Blue => (red[y0 + x], green[y0 + x], blue[y0 + x]),
                    ColorChannel::Green1 | ColorChannel::Green2 => {
                        let xi = x as isize;
                        let xm1 = reflect_parity(xi - 1, width);
                        let xp1 = reflect_parity(xi + 1, width);
                        let g_c = green[y0 + x];
                        let d = vh_dir[y0 + x];

                        let rv = 0.5 * ((red[ym1 + x] - green[ym1 + x]) + (red[yp1 + x] - green[yp1 + x]));
                        let rh = 0.5 * ((red[y0 + xm1] - green[y0 + xm1]) + (red[y0 + xp1] - green[y0 + xp1]));
                        let bv = 0.5 * ((blue[ym1 + x] - green[ym1 + x]) + (blue[yp1 + x] - green[yp1 + x]));
                        let bh = 0.5 * ((blue[y0 + xm1] - green[y0 + xm1]) + (blue[y0 + xp1] - green[y0 + xp1]));

                        (g_c + d * rh + (1.0 - d) * rv, g_c, g_c + d * bh + (1.0 - d) * bv)
                    }
                };

                let o = x * 3;
                out_row[o] = (r_wb * inv_wb[0]).max(0.0);
                out_row[o + 1] = (g_wb * inv_wb[1]).max(0.0);
                out_row[o + 2] = (b_wb * inv_wb[2]).max(0.0);
            }
        });

    Ok(LinearRgbImage {
        width,
        height,
        data: out,
        metadata,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demosaic::malvar::demosaic_malvar_f32;
    use approx::assert_relative_eq;

    #[test]
    fn rcd_reconstructs_flat_rgb_all_patterns() {
        let color = [0.75_f32, 0.42_f32, 0.25_f32];
        let wb = [2.0_f32, 1.0, 1.6];
        let (w, h) = (32, 32);
        for pat in [
            BayerPattern::Rggb,
            BayerPattern::Bggr,
            BayerPattern::Grbg,
            BayerPattern::Gbrg,
        ] {
            let mut bayer = vec![0.0_f32; w * h];
            for y in 0..h {
                for x in 0..w {
                    bayer[y * w + x] = color[pat.color_at(y, x).rgb_index()];
                }
            }
            let rgb = demosaic_rcd_f32(w, h, pat, &bayer, wb, CameraMetadata::default()).unwrap();
            for p in rgb.data.as_chunks::<3>().0 {
                assert_relative_eq!(p[0], color[0], epsilon = 1e-4);
                assert_relative_eq!(p[1], color[1], epsilon = 1e-4);
                assert_relative_eq!(p[2], color[2], epsilon = 1e-4);
            }
        }
    }

    #[test]
    fn rcd_smooth_gradient_and_high_contrast_edge_vs_malvar() {
        let (w, h) = (96, 96);
        // Smooth gradient
        let r_fn = |_y: usize, x: usize| 0.15 + 0.55 * (x as f32 / w as f32);
        let g_fn = |y: usize, _x: usize| 0.15 + 0.55 * (y as f32 / h as f32);
        let b_fn = |y: usize, x: usize| 0.65 - 0.35 * ((x + y) as f32 / (w + h) as f32);

        let mut grad = vec![0.0_f32; w * h];
        for y in 0..h {
            for x in 0..w {
                grad[y * w + x] = match BayerPattern::Rggb.color_at(y, x) {
                    ColorChannel::Red => r_fn(y, x),
                    ColorChannel::Green1 | ColorChannel::Green2 => g_fn(y, x),
                    ColorChannel::Blue => b_fn(y, x),
                };
            }
        }
        let rgb_grad = demosaic_rcd_f32(w, h, BayerPattern::Rggb, &grad, [1.0; 3], CameraMetadata::default()).unwrap();
        let mut max_err = 0.0_f32;
        for y in 4..(h - 4) {
            for x in 4..(w - 4) {
                let p = rgb_grad.pixel(y, x);
                max_err = max_err
                    .max((p[0] - r_fn(y, x)).abs())
                    .max((p[1] - g_fn(y, x)).abs())
                    .max((p[2] - b_fn(y, x)).abs());
            }
        }
        assert!(max_err < 0.01, "expected small gradient error, got {max_err}");

        // Sharp achromatic vertical-edge stripes (near Nyquist) where RCD reduces false color vs Malvar.
        let mut edge = vec![0.0_f32; w * h];
        let gt = |x: usize| -> f32 {
            if (x / 2).is_multiple_of(2) { 0.85 } else { 0.10 }
        };
        for y in 0..h {
            for x in 0..w {
                edge[y * w + x] = gt(x);
            }
        }
        let rcd = demosaic_rcd_f32(w, h, BayerPattern::Rggb, &edge, [1.0; 3], CameraMetadata::default()).unwrap();
        let malvar = demosaic_malvar_f32(w, h, BayerPattern::Rggb, &edge, CameraMetadata::default()).unwrap();

        let chroma_err = |img: &LinearRgbImage| -> f64 {
            let mut acc = 0.0_f64;
            let mut cnt = 0usize;
            for y in 8..(h - 8) {
                for x in 8..(w - 8) {
                    let p = img.pixel(y, x);
                    acc += ((p[0] - p[1]).abs() + (p[2] - p[1]).abs()) as f64;
                    cnt += 1;
                }
            }
            acc / cnt as f64
        };

        let c_rcd = chroma_err(&rcd);
        let c_mal = chroma_err(&malvar);
        assert!(
            c_rcd <= c_mal,
            "expected RCD false color ({c_rcd:.5}) <= Malvar ({c_mal:.5})"
        );
    }
}
