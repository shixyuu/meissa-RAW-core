use rayon::prelude::*;

use crate::demosaic::reflect_parity;
use crate::error::{MeissaError, Result};
use crate::image::{BayerPattern, CameraMetadata, ColorChannel, LinearRgbImage};

/// Malvar-He-Cutler (2004) 5x5 gradient-corrected linear Bayer demosaicing.
///
/// Input `bayer` is normalized linear sensor data (`width * height`, nominal `0.0..=1.0`,
/// negative noise samples allowed). Output is clamped to `>= 0.0` while preserving HDR values `> 1.0`.
pub fn demosaic_malvar_f32(
    width: usize,
    height: usize,
    pattern: BayerPattern,
    bayer: &[f32],
    metadata: CameraMetadata,
) -> Result<LinearRgbImage> {
    if width < 2 || height < 2 {
        return Err(MeissaError::InvalidDimensions {
            width,
            height,
            reason: "Malvar demosaic requires dimensions >= 2x2".to_string(),
        });
    }
    if bayer.len() != width * height {
        return Err(MeissaError::InvalidDimensions {
            width,
            height,
            reason: format!("buffer length {} does not match {}x{}", bayer.len(), width, height),
        });
    }

    let [r_off, _, _, _] = pattern.rggb_offsets();
    let red_row_parity = r_off.0;

    let mut out = vec![0.0_f32; width * height * 3];

    out.par_chunks_mut(width * 3)
        .enumerate()
        .for_each(|(y, out_row)| {
            let yi = y as isize;
            let ym2 = reflect_parity(yi - 2, height) * width;
            let ym1 = reflect_parity(yi - 1, height) * width;
            let y0 = y * width;
            let yp1 = reflect_parity(yi + 1, height) * width;
            let yp2 = reflect_parity(yi + 2, height) * width;

            for x in 0..width {
                let xi = x as isize;
                let xm2 = reflect_parity(xi - 2, width);
                let xm1 = reflect_parity(xi - 1, width);
                let xp1 = reflect_parity(xi + 1, width);
                let xp2 = reflect_parity(xi + 2, width);

                let c = bayer[y0 + x];

                let n2 = bayer[ym2 + x];
                let s2 = bayer[yp2 + x];
                let w2 = bayer[y0 + xm2];
                let e2 = bayer[y0 + xp2];

                let n1 = bayer[ym1 + x];
                let s1 = bayer[yp1 + x];
                let w1 = bayer[y0 + xm1];
                let e1 = bayer[y0 + xp1];

                let nw = bayer[ym1 + xm1];
                let ne = bayer[ym1 + xp1];
                let sw = bayer[yp1 + xm1];
                let se = bayer[yp1 + xp1];

                let (r, g, b) = match pattern.color_at(y, x) {
                    ColorChannel::Red => {
                        let g = (4.0 * c + 2.0 * (n1 + s1 + w1 + e1) - (n2 + s2 + w2 + e2)) * 0.125;
                        let b = (6.0 * c + 2.0 * (nw + ne + sw + se) - 1.5 * (n2 + s2 + w2 + e2)) * 0.125;
                        (c, g, b)
                    }
                    ColorChannel::Blue => {
                        let g = (4.0 * c + 2.0 * (n1 + s1 + w1 + e1) - (n2 + s2 + w2 + e2)) * 0.125;
                        let r = (6.0 * c + 2.0 * (nw + ne + sw + se) - 1.5 * (n2 + s2 + w2 + e2)) * 0.125;
                        (r, g, c)
                    }
                    ColorChannel::Green1 | ColorChannel::Green2 => {
                        let horiz = (5.0 * c + 4.0 * (w1 + e1) - (w2 + e2 + nw + ne + sw + se) + 0.5 * (n2 + s2)) * 0.125;
                        let vert = (5.0 * c + 4.0 * (n1 + s1) - (n2 + s2 + nw + ne + sw + se) + 0.5 * (w2 + e2)) * 0.125;
                        if (y & 1) == red_row_parity {
                            (horiz, c, vert)
                        } else {
                            (vert, c, horiz)
                        }
                    }
                };

                let o = x * 3;
                out_row[o] = r.max(0.0);
                out_row[o + 1] = g.max(0.0);
                out_row[o + 2] = b.max(0.0);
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
    use approx::assert_relative_eq;

    #[test]
    fn malvar_reconstructs_flat_rgb_all_patterns() {
        let color = [0.8_f32, 0.45_f32, 0.2_f32];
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
            let rgb = demosaic_malvar_f32(w, h, pat, &bayer, CameraMetadata::default()).unwrap();
            for p in rgb.data.as_chunks::<3>().0 {
                assert_relative_eq!(p[0], color[0], epsilon = 1e-5);
                assert_relative_eq!(p[1], color[1], epsilon = 1e-5);
                assert_relative_eq!(p[2], color[2], epsilon = 1e-5);
            }
        }
    }

    #[test]
    fn malvar_smooth_gradient_low_error() {
        let (w, h) = (64, 64);
        let r_fn = |_y: usize, x: usize| 0.2 + 0.5 * (x as f32 / w as f32);
        let g_fn = |y: usize, _x: usize| 0.1 + 0.6 * (y as f32 / h as f32);
        let b_fn = |y: usize, x: usize| 0.7 - 0.4 * ((x + y) as f32 / (w + h) as f32);

        let mut bayer = vec![0.0_f32; w * h];
        for y in 0..h {
            for x in 0..w {
                bayer[y * w + x] = match BayerPattern::Rggb.color_at(y, x) {
                    ColorChannel::Red => r_fn(y, x),
                    ColorChannel::Green1 | ColorChannel::Green2 => g_fn(y, x),
                    ColorChannel::Blue => b_fn(y, x),
                };
            }
        }
        let rgb = demosaic_malvar_f32(w, h, BayerPattern::Rggb, &bayer, CameraMetadata::default()).unwrap();
        let mut max_err = 0.0_f32;
        for y in 3..(h - 3) {
            for x in 3..(w - 3) {
                let p = rgb.pixel(y, x);
                max_err = max_err
                    .max((p[0] - r_fn(y, x)).abs())
                    .max((p[1] - g_fn(y, x)).abs())
                    .max((p[2] - b_fn(y, x)).abs());
            }
        }
        assert!(max_err < 1e-4, "expected tiny error on linear gradient, got {max_err}");
    }
}
