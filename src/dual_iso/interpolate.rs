use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::dual_iso::calibrate::DualIsoCalibration;
use crate::image::BayerFrame;

/// Missing-row interpolation method for Magic Lantern Dual ISO reconstruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum InterpolationMethod {
    /// 5-direction edge-directed interpolation using 3-tap horizontal matching.
    #[default]
    EdgeDirected,
    /// 4-point Catmull-Rom vertical interpolation with overshoot clamping.
    Mean23,
}

/// Builds normalized High-ISO and Low-ISO Bayer fields (in Low-ISO linear units where
/// `1.0 = white_low - black_low`), filling missing rows according to `method`.
pub fn build_interpolated_fields(
    frame: &BayerFrame,
    cal: &DualIsoCalibration,
    method: InterpolationMethod,
) -> (Vec<f32>, Vec<f32>, Vec<bool>) {
    let w = frame.width;
    let h = frame.height;
    let phase = (cal.phase & 3) as usize;

    let mut inv_low = [0.0_f32; 4];
    let mut inv_high = [0.0_f32; 4];
    for pos in 0..4 {
        let range_lo = cal.white_low[pos] - cal.black_low[pos];
        inv_low[pos] = 1.0 / range_lo;
        inv_high[pos] = 1.0 / (range_lo * cal.gain[pos]);
    }

    let is_bright_row: Vec<bool> = (0..h).map(|y| ((y + 4 - phase) & 3) < 2).collect();

    let mut high_field = vec![0.0_f32; w * h];
    let mut low_field = vec![0.0_f32; w * h];

    // Step 1: Normalize native known rows into Low-ISO linear units (unclamped to preserve zero-mean noise).
    high_field
        .par_chunks_mut(w)
        .zip(low_field.par_chunks_mut(w))
        .enumerate()
        .for_each(|(y, (hi_row, lo_row))| {
            let src_row = &frame.data[y * w..(y + 1) * w];
            let ry = (y & 1) << 1;
            if is_bright_row[y] {
                for x in 0..w {
                    let pos = ry | (x & 1);
                    hi_row[x] = (src_row[x] - cal.black_high[pos]) * inv_high[pos];
                }
            } else {
                for x in 0..w {
                    let pos = ry | (x & 1);
                    lo_row[x] = (src_row[x] - cal.black_low[pos]) * inv_low[pos];
                }
            }
        });

    // Step 2: Fill missing rows from known rows of matching Bayer parity.
    let high_src = high_field.clone();
    high_field
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            if !is_bright_row[y] {
                fill_missing_row(&high_src, w, h, y, out_row, method);
            }
        });

    let low_src = low_field.clone();
    low_field
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            if is_bright_row[y] {
                fill_missing_row(&low_src, w, h, y, out_row, method);
            }
        });

    (high_field, low_field, is_bright_row)
}

/// Steps `x + dx` while clamping inward by steps of 2 so horizontal Bayer parity is preserved.
#[inline]
fn clamp_same_parity_x(x: usize, dx: isize, w: usize) -> usize {
    let mut nx = x as isize + dx;
    while nx < 0 {
        nx += 2;
    }
    while nx >= w as isize {
        nx -= 2;
    }
    nx as usize
}

/// Returns `(up_row, dn_row)` at `y - 2` and `y + 2`, clamped to the nearest known matching row.
#[inline]
fn known_row_pair(y: usize, h: usize) -> (usize, usize) {
    let up = if y >= 2 { y - 2 } else { (y + 2).min(h - 1) };
    let dn = if y + 2 < h { y + 2 } else { y.saturating_sub(2) };
    (up, dn)
}

fn fill_missing_row(
    src: &[f32],
    w: usize,
    h: usize,
    y: usize,
    out_row: &mut [f32],
    method: InterpolationMethod,
) {
    let (y_u1, y_d1) = known_row_pair(y, h);
    let r_u1 = &src[y_u1 * w..(y_u1 + 1) * w];
    let r_d1 = &src[y_d1 * w..(y_d1 + 1) * w];

    match method {
        InterpolationMethod::Mean23 => {
            let y_u2 = if y >= 6 { y - 6 } else { y_u1 };
            let y_d2 = if y + 6 < h { y + 6 } else { y_d1 };
            let r_u2 = &src[y_u2 * w..(y_u2 + 1) * w];
            let r_d2 = &src[y_d2 * w..(y_d2 + 1) * w];

            for x in 0..w {
                let u1 = r_u1[x];
                let d1 = r_d1[x];
                let u2 = r_u2[x];
                let d2 = r_d2[x];
                let cubic = (-u2 + 9.0 * u1 + 9.0 * d1 - d2) * (1.0 / 16.0);
                let lo = u1.min(d1);
                let hi = u1.max(d1);
                let overshoot = 0.15 * (hi - lo);
                out_row[x] = cubic.clamp(lo - overshoot, hi + overshoot);
            }
        }
        InterpolationMethod::EdgeDirected => {
            const DIRS: [isize; 5] = [-4, -2, 0, 2, 4];
            const EPS: f32 = 1e-10;

            for x in 0..w {
                let mut w_sum = 0.0_f32;
                let mut v_sum = 0.0_f32;

                for &d in &DIRS {
                    let xu = clamp_same_parity_x(x, -d, w);
                    let xd = clamp_same_parity_x(x, d, w);

                    let a = r_u1[xu];
                    let b = r_d1[xd];
                    let diff_c = a - b;

                    let xul = clamp_same_parity_x(xu, -2, w);
                    let xdl = clamp_same_parity_x(xd, -2, w);
                    let diff_l = r_u1[xul] - r_d1[xdl];

                    let xur = clamp_same_parity_x(xu, 2, w);
                    let xdr = clamp_same_parity_x(xd, 2, w);
                    let diff_r = r_u1[xur] - r_d1[xdr];

                    let cost = (diff_c * diff_c + 0.5 * (diff_l * diff_l + diff_r * diff_r))
                        * (1.0 + 0.08 * (d.unsigned_abs() as f32));
                    let wt = 1.0 / (EPS + cost * cost);
                    w_sum += wt;
                    v_sum += wt * 0.5 * (a + b);
                }

                out_row[x] = if w_sum > 0.0 {
                    v_sum / w_sum
                } else {
                    0.5 * (r_u1[x] + r_d1[x])
                };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dual_iso::calibrate::calibrate_dual_iso;
    use crate::image::{BayerPattern, CameraMetadata};

    #[test]
    fn edge_directed_beats_vertical_on_diagonal_edge() {
        let (w, h) = (96, 96);
        let bl = 1000.0_f32;
        let wl = 15000.0_f32;
        let gain = 4.0_f32;
        let phase = 0usize;

        let scene = |y: usize, x: usize| -> f32 {
            // Sharp diagonal edge along x == y.
            if x > y { 0.18 } else { 0.03 }
        };

        let mut data = vec![0.0_f32; w * h];
        let mut gt = vec![0.0_f32; w * h];
        for y in 0..h {
            let is_bright = ((y + 4 - phase) % 4) < 2;
            for x in 0..w {
                let s = scene(y, x);
                gt[y * w + x] = s;
                data[y * w + x] = if is_bright {
                    bl + s * (wl - bl) * gain
                } else {
                    bl + s * (wl - bl)
                };
            }
        }

        let frame = BayerFrame {
            width: w,
            height: h,
            pattern: BayerPattern::Rggb,
            data,
            black_level: [bl; 4],
            white_level: [wl; 4],
            optical_black_by_phase: None,
            sensor_bps: 14,
            metadata: CameraMetadata::default(),
        };
        let cal = calibrate_dual_iso(&frame, phase as u8, Some(2.0)).unwrap();

        let (hi_edge, _, is_bright) =
            build_interpolated_fields(&frame, &cal, InterpolationMethod::EdgeDirected);
        let (hi_vert, _, _) =
            build_interpolated_fields(&frame, &cal, InterpolationMethod::Mean23);

        let mut err_edge = 0.0_f64;
        let mut err_vert = 0.0_f64;
        let mut count = 0usize;
        for y in 8..(h - 8) {
            if is_bright[y] {
                continue;
            }
            for x in 8..(w - 8) {
                let g = gt[y * w + x] as f64;
                err_edge += (hi_edge[y * w + x] as f64 - g).powi(2);
                err_vert += (hi_vert[y * w + x] as f64 - g).powi(2);
                count += 1;
            }
        }
        let rmse_edge = (err_edge / count as f64).sqrt();
        let rmse_vert = (err_vert / count as f64).sqrt();
        assert!(
            rmse_edge < rmse_vert,
            "expected EdgeDirected RMSE ({rmse_edge:.5}) < Mean23 RMSE ({rmse_vert:.5})"
        );
    }
}
