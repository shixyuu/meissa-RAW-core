use serde::{Deserialize, Serialize};

use crate::dual_iso::detect::median;
use crate::error::{MeissaError, Result};
use crate::image::BayerFrame;

/// Per-ISO black/white levels, gain multipliers, and noise calibration for Dual ISO decoding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DualIsoCalibration {
    pub phase: u8,
    /// Global estimated EV gap (`log2(median_gain)`).
    pub ev_gap: f32,
    /// Linear gain ratio `High / Low` per 2x2 Bayer cell position.
    pub gain: [f32; 4],
    /// High-ISO black level per 2x2 Bayer cell position (sensor ADU).
    pub black_high: [f32; 4],
    /// Low-ISO black level per 2x2 Bayer cell position (sensor ADU).
    pub black_low: [f32; 4],
    /// High-ISO white level per 2x2 Bayer cell position (sensor ADU).
    pub white_high: [f32; 4],
    /// Low-ISO white level per 2x2 Bayer cell position (sensor ADU).
    pub white_low: [f32; 4],
    /// Estimated normalized Low-ISO shadow read-noise standard deviation.
    pub shadow_sigma_low: f32,
}

/// Calibrates Dual ISO gain, black levels, white levels, and Low-ISO shadow noise.
pub fn calibrate_dual_iso(
    frame: &BayerFrame,
    phase: u8,
    override_ev: Option<f32>,
) -> Result<DualIsoCalibration> {
    if frame.height < 8 || frame.width < 8 {
        return Err(MeissaError::InvalidDimensions {
            width: frame.width,
            height: frame.height,
            reason: "Dual ISO calibration requires dimensions >= 8x8".to_string(),
        });
    }

    let phase_u = (phase & 3) as usize;
    let mut black_low = frame.black_level;
    let mut black_high = frame.black_level;

    if let Some(ob) = frame.optical_black_by_phase {
        for (pos, (bh, bl)) in black_high.iter_mut().zip(black_low.iter_mut()).enumerate() {
            let row_parity = pos >> 1;
            let p_hi = if (phase_u & 1) == row_parity {
                phase_u
            } else {
                (phase_u + 1) & 3
            };
            let p_lo = if ((phase_u + 2) & 1) == row_parity {
                (phase_u + 2) & 3
            } else {
                (phase_u + 3) & 3
            };
            *bh = ob[p_hi][pos];
            *bl = ob[p_lo][pos];
        }
    }

    let white_high = refine_white_levels(frame, phase_u, true);
    let white_low = refine_white_levels(frame, phase_u, false);

    // Collect regression pairs per Bayer cell position.
    let mut pairs = collect_pairs(frame, phase_u, &black_low, &white_low, &white_high, 0.15);
    let total_pairs: usize = pairs.iter().map(Vec::len).sum();
    if total_pairs < 64 {
        pairs = collect_pairs(frame, phase_u, &black_low, &white_low, &white_high, 0.30);
    }

    let init_black_high = black_high;
    let mut gain = [1.0_f32; 4];
    let mut valid_gains = Vec::new();
    let mut channel_counts = [0usize; 4];

    for pos in 0..4 {
        let pts = &pairs[pos];
        channel_counts[pos] = pts.len();
        if pts.is_empty() {
            continue;
        }

        if let Some(ev) = override_ev {
            let g = 2.0_f32.powf(ev);
            let mut offsets: Vec<f32> = pts.iter().map(|&(dx, y)| y - g * dx).collect();
            gain[pos] = g;
            black_high[pos] = median(&mut offsets)
                .clamp((init_black_high[pos] - 128.0).max(0.0), init_black_high[pos] + 128.0);
            valid_gains.push(g);
        } else if pts.len() >= 16 {
            let (g, b_hi) = fit_huber_line(pts, init_black_high[pos]);
            if g.is_finite() && g > 0.5 && g < 64.0 {
                gain[pos] = g;
                black_high[pos] = b_hi
                    .clamp((init_black_high[pos] - 128.0).max(0.0), init_black_high[pos] + 128.0);
                if pts.len() >= 32 {
                    valid_gains.push(g);
                }
            }
        }
    }

    let gain_global = if let Some(ev) = override_ev {
        2.0_f32.powf(ev)
    } else if !valid_gains.is_empty() {
        median(&mut valid_gains)
    } else {
        // Last-resort median ratio across all collected points.
        let mut all_ratios = Vec::new();
        for pos in 0..4 {
            for &(dx, y) in &pairs[pos] {
                let r = (y - init_black_high[pos]) / dx;
                if r.is_finite() && r > 0.5 && r < 64.0 {
                    all_ratios.push(r);
                }
            }
        }
        if all_ratios.is_empty() {
            return Err(MeissaError::CalibrationFailed(
                "insufficient unclipped flat pixels to calibrate Dual ISO gain".to_string(),
            ));
        }
        median(&mut all_ratios)
    };

    if !gain_global.is_finite() || gain_global <= 0.5 {
        return Err(MeissaError::CalibrationFailed(format!(
            "invalid global Dual ISO gain: {gain_global}"
        )));
    }

    // Clamp or fall back per-channel gain if sample count is low or deviation exceeds 12%.
    for pos in 0..4 {
        let too_few = channel_counts[pos] < 32;
        let deviant = override_ev.is_none()
            && ((gain[pos] - gain_global).abs() / gain_global > 0.12 || gain[pos] <= 0.5);
        if too_few || deviant {
            gain[pos] = gain_global;
            if !pairs[pos].is_empty() {
                let mut offsets: Vec<f32> =
                    pairs[pos].iter().map(|&(dx, y)| y - gain_global * dx).collect();
                black_high[pos] = median(&mut offsets)
                    .clamp((init_black_high[pos] - 128.0).max(0.0), init_black_high[pos] + 128.0);
            } else {
                black_high[pos] = init_black_high[pos];
            }
        }
    }

    for pos in 0..4 {
        if white_high[pos] <= black_high[pos] + 1.0 || white_low[pos] <= black_low[pos] + 1.0 {
            return Err(MeissaError::CalibrationFailed(format!(
                "degenerate black/white range at Bayer position {pos}"
            )));
        }
    }

    let shadow_sigma_low = estimate_shadow_sigma_low(frame, phase_u, &black_low, &white_low);
    let mut g_sorted = gain;
    let med_gain = median(&mut g_sorted);

    Ok(DualIsoCalibration {
        phase: phase_u as u8,
        ev_gap: med_gain.log2(),
        gain,
        black_high,
        black_low,
        white_high,
        white_low,
        shadow_sigma_low,
    })
}

fn refine_white_levels(frame: &BayerFrame, phase: usize, want_bright: bool) -> [f32; 4] {
    let w = frame.width;
    let h = frame.height;
    let mut white = frame.white_level;
    let mut bins: [Vec<f32>; 4] = Default::default();

    // Subsample large frames to keep white-level inspection cheap.
    let total = w * h / 8;
    let x_step = if total > 200_000 { 4 } else { 1 };
    let y_step = if total > 200_000 { 2 } else { 1 };

    let mut y = 0usize;
    while y < h {
        let is_bright = ((y + 4 - phase) & 3) < 2;
        if is_bright == want_bright {
            let ry = (y & 1) << 1;
            let row = &frame.data[y * w..(y + 1) * w];
            let mut x = 0usize;
            while x < w {
                let pos = ry | (x & 1);
                bins[pos].push(row[x]);
                x += x_step;
            }
        }
        y += y_step;
    }

    for pos in 0..4 {
        let vals = &mut bins[pos];
        if vals.len() < 64 {
            continue;
        }
        let meta_w = frame.white_level[pos];
        let q_idx = ((vals.len() as f64) * 0.9998).floor() as usize;
        let q_idx = q_idx.min(vals.len() - 1);
        let (_, &mut obs_max, _) = vals.select_nth_unstable_by(q_idx, |a, b| a.total_cmp(b));

        // Require both near-white magnitude AND a real saturation pile-up before lowering metadata white.
        if obs_max > 0.70 * meta_w && obs_max < meta_w {
            let pile_count = vals.iter().filter(|&&v| v >= obs_max - 2.0).count();
            let min_pile = ((vals.len() as f64 * 0.0005).ceil() as usize).max(4);
            if pile_count >= min_pile {
                white[pos] = obs_max;
            }
        }
    }

    white
}

fn collect_pairs(
    frame: &BayerFrame,
    phase: usize,
    black_low: &[f32; 4],
    white_low: &[f32; 4],
    white_high: &[f32; 4],
    flat_tol: f32,
) -> [Vec<(f32, f32)>; 4] {
    let w = frame.width;
    let h = frame.height;
    let mut pairs: [Vec<(f32, f32)>; 4] = Default::default();

    let approx_pixels = (w * (h - 8)) / 2;
    let x_step = if approx_pixels > 160_000 { 4 } else { 1 };
    let cap_per_channel = 16_384usize;

    for y in 2..(h - 2) {
        if ((y + 4 - phase) & 3) >= 2 {
            continue;
        }
        let ry = (y & 1) << 1;
        let row = &frame.data[y * w..(y + 1) * w];
        let row_up = &frame.data[(y - 2) * w..(y - 1) * w];
        let row_dn = &frame.data[(y + 2) * w..(y + 3) * w];

        let mut x = 0usize;
        while x < w {
            let pos = ry | (x & 1);
            if pairs[pos].len() < cap_per_channel {
                let bl_l = black_low[pos];
                let wl_l = white_low[pos];
                let wl_h = white_high[pos];
                let margin = (0.003 * (wl_l - bl_l)).max(16.0);

                let y_raw = row[x];
                let d0 = row_up[x];
                let d1 = row_dn[x];
                if y_raw < 0.85 * wl_h && d0 < 0.85 * wl_l && d1 < 0.85 * wl_l {
                    let dx = 0.5 * (d0 + d1) - bl_l;
                    if dx > margin && (d0 - d1).abs() < flat_tol * (dx + 32.0) {
                        pairs[pos].push((dx, y_raw));
                    }
                }
            }
            x += x_step;
        }
    }

    pairs
}

fn fit_huber_line(pts: &[(f32, f32)], init_black_high: f32) -> (f32, f32) {
    let mut ratios: Vec<f32> = pts
        .iter()
        .map(|&(dx, y)| (y - init_black_high) / dx)
        .filter(|r| r.is_finite() && *r > 0.5 && *r < 64.0)
        .collect();
    if ratios.is_empty() {
        return (1.0, init_black_high);
    }

    let mut slope = median(&mut ratios);
    let mut intercept = init_black_high;

    // If the scene spans a narrow brightness range (flat field), slope and intercept are
    // collinear; hold black_high at the optical/metadata initial value and use median ratio.
    let mean_x = pts.iter().map(|&(dx, _)| dx as f64).sum::<f64>() / pts.len() as f64;
    let var_x = pts
        .iter()
        .map(|&(dx, _)| {
            let d = dx as f64 - mean_x;
            d * d
        })
        .sum::<f64>()
        / pts.len() as f64;
    if var_x < 100.0 {
        return (slope, init_black_high);
    }

    let mut abs_resids = Vec::with_capacity(pts.len());
    for _ in 0..6 {
        abs_resids.clear();
        for &(dx, y) in pts {
            abs_resids.push((y - (slope * dx + intercept)).abs());
        }
        let mad = median(&mut abs_resids);
        let delta = (2.0 * mad).max(4.0) as f64;

        let mut sw = 0.0_f64;
        let mut sx = 0.0_f64;
        let mut sy = 0.0_f64;
        let mut sxx = 0.0_f64;
        let mut sxy = 0.0_f64;

        for &(dx, y) in pts {
            let x = dx as f64;
            let yv = y as f64;
            let r = (yv - (slope as f64 * x + intercept as f64)).abs();
            let w = if r <= delta { 1.0 } else { delta / r };
            sw += w;
            sx += w * x;
            sy += w * yv;
            sxx += w * x * x;
            sxy += w * x * yv;
        }

        let det = sxx * sw - sx * sx;
        if det.abs() < 1e-6 {
            break;
        }
        let new_slope = (sxy * sw - sx * sy) / det;
        let new_intercept = (sxx * sy - sx * sxy) / det;
        if !new_slope.is_finite() || !new_intercept.is_finite() || new_slope <= 0.5 || new_slope >= 64.0 {
            break;
        }
        slope = new_slope as f32;
        intercept = new_intercept as f32;
    }

    (slope, intercept)
}

fn estimate_shadow_sigma_low(
    frame: &BayerFrame,
    phase: usize,
    black_low: &[f32; 4],
    white_low: &[f32; 4],
) -> f32 {
    let w = frame.width;
    let h = frame.height;
    let mut diffs = Vec::new();
    let x_step = if w * h > 500_000 { 4 } else { 1 };

    for y in 0..(h - 4) {
        if ((y + 4 - phase) & 3) < 2 {
            continue;
        }
        let ry = (y & 1) << 1;
        let row0 = &frame.data[y * w..(y + 1) * w];
        let row4 = &frame.data[(y + 4) * w..(y + 5) * w];
        let mut x = 0usize;
        while x < w {
            let pos = ry | (x & 1);
            let bl = black_low[pos];
            let range = white_low[pos] - bl;
            let hi = bl + 0.12 * range;
            let a = row0[x];
            let b = row4[x];
            if a < hi && b < hi {
                diffs.push(((a - b).abs()) / range);
                if diffs.len() >= 32_768 {
                    break;
                }
            }
            x += x_step;
        }
        if diffs.len() >= 32_768 {
            break;
        }
    }

    if diffs.len() < 32 {
        return 0.0008;
    }
    let mad_diff = median(&mut diffs);
    // std(n1 - n2) = sqrt(2) * sigma, and for Gaussian MAD = 0.6745 * std.
    let sigma = (1.4826 * mad_diff) / std::f32::consts::SQRT_2;
    sigma.clamp(1e-5, 0.05)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{BayerPattern, CameraMetadata};

    #[test]
    fn calibrates_gain_and_distinct_black_offsets() {
        let (w, h) = (160, 160);
        let bl_lo = 2048.0_f32;
        let bl_hi = 2076.0_f32;
        let white = 15000.0_f32;
        let true_gain = 8.0_f32; // 3 EV
        let phase = 1usize;

        let mut data = vec![0.0_f32; w * h];
        for y in 0..h {
            let is_bright = ((y + 4 - phase) % 4) < 2;
            for x in 0..w {
                let scene = 0.005 + 0.09 * (x as f32 / w as f32);
                data[y * w + x] = if is_bright {
                    (bl_hi + scene * (white - bl_lo) * true_gain).min(white)
                } else {
                    (bl_lo + scene * (white - bl_lo)).min(white)
                };
            }
        }

        let ob = [
            [bl_lo; 4],
            [bl_hi; 4],
            [bl_hi; 4],
            [bl_lo; 4],
        ];
        let frame = BayerFrame {
            width: w,
            height: h,
            pattern: BayerPattern::Rggb,
            data,
            black_level: [bl_lo; 4],
            white_level: [white; 4],
            optical_black_by_phase: Some(ob),
            sensor_bps: 14,
            metadata: CameraMetadata::default(),
        };

        let cal = calibrate_dual_iso(&frame, phase as u8, None).unwrap();
        for pos in 0..4 {
            let rel_err = (cal.gain[pos] - true_gain).abs() / true_gain;
            assert!(rel_err < 0.02, "pos={pos} gain={} expected={true_gain}", cal.gain[pos]);
            assert!(
                (cal.black_high[pos] - bl_hi).abs() < 2.0,
                "pos={pos} bl_hi={} expected={bl_hi}",
                cal.black_high[pos]
            );
            assert!(
                (cal.black_low[pos] - bl_lo).abs() < 2.0,
                "pos={pos} bl_lo={} expected={bl_lo}",
                cal.black_low[pos]
            );
        }
    }
}
