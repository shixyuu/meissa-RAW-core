use serde::{Deserialize, Serialize};

use crate::image::BayerPattern;

/// Estimated Poisson-Gaussian sensor noise parameters in normalized linear space (`0..1`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NoiseEstimate {
    /// Additive signal-independent read-noise standard deviation (`sigma_r`).
    pub read_sigma: f32,
    /// Signal-dependent Poisson shot-noise slope (`a` in `Var(I) = a * I + read_sigma^2`).
    pub shot_gain: f32,
    /// Equivalent total noise std dev at mid-gray (`I = 0.18`), suitable for neural sigma maps.
    pub equiv_sigma: f32,
    /// Per-channel DNG `NoiseProfile` `(shot_slope, read_variance)` pairs for tag `51041`.
    pub channel_profile: [(f64, f64); 3],
}

#[inline]
fn median(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let mid = vals.len() / 2;
    let (_, &mut m, _) = vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    if vals.len().is_multiple_of(2) {
        let (_, &mut m_prev, _) = vals[..mid].select_nth_unstable_by(mid - 1, |a, b| a.total_cmp(b));
        0.5 * (m + m_prev)
    } else {
        m
    }
}

/// Estimates shot + read noise parameters directly from unclamped normalized Bayer data.
pub fn estimate_bayer_noise(
    width: usize,
    height: usize,
    pattern: BayerPattern,
    bayer: &[f32],
    wb_coeffs: [f32; 3],
) -> NoiseEstimate {
    let default_read = 0.001_f32;
    if width < 16 || height < 16 || bayer.len() != width * height {
        let read_var = (default_read as f64).powi(2);
        return NoiseEstimate {
            read_sigma: default_read,
            shot_gain: 0.0,
            equiv_sigma: default_read,
            channel_profile: [(0.0, read_var); 3],
        };
    }

    // Collect flat-patch (mean, var) pairs across the 4 half-res Bayer subplanes.
    let [r_off, g1_off, g2_off, b_off] = pattern.rggb_offsets();
    let offs = [r_off, g1_off, g2_off, b_off];
    let bw = width / 2;
    let bh = height / 2;
    let block = 4usize;

    let mut dark_sigmas = Vec::new();
    let mut all_sigmas = Vec::new();
    let mut patch_stats: Vec<(f32, f32)> = Vec::new(); // (mean, var)

    let step_y = ((bh / block) / 64).max(1) * block;
    let step_x = ((bw / block) / 64).max(1) * block;

    for off in offs {
        let mut by = 0usize;
        while by + block <= bh {
            let mut bx = 0usize;
            while bx + block <= bw {
                let mut sum = 0.0_f32;
                let mut sum_sq = 0.0_f32;
                let mut diff_sum = 0.0_f32;
                let mut diff_cnt = 0.0_f32;
                let mut clipped = false;
                let mut min_v = f32::INFINITY;
                let mut max_v = f32::NEG_INFINITY;

                let mut vals = [0.0_f32; 16];
                let mut k = 0usize;
                for dy in 0..block {
                    let y = (by + dy) * 2 + off.0;
                    for dx in 0..block {
                        let x = (bx + dx) * 2 + off.1;
                        let v = bayer[y * width + x];
                        if v >= 0.92 {
                            clipped = true;
                        }
                        vals[k] = v;
                        k += 1;
                        sum += v;
                        sum_sq += v * v;
                        if v < min_v {
                            min_v = v;
                        }
                        if v > max_v {
                            max_v = v;
                        }
                    }
                }

                if !clipped {
                    let mean = sum / 16.0;
                    let var = (sum_sq / 16.0 - mean * mean).max(0.0);
                    // Reject blocks with strong structured edge (left-half vs right-half or top vs bottom mean jump).
                    let mut left = 0.0_f32;
                    let mut right = 0.0_f32;
                    let mut top = 0.0_f32;
                    let mut bot = 0.0_f32;
                    for dy in 0..4 {
                        for dx in 0..4 {
                            let v = vals[dy * 4 + dx];
                            if dx < 2 { left += v; } else { right += v; }
                            if dy < 2 { top += v; } else { bot += v; }
                        }
                    }
                    let grad = ((left - right).abs().max((top - bot).abs())) / 8.0;
                    let std_dev = var.sqrt();
                    let is_flat = grad < (std_dev * 1.15 + 0.0005);

                    if is_flat && max_v - min_v < 0.25 {
                        // Local vertical/horizontal difference std (eliminates subtle linear shading ramps).
                        for dy in 0..3 {
                            for dx in 0..4 {
                                let d = vals[(dy + 1) * 4 + dx] - vals[dy * 4 + dx];
                                diff_sum += d * d;
                                diff_cnt += 1.0;
                            }
                        }
                        for dy in 0..4 {
                            for dx in 0..3 {
                                let d = vals[dy * 4 + (dx + 1)] - vals[dy * 4 + dx];
                                diff_sum += d * d;
                                diff_cnt += 1.0;
                            }
                        }
                        let diff_var = (diff_sum / (2.0 * diff_cnt)).max(0.0);
                        let diff_sigma = diff_var.sqrt();
                        all_sigmas.push(diff_sigma);
                        if mean < 0.04 {
                            dark_sigmas.push(diff_sigma);
                        }
                        if (0.05..=0.78).contains(&mean) {
                            patch_stats.push((mean, diff_var));
                        }
                    }
                }
                bx += step_x;
            }
            by += step_y;
        }
    }

    // Use the lower quartile of flat-patch noise as read-noise floor when no dark region exists.
    let read_sigma = if dark_sigmas.len() >= 8 {
        median(&mut dark_sigmas)
    } else if !all_sigmas.is_empty() {
        all_sigmas.sort_by(|a, b| a.total_cmp(b));
        let q_idx = (all_sigmas.len() / 10).min(all_sigmas.len() - 1);
        all_sigmas[q_idx]
    } else {
        default_read
    }
    .clamp(1e-5, 0.15);

    let read_var = read_sigma * read_sigma;

    // Fit shot_gain robustly via median of (var - read_var) / mean across flat mid/high patches.
    let shot_gain = if patch_stats.len() >= 8 {
        let mut slopes: Vec<f32> = patch_stats
            .iter()
            .map(|&(m, v)| ((v - read_var).max(0.0)) / m)
            .collect();
        median(&mut slopes)
    } else {
        0.0
    }
    .clamp(0.0, 0.05);

    let equiv_sigma = (shot_gain * 0.18 + read_var).sqrt().clamp(1e-5, 0.25);

    // Express DNG NoiseProfile in camera-native linear space (matching the output Linear DNG).
    let _ = wb_coeffs;
    let cp = (shot_gain as f64, read_var as f64);
    NoiseEstimate {
        read_sigma,
        shot_gain,
        equiv_sigma,
        channel_profile: [cp, cp, cp],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo_normal(seed: u64) -> f32 {
        let mut s = 0.0_f32;
        let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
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
    fn estimates_synthetic_shot_and_read_noise() {
        let (w, h) = (192, 192);
        let true_read = 0.004_f32;
        let true_shot = 0.0005_f32;
        let mut bayer = vec![0.0_f32; w * h];
        for y in 0..h {
            let sig = if y < 64 {
                0.01
            } else if y < 128 {
                0.20
            } else {
                0.60
            };
            let sigma = (true_shot * sig + true_read * true_read).sqrt();
            for x in 0..w {
                bayer[y * w + x] = sig + pseudo_normal((y * w + x) as u64) * sigma;
            }
        }
        let est = estimate_bayer_noise(w, h, BayerPattern::Rggb, &bayer, [1.0; 3]);
        assert!(
            (est.read_sigma - true_read).abs() < 0.002,
            "read_sigma={} expected={true_read}",
            est.read_sigma
        );
        assert!(
            (est.shot_gain - true_shot).abs() < 0.00035,
            "shot_gain={} expected={true_shot}",
            est.shot_gain
        );
    }
}
