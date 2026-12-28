use serde::{Deserialize, Serialize};

use crate::image::BayerFrame;

/// Result of automatic Magic Lantern Dual ISO pattern detection.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DualIsoDetection {
    pub is_dual_iso: bool,
    /// First row index modulo 4 of the High-ISO (bright) pair (`phase` and `(phase + 1) % 4`).
    pub phase: u8,
    /// Estimated EV gap between High-ISO and Low-ISO rows.
    pub estimated_ev: f32,
    /// Detection confidence in `0.0..=1.0`.
    pub confidence: f32,
    /// Median EV gap estimated from parity A bright rows (`(y + 4 - phase) % 4 == 0`).
    pub ev_parity_a: f32,
    /// Median EV gap estimated from parity B bright rows (`(y + 4 - phase) % 4 == 1`).
    pub ev_parity_b: f32,
    /// Number of valid bright/dark sample pairs contributing to the winning phase.
    pub valid_sample_count: usize,
}

#[derive(Default)]
struct PhaseStats {
    ev_a: Vec<f32>,
    ev_b: Vec<f32>,
    pos_count: usize,
    total_count: usize,
}

/// Detects Magic Lantern Dual ISO 2-bright / 2-dark interleaved row structure.
pub fn detect_dual_iso(frame: &BayerFrame) -> DualIsoDetection {
    let empty = DualIsoDetection {
        is_dual_iso: false,
        phase: 0,
        estimated_ev: 0.0,
        confidence: 0.0,
        ev_parity_a: 0.0,
        ev_parity_b: 0.0,
        valid_sample_count: 0,
    };

    if frame.height < 8 || frame.width < 8 {
        return empty;
    }

    let w = frame.width;
    let h = frame.height;
    let max_range = (0..4)
        .map(|p| (frame.white_level[p] - frame.black_level[p]).max(1.0))
        .fold(0.0_f32, f32::max);
    let noise_floor = (0.002 * max_range).max(16.0);

    // Keep detection fast (<10ms on 24MP) while collecting dense statistics on small frames.
    let target_samples = 65_536usize;
    let interior_pixels = (h - 8) * w;
    let x_step = if interior_pixels > target_samples * 2 {
        let s = ((interior_pixels / target_samples) as f32).sqrt().ceil() as usize;
        s.max(2)
    } else {
        1
    };
    let y_step = if interior_pixels > target_samples * 2 {
        ((interior_pixels / (target_samples * x_step)).max(1) + 3) & !3
    } else {
        4
    };

    let mut stats: [PhaseStats; 4] = Default::default();

    // Evaluate all 4 candidate phases in a single sweep.
    let mut y_base = 4usize;
    while y_base + 4 < h {
        for (phase, st) in stats.iter_mut().enumerate() {
            let p_rows = [y_base + phase, y_base + phase + 1];
            for (parity_idx, &y) in p_rows.iter().enumerate() {
                if y < 4 || y + 4 >= h {
                    continue;
                }
                let ry = (y & 1) << 1;
                let row = &frame.data[y * w..(y + 1) * w];
                let row_up = &frame.data[(y - 2) * w..(y - 1) * w];
                let row_dn = &frame.data[(y + 2) * w..(y + 3) * w];

                let mut x = 0usize;
                while x < w {
                    let pos = ry | (x & 1);
                    let bl = frame.black_level[pos];
                    let wl = frame.white_level[pos];
                    let hi_cap = 0.90 * wl;

                    let b_raw = row[x];
                    let d0_raw = row_up[x];
                    let d1_raw = row_dn[x];

                    if b_raw < hi_cap && d0_raw < hi_cap && d1_raw < hi_cap {
                        let d_avg = 0.5 * (d0_raw + d1_raw);
                        let dark_sig = d_avg - bl;
                        let bright_sig = b_raw - bl;
                        if dark_sig > noise_floor
                            && bright_sig > noise_floor
                            && (d0_raw - d1_raw).abs() < 0.35 * (dark_sig + 32.0)
                        {
                            let ev = (bright_sig / dark_sig).log2();
                            if ev.is_finite() {
                                st.total_count += 1;
                                if ev > 0.25 {
                                    st.pos_count += 1;
                                }
                                if parity_idx == 0 {
                                    st.ev_a.push(ev);
                                } else {
                                    st.ev_b.push(ev);
                                }
                            }
                        }
                    }
                    x += x_step;
                }
            }
        }
        y_base += y_step.max(4);
    }

    let mut best: Option<DualIsoDetection> = None;
    let mut best_score = f32::NEG_INFINITY;

    for (phase, st) in stats.iter_mut().enumerate() {
        if st.ev_a.len() < 16 || st.ev_b.len() < 16 {
            continue;
        }
        let med_a = median(&mut st.ev_a);
        let med_b = median(&mut st.ev_b);
        let min_ev = med_a.min(med_b);

        if min_ev > best_score {
            best_score = min_ev;
            let est_ev = 0.5 * (med_a + med_b);
            let mut abs_devs = Vec::with_capacity(st.total_count);
            for &v in &st.ev_a {
                abs_devs.push((v - est_ev).abs());
            }
            for &v in &st.ev_b {
                abs_devs.push((v - est_ev).abs());
            }
            let mad = median(&mut abs_devs);
            let pos_frac = st.pos_count as f32 / st.total_count as f32;
            let parity_score = (1.0 - (med_a - med_b).abs() / 0.6).clamp(0.0, 1.0);
            let mad_score = (1.0 - mad / 0.5).clamp(0.0, 1.0);
            let confidence = (pos_frac * (0.5 * parity_score + 0.5 * mad_score)).clamp(0.0, 1.0);
            let is_dual_iso = st.total_count >= 32
                && est_ev >= 0.45
                && (med_a - med_b).abs() <= 0.45
                && confidence >= 0.65;

            best = Some(DualIsoDetection {
                is_dual_iso,
                phase: phase as u8,
                estimated_ev: est_ev,
                confidence,
                ev_parity_a: med_a,
                ev_parity_b: med_b,
                valid_sample_count: st.total_count,
            });
        }
    }

    best.unwrap_or(empty)
}

pub(crate) fn median(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let mid = vals.len() / 2;
    let (_, &mut m, _) = vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    if vals.len() % 2 == 1 {
        m
    } else {
        let (_, &mut m_prev, _) = vals[..mid].select_nth_unstable_by(mid - 1, |a, b| a.total_cmp(b));
        0.5 * (m + m_prev)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{BayerPattern, CameraMetadata};

    fn make_dual_iso_frame(w: usize, h: usize, phase: usize, ev: f32) -> BayerFrame {
        let black = 2048.0_f32;
        let white = 15000.0_f32;
        let gain = 2.0_f32.powf(ev);
        let mut data = vec![0.0_f32; w * h];
        for y in 0..h {
            let is_bright = ((y + 4 - phase) % 4) < 2;
            for x in 0..w {
                // Smoothly varying scene spanning shadows to highlights.
                let scene = 0.02 + 0.12 * (x as f32 / w as f32) + 0.06 * (y as f32 / h as f32);
                let val = if is_bright {
                    black + scene * (white - black) * gain
                } else {
                    black + scene * (white - black)
                };
                data[y * w + x] = val.min(white);
            }
        }
        BayerFrame {
            width: w,
            height: h,
            pattern: BayerPattern::Rggb,
            data,
            black_level: [black; 4],
            white_level: [white; 4],
            optical_black_by_phase: None,
            sensor_bps: 14,
            metadata: CameraMetadata::default(),
        }
    }

    #[test]
    fn detects_all_phases_and_ev_gaps() {
        for phase in 0..4usize {
            for ev in [1.0_f32, 2.0, 3.0, 4.0] {
                let frame = make_dual_iso_frame(128, 128, phase, ev);
                let det = detect_dual_iso(&frame);
                assert!(det.is_dual_iso, "failed to detect phase={phase} ev={ev}: {det:?}");
                assert_eq!(det.phase as usize, phase, "wrong phase for ev={ev}: {det:?}");
                assert!(
                    (det.estimated_ev - ev).abs() < 0.15,
                    "expected ev={ev}, got {}: {det:?}",
                    det.estimated_ev
                );
                assert!(det.confidence > 0.85, "low confidence: {det:?}");
            }
        }
    }

    #[test]
    fn rejects_single_iso_image() {
        let frame = make_dual_iso_frame(128, 128, 0, 0.0);
        let det = detect_dual_iso(&frame);
        assert!(!det.is_dual_iso, "false positive on single ISO: {det:?}");
    }

    #[test]
    fn rejects_single_row_alternating_pattern() {
        let (w, h) = (128, 128);
        let black = 2048.0_f32;
        let white = 15000.0_f32;
        let mut data = vec![0.0_f32; w * h];
        for y in 0..h {
            let mul = if y % 2 == 0 { 4.0 } else { 1.0 };
            for x in 0..w {
                data[y * w + x] = black + 0.05 * (white - black) * mul;
            }
        }
        let frame = BayerFrame {
            width: w,
            height: h,
            pattern: BayerPattern::Rggb,
            data,
            black_level: [black; 4],
            white_level: [white; 4],
            optical_black_by_phase: None,
            sensor_bps: 14,
            metadata: CameraMetadata::default(),
        };
        let det = detect_dual_iso(&frame);
        assert!(!det.is_dual_iso, "false positive on 1-row stripe: {det:?}");
    }
}
