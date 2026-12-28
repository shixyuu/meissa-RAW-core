use rayon::prelude::*;

use crate::image::LinearRgbImage;

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge1 <= edge0 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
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

/// Inpaint-Opposed Highlight Reconstruction operating in white-balanced linear space.
///
/// Repairs magenta/cyan/yellow casts where one or two channels clip before the others,
/// while leaving unclipped pixels strictly unchanged and pulling fully blown cores toward neutral.
pub fn reconstruct_highlights(img: &mut LinearRgbImage, clip_levels: [f32; 3], strength: f32) {
    let strength = strength.clamp(0.0, 1.0);
    if strength <= 0.0 || img.width == 0 || img.height == 0 {
        return;
    }

    let wb = [
        img.metadata.wb_coeffs[0].max(1e-4),
        img.metadata.wb_coeffs[1].max(1e-4),
        img.metadata.wb_coeffs[2].max(1e-4),
    ];
    let inv_wb = [1.0 / wb[0], 1.0 / wb[1], 1.0 / wb[2]];
    let wb_clip = [
        clip_levels[0].max(1e-4) * wb[0],
        clip_levels[1].max(1e-4) * wb[1],
        clip_levels[2].max(1e-4) * wb[2],
    ];
    let min_clip = wb_clip[0].min(wb_clip[1]).min(wb_clip[2]);

    // Check quickly whether any pixel even approaches clipping.
    let any_near_clip = img.data.as_chunks::<3>().0.iter().any(|p| {
        p[0] * wb[0] > 0.90 * wb_clip[0]
            || p[1] * wb[1] > 0.90 * wb_clip[1]
            || p[2] * wb[2] > 0.90 * wb_clip[2]
    });
    if !any_near_clip {
        return;
    }

    // Estimate global opposed chromatic offsets C_c - mean(other 2) on bright unclipped pixels.
    let mut samples: [Vec<f32>; 3] = Default::default();
    let total_px = img.width * img.height;
    let stride = (total_px / 32_768).max(1);
    for (i, p) in img.data.as_chunks::<3>().0.iter().enumerate() {
        if !i.is_multiple_of(stride) {
            continue;
        }
        let r = p[0] * wb[0];
        let g = p[1] * wb[1];
        let b = p[2] * wb[2];
        let bright = r > 0.20 * min_clip && g > 0.20 * min_clip && b > 0.20 * min_clip;
        let unclipped = r < 0.94 * wb_clip[0] && g < 0.94 * wb_clip[1] && b < 0.94 * wb_clip[2];
        if bright && unclipped {
            samples[0].push(r - 0.5 * (g + b));
            samples[1].push(g - 0.5 * (r + b));
            samples[2].push(b - 0.5 * (r + g));
        }
    }

    let offset = [
        if samples[0].len() >= 16 { median(&mut samples[0]) } else { 0.0 },
        if samples[1].len() >= 16 { median(&mut samples[1]) } else { 0.0 },
        if samples[2].len() >= 16 { median(&mut samples[2]) } else { 0.0 },
    ];

    img.data
        .par_chunks_mut(img.width * 3)
        .for_each(|row| {
            for p in row.as_chunks_mut::<3>().0 {
                let mut v = [p[0] * wb[0], p[1] * wb[1], p[2] * wb[2]];
                let near = [
                    v[0] > 0.90 * wb_clip[0],
                    v[1] > 0.90 * wb_clip[1],
                    v[2] > 0.90 * wb_clip[2],
                ];
                if !near[0] && !near[1] && !near[2] {
                    continue;
                }
                let clipped = [
                    v[0] >= 0.985 * wb_clip[0],
                    v[1] >= 0.985 * wb_clip[1],
                    v[2] >= 0.985 * wb_clip[2],
                ];

                if clipped[0] && clipped[1] && clipped[2] {
                    // Fully blown core: gently pull toward neutral peak so white light stays white.
                    let max_v = v[0].max(v[1]).max(v[2]);
                    for c in &mut v {
                        *c += (max_v - *c) * strength;
                    }
                } else {
                    let orig = v;
                    for c in 0..3 {
                        if !near[c] {
                            continue;
                        }
                        let (i1, i2) = match c {
                            0 => (1, 2),
                            1 => (0, 2),
                            _ => (0, 1),
                        };
                        let ref_val = match (!clipped[i1], !clipped[i2]) {
                            (true, true) => 0.5 * (orig[i1] + orig[i2]),
                            (true, false) => orig[i1],
                            (false, true) => orig[i2],
                            (false, false) => 0.5 * (orig[i1] + orig[i2]),
                        };
                        let blend = smoothstep(0.90 * wb_clip[c], 0.985 * wb_clip[c], orig[c]) * strength;
                        let rebuilt = orig[c].max(ref_val + offset[c]);
                        v[c] = orig[c] + (rebuilt - orig[c]) * blend;
                    }
                }

                p[0] = (v[0] * inv_wb[0]).max(0.0);
                p[1] = (v[1] * inv_wb[1]).max(0.0);
                p[2] = (v[2] * inv_wb[2]).max(0.0);
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::CameraMetadata;
    use approx::assert_relative_eq;

    #[test]
    fn highlight_reconstruction_removes_magenta_cast_and_preserves_midtones() {
        let (w, h) = (32, 32);
        let wb = [2.0_f32, 1.0, 1.6];
        let mut data = vec![0.0_f32; w * h * 3];

        // Top half: bright unclipped neutral gray (0.7 in WB space).
        // Bottom half: neutral highlight (1.4 in WB space) clipped at 1.0 camera -> R=2.0, G=1.0, B=1.6 in WB space!
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) * 3;
                if y < h / 2 {
                    data[idx] = 0.7 / wb[0];
                    data[idx + 1] = 0.7 / wb[1];
                    data[idx + 2] = 0.7 / wb[2];
                } else {
                    // Sensor clips at 1.0 in camera space, so G clips at 1.0 while R hits 1.0*2.0=2.0!
                    data[idx] = 0.99; // 1.98 WB
                    data[idx + 1] = 1.0; // 1.00 WB (clipped!)
                    data[idx + 2] = 0.99; // 1.584 WB
                }
            }
        }

        let mut img = LinearRgbImage {
            width: w,
            height: h,
            data,
            metadata: CameraMetadata {
                wb_coeffs: wb,
                ..Default::default()
            },
        };

        reconstruct_highlights(&mut img, [1.0, 1.0, 1.0], 1.0);

        // Midtones must remain untouched.
        let mid = img.pixel(4, 4);
        assert_relative_eq!(mid[0] * wb[0], 0.7, epsilon = 1e-5);
        assert_relative_eq!(mid[1] * wb[1], 0.7, epsilon = 1e-5);
        assert_relative_eq!(mid[2] * wb[2], 0.7, epsilon = 1e-5);

        // Highlight green should be lifted from 1.0 toward the unclipped R/B average (~1.78), fixing magenta cast!
        let hi = img.pixel(24, 16);
        let r_wb = hi[0] * wb[0];
        let g_wb = hi[1] * wb[1];
        let b_wb = hi[2] * wb[2];
        assert!(g_wb > 1.5, "expected G to be reconstructed above 1.5 in WB space, got {g_wb}");
        assert!((g_wb - 0.5 * (r_wb + b_wb)).abs() < 0.25);
    }
}
