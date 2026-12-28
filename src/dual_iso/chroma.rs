use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::image::LinearRgbImage;

/// Opponent-space chroma median smoothing mode (leaves green luminance untouched).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ChromaSmoothMode {
    #[default]
    Off,
    /// 3x3 median filter on `(R - G, B - G)`.
    Radius1,
    /// 5x5 median filter on `(R - G, B - G)`.
    Radius2,
}

/// Applies median smoothing to color-difference planes `R - G` and `B - G` while preserving `G`.
pub fn smooth_chroma_rgb(img: &mut LinearRgbImage, mode: ChromaSmoothMode) {
    let radius = match mode {
        ChromaSmoothMode::Off => return,
        ChromaSmoothMode::Radius1 => 1usize,
        ChromaSmoothMode::Radius2 => 2usize,
    };

    let w = img.width;
    let h = img.height;
    if w < 2 * radius + 1 || h < 2 * radius + 1 {
        return;
    }

    let n = w * h;
    let mut c1 = vec![0.0_f32; n];
    let mut c2 = vec![0.0_f32; n];
    for (i, p) in img.data.as_chunks::<3>().0.iter().enumerate() {
        let g = p[1];
        c1[i] = p[0] - g;
        c2[i] = p[2] - g;
    }

    img.data
        .par_chunks_mut(w * 3)
        .enumerate()
        .for_each(|(y, out_row)| {
            for x in 0..w {
                let (m1, m2) = if radius == 1 {
                    let mut w1 = [0.0_f32; 9];
                    let mut w2 = [0.0_f32; 9];
                    let mut k = 0;
                    for dy in -1isize..=1 {
                        let sy = (y as isize + dy).clamp(0, (h - 1) as isize) as usize;
                        let row_off = sy * w;
                        for dx in -1isize..=1 {
                            let sx = (x as isize + dx).clamp(0, (w - 1) as isize) as usize;
                            let idx = row_off + sx;
                            w1[k] = c1[idx];
                            w2[k] = c2[idx];
                            k += 1;
                        }
                    }
                    (median9(w1), median9(w2))
                } else {
                    let mut w1 = [0.0_f32; 25];
                    let mut w2 = [0.0_f32; 25];
                    let mut k = 0;
                    for dy in -2isize..=2 {
                        let sy = (y as isize + dy).clamp(0, (h - 1) as isize) as usize;
                        let row_off = sy * w;
                        for dx in -2isize..=2 {
                            let sx = (x as isize + dx).clamp(0, (w - 1) as isize) as usize;
                            let idx = row_off + sx;
                            w1[k] = c1[idx];
                            w2[k] = c2[idx];
                            k += 1;
                        }
                    }
                    (median25(w1), median25(w2))
                };

                let o = x * 3;
                let g = out_row[o + 1];
                out_row[o] = (g + m1).max(0.0);
                out_row[o + 2] = (g + m2).max(0.0);
            }
        });
}

#[inline]
fn sort_pair(v: &mut [f32; 9], i: usize, j: usize) {
    if v[i] > v[j] {
        v.swap(i, j);
    }
}

/// Exact 19-comparator sorting network median for 9 floats (zero heap allocations).
#[inline]
fn median9(mut v: [f32; 9]) -> f32 {
    sort_pair(&mut v, 1, 2);
    sort_pair(&mut v, 4, 5);
    sort_pair(&mut v, 7, 8);
    sort_pair(&mut v, 0, 1);
    sort_pair(&mut v, 3, 4);
    sort_pair(&mut v, 6, 7);
    sort_pair(&mut v, 1, 2);
    sort_pair(&mut v, 4, 5);
    sort_pair(&mut v, 7, 8);
    sort_pair(&mut v, 0, 3);
    sort_pair(&mut v, 5, 8);
    sort_pair(&mut v, 4, 7);
    sort_pair(&mut v, 3, 6);
    sort_pair(&mut v, 1, 4);
    sort_pair(&mut v, 2, 5);
    sort_pair(&mut v, 4, 7);
    sort_pair(&mut v, 4, 2);
    sort_pair(&mut v, 6, 4);
    sort_pair(&mut v, 4, 2);
    v[4]
}

#[inline]
fn median25(mut v: [f32; 25]) -> f32 {
    let (_, &mut m, _) = v.select_nth_unstable_by(12, |a, b| a.total_cmp(b));
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::CameraMetadata;

    #[test]
    fn chroma_smooth_removes_color_spike_and_preserves_green() {
        let (w, h) = (16, 16);
        let mut data = vec![0.0_f32; w * h * 3];
        for i in 0..(w * h) {
            data[i * 3] = 0.4;
            data[i * 3 + 1] = 0.35 + (i % 7) as f32 * 0.01;
            data[i * 3 + 2] = 0.3;
        }
        let orig_g: Vec<f32> = data.as_chunks::<3>().0.iter().map(|p| p[1]).collect();

        // Inject isolated magenta color-aliasing spike.
        let s = (8 * w + 8) * 3;
        data[s] = 0.95;
        data[s + 2] = 0.95;

        let mut img = LinearRgbImage {
            width: w,
            height: h,
            data,
            metadata: CameraMetadata::default(),
        };

        smooth_chroma_rgb(&mut img, ChromaSmoothMode::Radius1);
        for (i, p) in img.data.as_chunks::<3>().0.iter().enumerate() {
            assert_eq!(p[1].to_bits(), orig_g[i].to_bits(), "green channel mutated at pixel {i}");
        }
        let fixed = img.pixel(8, 8);
        assert!((fixed[0] - 0.4).abs() < 0.05, "R spike not removed: {}", fixed[0]);
        assert!((fixed[2] - 0.3).abs() < 0.05, "B spike not removed: {}", fixed[2]);
    }
}
