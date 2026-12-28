use serde::{Deserialize, Serialize};

/// Color channel within a 2x2 Bayer cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ColorChannel {
    Red,
    Green1,
    Green2,
    Blue,
}

impl ColorChannel {
    /// Returns `0` for R, `1` for G1/G2, `2` for B.
    #[inline]
    pub fn rgb_index(self) -> usize {
        match self {
            Self::Red => 0,
            Self::Green1 | Self::Green2 => 1,
            Self::Blue => 2,
        }
    }
}

/// Supported 2x2 RGB Bayer CFA patterns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BayerPattern {
    Rggb,
    Bggr,
    Grbg,
    Gbrg,
}

impl BayerPattern {
    /// Constructs a `BayerPattern` from a 2x2 row-major CFA array where `0=R, 1=G, 2=B`.
    pub fn from_cfa_2x2(cfa: [u8; 4]) -> Option<Self> {
        match cfa {
            [0, 1, 1, 2] => Some(Self::Rggb),
            [2, 1, 1, 0] => Some(Self::Bggr),
            [1, 0, 2, 1] => Some(Self::Grbg),
            [1, 2, 0, 1] => Some(Self::Gbrg),
            _ => None,
        }
    }

    /// Returns the DNG `CFAPattern` tag bytes (`[0,0], [0,1], [1,0], [1,1]`).
    #[inline]
    pub fn dng_cfa_pattern(self) -> [u8; 4] {
        match self {
            Self::Rggb => [0, 1, 1, 2],
            Self::Bggr => [2, 1, 1, 0],
            Self::Grbg => [1, 0, 2, 1],
            Self::Gbrg => [1, 2, 0, 1],
        }
    }

    /// Shifts the Bayer pattern to match a crop starting at `(dx, dy)`.
    #[inline]
    pub fn shift(self, dx: usize, dy: usize) -> Self {
        let src = self.dng_cfa_pattern();
        let at = |y: usize, x: usize| src[((y + dy) & 1) * 2 + ((x + dx) & 1)];
        let shifted = [at(0, 0), at(0, 1), at(1, 0), at(1, 1)];
        Self::from_cfa_2x2(shifted).expect("shifting a valid Bayer pattern stays valid")
    }

    /// Returns the `(dy, dx)` offset within a 2x2 cell for `[R, G1, G2, B]`,
    /// where `G1` is the green site on the red row (Gr) and `G2` is on the blue row (Gb).
    #[inline]
    pub fn rggb_offsets(self) -> [(usize, usize); 4] {
        match self {
            Self::Rggb => [(0, 0), (0, 1), (1, 0), (1, 1)],
            Self::Bggr => [(1, 1), (1, 0), (0, 1), (0, 0)],
            Self::Grbg => [(0, 1), (0, 0), (1, 1), (1, 0)],
            Self::Gbrg => [(1, 0), (1, 1), (0, 0), (0, 1)],
        }
    }

    /// Returns the color channel at image coordinate `(y, x)`.
    #[inline]
    pub fn color_at(self, y: usize, x: usize) -> ColorChannel {
        let [r, g1, g2, b] = self.rggb_offsets();
        let pos = (y & 1, x & 1);
        if pos == r {
            ColorChannel::Red
        } else if pos == g1 {
            ColorChannel::Green1
        } else if pos == g2 {
            ColorChannel::Green2
        } else {
            debug_assert_eq!(pos, b);
            ColorChannel::Blue
        }
    }

    /// Returns the human-readable uppercase pattern name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Rggb => "RGGB",
            Self::Bggr => "BGGR",
            Self::Grbg => "GRBG",
            Self::Gbrg => "GBRG",
        }
    }
}

/// XYZ-to-camera color matrix (row-major 3x3) associated with a DNG calibration illuminant.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IlluminantMatrix {
    /// DNG `CalibrationIlluminant` tag code (e.g. `17` = Standard Light A, `21` = D65, `23` = D50).
    pub illuminant_code: u16,
    /// Row-major 3x3 matrix mapping CIE XYZ to camera native RGB.
    pub matrix: [f32; 9],
}

/// Basic shooting EXIF metadata preserved into the output Linear DNG.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExifMetadata {
    pub exposure_time: Option<(u32, u32)>,
    pub f_number: Option<(u32, u32)>,
    pub iso: Option<u32>,
    pub focal_length: Option<(u32, u32)>,
    pub date_time_original: Option<String>,
    pub lens_model: Option<String>,
}

/// Camera and color calibration metadata carried across the pipeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraMetadata {
    pub make: String,
    pub model: String,
    pub unique_camera_model: String,
    /// TIFF orientation code in `1..=8`.
    pub orientation: u16,
    /// Camera white-balance multipliers in `[R, G, B]` order (normalized so `G = 1.0` when valid).
    pub wb_coeffs: [f32; 3],
    /// DNG `AsShotNeutral` coordinates in `(0.0, 1.0]` (reciprocal of WB, max normalized to `1.0`).
    pub as_shot_neutral: [f32; 3],
    /// Up to 2 XYZ-to-camera matrices (prioritizing StdA / D65).
    pub color_matrices: Vec<IlluminantMatrix>,
    /// DNG `BaselineExposure` in EV stops.
    pub baseline_exposure: f32,
    /// Optional per-channel DNG `NoiseProfile` `(shot_slope, read_variance)` pairs for tag `51041`.
    pub noise_profile: Option<[(f64, f64); 3]>,
    pub exif: ExifMetadata,
}

impl Default for CameraMetadata {
    fn default() -> Self {
        Self {
            make: String::new(),
            model: String::new(),
            unique_camera_model: String::new(),
            orientation: 1,
            wb_coeffs: [1.0, 1.0, 1.0],
            as_shot_neutral: [1.0, 1.0, 1.0],
            color_matrices: Vec::new(),
            baseline_exposure: 0.0,
            noise_profile: None,
            exif: ExifMetadata::default(),
        }
    }
}

/// Cropped, active-area Bayer RAW frame in unscaled sensor ADU units stored as `f32`.
#[derive(Debug, Clone)]
pub struct BayerFrame {
    pub width: usize,
    pub height: usize,
    pub pattern: BayerPattern,
    /// Row-major Bayer samples (`width * height`) in sensor ADU units.
    pub data: Vec<f32>,
    /// Black level per 2x2 cell position `((y & 1) * 2 + (x & 1))` aligned to cropped coordinates.
    pub black_level: [f32; 4],
    /// White level per 2x2 cell position `((y & 1) * 2 + (x & 1))` aligned to cropped coordinates.
    pub white_level: [f32; 4],
    /// Optional optical black levels indexed by `[phase_y][bayer_pos]` where
    /// `phase_y = y % 4` in cropped coordinates.
    pub optical_black_by_phase: Option<[[f32; 4]; 4]>,
    pub sensor_bps: usize,
    pub metadata: CameraMetadata,
}

impl BayerFrame {
    #[inline]
    pub fn cell_pos(y: usize, x: usize) -> usize {
        ((y & 1) << 1) | (x & 1)
    }

    #[inline]
    pub fn get(&self, y: usize, x: usize) -> f32 {
        self.data[y * self.width + x]
    }
}

/// Interleaved 3-channel camera-native linear RGB image (nominal white = `1.0`).
#[derive(Debug, Clone)]
pub struct LinearRgbImage {
    pub width: usize,
    pub height: usize,
    /// Interleaved `RGBRGB...` samples (`width * height * 3`), un-white-balanced camera linear.
    pub data: Vec<f32>,
    pub metadata: CameraMetadata,
}

impl LinearRgbImage {
    #[inline]
    pub fn pixel(&self, y: usize, x: usize) -> [f32; 3] {
        let idx = (y * self.width + x) * 3;
        [self.data[idx], self.data[idx + 1], self.data[idx + 2]]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bayer_pattern_shift_and_offsets_all_four() {
        let patterns = [
            BayerPattern::Rggb,
            BayerPattern::Bggr,
            BayerPattern::Grbg,
            BayerPattern::Gbrg,
        ];
        for pat in patterns {
            let [r, g1, g2, b] = pat.rggb_offsets();
            let dng = pat.dng_cfa_pattern();
            assert_eq!(dng[r.0 * 2 + r.1], 0);
            assert_eq!(dng[g1.0 * 2 + g1.1], 1);
            assert_eq!(dng[g2.0 * 2 + g2.1], 1);
            assert_eq!(dng[b.0 * 2 + b.1], 2);
            // G1 shares row with R, G2 shares row with B
            assert_eq!(g1.0, r.0);
            assert_eq!(g2.0, b.0);

            assert_eq!(pat.shift(0, 0), pat);
            assert_eq!(pat.shift(2, 2), pat);
            for dy in 0..2 {
                for dx in 0..2 {
                    let s = pat.shift(dx, dy);
                    assert_eq!(s.color_at(0, 0).rgb_index(), pat.color_at(dy, dx).rgb_index());
                    assert_eq!(s.color_at(0, 1).rgb_index(), pat.color_at(dy, dx + 1).rgb_index());
                    assert_eq!(s.color_at(1, 0).rgb_index(), pat.color_at(dy + 1, dx).rgb_index());
                    assert_eq!(s.color_at(1, 1).rgb_index(), pat.color_at(dy + 1, dx + 1).rgb_index());
                }
            }
        }
        assert_eq!(BayerPattern::Rggb.shift(1, 0), BayerPattern::Grbg);
        assert_eq!(BayerPattern::Rggb.shift(0, 1), BayerPattern::Gbrg);
        assert_eq!(BayerPattern::Rggb.shift(1, 1), BayerPattern::Bggr);
    }
}
