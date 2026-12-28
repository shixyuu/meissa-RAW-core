use std::path::Path;

use rawler::decoders::{RawDecodeParams, RawMetadata};
use rawler::imgop::Rect;
use rawler::imgop::xyz::Illuminant;
use rawler::rawimage::{RawImage, RawImageData, RawPhotometricInterpretation};
use rawler::rawsource::RawSource;

use crate::error::{MeissaError, Result};
use crate::image::{BayerFrame, BayerPattern, CameraMetadata, ExifMetadata, IlluminantMatrix};

/// Loads and decodes a camera RAW file from disk into a cropped [`BayerFrame`].
pub fn load_raw_file(path: &Path) -> Result<BayerFrame> {
    let rawsource = RawSource::new(path)?;
    load_raw_source(&rawsource)
}

/// Loads and decodes a camera RAW file from an in-memory byte slice into a cropped [`BayerFrame`].
pub fn load_raw_bytes(bytes: &[u8]) -> Result<BayerFrame> {
    let rawsource = RawSource::new_from_slice(bytes);
    load_raw_source(&rawsource)
}

fn load_raw_source(rawsource: &RawSource) -> Result<BayerFrame> {
    let decoder = rawler::get_decoder(rawsource)
        .map_err(|e| MeissaError::RawDecode(e.to_string()))?;
    let params = RawDecodeParams::default();
    let raw_image = decoder
        .raw_image(rawsource, &params, false)
        .map_err(|e| MeissaError::RawDecode(e.to_string()))?;
    let raw_metadata = decoder.raw_metadata(rawsource, &params).ok();
    from_raw_image(raw_image, raw_metadata)
}

fn from_raw_image(raw: RawImage, raw_meta: Option<RawMetadata>) -> Result<BayerFrame> {
    if raw.cpp != 1 {
        return Err(MeissaError::UnsupportedCfa(format!(
            "expected 1 sample per pixel (Bayer CFA), got cpp={}",
            raw.cpp
        )));
    }

    let cfa = match &raw.photometric {
        RawPhotometricInterpretation::Cfa(cfg) => &cfg.cfa,
        other => {
            return Err(MeissaError::UnsupportedCfa(format!(
                "expected CFA photometric interpretation, got {other:?}"
            )));
        }
    };

    if cfa.width != 2 || cfa.height != 2 {
        return Err(MeissaError::UnsupportedCfa(format!(
            "only 2x2 RGB Bayer CFA is supported, got {}x{} ({})",
            cfa.width, cfa.height, cfa.name
        )));
    }

    let raw_cfa = [
        cfa.color_at(0, 0) as u8,
        cfa.color_at(0, 1) as u8,
        cfa.color_at(1, 0) as u8,
        cfa.color_at(1, 1) as u8,
    ];
    let base_pattern = BayerPattern::from_cfa_2x2(raw_cfa).ok_or_else(|| {
        MeissaError::UnsupportedCfa(format!("non-RGB Bayer pattern: {} ({raw_cfa:?})", cfa.name))
    })?;

    if raw.width < 2 || raw.height < 2 {
        return Err(MeissaError::InvalidDimensions {
            width: raw.width,
            height: raw.height,
            reason: "RAW image must be at least 2x2".to_string(),
        });
    }

    let raw_data_f32: Vec<f32> = match &raw.data {
        RawImageData::Integer(vals) => vals.iter().map(|&v| v as f32).collect(),
        RawImageData::Float(vals) => vals.clone(),
    };

    let expected_len = raw.width * raw.height;
    if raw_data_f32.len() < expected_len {
        return Err(MeissaError::RawDecode(format!(
            "decoded pixel buffer too short: got {}, expected {}",
            raw_data_f32.len(),
            expected_len
        )));
    }

    // Choose crop rectangle: prefer recommended crop_area, else active_area, else full frame.
    let (crop_x, crop_y, crop_w, crop_h) = select_crop_rect(
        raw.width,
        raw.height,
        raw.crop_area.as_ref(),
        raw.active_area.as_ref(),
    )?;

    let pattern = base_pattern.shift(crop_x, crop_y);

    // Map black level to cropped 2x2 Bayer cell order.
    let shifted_bl = raw.blacklevel.shift(crop_x, crop_y);
    let black_level = extract_bayer_black_level(&shifted_bl);

    // Map white level to cropped 2x2 Bayer cell order.
    let white_level = extract_bayer_white_level(&raw.whitelevel.0, crop_x, crop_y);

    // Compute per-phase optical black medians before cropping (for Dual ISO calibration).
    let optical_black_by_phase = if !raw.blackareas.is_empty() {
        compute_optical_black_by_phase(
            &raw_data_f32,
            raw.width,
            raw.height,
            &raw.blackareas,
            crop_x,
            crop_y,
        )
    } else {
        None
    };

    // Copy cropped active region into contiguous row-major buffer.
    let mut data = Vec::with_capacity(crop_w * crop_h);
    for y in 0..crop_h {
        let src_start = (crop_y + y) * raw.width + crop_x;
        data.extend_from_slice(&raw_data_f32[src_start..src_start + crop_w]);
    }

    let wb_coeffs = extract_wb_coeffs(&raw);
    let as_shot_neutral = compute_as_shot_neutral(wb_coeffs);
    let color_matrices = extract_color_matrices(&raw);
    let orientation = match raw.orientation.to_u16() {
        1..=8 => raw.orientation.to_u16(),
        _ => 1,
    };

    let make = if !raw.make.trim().is_empty() {
        raw.make.trim().to_string()
    } else {
        raw.clean_make.trim().to_string()
    };
    let model = if !raw.model.trim().is_empty() {
        raw.model.trim().to_string()
    } else {
        raw.clean_model.trim().to_string()
    };
    let unique_camera_model = format!(
        "{} {}",
        raw.clean_make.trim(),
        raw.clean_model.trim()
    )
    .trim()
    .to_string();
    let unique_camera_model = if unique_camera_model.is_empty() {
        format!("{make} {model}").trim().to_string()
    } else {
        unique_camera_model
    };

    let exif = extract_exif(raw_meta.as_ref());

    let metadata = CameraMetadata {
        make,
        model,
        unique_camera_model,
        orientation,
        wb_coeffs,
        as_shot_neutral,
        color_matrices,
        baseline_exposure: 0.0,
        noise_profile: None,
        exif,
    };

    let sensor_bps = if raw.bps > 0 { raw.bps } else { 16 };

    Ok(BayerFrame {
        width: crop_w,
        height: crop_h,
        pattern,
        data,
        black_level,
        white_level,
        optical_black_by_phase,
        sensor_bps,
        metadata,
    })
}

fn select_crop_rect(
    width: usize,
    height: usize,
    crop_area: Option<&Rect>,
    active_area: Option<&Rect>,
) -> Result<(usize, usize, usize, usize)> {
    let rect = crop_area.or(active_area);
    let (mut x, mut y, mut w, mut h) = if let Some(r) = rect {
        let x0 = r.p.x.min(width);
        let y0 = r.p.y.min(height);
        let w0 = r.d.w.min(width - x0);
        let h0 = r.d.h.min(height - y0);
        if w0 >= 2 && h0 >= 2 {
            (x0, y0, w0, h0)
        } else {
            (0, 0, width, height)
        }
    } else {
        (0, 0, width, height)
    };

    // Keep output dimensions even so 2x2 Bayer cells remain intact.
    w &= !1;
    h &= !1;

    if w < 2 || h < 2 {
        return Err(MeissaError::InvalidDimensions {
            width,
            height,
            reason: "cropped dimensions are smaller than 2x2".to_string(),
        });
    }

    if x + w > width {
        x = 0;
    }
    if y + h > height {
        y = 0;
    }

    Ok((x, y, w, h))
}

fn extract_bayer_black_level(bl: &rawler::rawimage::BlackLevel) -> [f32; 4] {
    if bl.width == 2 && bl.height == 2 && bl.levels.len() >= 4 {
        [
            bl.levels[0].as_f32(),
            bl.levels[1].as_f32(),
            bl.levels[2].as_f32(),
            bl.levels[3].as_f32(),
        ]
    } else if !bl.levels.is_empty() {
        let v = bl.levels[0].as_f32();
        [v, v, v, v]
    } else {
        [0.0; 4]
    }
}

fn extract_bayer_white_level(levels: &[u32], crop_x: usize, crop_y: usize) -> [f32; 4] {
    match levels.len() {
        0 => [65535.0; 4],
        1..=3 => {
            let v = levels[0] as f32;
            [v, v, v, v]
        }
        _ => {
            let at = |y: usize, x: usize| levels[((y + crop_y) & 1) * 2 + ((x + crop_x) & 1)] as f32;
            [at(0, 0), at(0, 1), at(1, 0), at(1, 1)]
        }
    }
}

fn compute_optical_black_by_phase(
    data: &[f32],
    width: usize,
    height: usize,
    blackareas: &[Rect],
    crop_x: usize,
    crop_y: usize,
) -> Option<[[f32; 4]; 4]> {
    let mut bins: [[Vec<f32>; 2]; 4] = Default::default();
    let y_shift = 4 - (crop_y % 4);
    let x_shift = 2 - (crop_x % 2);

    for area in blackareas {
        let y_start = area.p.y.min(height);
        let y_end = (area.p.y + area.d.h).min(height);
        let x_start = area.p.x.min(width);
        let x_end = (area.p.x + area.d.w).min(width);
        for y in y_start..y_end {
            let phase_y = (y + y_shift) & 3;
            let row = &data[y * width..y * width + width];
            for (x, &v) in row.iter().enumerate().take(x_end).skip(x_start) {
                let hx = (x + x_shift) & 1;
                if v.is_finite() {
                    bins[phase_y][hx].push(v);
                }
            }
        }
    }

    let mut out = [[0.0_f32; 4]; 4];
    let mut any_valid = false;
    for phase_y in 0..4 {
        let m0 = median_opt(&mut bins[phase_y][0]);
        let m1 = median_opt(&mut bins[phase_y][1]);
        let (v0, v1) = match (m0, m1) {
            (Some(a), Some(b)) => {
                any_valid = true;
                (a, b)
            }
            (Some(a), None) => {
                any_valid = true;
                (a, a)
            }
            (None, Some(b)) => {
                any_valid = true;
                (b, b)
            }
            (None, None) => return None,
        };
        // Populate both horizontal parity entries; store in both row parities so lookups are safe.
        out[phase_y] = [v0, v1, v0, v1];
    }

    any_valid.then_some(out)
}

fn median_opt(vals: &mut [f32]) -> Option<f32> {
    if vals.is_empty() {
        return None;
    }
    let mid = vals.len() / 2;
    let (_, &mut m, _) = vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    if vals.len() % 2 == 1 {
        Some(m)
    } else {
        let (_, &mut m_prev, _) = vals[..mid].select_nth_unstable_by(mid - 1, |a, b| a.total_cmp(b));
        Some(0.5 * (m + m_prev))
    }
}

fn valid_wb_triplet(c: [f32; 4]) -> Option<[f32; 3]> {
    if c[0].is_finite() && c[1].is_finite() && c[2].is_finite() && c[0] > 0.0 && c[1] > 0.0 && c[2] > 0.0 {
        Some([c[0] / c[1], 1.0, c[2] / c[1]])
    } else {
        None
    }
}

fn extract_wb_coeffs(raw: &RawImage) -> [f32; 3] {
    valid_wb_triplet(raw.wb_coeffs)
        .or_else(|| valid_wb_triplet(raw.neutralwb()))
        .unwrap_or([1.0, 1.0, 1.0])
}

fn compute_as_shot_neutral(wb: [f32; 3]) -> [f32; 3] {
    let inv = [1.0 / wb[0], 1.0 / wb[1], 1.0 / wb[2]];
    let max_val = inv[0].max(inv[1]).max(inv[2]);
    if max_val.is_finite() && max_val > 0.0 {
        [inv[0] / max_val, inv[1] / max_val, inv[2] / max_val]
    } else {
        [1.0, 1.0, 1.0]
    }
}

fn normalize_matrix(slice: &[f32]) -> Option<[f32; 9]> {
    if slice.len() < 9 {
        return None;
    }
    let mut m = [0.0_f32; 9];
    let mut max_abs = 0.0_f32;
    for (i, dst) in m.iter_mut().enumerate() {
        let v = slice[i];
        if !v.is_finite() {
            return None;
        }
        *dst = v;
        max_abs = max_abs.max(v.abs());
    }
    if max_abs < 1e-6 {
        return None;
    }
    if max_abs > 10.0 {
        for v in &mut m {
            *v /= 10_000.0;
        }
    }
    Some(m)
}

fn extract_color_matrices(raw: &RawImage) -> Vec<IlluminantMatrix> {
    let mut matrices = Vec::new();
    let preferred = [
        Illuminant::A,
        Illuminant::D65,
        Illuminant::D50,
        Illuminant::D55,
        Illuminant::D75,
    ];

    for ill in preferred {
        if let Some(flat) = raw.color_matrix.get(&ill) {
            if let Some(m) = normalize_matrix(flat) {
                matrices.push(IlluminantMatrix {
                    illuminant_code: u16::from(ill),
                    matrix: m,
                });
                if matrices.len() == 2 {
                    return matrices;
                }
            }
        }
    }

    if matrices.is_empty() {
        for (&ill, flat) in &raw.color_matrix {
            if let Some(m) = normalize_matrix(flat) {
                matrices.push(IlluminantMatrix {
                    illuminant_code: u16::from(ill),
                    matrix: m,
                });
                if matrices.len() == 2 {
                    return matrices;
                }
            }
        }
    }

    if matrices.is_empty() {
        let flat = [
            raw.xyz_to_cam[0][0],
            raw.xyz_to_cam[0][1],
            raw.xyz_to_cam[0][2],
            raw.xyz_to_cam[1][0],
            raw.xyz_to_cam[1][1],
            raw.xyz_to_cam[1][2],
            raw.xyz_to_cam[2][0],
            raw.xyz_to_cam[2][1],
            raw.xyz_to_cam[2][2],
        ];
        if let Some(m) = normalize_matrix(&flat) {
            matrices.push(IlluminantMatrix {
                illuminant_code: u16::from(Illuminant::D65),
                matrix: m,
            });
        }
    }

    matrices
}

fn extract_exif(raw_meta: Option<&RawMetadata>) -> ExifMetadata {
    let Some(meta) = raw_meta else {
        return ExifMetadata::default();
    };
    let e = &meta.exif;
    let iso = e
        .iso_speed_ratings
        .map(u32::from)
        .or(e.iso_speed)
        .or(e.recommended_exposure_index);
    ExifMetadata {
        exposure_time: e.exposure_time.map(|r| (r.n, r.d)).filter(|&(_, d)| d > 0),
        f_number: e.fnumber.map(|r| (r.n, r.d)).filter(|&(_, d)| d > 0),
        iso,
        focal_length: e.focal_length.map(|r| (r.n, r.d)).filter(|&(_, d)| d > 0),
        date_time_original: e.date_time_original.clone(),
        lens_model: e.lens_model.clone(),
    }
}
