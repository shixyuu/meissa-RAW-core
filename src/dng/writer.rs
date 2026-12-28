use std::collections::BTreeMap;
use std::io::Write;

use flate2::write::ZlibEncoder;
use flate2::Compression;

use crate::dng::tags::*;
use crate::dng::{BitDepth, DngCompression, DngOutputConfig};
use crate::error::{MeissaError, Result};
use crate::image::{CameraMetadata, IlluminantMatrix, LinearRgbImage};

/// Typed TIFF IFD field value.
#[derive(Debug, Clone)]
enum TiffValue {
    Byte(Vec<u8>),
    Ascii(String),
    Short(Vec<u16>),
    Long(Vec<u32>),
    Rational(Vec<(u32, u32)>),
    SRational(Vec<(i32, i32)>),
    Undefined(Vec<u8>),
    Double(Vec<f64>),
}

impl TiffValue {
    fn type_code(&self) -> u16 {
        match self {
            Self::Byte(_) => TYPE_BYTE,
            Self::Ascii(_) => TYPE_ASCII,
            Self::Short(_) => TYPE_SHORT,
            Self::Long(_) => TYPE_LONG,
            Self::Rational(_) => TYPE_RATIONAL,
            Self::SRational(_) => TYPE_SRATIONAL,
            Self::Undefined(_) => TYPE_UNDEFINED,
            Self::Double(_) => TYPE_DOUBLE,
        }
    }

    fn count(&self) -> u32 {
        match self {
            Self::Byte(v) | Self::Undefined(v) => v.len() as u32,
            Self::Ascii(s) => ascii_bytes(s).len() as u32,
            Self::Short(v) => v.len() as u32,
            Self::Long(v) => v.len() as u32,
            Self::Rational(v) => v.len() as u32,
            Self::SRational(v) => v.len() as u32,
            Self::Double(v) => v.len() as u32,
        }
    }

    fn encode_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        match self {
            Self::Byte(v) | Self::Undefined(v) => out.extend_from_slice(v),
            Self::Ascii(s) => out.extend_from_slice(&ascii_bytes(s)),
            Self::Short(v) => {
                for &x in v {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
            Self::Long(v) => {
                for &x in v {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
            Self::Rational(v) => {
                for &(n, d) in v {
                    out.extend_from_slice(&n.to_le_bytes());
                    out.extend_from_slice(&d.to_le_bytes());
                }
            }
            Self::SRational(v) => {
                for &(n, d) in v {
                    out.extend_from_slice(&n.to_le_bytes());
                    out.extend_from_slice(&d.to_le_bytes());
                }
            }
            Self::Double(v) => {
                for &x in v {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
        out
    }
}

fn ascii_bytes(s: &str) -> Vec<u8> {
    let mut b: Vec<u8> = s.bytes().take_while(|&c| c != 0).collect();
    b.push(0);
    b
}

#[inline]
fn align4(n: usize) -> usize {
    (n + 3) & !3
}

/// Builds a TIFF IFD whose entries are always serialized in strictly ascending tag ID order.
#[derive(Default)]
struct IfdBuilder {
    entries: BTreeMap<u16, TiffValue>,
}

impl IfdBuilder {
    fn set(&mut self, tag: u16, value: TiffValue) {
        self.entries.insert(tag, value);
    }

    /// Computes total serialized byte length (padded up to 4 bytes).
    fn serialized_len(&self) -> usize {
        let header = 2 + self.entries.len() * 12 + 4;
        let mut cursor = align4(header);
        for val in self.entries.values() {
            let bytes_len = val.encode_bytes().len();
            if bytes_len > 4 {
                cursor = align4(cursor + bytes_len);
            }
        }
        cursor
    }

    /// Serializes the IFD assuming it begins at absolute file offset `base_offset`.
    fn serialize(&self, base_offset: usize) -> Result<Vec<u8>> {
        if base_offset > u32::MAX as usize {
            return Err(MeissaError::DngWrite("IFD offset exceeds 32-bit TIFF limit".to_string()));
        }
        let mut buf = Vec::with_capacity(self.serialized_len());
        let count = u16::try_from(self.entries.len())
            .map_err(|_| MeissaError::DngWrite("too many IFD entries".to_string()))?;
        buf.extend_from_slice(&count.to_le_bytes());

        let header_end = 2 + self.entries.len() * 12 + 4;
        let mut extra = Vec::new();
        let mut extra_abs = base_offset + align4(header_end);

        for (&tag, val) in &self.entries {
            let encoded = val.encode_bytes();
            buf.extend_from_slice(&tag.to_le_bytes());
            buf.extend_from_slice(&val.type_code().to_le_bytes());
            buf.extend_from_slice(&val.count().to_le_bytes());

            if encoded.len() <= 4 {
                let mut inline = [0u8; 4];
                inline[..encoded.len()].copy_from_slice(&encoded);
                buf.extend_from_slice(&inline);
            } else {
                let off = u32::try_from(extra_abs).map_err(|_| {
                    MeissaError::DngWrite("value offset exceeds 32-bit TIFF limit".to_string())
                })?;
                buf.extend_from_slice(&off.to_le_bytes());
                extra.extend_from_slice(&encoded);
                let pad = align4(extra.len()) - extra.len();
                extra.resize(extra.len() + pad, 0);
                extra_abs = base_offset + align4(header_end) + extra.len();
            }
        }

        // Next IFD offset = 0
        buf.extend_from_slice(&0u32.to_le_bytes());
        let header_pad = align4(buf.len()) - buf.len();
        buf.resize(buf.len() + header_pad, 0);
        buf.extend_from_slice(&extra);
        Ok(buf)
    }
}

/// Serializes `img` as an Adobe DNG 1.4 LinearRaw file to any [`Write`] sink.
pub fn write_linear_dng_to_writer<W: Write>(
    mut writer: W,
    img: &LinearRgbImage,
    cfg: &DngOutputConfig,
) -> Result<()> {
    if img.width == 0 || img.height == 0 {
        return Err(MeissaError::InvalidDimensions {
            width: img.width,
            height: img.height,
            reason: "cannot write empty Linear DNG".to_string(),
        });
    }
    let expected = img.width * img.height * 3;
    if img.data.len() != expected {
        return Err(MeissaError::InvalidDimensions {
            width: img.width,
            height: img.height,
            reason: format!("RGB buffer length {} does not match {}x{}x3", img.data.len(), img.width, img.height),
        });
    }

    let rows_per_strip = cfg.rows_per_strip.max(1).min(img.height);
    let strips = encode_strips(img, rows_per_strip, cfg)?;
    let strip_byte_counts: Vec<u32> = strips.iter().map(|s| s.len() as u32).collect();

    let preview = if cfg.embed_preview {
        Some(build_srgb_preview(img, cfg.preview_max_dim.max(16)))
    } else {
        None
    };

    let exif_ifd_opt = build_exif_ifd(&img.metadata);

    let mut ifd0 = IfdBuilder::default();
    let mut sub_ifd_opt: Option<IfdBuilder> = None;

    if let Some((pw, ph, ref pdata)) = preview {
        // IFD0 holds the 8-bit sRGB preview thumbnail + DNG root tags.
        ifd0.set(TAG_NEW_SUBFILE_TYPE, TiffValue::Long(vec![1]));
        ifd0.set(TAG_IMAGE_WIDTH, TiffValue::Long(vec![pw as u32]));
        ifd0.set(TAG_IMAGE_LENGTH, TiffValue::Long(vec![ph as u32]));
        ifd0.set(TAG_BITS_PER_SAMPLE, TiffValue::Short(vec![8, 8, 8]));
        ifd0.set(TAG_COMPRESSION, TiffValue::Short(vec![COMPRESSION_NONE]));
        ifd0.set(TAG_PHOTOMETRIC_INTERPRETATION, TiffValue::Short(vec![PHOTOMETRIC_RGB]));
        ifd0.set(TAG_STRIP_OFFSETS, TiffValue::Long(vec![0]));
        ifd0.set(TAG_SAMPLES_PER_PIXEL, TiffValue::Short(vec![3]));
        ifd0.set(TAG_ROWS_PER_STRIP, TiffValue::Long(vec![ph as u32]));
        ifd0.set(TAG_STRIP_BYTE_COUNTS, TiffValue::Long(vec![pdata.len() as u32]));
        ifd0.set(TAG_PLANAR_CONFIGURATION, TiffValue::Short(vec![1]));
        ifd0.set(TAG_SUB_IFDS, TiffValue::Long(vec![0]));

        let mut sub = IfdBuilder::default();
        populate_linear_raw_tags(&mut sub, img, rows_per_strip, strip_byte_counts.len(), &strip_byte_counts, cfg);
        sub_ifd_opt = Some(sub);
    } else {
        populate_linear_raw_tags(&mut ifd0, img, rows_per_strip, strip_byte_counts.len(), &strip_byte_counts, cfg);
    }

    populate_root_dng_tags(&mut ifd0, &img.metadata, cfg);
    if exif_ifd_opt.is_some() {
        ifd0.set(TAG_EXIF_IFD, TiffValue::Long(vec![0]));
    }

    // Compute exact byte offsets for IFDs, preview pixels, and LinearRaw strips.
    let ifd0_off = 8usize;
    let ifd0_len = ifd0.serialized_len();
    let mut cursor = align4(ifd0_off + ifd0_len);

    let sub_ifd_off = if let Some(ref sub) = sub_ifd_opt {
        let off = cursor;
        cursor = align4(cursor + sub.serialized_len());
        Some(off)
    } else {
        None
    };

    let exif_ifd_off = if let Some(ref exif_ifd) = exif_ifd_opt {
        let off = cursor;
        cursor = align4(cursor + exif_ifd.serialized_len());
        Some(off)
    } else {
        None
    };

    let preview_off = if let Some((_, _, ref pdata)) = preview {
        let off = cursor;
        cursor = align4(cursor + pdata.len());
        Some(off)
    } else {
        None
    };

    let mut strip_offsets = Vec::with_capacity(strips.len());
    for strip in &strips {
        strip_offsets.push(u32::try_from(cursor).map_err(|_| {
            MeissaError::DngWrite("file size exceeds 32-bit TIFF limit (4 GiB)".to_string())
        })?);
        cursor = align4(cursor + strip.len());
    }

    // Patch placeholder offsets with exact addresses.
    if let Some(off) = sub_ifd_off {
        ifd0.set(TAG_SUB_IFDS, TiffValue::Long(vec![off as u32]));
    }
    if let Some(off) = exif_ifd_off {
        ifd0.set(TAG_EXIF_IFD, TiffValue::Long(vec![off as u32]));
    }
    if let Some(off) = preview_off {
        ifd0.set(TAG_STRIP_OFFSETS, TiffValue::Long(vec![off as u32]));
    }
    if let Some(ref mut sub) = sub_ifd_opt {
        sub.set(TAG_STRIP_OFFSETS, TiffValue::Long(strip_offsets));
    } else {
        ifd0.set(TAG_STRIP_OFFSETS, TiffValue::Long(strip_offsets));
    }

    // Emit TIFF header + IFDs + pixel payloads.
    let mut written = 0usize;
    let header = [b'I', b'I', 42, 0, 8, 0, 0, 0];
    writer.write_all(&header)?;
    written += header.len();

    let ifd0_bytes = ifd0.serialize(ifd0_off)?;
    debug_assert_eq!(written, ifd0_off);
    writer.write_all(&ifd0_bytes)?;
    written += ifd0_bytes.len();

    if let (Some(sub), Some(off)) = (sub_ifd_opt, sub_ifd_off) {
        write_pad(&mut writer, &mut written, off)?;
        let bytes = sub.serialize(off)?;
        writer.write_all(&bytes)?;
        written += bytes.len();
    }

    if let (Some(exif_ifd), Some(off)) = (exif_ifd_opt, exif_ifd_off) {
        write_pad(&mut writer, &mut written, off)?;
        let bytes = exif_ifd.serialize(off)?;
        writer.write_all(&bytes)?;
        written += bytes.len();
    }

    if let (Some((_, _, pdata)), Some(off)) = (preview, preview_off) {
        write_pad(&mut writer, &mut written, off)?;
        writer.write_all(&pdata)?;
        written += pdata.len();
    }

    for strip in &strips {
        let target = align4(written);
        write_pad(&mut writer, &mut written, target)?;
        writer.write_all(strip)?;
        written += strip.len();
    }

    Ok(())
}

fn write_pad<W: Write>(writer: &mut W, written: &mut usize, target: usize) -> Result<()> {
    if target > *written {
        let pad = vec![0u8; target - *written];
        writer.write_all(&pad)?;
        *written = target;
    }
    Ok(())
}

fn populate_root_dng_tags(ifd: &mut IfdBuilder, meta: &CameraMetadata, cfg: &DngOutputConfig) {
    let make = if meta.make.is_empty() { "Unknown" } else { meta.make.as_str() };
    let model = if meta.model.is_empty() { "Unknown" } else { meta.model.as_str() };
    let unique = if meta.unique_camera_model.is_empty() {
        format!("{make} {model}")
    } else {
        meta.unique_camera_model.clone()
    };

    ifd.set(TAG_MAKE, TiffValue::Ascii(make.to_string()));
    ifd.set(TAG_MODEL, TiffValue::Ascii(model.to_string()));
    ifd.set(
        TAG_ORIENTATION,
        TiffValue::Short(vec![match meta.orientation {
            1..=8 => meta.orientation,
            _ => 1,
        }]),
    );
    ifd.set(TAG_SOFTWARE, TiffValue::Ascii(cfg.software.clone()));
    if let Some(ref dt) = meta.exif.date_time_original {
        ifd.set(TAG_DATE_TIME, TiffValue::Ascii(dt.clone()));
    }

    let backward = match (cfg.bit_depth, cfg.compression) {
        (BitDepth::F32, _) | (_, DngCompression::Deflate) => vec![1, 4, 0, 0],
        (BitDepth::U16, DngCompression::Uncompressed) => vec![1, 1, 0, 0],
    };
    ifd.set(TAG_DNG_VERSION, TiffValue::Byte(vec![1, 4, 0, 0]));
    ifd.set(TAG_DNG_BACKWARD_VERSION, TiffValue::Byte(backward));
    ifd.set(TAG_UNIQUE_CAMERA_MODEL, TiffValue::Ascii(unique));

    // Write up to 2 ColorMatrices; fall back to identity D65 matrix if missing.
    let m1 = meta.color_matrices.first().cloned().unwrap_or(IlluminantMatrix {
        illuminant_code: 21,
        matrix: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    });
    ifd.set(TAG_CALIBRATION_ILLUMINANT_1, TiffValue::Short(vec![m1.illuminant_code]));
    ifd.set(
        TAG_COLOR_MATRIX_1,
        TiffValue::SRational(m1.matrix.iter().map(|&v| f32_to_srational(v, 10_000)).collect()),
    );
    if let Some(m2) = meta.color_matrices.get(1) {
        ifd.set(TAG_CALIBRATION_ILLUMINANT_2, TiffValue::Short(vec![m2.illuminant_code]));
        ifd.set(
            TAG_COLOR_MATRIX_2,
            TiffValue::SRational(m2.matrix.iter().map(|&v| f32_to_srational(v, 10_000)).collect()),
        );
    }

    let neutral = meta
        .as_shot_neutral
        .iter()
        .map(|&v| f32_to_urational(v.max(1e-6), 1_000_000))
        .collect();
    ifd.set(TAG_AS_SHOT_NEUTRAL, TiffValue::Rational(neutral));
    ifd.set(
        TAG_BASELINE_EXPOSURE,
        TiffValue::SRational(vec![f32_to_srational(meta.baseline_exposure, 10_000)]),
    );
    ifd.set(TAG_LINEAR_RESPONSE_LIMIT, TiffValue::Rational(vec![(1, 1)]));
}

fn populate_linear_raw_tags(
    ifd: &mut IfdBuilder,
    img: &LinearRgbImage,
    rows_per_strip: usize,
    strip_count: usize,
    strip_byte_counts: &[u32],
    cfg: &DngOutputConfig,
) {
    let w = img.width as u32;
    let h = img.height as u32;

    let (bps, sample_format, white_level) = match cfg.bit_depth {
        BitDepth::U16 => (16u16, SAMPLE_FORMAT_UINT, vec![65_535u32; 3]),
        BitDepth::F32 => (32u16, SAMPLE_FORMAT_IEEE_FLOAT, vec![1u32; 3]),
    };

    let compression = match cfg.compression {
        DngCompression::Uncompressed => COMPRESSION_NONE,
        DngCompression::Deflate => COMPRESSION_DEFLATE,
    };

    ifd.set(TAG_NEW_SUBFILE_TYPE, TiffValue::Long(vec![0]));
    ifd.set(TAG_IMAGE_WIDTH, TiffValue::Long(vec![w]));
    ifd.set(TAG_IMAGE_LENGTH, TiffValue::Long(vec![h]));
    ifd.set(TAG_BITS_PER_SAMPLE, TiffValue::Short(vec![bps, bps, bps]));
    ifd.set(TAG_COMPRESSION, TiffValue::Short(vec![compression]));
    ifd.set(
        TAG_PHOTOMETRIC_INTERPRETATION,
        TiffValue::Short(vec![PHOTOMETRIC_LINEAR_RAW]),
    );
    ifd.set(TAG_STRIP_OFFSETS, TiffValue::Long(vec![0; strip_count]));
    ifd.set(TAG_SAMPLES_PER_PIXEL, TiffValue::Short(vec![3]));
    ifd.set(TAG_ROWS_PER_STRIP, TiffValue::Long(vec![rows_per_strip as u32]));
    ifd.set(TAG_STRIP_BYTE_COUNTS, TiffValue::Long(strip_byte_counts.to_vec()));
    ifd.set(TAG_PLANAR_CONFIGURATION, TiffValue::Short(vec![1]));
    if cfg.compression == DngCompression::Deflate {
        ifd.set(TAG_PREDICTOR, TiffValue::Short(vec![1]));
    }
    ifd.set(
        TAG_SAMPLE_FORMAT,
        TiffValue::Short(vec![sample_format, sample_format, sample_format]),
    );
    ifd.set(TAG_BLACK_LEVEL_REPEAT_DIM, TiffValue::Short(vec![1, 1]));
    ifd.set(TAG_BLACK_LEVEL, TiffValue::Long(vec![0, 0, 0]));
    ifd.set(TAG_WHITE_LEVEL, TiffValue::Long(white_level));
    ifd.set(TAG_DEFAULT_SCALE, TiffValue::Rational(vec![(1, 1), (1, 1)]));
    ifd.set(TAG_DEFAULT_CROP_ORIGIN, TiffValue::Long(vec![0, 0]));
    ifd.set(TAG_DEFAULT_CROP_SIZE, TiffValue::Long(vec![w, h]));
    ifd.set(TAG_ACTIVE_AREA, TiffValue::Long(vec![0, 0, h, w]));
    if let Some(np) = img.metadata.noise_profile {
        ifd.set(
            TAG_NOISE_PROFILE,
            TiffValue::Double(vec![np[0].0, np[0].1, np[1].0, np[1].1, np[2].0, np[2].1]),
        );
    }
}

fn build_exif_ifd(meta: &CameraMetadata) -> Option<IfdBuilder> {
    let e = &meta.exif;
    let has_any = e.exposure_time.is_some()
        || e.f_number.is_some()
        || e.iso.is_some()
        || e.focal_length.is_some()
        || e.date_time_original.is_some()
        || e.lens_model.is_some();
    if !has_any {
        return None;
    }

    let mut ifd = IfdBuilder::default();
    ifd.set(TAG_EXIF_VERSION, TiffValue::Undefined(b"0230".to_vec()));
    if let Some(et) = e.exposure_time {
        ifd.set(TAG_EXIF_EXPOSURE_TIME, TiffValue::Rational(vec![et]));
    }
    if let Some(fnm) = e.f_number {
        ifd.set(TAG_EXIF_F_NUMBER, TiffValue::Rational(vec![fnm]));
    }
    if let Some(iso) = e.iso {
        ifd.set(
            TAG_EXIF_ISO_SPEED_RATINGS,
            TiffValue::Short(vec![iso.min(u16::MAX as u32) as u16]),
        );
    }
    if let Some(fl) = e.focal_length {
        ifd.set(TAG_EXIF_FOCAL_LENGTH, TiffValue::Rational(vec![fl]));
    }
    if let Some(ref dt) = e.date_time_original {
        ifd.set(TAG_EXIF_DATE_TIME_ORIGINAL, TiffValue::Ascii(dt.clone()));
    }
    if let Some(ref lens) = e.lens_model {
        ifd.set(TAG_EXIF_LENS_MODEL, TiffValue::Ascii(lens.clone()));
    }
    Some(ifd)
}

fn encode_strips(
    img: &LinearRgbImage,
    rows_per_strip: usize,
    cfg: &DngOutputConfig,
) -> Result<Vec<Vec<u8>>> {
    let w = img.width;
    let h = img.height;
    let mut strips = Vec::with_capacity(h.div_ceil(rows_per_strip));

    let mut y0 = 0usize;
    while y0 < h {
        let y1 = (y0 + rows_per_strip).min(h);
        let raw_cap = (y1 - y0) * w * 3 * match cfg.bit_depth {
            BitDepth::U16 => 2,
            BitDepth::F32 => 4,
        };
        let mut raw = Vec::with_capacity(raw_cap);

        match cfg.bit_depth {
            BitDepth::U16 => {
                for y in y0..y1 {
                    let row = &img.data[y * w * 3..(y + 1) * w * 3];
                    for x in 0..w {
                        let o = x * 3;
                        for c in 0..3 {
                            let mut scaled = row[o + c].clamp(0.0, 1.0) * 65_535.0;
                            if cfg.dither {
                                scaled += tpdf_dither(y, x, c);
                            }
                            let q = scaled.round().clamp(0.0, 65_535.0) as u16;
                            raw.extend_from_slice(&q.to_le_bytes());
                        }
                    }
                }
            }
            BitDepth::F32 => {
                for y in y0..y1 {
                    let row = &img.data[y * w * 3..(y + 1) * w * 3];
                    for &v in row {
                        let clean = if v.is_finite() { v.max(0.0) } else { 0.0 };
                        raw.extend_from_slice(&clean.to_le_bytes());
                    }
                }
            }
        }

        let payload = match cfg.compression {
            DngCompression::Uncompressed => raw,
            DngCompression::Deflate => {
                // TIFF/DNG Compression=8 requires RFC 1950 zlib-wrapped deflate.
                let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
                encoder.write_all(&raw)?;
                encoder.finish()?
            }
        };
        strips.push(payload);
        y0 = y1;
    }

    Ok(strips)
}

/// Deterministic triangular PDF dither strictly inside `[-0.5, +0.5]`.
#[inline]
fn tpdf_dither(y: usize, x: usize, c: usize) -> f32 {
    let mut h = (y as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (x as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (c as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    let u1 = (h & 0x00FF_FFFF) as f32 / 16_777_216.0;
    let u2 = ((h >> 24) & 0x00FF_FFFF) as f32 / 16_777_216.0;
    0.5 * (u1 - u2)
}

fn build_srgb_preview(img: &LinearRgbImage, max_dim: usize) -> (usize, usize, Vec<u8>) {
    let scale = (max_dim as f32 / img.width.max(img.height) as f32).min(1.0);
    let pw = ((img.width as f32 * scale).round() as usize).max(1);
    let ph = ((img.height as f32 * scale).round() as usize).max(1);

    let cam_to_srgb = crate::preview::build_cam_to_srgb_matrix(&img.metadata);
    let wb = img.metadata.wb_coeffs;
    let exp_mul = 2.0_f32.powf(img.metadata.baseline_exposure);

    let mut out = Vec::with_capacity(pw * ph * 3);
    for py in 0..ph {
        let sy0 = (py * img.height) / ph;
        let sy1 = (((py + 1) * img.height) / ph).max(sy0 + 1).min(img.height);
        for px in 0..pw {
            let sx0 = (px * img.width) / pw;
            let sx1 = (((px + 1) * img.width) / pw).max(sx0 + 1).min(img.width);

            let mut acc = [0.0_f32; 3];
            let mut cnt = 0.0_f32;
            for sy in sy0..sy1 {
                for sx in sx0..sx1 {
                    let p = img.pixel(sy, sx);
                    acc[0] += p[0];
                    acc[1] += p[1];
                    acc[2] += p[2];
                    cnt += 1.0;
                }
            }
            let r = (acc[0] / cnt) * wb[0] * exp_mul;
            let g = (acc[1] / cnt) * wb[1] * exp_mul;
            let b = (acc[2] / cnt) * wb[2] * exp_mul;

            let sr = cam_to_srgb[0] * r + cam_to_srgb[1] * g + cam_to_srgb[2] * b;
            let sg = cam_to_srgb[3] * r + cam_to_srgb[4] * g + cam_to_srgb[5] * b;
            let sb = cam_to_srgb[6] * r + cam_to_srgb[7] * g + cam_to_srgb[8] * b;

            out.extend_from_slice(&crate::preview::linear_rgb_to_srgb_u8([sr, sg, sb]));
        }
    }

    (pw, ph, out)
}
