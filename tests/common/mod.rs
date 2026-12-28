#![allow(dead_code)]

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;

use flate2::read::ZlibDecoder;
use meissa_core::BayerPattern;
use std::io::Read;

/// Parameters for generating a synthetic 14-bit Bayer CFA DNG readable by `rawler`.
pub struct SyntheticCfaDngParams {
    pub width: usize,
    pub height: usize,
    pub pattern: BayerPattern,
    pub black_level: u32,
    pub white_level: u32,
    pub wb_as_shot_neutral: [f32; 3],
    pub color_matrix_d65: [f32; 9],
    /// Optional Dual ISO parameters `(phase, ev_gap)`.
    pub dual_iso: Option<(u8, f32)>,
    /// Optional read-noise standard deviation in ADU.
    pub read_noise_adu: f32,
}

impl Default for SyntheticCfaDngParams {
    fn default() -> Self {
        Self {
            width: 128,
            height: 128,
            pattern: BayerPattern::Rggb,
            black_level: 2048,
            white_level: 15_000,
            wb_as_shot_neutral: [0.5, 1.0, 0.65],
            color_matrix_d65: [
                0.6722, -0.0635, -0.0963, -0.4287, 1.2460, 0.2028, -0.0908, 0.2162, 0.5668,
            ],
            dual_iso: None,
            read_noise_adu: 0.0,
        }
    }
}

/// Deterministic pseudo-Gaussian noise (Box-Muller approximation via sum of uniforms).
fn pseudo_normal(seed: u64) -> f32 {
    let mut s = 0.0_f32;
    let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    for _ in 0..6 {
        x ^= x >> 30;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        s += (x & 0xFFFF) as f32 / 65536.0;
    }
    (s - 3.0) * std::f32::consts::SQRT_2
}

/// Writes a synthetic 16-bit-container CFA DNG file with pixel generator `scene(y, x, channel)`.
/// `channel` is `0=R, 1=G, 2=B`, return value is linear scene radiance in `0.0..=1.0`.
pub fn write_synthetic_cfa_dng<F>(
    path: &Path,
    params: &SyntheticCfaDngParams,
    scene: F,
) -> std::io::Result<()>
where
    F: Fn(usize, usize, usize) -> f32,
{
    let w = params.width;
    let h = params.height;
    let bl = params.black_level as f32;
    let wl = params.white_level as f32;
    let range = wl - bl;

    let mut pixels = Vec::with_capacity(w * h * 2);
    for y in 0..h {
        let gain = match params.dual_iso {
            Some((phase, ev)) if ((y + 4 - (phase as usize)) & 3) < 2 => 2.0_f32.powf(ev),
            _ => 1.0,
        };
        for x in 0..w {
            let ch = params.pattern.color_at(y, x).rgb_index();
            let rad = scene(y, x, ch).max(0.0);
            let noise = if params.read_noise_adu > 0.0 {
                pseudo_normal((y as u64) * 1_000_003 + x as u64) * params.read_noise_adu
            } else {
                0.0
            };
            let adu = (bl + rad * range * gain + noise).round().clamp(0.0, wl) as u16;
            pixels.extend_from_slice(&adu.to_le_bytes());
        }
    }

    // Build minimal little-endian TIFF/DNG CFA IFD0 + ExifIFD.
    let mut entries: BTreeMap<u16, (u16, u32, Vec<u8>)> = BTreeMap::new();
    let put_ascii = |m: &mut BTreeMap<u16, (u16, u32, Vec<u8>)>, tag: u16, s: &str| {
        let mut b = s.as_bytes().to_vec();
        b.push(0);
        m.insert(tag, (2, b.len() as u32, b));
    };
    let put_short = |m: &mut BTreeMap<u16, (u16, u32, Vec<u8>)>, tag: u16, vals: &[u16]| {
        let mut b = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        m.insert(tag, (3, vals.len() as u32, b));
    };
    let put_long = |m: &mut BTreeMap<u16, (u16, u32, Vec<u8>)>, tag: u16, vals: &[u32]| {
        let mut b = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        m.insert(tag, (4, vals.len() as u32, b));
    };
    let put_rat = |m: &mut BTreeMap<u16, (u16, u32, Vec<u8>)>, tag: u16, vals: &[(u32, u32)]| {
        let mut b = Vec::with_capacity(vals.len() * 8);
        for &(n, d) in vals {
            b.extend_from_slice(&n.to_le_bytes());
            b.extend_from_slice(&d.to_le_bytes());
        }
        m.insert(tag, (5, vals.len() as u32, b));
    };
    let put_srat = |m: &mut BTreeMap<u16, (u16, u32, Vec<u8>)>, tag: u16, vals: &[(i32, i32)]| {
        let mut b = Vec::with_capacity(vals.len() * 8);
        for &(n, d) in vals {
            b.extend_from_slice(&n.to_le_bytes());
            b.extend_from_slice(&d.to_le_bytes());
        }
        m.insert(tag, (10, vals.len() as u32, b));
    };

    put_long(&mut entries, 254, &[0]); // NewSubfileType
    put_long(&mut entries, 256, &[w as u32]); // ImageWidth
    put_long(&mut entries, 257, &[h as u32]); // ImageLength
    put_short(&mut entries, 258, &[16]); // BitsPerSample
    put_short(&mut entries, 259, &[1]); // Compression = None
    put_short(&mut entries, 262, &[32803]); // PhotometricInterpretation = CFA
    put_ascii(&mut entries, 271, "Canon");
    put_ascii(&mut entries, 272, "EOS Synthetic 5D");
    put_long(&mut entries, 273, &[0]); // StripOffsets placeholder
    put_short(&mut entries, 274, &[1]); // Orientation
    put_short(&mut entries, 277, &[1]); // SamplesPerPixel
    put_long(&mut entries, 278, &[h as u32]); // RowsPerStrip
    put_long(&mut entries, 279, &[pixels.len() as u32]); // StripByteCounts
    put_short(&mut entries, 284, &[1]); // PlanarConfiguration
    put_short(&mut entries, 33421, &[2, 2]); // CFARepeatPatternDim
    entries.insert(33422, (1, 4, params.pattern.dng_cfa_pattern().to_vec())); // CFAPattern
    put_long(&mut entries, 34665, &[0]); // ExifIFD placeholder
    entries.insert(50706, (1, 4, vec![1, 4, 0, 0])); // DNGVersion
    entries.insert(50707, (1, 4, vec![1, 1, 0, 0])); // DNGBackwardVersion
    put_ascii(&mut entries, 50708, "Canon EOS Synthetic 5D");
    put_short(&mut entries, 50713, &[1, 1]); // BlackLevelRepeatDim
    put_long(&mut entries, 50714, &[params.black_level]); // BlackLevel
    put_long(&mut entries, 50717, &[params.white_level]); // WhiteLevel
    let cm: Vec<(i32, i32)> = params
        .color_matrix_d65
        .iter()
        .map(|&v| ((v * 10_000.0).round() as i32, 10_000))
        .collect();
    put_srat(&mut entries, 50721, &cm); // ColorMatrix1
    let neut: Vec<(u32, u32)> = params
        .wb_as_shot_neutral
        .iter()
        .map(|&v| ((v * 1_000_000.0).round() as u32, 1_000_000))
        .collect();
    put_rat(&mut entries, 50728, &neut); // AsShotNeutral
    put_short(&mut entries, 50778, &[21]); // CalibrationIlluminant1 = D65

    // Minimal ExifIFD
    let mut exif: BTreeMap<u16, (u16, u32, Vec<u8>)> = BTreeMap::new();
    put_rat(&mut exif, 33434, &[(1, 125)]); // ExposureTime
    put_rat(&mut exif, 33437, &[(28, 10)]); // FNumber
    put_short(&mut exif, 34855, &[100]); // ISO
    exif.insert(36864, (7, 4, b"0230".to_vec())); // ExifVersion
    put_ascii(&mut exif, 36867, "2026:12:27 10:00:00"); // DateTimeOriginal
    put_rat(&mut exif, 37386, &[(50, 1)]); // FocalLength
    put_ascii(&mut exif, 42036, "EF 50mm f/1.4 USM"); // LensModel

    let align4 = |n: usize| (n + 3) & !3;
    let ifd_size = |m: &BTreeMap<u16, (u16, u32, Vec<u8>)>| {
        let mut s = align4(2 + m.len() * 12 + 4);
        for (_, _, b) in m.values() {
            if b.len() > 4 {
                s = align4(s + b.len());
            }
        }
        s
    };

    let ifd0_off = 8usize;
    let exif_off = align4(ifd0_off + ifd_size(&entries));
    let pix_off = align4(exif_off + ifd_size(&exif));

    put_long(&mut entries, 273, &[pix_off as u32]);
    put_long(&mut entries, 34665, &[exif_off as u32]);

    let serialize_ifd = |m: &BTreeMap<u16, (u16, u32, Vec<u8>)>, base: usize| {
        let mut head = Vec::new();
        head.extend_from_slice(&(m.len() as u16).to_le_bytes());
        let hlen = align4(2 + m.len() * 12 + 4);
        let mut extra = Vec::new();
        for (&tag, (ty, cnt, data)) in m {
            head.extend_from_slice(&tag.to_le_bytes());
            head.extend_from_slice(&ty.to_le_bytes());
            head.extend_from_slice(&cnt.to_le_bytes());
            if data.len() <= 4 {
                let mut inline = [0u8; 4];
                inline[..data.len()].copy_from_slice(data);
                head.extend_from_slice(&inline);
            } else {
                let off = (base + hlen + extra.len()) as u32;
                head.extend_from_slice(&off.to_le_bytes());
                extra.extend_from_slice(data);
                let pad = align4(extra.len()) - extra.len();
                extra.resize(extra.len() + pad, 0);
            }
        }
        head.extend_from_slice(&0u32.to_le_bytes());
        let hpad = align4(head.len()) - head.len();
        head.resize(head.len() + hpad, 0);
        head.extend_from_slice(&extra);
        head
    };

    let mut f = File::create(path)?;
    f.write_all(&[b'I', b'I', 42, 0, 8, 0, 0, 0])?;
    let ifd0_bytes = serialize_ifd(&entries, ifd0_off);
    f.write_all(&ifd0_bytes)?;
    let pad1 = exif_off - (ifd0_off + ifd0_bytes.len());
    if pad1 > 0 {
        f.write_all(&vec![0u8; pad1])?;
    }
    let exif_bytes = serialize_ifd(&exif, exif_off);
    f.write_all(&exif_bytes)?;
    let pad2 = pix_off - (exif_off + exif_bytes.len());
    if pad2 > 0 {
        f.write_all(&vec![0u8; pad2])?;
    }
    f.write_all(&pixels)?;
    Ok(())
}

/// Minimal parsed TIFF IFD entry for structural validation of generated Linear DNGs.
#[derive(Debug, Clone)]
pub struct ParsedEntry {
    pub tag: u16,
    pub field_type: u16,
    pub count: u32,
    pub raw_bytes: Vec<u8>,
}

impl ParsedEntry {
    pub fn u16_vals(&self) -> Vec<u16> {
        self.raw_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()
    }
    pub fn u32_vals(&self) -> Vec<u32> {
        self.raw_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
    pub fn ascii_raw(&self) -> &[u8] {
        &self.raw_bytes
    }
}

fn type_size(ty: u16) -> usize {
    match ty {
        1 | 2 | 6 | 7 => 1,
        3 | 8 => 2,
        4 | 9 | 11 => 4,
        5 | 10 | 12 => 8,
        _ => 1,
    }
}

/// Parses an IFD at `offset`, asserting strictly ascending tag ID order and NUL-terminated ASCII.
pub fn parse_and_validate_ifd(data: &[u8], offset: usize) -> BTreeMap<u16, ParsedEntry> {
    let count = u16::from_le_bytes([data[offset], data[offset + 1]]) as usize;
    let mut map = BTreeMap::new();
    let mut prev_tag: Option<u16> = None;

    for i in 0..count {
        let base = offset + 2 + i * 12;
        let tag = u16::from_le_bytes([data[base], data[base + 1]]);
        if let Some(prev) = prev_tag {
            assert!(tag > prev, "IFD tags not strictly ascending: {prev} -> {tag}");
        }
        prev_tag = Some(tag);

        let field_type = u16::from_le_bytes([data[base + 2], data[base + 3]]);
        let val_count = u32::from_le_bytes([
            data[base + 4],
            data[base + 5],
            data[base + 6],
            data[base + 7],
        ]);
        let byte_len = type_size(field_type) * val_count as usize;
        let raw_bytes = if byte_len <= 4 {
            data[base + 8..base + 8 + byte_len].to_vec()
        } else {
            let ptr = u32::from_le_bytes([
                data[base + 8],
                data[base + 9],
                data[base + 10],
                data[base + 11],
            ]) as usize;
            assert_eq!(ptr % 4, 0, "out-of-line offset not 4-byte aligned for tag {tag}");
            data[ptr..ptr + byte_len].to_vec()
        };

        if field_type == 2 {
            assert_eq!(
                raw_bytes.last(),
                Some(&0),
                "ASCII tag {tag} is not NUL-terminated"
            );
        }

        map.insert(
            tag,
            ParsedEntry {
                tag,
                field_type,
                count: val_count,
                raw_bytes,
            },
        );
    }

    map
}

/// Validates a Linear DNG file's TIFF/IFD structure and optional zlib strips.
pub fn validate_linear_dng_bytes(
    data: &[u8],
    expect_w: usize,
    expect_h: usize,
    expect_bps: u16,
    expect_compression: u16,
    expect_preview: bool,
    expect_exif: bool,
) -> (BTreeMap<u16, ParsedEntry>, BTreeMap<u16, ParsedEntry>) {
    assert_eq!(&data[0..2], b"II");
    assert_eq!(u16::from_le_bytes([data[2], data[3]]), 42);
    let ifd0_off = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    let ifd0 = parse_and_validate_ifd(data, ifd0_off);

    assert!(ifd0.contains_key(&50706), "missing DNGVersion");
    assert!(ifd0.contains_key(&50721), "missing ColorMatrix1");
    assert!(ifd0.contains_key(&50728), "missing AsShotNeutral");
    assert!(ifd0.contains_key(&50778), "missing CalibrationIlluminant1");

    let raw_ifd = if expect_preview {
        assert_eq!(ifd0[&254].u32_vals(), vec![1], "IFD0 should be thumbnail");
        assert_eq!(ifd0[&262].u16_vals(), vec![2], "IFD0 preview should be RGB");
        let sub_off = ifd0[&330].u32_vals()[0] as usize;
        parse_and_validate_ifd(data, sub_off)
    } else {
        assert!(!ifd0.contains_key(&330), "unexpected SubIFDs when preview disabled");
        ifd0.clone()
    };

    if expect_exif {
        let exif_off = ifd0[&34665].u32_vals()[0] as usize;
        let exif_ifd = parse_and_validate_ifd(data, exif_off);
        assert!(exif_ifd.contains_key(&36864), "missing ExifVersion");
        assert!(exif_ifd.contains_key(&33434), "missing ExposureTime");
        assert!(exif_ifd.contains_key(&34855), "missing ISO");
    }

    assert_eq!(raw_ifd[&254].u32_vals(), vec![0]);
    assert_eq!(raw_ifd[&256].u32_vals(), vec![expect_w as u32]);
    assert_eq!(raw_ifd[&257].u32_vals(), vec![expect_h as u32]);
    assert_eq!(raw_ifd[&258].u16_vals(), vec![expect_bps, expect_bps, expect_bps]);
    assert_eq!(raw_ifd[&259].u16_vals(), vec![expect_compression]);
    assert_eq!(raw_ifd[&262].u16_vals(), vec![34892]); // LinearRaw
    assert_eq!(raw_ifd[&277].u16_vals(), vec![3]);

    // Verify strip bytes decode properly if Deflate-compressed.
    if expect_compression == 8 {
        assert_eq!(raw_ifd[&317].u16_vals(), vec![1], "Predictor should be 1");
        let offsets = raw_ifd[&273].u32_vals();
        let counts = raw_ifd[&279].u32_vals();
        assert_eq!(offsets.len(), counts.len());
        let mut total_decoded = 0usize;
        for (&off, &cnt) in offsets.iter().zip(counts.iter()) {
            let slice = &data[off as usize..(off + cnt) as usize];
            let mut dec = ZlibDecoder::new(slice);
            let mut out = Vec::new();
            dec.read_to_end(&mut out).expect("valid RFC 1950 zlib strip");
            total_decoded += out.len();
        }
        let expected_bytes = expect_w * expect_h * 3 * (expect_bps as usize / 8);
        assert_eq!(total_decoded, expected_bytes);
    }

    (ifd0, raw_ifd)
}
