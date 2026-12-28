mod common;

use approx::assert_relative_eq;
use common::{validate_linear_dng_bytes, write_synthetic_cfa_dng, SyntheticCfaDngParams};
use meissa_core::{
    BayerPattern, BitDepth, ChromaSmoothMode, DngCompression, DngOutputConfig, DualIsoConfig,
    ProcessConfig, ProcessingMode, Processor, SuperPixelAlignment, SuperPixelConfig,
};
use rawler::rawimage::{RawImageData, RawPhotometricInterpretation};
use tempfile::tempdir;

#[test]
fn superpixel_e2e_roundtrip_with_rawler() {
    let dir = tempdir().unwrap();
    let in_path = dir.path().join("standard.dng");
    let out_path = dir.path().join("standard_linear.dng");

    let params = SyntheticCfaDngParams {
        width: 128,
        height: 96,
        pattern: BayerPattern::Bggr,
        black_level: 2048,
        white_level: 15_000,
        ..Default::default()
    };

    let target = [0.65_f32, 0.42_f32, 0.28_f32];
    write_synthetic_cfa_dng(&in_path, &params, |_y, _x, ch| target[ch]).unwrap();

    let cfg = ProcessConfig {
        mode: ProcessingMode::Auto,
        superpixel: SuperPixelConfig {
            alignment: SuperPixelAlignment::Exact,
            green_balance: false,
            hot_pixel_filter: false,
            chroma_lowpass: 0.0,
        },
        dng: DngOutputConfig {
            bit_depth: BitDepth::U16,
            compression: DngCompression::Uncompressed,
            dither: false,
            embed_preview: true,
            ..Default::default()
        },
        ..Default::default()
    };

    let processor = Processor::new();
    let report = processor.process_file(&in_path, &out_path, &cfg).unwrap();
    assert_eq!(report.effective_mode, ProcessingMode::SuperPixel);
    assert_eq!(report.output_width, 64);
    assert_eq!(report.output_height, 48);

    // Structural validation
    let bytes = std::fs::read(&out_path).unwrap();
    validate_linear_dng_bytes(&bytes, 64, 48, 16, 1, true, true);

    // Full round-trip decode using rawler
    let decoded = rawler::decode_file(&out_path).unwrap();
    assert_eq!(decoded.width, 64);
    assert_eq!(decoded.height, 48);
    assert_eq!(decoded.cpp, 3);
    assert_eq!(decoded.photometric, RawPhotometricInterpretation::LinearRaw);
    if let RawImageData::Integer(pix) = decoded.data {
        let p = &pix[0..3];
        assert_relative_eq!(p[0] as f32 / 65535.0, target[0], epsilon = 0.002);
        assert_relative_eq!(p[1] as f32 / 65535.0, target[1], epsilon = 0.002);
        assert_relative_eq!(p[2] as f32 / 65535.0, target[2], epsilon = 0.002);
    } else {
        panic!("expected Integer pixel data for U16 DNG");
    }
}

#[test]
fn dual_iso_hdr_shadow_snr_highlight_recovery_and_no_banding() {
    let dir = tempdir().unwrap();
    let in_path = dir.path().join("dual_iso.dng");

    let params = SyntheticCfaDngParams {
        width: 192,
        height: 160,
        pattern: BayerPattern::Rggb,
        black_level: 2048,
        white_level: 15_000,
        dual_iso: Some((2, 3.0)), // 3 EV gap, phase 2
        read_noise_adu: 12.0,
        ..Default::default()
    };

    // Three horizontal bands:
    // top (0..48): deep shadow (0.008)
    // mid (48..112): clean midtone ramp (0.04..0.11)
    // bottom (112..160): highlight unclipped in Low ISO but clipped in High ISO (0.35)
    let scene = |y: usize, x: usize, _ch: usize| -> f32 {
        if y < 48 {
            0.008
        } else if y < 112 {
            0.04 + 0.07 * (x as f32 / 192.0)
        } else {
            0.35
        }
    };
    write_synthetic_cfa_dng(&in_path, &params, scene).unwrap();

    let processor = Processor::new();
    let inspect = processor.inspect_file(&in_path).unwrap();
    assert!(inspect.dual_iso.is_dual_iso, "expected Dual ISO detection: {:?}", inspect.dual_iso);
    assert_eq!(inspect.dual_iso.phase, 2);
    assert!((inspect.dual_iso.estimated_ev - 3.0).abs() < 0.15);

    // 1. Test Auto -> DualIsoFullRes (Dual ISO and Super Pixel are mutually exclusive)
    let out_auto = dir.path().join("dual_auto_f32.dng");
    let cfg_auto = ProcessConfig {
        mode: ProcessingMode::Auto,
        dual_iso: DualIsoConfig {
            chroma_smooth: ChromaSmoothMode::Radius1,
            ..Default::default()
        },
        dng: DngOutputConfig {
            bit_depth: BitDepth::F32,
            compression: DngCompression::Uncompressed,
            embed_preview: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let rep_auto = processor.process_file(&in_path, &out_auto, &cfg_auto).unwrap();
    assert_eq!(rep_auto.effective_mode, ProcessingMode::DualIsoFullRes);
    assert_eq!(rep_auto.output_width, 192);
    assert_eq!(rep_auto.output_height, 160);

    let auto_bytes = std::fs::read(&out_auto).unwrap();
    validate_linear_dng_bytes(&auto_bytes, 192, 160, 32, 1, true, true);
    let auto_dec = rawler::decode_file(&out_auto).unwrap();
    assert_eq!(auto_dec.width, 192);
    assert_eq!(auto_dec.height, 160);
    assert_eq!(auto_dec.cpp, 3);
    assert_eq!(auto_dec.photometric, RawPhotometricInterpretation::LinearRaw);
    let RawImageData::Float(auto_pix) = auto_dec.data else {
        panic!("expected Float pixel data for F32 DNG");
    };

    // Check shadow SNR improvement over Low-ISO alone (Low-ISO sigma = 12 / 12952 ≈ 0.000926).
    let mut shadow_vals = Vec::new();
    for y in 8..40 {
        for x in 8..184 {
            shadow_vals.push(auto_pix[(y * 192 + x) * 3 + 1]);
        }
    }
    let mean_sh: f32 = shadow_vals.iter().sum::<f32>() / shadow_vals.len() as f32;
    let var_sh: f32 = shadow_vals.iter().map(|v| (v - mean_sh).powi(2)).sum::<f32>()
        / shadow_vals.len() as f32;
    let std_sh = var_sh.sqrt();
    let low_iso_sigma = 12.0_f32 / (15_000.0 - 2048.0);
    assert_relative_eq!(mean_sh, 0.008, epsilon = 0.0015);
    assert!(
        std_sh < low_iso_sigma * 0.65,
        "expected shadow noise {std_sh:.6} much lower than Low-ISO sigma {low_iso_sigma:.6}"
    );

    // Check highlight recovery (High ISO clips at ~0.125; output should recover 0.35 cleanly).
    let mut hi_vals = Vec::new();
    for y in 124..152 {
        for x in 8..184 {
            hi_vals.push(auto_pix[(y * 192 + x) * 3 + 1]);
        }
    }
    let mean_hi: f32 = hi_vals.iter().sum::<f32>() / hi_vals.len() as f32;
    assert_relative_eq!(mean_hi, 0.35, epsilon = 0.005);

    // 2. Test DualIsoFullRes with U16 Deflate and NO preview thumbnail
    let out_full = dir.path().join("dual_full_u16_deflate.dng");
    let cfg_full = ProcessConfig {
        mode: ProcessingMode::DualIsoFullRes,
        dng: DngOutputConfig {
            bit_depth: BitDepth::U16,
            compression: DngCompression::Deflate,
            embed_preview: false,
            ..Default::default()
        },
        ..Default::default()
    };
    let rep_full = processor.process_file(&in_path, &out_full, &cfg_full).unwrap();
    assert_eq!(rep_full.effective_mode, ProcessingMode::DualIsoFullRes);
    assert_eq!(rep_full.output_width, 192);
    assert_eq!(rep_full.output_height, 160);
    let full_bytes = std::fs::read(&out_full).unwrap();
    validate_linear_dng_bytes(&full_bytes, 192, 160, 16, 8, false, true);

    // 3. Test DualIsoFullRes U16 Uncompressed round-trip via rawler & check zero 2-row banding
    let out_full_raw = dir.path().join("dual_full_u16_none.dng");
    let cfg_full_raw = ProcessConfig {
        mode: ProcessingMode::DualIsoFullRes,
        dng: DngOutputConfig {
            bit_depth: BitDepth::U16,
            compression: DngCompression::Uncompressed,
            embed_preview: false,
            dither: false,
            ..Default::default()
        },
        ..Default::default()
    };
    processor.process_file(&in_path, &out_full_raw, &cfg_full_raw).unwrap();
    let full_dec = rawler::decode_file(&out_full_raw).unwrap();
    assert_eq!(full_dec.width, 192);
    assert_eq!(full_dec.height, 160);
    assert_eq!(full_dec.cpp, 3);
    let RawImageData::Integer(full_pix) = full_dec.data else {
        panic!("expected Integer pixel data");
    };
    // Compare bright-row means vs dark-row means in shadow, midtone, and highlight bands.
    for (y0, y1, label) in [(8, 40, "shadow"), (56, 104, "midtone"), (120, 152, "highlight")] {
        let mut bright_acc = 0.0_f64;
        let mut dark_acc = 0.0_f64;
        let mut bn = 0usize;
        let mut dn = 0usize;
        for y in y0..y1 {
            let is_bright = ((y + 4 - 2) % 4) < 2;
            for x in 16..176 {
                let g = full_pix[(y * 192 + x) * 3 + 1] as f64 / 65535.0;
                if is_bright {
                    bright_acc += g;
                    bn += 1;
                } else {
                    dark_acc += g;
                    dn += 1;
                }
            }
        }
        let bm = bright_acc / bn as f64;
        let dm = dark_acc / dn as f64;
        assert!(
            (bm - dm).abs() < 0.002,
            "banding detected in {label}: bright_mean={bm:.5}, dark_mean={dm:.5}"
        );
    }
}

#[test]
fn all_four_output_combinations_pass_structural_validation() {
    let dir = tempdir().unwrap();
    let in_path = dir.path().join("combo.dng");
    write_synthetic_cfa_dng(
        &in_path,
        &SyntheticCfaDngParams {
            width: 64,
            height: 64,
            ..Default::default()
        },
        |_y, _x, ch| [0.5, 0.3, 0.2][ch],
    )
    .unwrap();

    let processor = Processor::new();
    for (depth, expect_bps) in [(BitDepth::U16, 16), (BitDepth::F32, 32)] {
        for (comp, expect_comp) in [
            (DngCompression::Uncompressed, 1),
            (DngCompression::Deflate, 8),
        ] {
            for preview in [true, false] {
                let out = dir
                    .path()
                    .join(format!("out_{expect_bps}_{expect_comp}_{preview}.dng"));
                let cfg = ProcessConfig {
                    mode: ProcessingMode::SuperPixel,
                    dng: DngOutputConfig {
                        bit_depth: depth,
                        compression: comp,
                        embed_preview: preview,
                        ..Default::default()
                    },
                    ..Default::default()
                };
                processor.process_file(&in_path, &out, &cfg).unwrap();
                let bytes = std::fs::read(&out).unwrap();
                validate_linear_dng_bytes(&bytes, 32, 32, expect_bps, expect_comp, preview, true);
                if expect_comp == 1 {
                    let dec = rawler::decode_file(&out).unwrap();
                    assert_eq!(dec.width, 32);
                    assert_eq!(dec.height, 32);
                    assert_eq!(dec.cpp, 3);
                }
            }
        }
    }
}

#[test]
fn superpixel_and_dual_iso_cannot_be_enabled_together() {
    let dir = tempdir().unwrap();
    let in_path = dir.path().join("single.dng");
    write_synthetic_cfa_dng(
        &in_path,
        &SyntheticCfaDngParams {
            width: 32,
            height: 32,
            ..Default::default()
        },
        |_y, _x, ch| [0.4, 0.3, 0.2][ch],
    )
    .unwrap();
    let frame = meissa_core::load_raw_file(&in_path).unwrap();
    let processor = Processor::new();

    for dual_iso in [
        DualIsoConfig {
            force: true,
            ..Default::default()
        },
        DualIsoConfig {
            phase_override: Some(0),
            ..Default::default()
        },
        DualIsoConfig {
            ev_override: Some(3.0),
            ..Default::default()
        },
    ] {
        let cfg = ProcessConfig {
            mode: ProcessingMode::SuperPixel,
            dual_iso,
            ..Default::default()
        };
        assert!(matches!(
            cfg.validate(),
            Err(meissa_core::MeissaError::InvalidConfig(_))
        ));
        assert!(matches!(
            processor.process_frame_detailed(&frame, &cfg),
            Err(meissa_core::MeissaError::InvalidConfig(_))
        ));
    }
}
