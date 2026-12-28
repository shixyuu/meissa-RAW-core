mod common;
#[cfg(feature = "onnx")]
#[path = "common/onnx_gen.rs"]
mod onnx_gen;

use approx::assert_relative_eq;
use common::{validate_linear_dng_bytes, write_synthetic_cfa_dng, SyntheticCfaDngParams};
use meissa_core::lensfun::{
    eval_vignetting_gain, interpolate_distortion, interpolate_vignetting,
};
use meissa_core::{
    apply_lens_correction, BayerPattern, BitDepth, CameraMetadata, DenoiseConfig,
    DemosaicAlgorithm, DngCompression, DngOutputConfig, DistortionModel, LensDatabase, LensfunConfig,
    LinearRgbImage, ProcessConfig, ProcessingMode, Processor, ResampleKernel,
    ResolvedLensCorrection, TcaModel,
};
use rawler::rawimage::{RawImageData, RawPhotometricInterpretation};
use tempfile::tempdir;

const SAMPLE_LENSFUN_XML: &str = r#"<?xml version="1.0" encoding="utf-8"?>
<lensdatabase version="2">
    <camera>
        <maker>Canon</maker>
        <model>EOS Synthetic 5D</model>
        <mount>Canon EF</mount>
        <cropfactor>1.0</cropfactor>
    </camera>
    <lens>
        <maker>Canon</maker>
        <model>EF 50mm f/1.4 USM</model>
        <mount>Canon EF</mount>
        <cropfactor>1.0</cropfactor>
        <calibration>
            <distortion model="poly3" focal="50" k1="-0.04" />
            <tca model="linear" focal="50" kr="1.006" kb="0.994" />
            <vignetting model="pa" focal="50" aperture="2.8" distance="1000" k1="-0.5" k2="-0.2" k3="0.0" />
            <vignetting model="pa" focal="50" aperture="4.0" distance="1000" k1="-0.3" k2="-0.1" k3="0.0" />
            <vignetting model="pa" focal="50" aperture="2.8" distance="1.0" k1="-0.9" k2="-0.9" k3="0.0" />
            <unknown-tag foo="bar" />
        </calibration>
    </lens>
    <lens>
        <maker>Test</maker>
        <model>Zoom 24-70mm</model>
        <cropfactor>1.0</cropfactor>
        <calibration>
            <distortion model="poly3" focal="24" k1="-0.06" />
            <distortion model="ptlens" focal="70" a="0.01" b="-0.02" c="0.01" />
            <distortion model="unsupported_fisheye" focal="24" k1="0.5" />
            <tca model="poly3" focal="24" vr="1.002" cr="0.0" br="0.001" vb="0.998" cb="0.0" bb="-0.001" />
            <vignetting model="pa" focal="24" aperture="2.8" distance="1000" k1="-0.4" k2="-0.1" k3="0.0" />
            <vignetting model="pa" focal="70" aperture="2.8" distance="1000" k1="-0.2" k2="0.0" k3="0.0" />
        </calibration>
    </lens>
</lensdatabase>
"#;

#[test]
fn lensfun_xml_parse_and_interpolation() {
    let mut db = LensDatabase::default();
    db.load_xml_str(SAMPLE_LENSFUN_XML).unwrap();
    assert_eq!(db.cameras.len(), 1);
    assert_eq!(db.lenses.len(), 2);

    let cam = db.find_camera("Canon", "EOS Synthetic 5D").unwrap();
    assert_relative_eq!(cam.crop_factor, 1.0, epsilon = 1e-6);

    let lens = db.find_lens("Canon", "EF 50mm f/1.4 USM").unwrap();
    assert_eq!(lens.distortion.len(), 1);
    // Should prefer distance=1000 over distance=1.0 when interpolating at f/2.8.
    let vig_28 = interpolate_vignetting(&lens.vignetting, 50.0, 2.8).unwrap();
    assert_relative_eq!(vig_28[0], -0.5, epsilon = 1e-6);
    assert_relative_eq!(vig_28[1], -0.2, epsilon = 1e-6);

    let vig_34 = interpolate_vignetting(&lens.vignetting, 50.0, 3.4).unwrap();
    assert_relative_eq!(vig_34[0], -0.4, epsilon = 1e-6);

    let zoom = db.find_lens("Test", "Zoom 24-70mm").unwrap();
    // Mixed Poly3 + PtLens unifies cleanly to PtLens.
    let d_mid = interpolate_distortion(&zoom.distortion, 47.0).unwrap();
    assert!(matches!(d_mid, DistortionModel::PtLens { .. }));
}

#[test]
fn lensfun_vignetting_correction_recovers_flat_field() {
    let (w, h) = (120, 80);
    let cx = (w as f64 - 1.0) * 0.5;
    let cy = (h as f64 - 1.0) * 0.5;
    let diag = (cx * cx + cy * cy).sqrt();
    let k = [-0.5_f64, -0.2_f64, 0.0_f64];

    let mut data = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        let dy = y as f64 - cy;
        for x in 0..w {
            let dx = x as f64 - cx;
            let r_v = (dx * dx + dy * dy).sqrt() / diag;
            let atten = (1.0 + k[0] * r_v * r_v + k[1] * r_v.powi(4)) as f32;
            let v = 0.6 * atten;
            data.extend_from_slice(&[v, v, v]);
        }
    }

    let mut img = LinearRgbImage {
        width: w,
        height: h,
        data,
        metadata: CameraMetadata::default(),
    };
    let resolved = ResolvedLensCorrection {
        camera_name: None,
        lens_name: "Test".to_string(),
        focal_mm: 50.0,
        aperture: 2.8,
        crop_scale: 1.0,
        distortion: None,
        tca: None,
        vignetting: Some(k),
    };
    let cfg = LensfunConfig {
        enabled: true,
        correct_distortion: false,
        correct_tca: false,
        ..Default::default()
    };

    let rep = apply_lens_correction(&mut img, &resolved, &cfg);
    assert!(rep.vignetting_applied);
    for p in img.data.as_chunks::<3>().0 {
        assert_relative_eq!(p[0], 0.6, epsilon = 1e-4);
        assert_relative_eq!(p[1], 0.6, epsilon = 1e-4);
        assert_relative_eq!(p[2], 0.6, epsilon = 1e-4);
    }
    assert!(eval_vignetting_gain(k, 1.0) > 3.0);
}

#[test]
fn lensfun_vignetting_respects_crop_scale() {
    let (w, h) = (120, 80);
    let cx = (w as f64 - 1.0) * 0.5;
    let cy = (h as f64 - 1.0) * 0.5;
    let diag = (cx * cx + cy * cy).sqrt();
    let k = [-0.5_f64, -0.2_f64, 0.0_f64];
    let crop_scale = 0.625_f64; // Full-frame (1.0) lens on 1.6x APS-C body

    let mut data = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        let dy = y as f64 - cy;
        for x in 0..w {
            let dx = x as f64 - cx;
            let r_v = (dx * dx + dy * dy).sqrt() / diag * crop_scale;
            let atten = (1.0 + k[0] * r_v * r_v + k[1] * r_v.powi(4)) as f32;
            let v = 0.6 * atten;
            data.extend_from_slice(&[v, v, v]);
        }
    }

    let mut img = LinearRgbImage {
        width: w,
        height: h,
        data,
        metadata: CameraMetadata::default(),
    };
    let resolved = ResolvedLensCorrection {
        camera_name: None,
        lens_name: "FF-on-APSC Test".to_string(),
        focal_mm: 50.0,
        aperture: 2.8,
        crop_scale,
        distortion: None,
        tca: None,
        vignetting: Some(k),
    };
    let cfg = LensfunConfig {
        enabled: true,
        correct_distortion: false,
        correct_tca: false,
        ..Default::default()
    };

    let rep = apply_lens_correction(&mut img, &resolved, &cfg);
    assert!(rep.vignetting_applied);
    for p in img.data.as_chunks::<3>().0 {
        assert_relative_eq!(p[0], 0.6, epsilon = 1e-4);
        assert_relative_eq!(p[1], 0.6, epsilon = 1e-4);
        assert_relative_eq!(p[2], 0.6, epsilon = 1e-4);
    }
}

#[test]
fn lensfun_tca_correction_realigns_rb_fringes() {
    let (w, h) = (160, 120);
    let cx = (w as f64 - 1.0) * 0.5;
    let kr = 1.015_f64;
    let kb = 0.985_f64;

    // Use a smooth band-limited bar so sub-pixel TCA shift is faithfully represented without binary aliasing.
    let ideal_bar = |ux: f64| -> f32 {
        let d = ux - 135.0;
        0.1 + 0.8 * (-(d * d) / (2.0 * 2.5 * 2.5)).exp() as f32
    };
    let mut data = vec![0.0_f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let dx = x as f64 - cx;
            // Sensor recorded R shifted outward by 1/kr, B shifted inward by 1/kb.
            let r = ideal_bar(cx + dx / kr);
            let g = ideal_bar(x as f64);
            let b = ideal_bar(cx + dx / kb);
            let o = (y * w + x) * 3;
            data[o] = r;
            data[o + 1] = g;
            data[o + 2] = b;
        }
    }

    let orig_err: f64 = (128..142)
        .map(|x| {
            let p = &data[(60 * w + x) * 3..(60 * w + x) * 3 + 3];
            ((p[0] - p[1]).abs() + (p[2] - p[1]).abs()) as f64
        })
        .sum();

    let mut img = LinearRgbImage {
        width: w,
        height: h,
        data,
        metadata: CameraMetadata::default(),
    };
    let resolved = ResolvedLensCorrection {
        camera_name: None,
        lens_name: "TCA Test".to_string(),
        focal_mm: 50.0,
        aperture: 4.0,
        crop_scale: 1.0,
        distortion: None,
        tca: Some(TcaModel::Linear { kr, kb }),
        vignetting: None,
    };
    let cfg = LensfunConfig {
        enabled: true,
        correct_vignetting: false,
        correct_distortion: false,
        correct_tca: true,
        kernel: ResampleKernel::Lanczos3,
        ..Default::default()
    };

    let rep = apply_lens_correction(&mut img, &resolved, &cfg);
    assert!(rep.tca_applied);

    let corr_err: f64 = (128..142)
        .map(|x| {
            let p = img.pixel(60, x);
            ((p[0] - p[1]).abs() + (p[2] - p[1]).abs()) as f64
        })
        .sum();
    assert!(
        corr_err < orig_err * 0.25,
        "expected TCA fringe error to collapse: orig={orig_err:.4}, corr={corr_err:.4}"
    );
}

#[test]
fn lensfun_distortion_straightens_curved_line() {
    let (w, h) = (160, 120);
    let cx = (w as f64 - 1.0) * 0.5;
    let cy = (h as f64 - 1.0) * 0.5;
    let hugin_norm = w.min(h) as f64 * 0.5;
    let dist_model = DistortionModel::Poly3 { k1: -0.06 };

    // Generate distorted image of an ideal horizontal white line at y = 20.
    // To know the ideal coordinate (ux, uy) for a distorted sensor pixel (sx, sy),
    // iterate fixed-point inversion of the forward mapping.
    let mut data = vec![0.0_f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let dx_d = x as f64 - cx;
            let dy_d = y as f64 - cy;
            let r_d = (dx_d * dx_d + dy_d * dy_d).sqrt() / hugin_norm;
            let mut r_u = r_d;
            for _ in 0..10 {
                let s = 1.0 - (-0.06) + (-0.06) * r_u * r_u;
                r_u = r_d / s;
            }
            let scale = if r_d > 1e-9 { r_u / r_d } else { 1.0 };
            let uy = cy + dy_d * scale;
            let v = if (uy - 20.0).abs() < 1.5 { 0.9 } else { 0.05 };
            let o = (y * w + x) * 3;
            data[o] = v;
            data[o + 1] = v;
            data[o + 2] = v;
        }
    }

    let centroid_y = |img: &LinearRgbImage, x: usize| -> f64 {
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for y in 0..h {
            let v = img.pixel(y, x)[1] as f64 - 0.05;
            if v > 0.05 {
                num += y as f64 * v;
                den += v;
            }
        }
        num / den.max(1e-9)
    };

    let mut img = LinearRgbImage {
        width: w,
        height: h,
        data,
        metadata: CameraMetadata::default(),
    };
    let bow_before = (centroid_y(&img, 80) - centroid_y(&img, 20)).abs();

    let resolved = ResolvedLensCorrection {
        camera_name: None,
        lens_name: "Dist Test".to_string(),
        focal_mm: 24.0,
        aperture: 4.0,
        crop_scale: 1.0,
        distortion: Some(dist_model),
        tca: None,
        vignetting: None,
    };
    let cfg = LensfunConfig {
        enabled: true,
        correct_vignetting: false,
        correct_distortion: true,
        correct_tca: false,
        auto_scale: false,
        ..Default::default()
    };
    apply_lens_correction(&mut img, &resolved, &cfg);
    let bow_after = (centroid_y(&img, 80) - centroid_y(&img, 20)).abs();
    assert!(
        bow_after < bow_before * 0.2,
        "expected line bow to drop sharply: before={bow_before:.3}px, after={bow_after:.3}px"
    );
}

#[test]
fn raw_denoise_classical_and_dual_iso_lensfun_e2e_roundtrip() {
    let dir = tempdir().unwrap();
    let in_path = dir.path().join("noisy_dual.dng");
    let xml_path = dir.path().join("lensfun.xml");
    let out_path = dir.path().join("raw_denoise_out.dng");
    std::fs::write(&xml_path, SAMPLE_LENSFUN_XML).unwrap();

    write_synthetic_cfa_dng(
        &in_path,
        &SyntheticCfaDngParams {
            width: 128,
            height: 128,
            pattern: BayerPattern::Rggb,
            black_level: 2048,
            white_level: 15_000,
            dual_iso: Some((0, 3.0)),
            read_noise_adu: 18.0,
            ..Default::default()
        },
        |_y, x, _ch| if x < 64 { 0.015 } else { 0.28 },
    )
    .unwrap();

    let cfg = ProcessConfig {
        mode: ProcessingMode::DualIsoDenoise,
        demosaic: DemosaicAlgorithm::Rcd,
        denoise: DenoiseConfig {
            luma_strength: 0.7,
            chroma_strength: 0.9,
            highlight_reconstruction: true,
            ..Default::default()
        },
        lensfun: LensfunConfig {
            enabled: true,
            db_path: Some(xml_path),
            correct_vignetting: true,
            correct_distortion: true,
            correct_tca: true,
            auto_scale: true,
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

    let processor = Processor::new();
    let rep = processor.process_file(&in_path, &out_path, &cfg).unwrap();
    assert_eq!(rep.effective_mode, ProcessingMode::DualIsoDenoise);
    assert!(rep.denoise.is_some());
    let lf = rep.lensfun.expect("expected lensfun report");
    assert!(lf.vignetting_applied && lf.distortion_applied && lf.tca_applied);

    // Check DNG NoiseProfile tag 51041 is written into the Raw SubIFD.
    let bytes = std::fs::read(&out_path).unwrap();
    let (_ifd0, raw_ifd) = validate_linear_dng_bytes(&bytes, 128, 128, 32, 1, true, true);
    assert!(raw_ifd.contains_key(&51041), "missing DNG NoiseProfile tag 51041");
    assert_eq!(raw_ifd[&51041].field_type, 12); // DOUBLE
    assert_eq!(raw_ifd[&51041].count, 6);

    // Round-trip via rawler.
    let dec = rawler::decode_file(&out_path).unwrap();
    assert_eq!(dec.width, 128);
    assert_eq!(dec.height, 128);
    assert_eq!(dec.cpp, 3);
    assert_eq!(dec.photometric, RawPhotometricInterpretation::LinearRaw);
    assert!(matches!(dec.data, RawImageData::Float(_)));
}

#[cfg(feature = "onnx")]
#[test]
fn onnx_tiled_bayer_denoise_and_joint_demosaic_with_sidecar() {
    use meissa_core::{DenoiseBackend, OnnxModelConfig, OnnxModelLayout};

    let dir = tempdir().unwrap();
    let in_path = dir.path().join("raw_onnx.dng");
    let denoise_onnx = dir.path().join("denoise_4ch.onnx");
    let joint_onnx = dir.path().join("joint_demosaic.onnx");
    let joint_json = dir.path().join("joint_demosaic.json");
    let out_denoise = dir.path().join("out_onnx_denoise.dng");
    let out_joint = dir.path().join("out_onnx_joint.dng");

    // Non-multiple of tile_size*2 (100x84 -> 50x42 packed 4ch with tile=32, overlap=6 -> multi-tile!).
    let target = [0.60_f32, 0.35_f32, 0.22_f32];
    write_synthetic_cfa_dng(
        &in_path,
        &SyntheticCfaDngParams {
            width: 100,
            height: 84,
            pattern: BayerPattern::Rggb,
            ..Default::default()
        },
        |_y, _x, ch| target[ch],
    )
    .unwrap();

    onnx_gen::write_conv_bayer_denoise_onnx(&denoise_onnx).unwrap();
    onnx_gen::write_joint_demosaic_onnx(&joint_onnx).unwrap();
    std::fs::write(
        &joint_json,
        r#"{
            "layout": "Bayer4ChJointDemosaic",
            "has_noise_map": true,
            "apply_wb": true,
            "transfer": "Linear",
            "tile_size": 32,
            "tile_overlap": 6,
            "noise_scale": 1.0
        }"#,
    )
    .unwrap();

    let processor = Processor::new();

    // 1. Test Bayer4ChDenoise -> RCD
    let mut d_cfg = OnnxModelConfig::from_path_with_sidecar(&denoise_onnx);
    d_cfg.layout = OnnxModelLayout::Bayer4ChDenoise;
    d_cfg.tile_size = 32;
    d_cfg.tile_overlap = 6;
    let cfg1 = ProcessConfig {
        mode: ProcessingMode::RawDenoise,
        denoise: DenoiseConfig {
            backend: DenoiseBackend::Onnx(d_cfg),
            luma_strength: 1.0,
            chroma_strength: 1.0,
            highlight_reconstruction: false,
            ..Default::default()
        },
        dng: DngOutputConfig {
            bit_depth: BitDepth::F32,
            compression: DngCompression::Uncompressed,
            ..Default::default()
        },
        ..Default::default()
    };
    let rep1 = processor.process_file(&in_path, &out_denoise, &cfg1).unwrap();
    assert!(rep1.denoise.unwrap().backend.contains("Bayer4ChDenoise"));
    let dec1 = rawler::decode_file(&out_denoise).unwrap();
    assert_eq!(dec1.width, 100);
    assert_eq!(dec1.height, 84);
    let RawImageData::Float(pix1) = dec1.data else { panic!("expected float") };
    // Interior pixels (away from zero-padded Conv border) should match target cleanly.
    let center = &pix1[(42 * 100 + 50) * 3..(42 * 100 + 50) * 3 + 3];
    assert_relative_eq!(center[0], target[0], epsilon = 0.01);
    assert_relative_eq!(center[1], target[1], epsilon = 0.01);
    assert_relative_eq!(center[2], target[2], epsilon = 0.01);

    // 2. Test Bayer4ChJointDemosaic auto-configured from sidecar JSON
    let j_cfg = OnnxModelConfig::from_path_with_sidecar(&joint_onnx);
    assert!(j_cfg.has_noise_map);
    assert_eq!(j_cfg.tile_size, 32);
    let cfg2 = ProcessConfig {
        mode: ProcessingMode::RawDenoise,
        denoise: DenoiseConfig {
            backend: DenoiseBackend::Onnx(j_cfg),
            luma_strength: 1.0,
            chroma_strength: 1.0,
            highlight_reconstruction: false,
            ..Default::default()
        },
        dng: DngOutputConfig {
            bit_depth: BitDepth::F32,
            compression: DngCompression::Uncompressed,
            ..Default::default()
        },
        ..Default::default()
    };
    let rep2 = processor.process_file(&in_path, &out_joint, &cfg2).unwrap();
    assert!(rep2.denoise.unwrap().backend.contains("Bayer4ChJointDemosaic"));
    let dec2 = rawler::decode_file(&out_joint).unwrap();
    assert_eq!(dec2.width, 100);
    assert_eq!(dec2.height, 84);
    let RawImageData::Float(pix2) = dec2.data else { panic!("expected float") };
    // Every pixel across tile seams must match ground truth exactly!
    for p in pix2.as_chunks::<3>().0 {
        assert_relative_eq!(p[0], target[0], epsilon = 1e-4);
        assert_relative_eq!(p[1], target[1], epsilon = 1e-4);
        assert_relative_eq!(p[2], target[2], epsilon = 1e-4);
    }
}
