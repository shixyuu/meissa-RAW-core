pub mod noise;
#[cfg(feature = "onnx")]
pub mod onnx;
pub mod raw_denoise;

pub use noise::{estimate_bayer_noise, NoiseEstimate};
#[cfg(feature = "onnx")]
pub use onnx::{
    OnnxBayerResult, OnnxDenoiseRunner, OnnxModelConfig, OnnxModelLayout, OnnxModelManifest,
    OnnxTransfer,
};
pub use raw_denoise::{denoise_bayer_4ch, pack_bayer_4ch, unpack_bayer_4ch, RawDenoiseConfig};

use serde::{Deserialize, Serialize};

use crate::demosaic::{demosaic_bayer_f32, reconstruct_highlights, DemosaicAlgorithm};
use crate::error::Result;
use crate::image::{BayerPattern, CameraMetadata, LinearRgbImage};

/// RAW denoising execution backend selection.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub enum DenoiseBackend {
    /// Built-in pure-Rust GAT variance-stabilized 4-channel patch denoiser + RCD/Malvar.
    #[default]
    Classical,
    /// User-supplied ONNX model executed via pure-Rust `tract-onnx`.
    #[cfg(feature = "onnx")]
    Onnx(OnnxModelConfig),
}

/// Configuration for RAW-domain joint denoising & demosaicing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DenoiseConfig {
    pub backend: DenoiseBackend,
    pub demosaic: DemosaicAlgorithm,
    pub raw_denoise: RawDenoiseConfig,
    /// Luma blend strength (`0.0` = no denoising, `1.0` = full denoiser luma).
    pub luma_strength: f32,
    /// Chroma blend strength (`0.0` = no denoising, `1.0` = full denoiser chroma).
    pub chroma_strength: f32,
    pub highlight_reconstruction: bool,
    pub highlight_strength: f32,
}

impl Default for DenoiseConfig {
    fn default() -> Self {
        Self {
            backend: DenoiseBackend::Classical,
            demosaic: DemosaicAlgorithm::Rcd,
            raw_denoise: RawDenoiseConfig::default(),
            luma_strength: 0.55,
            chroma_strength: 0.80,
            highlight_reconstruction: true,
            highlight_strength: 1.0,
        }
    }
}

/// Summary report emitted by the RAW denoising stage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DenoiseSummary {
    pub backend: String,
    pub demosaic: DemosaicAlgorithm,
    pub noise: NoiseEstimate,
    pub highlight_reconstruction: bool,
}

/// Runs RAW-domain denoising + demosaicing + highlight reconstruction.
///
/// Input `bayer_norm` is normalized camera-native linear Bayer data (unclamped negatives allowed).
/// Attaches the estimated DNG `NoiseProfile` to the returned image's metadata.
#[allow(clippy::too_many_arguments)]
pub fn process_raw_denoise_bayer(
    width: usize,
    height: usize,
    pattern: BayerPattern,
    bayer_norm: &[f32],
    wb_coeffs: [f32; 3],
    clip_levels: [f32; 3],
    mut metadata: CameraMetadata,
    cfg: &DenoiseConfig,
) -> Result<(LinearRgbImage, DenoiseSummary)> {
    let noise = estimate_bayer_noise(width, height, pattern, bayer_norm, wb_coeffs);
    metadata.noise_profile = Some(noise.channel_profile);

    let (mut img, backend_label) = match &cfg.backend {
        DenoiseBackend::Classical => {
            let mut rd_cfg = cfg.raw_denoise;
            rd_cfg.luma_strength = cfg.luma_strength;
            rd_cfg.chroma_strength = cfg.chroma_strength;
            let denoised_bayer =
                denoise_bayer_4ch(width, height, pattern, bayer_norm, wb_coeffs, &noise, &rd_cfg);
            let rgb = demosaic_bayer_f32(
                cfg.demosaic,
                width,
                height,
                pattern,
                &denoised_bayer,
                wb_coeffs,
                metadata,
            )?;
            (rgb, "classical-gat-nlm".to_string())
        }
        #[cfg(feature = "onnx")]
        DenoiseBackend::Onnx(onnx_cfg) => {
            let runner = OnnxDenoiseRunner::load(onnx_cfg.clone())?;
            let rgb = match onnx_cfg.layout {
                OnnxModelLayout::Bayer4ChJointDemosaic => {
                    let OnnxBayerResult::Rgb(mut joint) = runner.run_bayer(
                        width,
                        height,
                        pattern,
                        bayer_norm,
                        wb_coeffs,
                        noise.equiv_sigma,
                        metadata.clone(),
                    )?
                    else {
                        unreachable!("Bayer4ChJointDemosaic always returns Rgb");
                    };
                    if cfg.luma_strength < 0.999 || cfg.chroma_strength < 0.999 {
                        let base = demosaic_bayer_f32(
                            cfg.demosaic,
                            width,
                            height,
                            pattern,
                            bayer_norm,
                            wb_coeffs,
                            metadata,
                        )?;
                        blend_luma_chroma(&base, &mut joint, cfg.luma_strength, cfg.chroma_strength);
                    }
                    *joint
                }
                OnnxModelLayout::Bayer4ChDenoise => {
                    let OnnxBayerResult::Bayer(denoised_bayer) = runner.run_bayer(
                        width,
                        height,
                        pattern,
                        bayer_norm,
                        wb_coeffs,
                        noise.equiv_sigma,
                        metadata.clone(),
                    )?
                    else {
                        unreachable!("Bayer4ChDenoise always returns Bayer");
                    };
                    let mut rgb = demosaic_bayer_f32(
                        cfg.demosaic,
                        width,
                        height,
                        pattern,
                        &denoised_bayer,
                        wb_coeffs,
                        metadata.clone(),
                    )?;
                    if cfg.luma_strength < 0.999 || cfg.chroma_strength < 0.999 {
                        let base = demosaic_bayer_f32(
                            cfg.demosaic,
                            width,
                            height,
                            pattern,
                            bayer_norm,
                            wb_coeffs,
                            metadata,
                        )?;
                        blend_luma_chroma(&base, &mut rgb, cfg.luma_strength, cfg.chroma_strength);
                    }
                    rgb
                }
                OnnxModelLayout::LinearRgbDenoise => {
                    let base = demosaic_bayer_f32(
                        cfg.demosaic,
                        width,
                        height,
                        pattern,
                        bayer_norm,
                        wb_coeffs,
                        metadata,
                    )?;
                    let mut rgb = base.clone();
                    runner.run_linear_rgb(&mut rgb, noise.equiv_sigma)?;
                    if cfg.luma_strength < 0.999 || cfg.chroma_strength < 0.999 {
                        blend_luma_chroma(&base, &mut rgb, cfg.luma_strength, cfg.chroma_strength);
                    }
                    rgb
                }
            };
            (rgb, format!("onnx:{:?}", onnx_cfg.layout))
        }
    };

    if cfg.highlight_reconstruction {
        reconstruct_highlights(&mut img, clip_levels, cfg.highlight_strength);
    }

    Ok((
        img,
        DenoiseSummary {
            backend: backend_label,
            demosaic: cfg.demosaic,
            noise,
            highlight_reconstruction: cfg.highlight_reconstruction,
        },
    ))
}

#[cfg(feature = "onnx")]
fn blend_luma_chroma(base: &LinearRgbImage, denoised: &mut LinearRgbImage, luma_s: f32, chroma_s: f32) {
    let ls = luma_s.clamp(0.0, 1.0);
    let cs = chroma_s.clamp(0.0, 1.0);
    for (b, d) in base
        .data
        .as_chunks::<3>()
        .0
        .iter()
        .zip(denoised.data.as_chunks_mut::<3>().0.iter_mut())
    {
        let bg = b[1];
        let dg = d[1];
        let og = bg + (dg - bg) * ls;
        let oc1 = (b[0] - bg) + ((d[0] - dg) - (b[0] - bg)) * cs;
        let oc2 = (b[2] - bg) + ((d[2] - dg) - (b[2] - bg)) * cs;
        d[0] = (og + oc1).max(0.0);
        d[1] = og.max(0.0);
        d[2] = (og + oc2).max(0.0);
    }
}
