//! Core RAW preprocessing library for **Meissa Photo Lab**.
//!
//! Provides:
//! - RAW decoding via `rawler` into active-area [`BayerFrame`] buffers
//! - 2x2 Bayer Super Pixel conversion (`Exact` and `CentroidAligned`)
//! - RAW-domain joint denoising & demosaicing (pure-Rust GAT VST patch
//!   denoiser + RCD + Inpaint-Opposed highlight reconstruction, plus pluggable `tract-onnx`
//!   ONNX neural inference behind the `onnx` feature)
//! - Pure-Rust Lensfun optical lens correction (vignetting, distortion, TCA)
//! - Magic Lantern Dual ISO detection, calibration, edge-directed interpolation,
//!   3-zone HDR fusion, and opponent-space chroma median smoothing
//! - Adobe DNG 1.4 LinearRaw (`PhotometricInterpretation = 34892`) writer

pub mod demosaic;
pub mod denoise;
pub mod dng;
pub mod dual_iso;
pub mod error;
pub mod image;
pub mod lensfun;
pub mod pipeline;
pub mod preview;
pub mod raw;
pub mod superpixel;

pub use denoise::{
    denoise_bayer_4ch, estimate_bayer_noise, process_raw_denoise_bayer, DenoiseBackend,
    DenoiseConfig, DenoiseSummary, NoiseEstimate, RawDenoiseConfig,
};
#[cfg(feature = "onnx")]
pub use denoise::{
    OnnxBayerResult, OnnxDenoiseRunner, OnnxModelConfig, OnnxModelLayout, OnnxModelManifest,
    OnnxTransfer,
};
pub use demosaic::{
    demosaic_bayer_f32, demosaic_malvar_f32, demosaic_rcd_f32, reconstruct_highlights,
    DemosaicAlgorithm,
};
pub use dng::{write_linear_dng, write_linear_dng_to_writer, BitDepth, DngCompression, DngOutputConfig};
pub use dual_iso::{
    calibrate_dual_iso, detect_dual_iso, fuse_dual_iso_bayer, reconstruct_dual_iso_bayer,
    smooth_chroma_rgb, ChromaSmoothMode, DualIsoBayerOutput, DualIsoCalibration, DualIsoConfig,
    DualIsoDetection, DualIsoFuseConfig, InterpolationMethod,
};
pub use error::{MeissaError, Result};
pub use image::{
    BayerFrame, BayerPattern, CameraMetadata, ColorChannel, ExifMetadata, IlluminantMatrix,
    LinearRgbImage,
};
pub use lensfun::{
    apply_lens_correction, apply_lensfun_from_config, CameraProfile, DistortionCalib,
    DistortionModel, LensDatabase, LensProfile, LensfunConfig, LensfunReport, ResampleKernel,
    ResolvedLensCorrection, TcaCalib, TcaModel, VignettingCalib,
};
pub use pipeline::{
    FrameProcessResult, InspectReport, ProcessConfig, ProcessReport, ProcessingMode, Processor,
    ProgressEvent,
};
pub use preview::{
    apply_subtractive_filmic, compute_histogram, quick_bayer_preview, render_srgb_preview,
    render_srgb_preview_with_look, PreviewLook, RgbHistogram, SrgbPreview,
};
pub use raw::{load_raw_bytes, load_raw_file};
pub use superpixel::{
    superpixel_bayer, superpixel_normalized_bayer, SuperPixelAlignment, SuperPixelConfig,
};
