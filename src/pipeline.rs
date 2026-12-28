use std::path::{Path, PathBuf};
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::denoise::{process_raw_denoise_bayer, DenoiseConfig, DenoiseSummary};
use crate::demosaic::{demosaic_bayer_f32, DemosaicAlgorithm};
use crate::dng::{write_linear_dng, DngOutputConfig};
use crate::dual_iso::{
    detect_dual_iso, reconstruct_dual_iso_bayer, smooth_chroma_rgb, DualIsoCalibration,
    DualIsoConfig, DualIsoDetection,
};
use crate::error::{MeissaError, Result};
use crate::image::{BayerFrame, CameraMetadata, LinearRgbImage};
use crate::lensfun::{apply_lensfun_from_config, LensfunConfig, LensfunReport};
use crate::raw::load_raw_file;
use crate::superpixel::{superpixel_bayer, SuperPixelConfig};

/// High-level processing mode for RAW preprocessing.
///
/// Note: Magic Lantern Dual ISO and 2x2 Bayer Super Pixel are mutually exclusive
/// and cannot be enabled at the same time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ProcessingMode {
    /// Detect Dual ISO automatically; route Dual ISO frames to full-res `DualIsoFullRes`
    /// and standard single-ISO frames to `SuperPixel`.
    #[default]
    Auto,
    /// Standard 2x2 Bayer Super Pixel producing `(H/2, W/2)` Linear DNG (Dual ISO disabled).
    SuperPixel,
    /// RAW-domain joint denoise + RCD/ONNX demosaic + highlight reconstruction.
    RawDenoise,
    /// Magic Lantern Dual ISO HDR fusion + RCD/Malvar demosaic producing `(H, W)` Linear DNG.
    DualIsoFullRes,
    /// Magic Lantern Dual ISO HDR fusion + RAW-domain denoise/demosaic producing `(H, W)` HDR Linear DNG.
    DualIsoDenoise,
}

/// Complete preprocessing pipeline configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProcessConfig {
    pub mode: ProcessingMode,
    pub demosaic: DemosaicAlgorithm,
    pub superpixel: SuperPixelConfig,
    pub dual_iso: DualIsoConfig,
    pub denoise: DenoiseConfig,
    pub lensfun: LensfunConfig,
    pub dng: DngOutputConfig,
    /// Optional DNG `BaselineExposure` override in EV stops.
    pub baseline_exposure: Option<f32>,
}

impl Default for ProcessConfig {
    fn default() -> Self {
        Self {
            mode: ProcessingMode::Auto,
            demosaic: DemosaicAlgorithm::Rcd,
            superpixel: SuperPixelConfig::default(),
            dual_iso: DualIsoConfig::default(),
            denoise: DenoiseConfig::default(),
            lensfun: LensfunConfig::default(),
            dng: DngOutputConfig::default(),
            baseline_exposure: None,
        }
    }
}

impl ProcessConfig {
    /// Validates cross-option invariants before running the pipeline.
    pub fn validate(&self) -> Result<()> {
        let has_dual_iso_override = self.dual_iso.force
            || self.dual_iso.phase_override.is_some()
            || self.dual_iso.ev_override.is_some();
        if self.mode == ProcessingMode::SuperPixel && has_dual_iso_override {
            return Err(MeissaError::InvalidConfig(
                "Dual ISO and Super Pixel cannot be enabled at the same time".to_string(),
            ));
        }
        Ok(())
    }
}

/// Progress notification emitted by [`Processor::process_file_with_progress`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProgressEvent {
    pub stage: String,
    pub progress: f32,
}

/// Diagnostic inspection report for a RAW file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InspectReport {
    pub input_path: PathBuf,
    pub width: usize,
    pub height: usize,
    pub bayer_pattern: String,
    pub sensor_bps: usize,
    pub black_level: [f32; 4],
    pub white_level: [f32; 4],
    pub has_optical_black_by_phase: bool,
    pub metadata: CameraMetadata,
    pub dual_iso: DualIsoDetection,
}

/// Output summary returned after processing a RAW file into a Linear DNG.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcessReport {
    pub input_path: PathBuf,
    pub output_path: PathBuf,
    pub requested_mode: ProcessingMode,
    pub effective_mode: ProcessingMode,
    pub input_width: usize,
    pub input_height: usize,
    pub output_width: usize,
    pub output_height: usize,
    pub bayer_pattern: String,
    pub dual_iso_detection: Option<DualIsoDetection>,
    pub dual_iso_calibration: Option<DualIsoCalibration>,
    pub denoise: Option<DenoiseSummary>,
    pub lensfun: Option<LensfunReport>,
    pub elapsed_ms: u64,
}

/// Detailed result returned by [`Processor::process_frame_detailed`].
#[derive(Debug, Clone)]
pub struct FrameProcessResult {
    pub image: LinearRgbImage,
    pub effective_mode: ProcessingMode,
    pub dual_iso_detection: Option<DualIsoDetection>,
    pub dual_iso_calibration: Option<DualIsoCalibration>,
    pub denoise: Option<DenoiseSummary>,
    pub lensfun: Option<LensfunReport>,
}

/// Normalizes an unscaled [`BayerFrame`] into linear units without clamping negative noise.
fn normalize_bayer_frame(frame: &BayerFrame) -> Result<Vec<f32>> {
    let mut inv_range = [0.0_f32; 4];
    for pos in 0..4 {
        let range = frame.white_level[pos] - frame.black_level[pos];
        if !range.is_finite() || range <= 0.0 {
            return Err(MeissaError::CalibrationFailed(format!(
                "invalid black/white range at Bayer position {pos}: black={}, white={}",
                frame.black_level[pos], frame.white_level[pos]
            )));
        }
        inv_range[pos] = 1.0 / range;
    }

    let w = frame.width;
    let mut out = vec![0.0_f32; frame.data.len()];
    out.par_chunks_mut(w).enumerate().for_each(|(y, dst_row)| {
        let src_row = &frame.data[y * w..(y + 1) * w];
        let ry = (y & 1) << 1;
        for (x, dst) in dst_row.iter_mut().enumerate() {
            let pos = ry | (x & 1);
            *dst = (src_row[x] - frame.black_level[pos]) * inv_range[pos];
        }
    });
    Ok(out)
}

/// Stateless orchestrator for inspecting and preprocessing RAW images.
#[derive(Debug, Default, Clone)]
pub struct Processor;

impl Processor {
    pub fn new() -> Self {
        Self
    }

    /// Decodes a RAW file and reports dimensions, color metadata, and Dual ISO detection metrics.
    pub fn inspect_file(&self, path: &Path) -> Result<InspectReport> {
        let frame = load_raw_file(path)?;
        let dual_iso = detect_dual_iso(&frame);
        Ok(InspectReport {
            input_path: path.to_path_buf(),
            width: frame.width,
            height: frame.height,
            bayer_pattern: frame.pattern.as_str().to_string(),
            sensor_bps: frame.sensor_bps,
            black_level: frame.black_level,
            white_level: frame.white_level,
            has_optical_black_by_phase: frame.optical_black_by_phase.is_some(),
            metadata: frame.metadata,
            dual_iso,
        })
    }

    /// Processes an in-memory [`BayerFrame`] and returns the image along with stage reports.
    pub fn process_frame_detailed(
        &self,
        frame: &BayerFrame,
        cfg: &ProcessConfig,
    ) -> Result<FrameProcessResult> {
        cfg.validate()?;

        let mut effective_mode = cfg.mode;
        let mut detection_opt = None;
        let mut calibration_opt = None;
        let mut denoise_opt = None;

        if effective_mode == ProcessingMode::Auto {
            let det = detect_dual_iso(frame);
            detection_opt = Some(det);
            if det.is_dual_iso
                || cfg.dual_iso.force
                || cfg.dual_iso.phase_override.is_some()
                || cfg.dual_iso.ev_override.is_some()
            {
                effective_mode = ProcessingMode::DualIsoFullRes;
            } else {
                effective_mode = ProcessingMode::SuperPixel;
            }
        }

        let mut rgb = match effective_mode {
            ProcessingMode::SuperPixel => superpixel_bayer(frame, &cfg.superpixel)?,
            ProcessingMode::RawDenoise => {
                let norm = normalize_bayer_frame(frame)?;
                let mut dn_cfg = cfg.denoise.clone();
                dn_cfg.demosaic = cfg.demosaic;
                let (img, summary) = process_raw_denoise_bayer(
                    frame.width,
                    frame.height,
                    frame.pattern,
                    &norm,
                    frame.metadata.wb_coeffs,
                    [1.0, 1.0, 1.0],
                    frame.metadata.clone(),
                    &dn_cfg,
                )?;
                denoise_opt = Some(summary);
                img
            }
            ProcessingMode::DualIsoFullRes => {
                let dual = reconstruct_dual_iso_bayer(frame, &cfg.dual_iso)?;
                detection_opt = Some(dual.detection);
                calibration_opt = Some(dual.calibration);
                let mut img = demosaic_bayer_f32(
                    cfg.demosaic,
                    frame.width,
                    frame.height,
                    frame.pattern,
                    &dual.data,
                    frame.metadata.wb_coeffs,
                    frame.metadata.clone(),
                )?;
                smooth_chroma_rgb(&mut img, cfg.dual_iso.chroma_smooth);
                img
            }
            ProcessingMode::DualIsoDenoise => {
                let dual = reconstruct_dual_iso_bayer(frame, &cfg.dual_iso)?;
                detection_opt = Some(dual.detection);
                calibration_opt = Some(dual.calibration);
                let mut dn_cfg = cfg.denoise.clone();
                dn_cfg.demosaic = cfg.demosaic;
                let (mut img, summary) = process_raw_denoise_bayer(
                    frame.width,
                    frame.height,
                    frame.pattern,
                    &dual.data,
                    frame.metadata.wb_coeffs,
                    [1.0, 1.0, 1.0],
                    frame.metadata.clone(),
                    &dn_cfg,
                )?;
                smooth_chroma_rgb(&mut img, cfg.dual_iso.chroma_smooth);
                denoise_opt = Some(summary);
                img
            }
            ProcessingMode::Auto => unreachable!("Auto resolved above"),
        };

        let lensfun_opt = if cfg.lensfun.enabled {
            apply_lensfun_from_config(&mut rgb, &cfg.lensfun)?
        } else {
            None
        };

        if let Some(ev) = cfg.baseline_exposure {
            rgb.metadata.baseline_exposure = ev;
        }

        Ok(FrameProcessResult {
            image: rgb,
            effective_mode,
            dual_iso_detection: detection_opt,
            dual_iso_calibration: calibration_opt,
            denoise: denoise_opt,
            lensfun: lensfun_opt,
        })
    }

    /// Processes an in-memory [`BayerFrame`] into a [`LinearRgbImage`].
    pub fn process_frame(
        &self,
        frame: &BayerFrame,
        cfg: &ProcessConfig,
    ) -> Result<(
        LinearRgbImage,
        ProcessingMode,
        Option<DualIsoDetection>,
        Option<DualIsoCalibration>,
    )> {
        let res = self.process_frame_detailed(frame, cfg)?;
        Ok((
            res.image,
            res.effective_mode,
            res.dual_iso_detection,
            res.dual_iso_calibration,
        ))
    }

    /// Processes `input` and writes a Linear DNG to `output`.
    pub fn process_file(
        &self,
        input: &Path,
        output: &Path,
        cfg: &ProcessConfig,
    ) -> Result<ProcessReport> {
        self.process_file_with_progress(input, output, cfg, |_| {})
    }

    /// Processes `input` and writes a Linear DNG to `output`, invoking `on_progress` at each stage.
    pub fn process_file_with_progress<F>(
        &self,
        input: &Path,
        output: &Path,
        cfg: &ProcessConfig,
        mut on_progress: F,
    ) -> Result<ProcessReport>
    where
        F: FnMut(ProgressEvent),
    {
        let start = Instant::now();
        on_progress(ProgressEvent {
            stage: "decoding".to_string(),
            progress: 0.05,
        });

        let frame = load_raw_file(input)?;
        on_progress(ProgressEvent {
            stage: "processing".to_string(),
            progress: 0.35,
        });

        let res = self.process_frame_detailed(&frame, cfg)?;

        on_progress(ProgressEvent {
            stage: "writing_dng".to_string(),
            progress: 0.80,
        });

        if let Some(parent) = output.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        write_linear_dng(output, &res.image, &cfg.dng)?;

        on_progress(ProgressEvent {
            stage: "done".to_string(),
            progress: 1.0,
        });

        Ok(ProcessReport {
            input_path: input.to_path_buf(),
            output_path: output.to_path_buf(),
            requested_mode: cfg.mode,
            effective_mode: res.effective_mode,
            input_width: frame.width,
            input_height: frame.height,
            output_width: res.image.width,
            output_height: res.image.height,
            bayer_pattern: frame.pattern.as_str().to_string(),
            dual_iso_detection: res.dual_iso_detection,
            dual_iso_calibration: res.dual_iso_calibration,
            denoise: res.denoise,
            lensfun: res.lensfun,
            elapsed_ms: start.elapsed().as_millis() as u64,
        })
    }
}
