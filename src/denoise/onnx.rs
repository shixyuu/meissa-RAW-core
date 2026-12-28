use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tract_onnx::prelude::*;

use crate::denoise::raw_denoise::{pack_bayer_4ch, unpack_bayer_4ch};
use crate::error::{MeissaError, Result};
use crate::image::{BayerPattern, CameraMetadata, LinearRgbImage};

/// Supported tensor layouts for open-source RAW neural models (ONNX).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum OnnxModelLayout {
    /// DemosaicNet / RawNIND style: `[1, 4(+1), H/2, W/2]` -> `[1, 3, H, W]`.
    #[default]
    Bayer4ChJointDemosaic,
    /// NAFNet-RAW / SIDD-RAW style: `[1, 4(+1), H/2, W/2]` -> `[1, 4, H/2, W/2]`.
    Bayer4ChDenoise,
    /// TreeNet / RawForge linear RGB style: `[1, 3(+1), H, W]` -> `[1, 3, H, W]`.
    LinearRgbDenoise,
}

/// Optional tonal conditioning applied before/after neural inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum OnnxTransfer {
    #[default]
    Linear,
    Gamma22,
    Sqrt,
}

/// Optional JSON sidecar manifest (`<model>.json`) describing a model's contract.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnnxModelManifest {
    pub layout: OnnxModelLayout,
    #[serde(default)]
    pub has_noise_map: bool,
    #[serde(default = "default_true")]
    pub apply_wb: bool,
    #[serde(default)]
    pub transfer: OnnxTransfer,
    #[serde(default = "default_tile_size")]
    pub tile_size: usize,
    #[serde(default = "default_overlap")]
    pub tile_overlap: usize,
    #[serde(default = "default_one")]
    pub noise_scale: f32,
}

fn default_true() -> bool {
    true
}
fn default_tile_size() -> usize {
    128
}
fn default_overlap() -> usize {
    16
}
fn default_one() -> f32 {
    1.0
}

/// Configuration for pluggable pure-Rust ONNX inference via `tract-onnx`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnnxModelConfig {
    pub model_path: PathBuf,
    pub layout: OnnxModelLayout,
    /// Append a constant normalized noise-sigma channel (`equiv_sigma * noise_scale`).
    pub has_noise_map: bool,
    /// Apply camera white-balance multipliers before inference and divide them back out afterward.
    pub apply_wb: bool,
    pub transfer: OnnxTransfer,
    /// Input-tensor tile width/height (must be even and >= 16).
    pub tile_size: usize,
    /// Overlap margin between adjacent input tiles for raised-cosine feather stitching.
    pub tile_overlap: usize,
    pub noise_scale: f32,
}

impl OnnxModelConfig {
    pub fn from_path_with_sidecar(model_path: impl Into<PathBuf>) -> Self {
        let model_path = model_path.into();
        let mut cfg = Self {
            model_path: model_path.clone(),
            layout: OnnxModelLayout::Bayer4ChJointDemosaic,
            has_noise_map: false,
            apply_wb: true,
            transfer: OnnxTransfer::Linear,
            tile_size: 128,
            tile_overlap: 16,
            noise_scale: 1.0,
        };
        if let Some(manifest) = try_load_manifest(&model_path) {
            cfg.layout = manifest.layout;
            cfg.has_noise_map = manifest.has_noise_map;
            cfg.apply_wb = manifest.apply_wb;
            cfg.transfer = manifest.transfer;
            cfg.tile_size = manifest.tile_size;
            cfg.tile_overlap = manifest.tile_overlap;
            cfg.noise_scale = manifest.noise_scale;
        }
        cfg
    }

    fn input_channels(&self) -> usize {
        let base = match self.layout {
            OnnxModelLayout::Bayer4ChJointDemosaic | OnnxModelLayout::Bayer4ChDenoise => 4,
            OnnxModelLayout::LinearRgbDenoise => 3,
        };
        base + usize::from(self.has_noise_map)
    }

    fn output_spec(&self) -> (usize, usize) {
        // Returns (output_channels, spatial_upscale_factor).
        match self.layout {
            OnnxModelLayout::Bayer4ChJointDemosaic => (3, 2),
            OnnxModelLayout::Bayer4ChDenoise => (4, 1),
            OnnxModelLayout::LinearRgbDenoise => (3, 1),
        }
    }
}

fn try_load_manifest(model_path: &Path) -> Option<OnnxModelManifest> {
    let mut sidecar = model_path.to_path_buf();
    sidecar.set_extension("json");
    if !sidecar.exists() {
        return None;
    }
    let text = std::fs::read_to_string(sidecar).ok()?;
    serde_json::from_str(&text).ok()
}

type RunnablePlan = Arc<TypedRunnableModel>;

/// Reusable tiled ONNX inference runner built on pure-Rust `tract-onnx`.
pub struct OnnxDenoiseRunner {
    cfg: OnnxModelConfig,
    tile: usize,
    overlap: usize,
    in_ch: usize,
    out_ch: usize,
    scale: usize,
    plan: RunnablePlan,
}

impl OnnxDenoiseRunner {
    /// Loads and optimizes an ONNX model for fixed square tiles of `cfg.tile_size`.
    pub fn load(cfg: OnnxModelConfig) -> Result<Self> {
        if !cfg.model_path.exists() {
            return Err(MeissaError::OnnxModel(format!(
                "model file not found: {}",
                cfg.model_path.display()
            )));
        }
        let tile = (cfg.tile_size.max(16) + 1) & !1;
        let overlap = cfg.tile_overlap.min(tile / 2 - 2);
        let in_ch = cfg.input_channels();
        let (out_ch, scale) = cfg.output_spec();

        let fact = InferenceFact::dt_shape(
            f32::datum_type(),
            tvec!(1usize, in_ch, tile, tile),
        );
        let model = tract_onnx::onnx()
            .model_for_path(&cfg.model_path)
            .map_err(|e| MeissaError::OnnxModel(format!("failed to parse ONNX: {e}")))?
            .with_input_fact(0, fact)
            .map_err(|e| MeissaError::OnnxModel(format!("failed to bind input shape: {e}")))?
            .into_optimized()
            .map_err(|e| MeissaError::OnnxModel(format!("failed to optimize ONNX graph: {e}")))?
            .into_runnable()
            .map_err(|e| MeissaError::OnnxModel(format!("failed to compile ONNX plan: {e}")))?;

        Ok(Self {
            cfg,
            tile,
            overlap,
            in_ch,
            out_ch,
            scale,
            plan: model,
        })
    }

    /// Runs tiled joint demosaicing or Bayer denoising on a normalized `(H, W)` Bayer frame.
    #[allow(clippy::too_many_arguments)]
    pub fn run_bayer(
        &self,
        width: usize,
        height: usize,
        pattern: BayerPattern,
        bayer: &[f32],
        wb_coeffs: [f32; 3],
        equiv_sigma: f32,
        metadata: CameraMetadata,
    ) -> Result<OnnxBayerResult> {
        let wb = if self.cfg.apply_wb {
            [
                wb_coeffs[0].max(1e-4),
                wb_coeffs[1].max(1e-4),
                wb_coeffs[2].max(1e-4),
            ]
        } else {
            [1.0, 1.0, 1.0]
        };

        let bw = width / 2;
        let bh = height / 2;
        let mut packed = pack_bayer_4ch(width, height, pattern, bayer, wb);
        apply_forward_transfer(&mut packed, self.cfg.transfer);

        let sigma = (equiv_sigma * self.cfg.noise_scale).clamp(0.0, 1.0);
        let stitched = self.run_tiled_planar(&packed, 4, bw, bh, sigma)?;
        let mut out_planar = stitched;
        apply_inverse_transfer(&mut out_planar, self.cfg.transfer);

        match self.cfg.layout {
            OnnxModelLayout::Bayer4ChJointDemosaic => {
                let inv_wb = [1.0 / wb[0], 1.0 / wb[1], 1.0 / wb[2]];
                let plane = width * height;
                let mut rgb = vec![0.0_f32; plane * 3];
                for i in 0..plane {
                    rgb[i * 3] = (out_planar[i] * inv_wb[0]).max(0.0);
                    rgb[i * 3 + 1] = (out_planar[plane + i] * inv_wb[1]).max(0.0);
                    rgb[i * 3 + 2] = (out_planar[2 * plane + i] * inv_wb[2]).max(0.0);
                }
                Ok(OnnxBayerResult::Rgb(Box::new(LinearRgbImage {
                    width,
                    height,
                    data: rgb,
                    metadata,
                })))
            }
            OnnxModelLayout::Bayer4ChDenoise => {
                let bayer_out = unpack_bayer_4ch(width, height, pattern, &out_planar, wb);
                Ok(OnnxBayerResult::Bayer(bayer_out))
            }
            OnnxModelLayout::LinearRgbDenoise => Err(MeissaError::OnnxModel(
                "LinearRgbDenoise model cannot run directly on raw Bayer input".to_string(),
            )),
        }
    }

    /// Runs tiled denoising on an interleaved linear RGB image.
    pub fn run_linear_rgb(&self, img: &mut LinearRgbImage, equiv_sigma: f32) -> Result<()> {
        if self.cfg.layout != OnnxModelLayout::LinearRgbDenoise {
            return Err(MeissaError::OnnxModel(
                "expected LinearRgbDenoise layout for RGB inference".to_string(),
            ));
        }
        let wb = if self.cfg.apply_wb {
            [
                img.metadata.wb_coeffs[0].max(1e-4),
                img.metadata.wb_coeffs[1].max(1e-4),
                img.metadata.wb_coeffs[2].max(1e-4),
            ]
        } else {
            [1.0, 1.0, 1.0]
        };
        let inv_wb = [1.0 / wb[0], 1.0 / wb[1], 1.0 / wb[2]];
        let plane = img.width * img.height;

        let mut planar = vec![0.0_f32; plane * 3];
        for (i, p) in img.data.as_chunks::<3>().0.iter().enumerate() {
            planar[i] = p[0] * wb[0];
            planar[plane + i] = p[1] * wb[1];
            planar[2 * plane + i] = p[2] * wb[2];
        }
        apply_forward_transfer(&mut planar, self.cfg.transfer);

        let sigma = (equiv_sigma * self.cfg.noise_scale).clamp(0.0, 1.0);
        let mut out_planar = self.run_tiled_planar(&planar, 3, img.width, img.height, sigma)?;
        apply_inverse_transfer(&mut out_planar, self.cfg.transfer);

        for (i, p) in img.data.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            p[0] = (out_planar[i] * inv_wb[0]).max(0.0);
            p[1] = (out_planar[plane + i] * inv_wb[1]).max(0.0);
            p[2] = (out_planar[2 * plane + i] * inv_wb[2]).max(0.0);
        }
        Ok(())
    }

    fn run_tiled_planar(
        &self,
        src_planar: &[f32],
        base_ch: usize,
        src_w: usize,
        src_h: usize,
        sigma: f32,
    ) -> Result<Vec<f32>> {
        let tile = self.tile;
        let overlap = self.overlap;
        let stride = tile.saturating_sub(2 * overlap).max(1);
        let out_tile = tile * self.scale;
        let out_w = src_w * self.scale;
        let out_h = src_h * self.scale;
        let out_plane = out_w * out_h;
        let src_plane = src_w * src_h;

        let mut out_acc = vec![0.0_f32; self.out_ch * out_plane];
        let mut wt_acc = vec![0.0_f32; out_plane];

        // 1D raised-cosine feather weights inside output tile overlap borders.
        let out_ov = overlap * self.scale;
        let weight_1d = build_feather_1d(out_tile, out_ov);

        let tile_starts = |dim: usize| -> Vec<usize> {
            let mut starts = Vec::new();
            let mut p = 0usize;
            loop {
                starts.push(p);
                if p + tile >= dim {
                    break;
                }
                p += stride;
            }
            starts
        };

        let y_starts = tile_starts(src_h);
        let x_starts = tile_starts(src_w);
        let mut tile_in = vec![0.0_f32; self.in_ch * tile * tile];

        for &ty in &y_starts {
            for &tx in &x_starts {
                // Fill input tile with mirror-reflected border padding.
                for ch in 0..base_ch {
                    let src_ch = &src_planar[ch * src_plane..(ch + 1) * src_plane];
                    let dst_ch = &mut tile_in[ch * tile * tile..(ch + 1) * tile * tile];
                    for ly in 0..tile {
                        let sy = reflect_index(ty + ly, src_h);
                        let src_row = &src_ch[sy * src_w..(sy + 1) * src_w];
                        let dst_row = &mut dst_ch[ly * tile..(ly + 1) * tile];
                        for (lx, dst) in dst_row.iter_mut().enumerate() {
                            let sx = reflect_index(tx + lx, src_w);
                            *dst = src_row[sx];
                        }
                    }
                }
                if self.cfg.has_noise_map {
                    let dst_sigma = &mut tile_in[base_ch * tile * tile..(base_ch + 1) * tile * tile];
                    dst_sigma.fill(sigma);
                }

                let tensor = Tensor::from_shape(&[1, self.in_ch, tile, tile], &tile_in)
                    .map_err(|e| MeissaError::OnnxModel(format!("failed to create input tensor: {e}")))?;
                let outputs = self
                    .plan
                    .run(tvec!(tensor.into()))
                    .map_err(|e| MeissaError::OnnxModel(format!("ONNX inference failed: {e}")))?;
                let out_tensor = outputs
                    .first()
                    .ok_or_else(|| MeissaError::OnnxModel("ONNX model produced no outputs".to_string()))?;

                let shape = out_tensor.shape();
                if shape != [1, self.out_ch, out_tile, out_tile] {
                    return Err(MeissaError::OnnxModel(format!(
                        "unexpected ONNX output shape {shape:?}, expected [1, {}, {out_tile}, {out_tile}]",
                        self.out_ch
                    )));
                }

                let view = out_tensor
                    .try_as_plain_ram()
                    .map_err(|e| MeissaError::OnnxModel(format!("output tensor not readable: {e}")))?;
                let out_slice = view
                    .as_slice::<f32>()
                    .map_err(|e| MeissaError::OnnxModel(format!("output tensor not f32: {e}")))?;

                let oy0 = ty * self.scale;
                let ox0 = tx * self.scale;
                let max_ly = (out_h.saturating_sub(oy0)).min(out_tile);
                let max_lx = (out_w.saturating_sub(ox0)).min(out_tile);

                for ly in 0..max_ly {
                    // Use full weight 1.0 on image outer edges where no adjacent tile overlaps.
                    let wy = if (oy0 == 0 && ly < out_ov)
                        || (oy0 + out_tile >= out_h && ly >= out_tile - out_ov)
                    {
                        1.0
                    } else {
                        weight_1d[ly]
                    };
                    let dy = oy0 + ly;
                    for (lx, &w_1d) in weight_1d.iter().enumerate().take(max_lx) {
                        let wx = if (ox0 == 0 && lx < out_ov)
                            || (ox0 + out_tile >= out_w && lx >= out_tile - out_ov)
                        {
                            1.0
                        } else {
                            w_1d
                        };
                        let w = wy * wx;
                        let dst_i = dy * out_w + (ox0 + lx);
                        let src_i = ly * out_tile + lx;
                        wt_acc[dst_i] += w;
                        for ch in 0..self.out_ch {
                            out_acc[ch * out_plane + dst_i] +=
                                w * out_slice[ch * out_tile * out_tile + src_i];
                        }
                    }
                }
            }
        }

        for i in 0..out_plane {
            let inv_w = if wt_acc[i] > 1e-6 { 1.0 / wt_acc[i] } else { 1.0 };
            for ch in 0..self.out_ch {
                out_acc[ch * out_plane + i] *= inv_w;
            }
        }

        Ok(out_acc)
    }
}

pub enum OnnxBayerResult {
    Rgb(Box<LinearRgbImage>),
    Bayer(Vec<f32>),
}

#[inline]
fn reflect_index(idx: usize, len: usize) -> usize {
    if idx < len {
        return idx;
    }
    if len <= 1 {
        return 0;
    }
    let period = 2 * (len - 1);
    let m = idx % period;
    if m < len { m } else { period - m }
}

fn build_feather_1d(len: usize, overlap: usize) -> Vec<f32> {
    let mut w = vec![1.0_f32; len];
    if overlap == 0 {
        return w;
    }
    for i in 0..overlap.min(len) {
        let t = (i as f32 + 0.5) / overlap as f32;
        let ramp = 0.5 - 0.5 * (std::f32::consts::PI * t).cos();
        w[i] = ramp.max(1e-3);
        w[len - 1 - i] = w[i];
    }
    w
}

fn apply_forward_transfer(buf: &mut [f32], transfer: OnnxTransfer) {
    match transfer {
        OnnxTransfer::Linear => {}
        OnnxTransfer::Gamma22 => {
            for v in buf {
                let sign = if *v < 0.0 { -1.0 } else { 1.0 };
                *v = sign * v.abs().powf(1.0 / 2.2);
            }
        }
        OnnxTransfer::Sqrt => {
            for v in buf {
                let sign = if *v < 0.0 { -1.0 } else { 1.0 };
                *v = sign * v.abs().sqrt();
            }
        }
    }
}

fn apply_inverse_transfer(buf: &mut [f32], transfer: OnnxTransfer) {
    match transfer {
        OnnxTransfer::Linear => {}
        OnnxTransfer::Gamma22 => {
            for v in buf {
                let sign = if *v < 0.0 { -1.0 } else { 1.0 };
                *v = sign * v.abs().powf(2.2);
            }
        }
        OnnxTransfer::Sqrt => {
            for v in buf {
                let sign = if *v < 0.0 { -1.0 } else { 1.0 };
                *v = sign * (*v) * (*v);
            }
        }
    }
}
