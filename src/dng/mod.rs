pub mod tags;
mod writer;

use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::Result;
use crate::image::LinearRgbImage;

pub use writer::write_linear_dng_to_writer;

/// Output sample bit depth for Linear DNG files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum BitDepth {
    /// 16-bit unsigned integer (`0..=65535`), universally supported by RAW converters.
    #[default]
    U16,
    /// 32-bit IEEE floating point (`SampleFormat = 3`), preserving unclipped HDR values.
    F32,
}

/// Output compression scheme for Linear DNG image strips.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum DngCompression {
    /// Uncompressed (`Compression = 1`), fastest write and widest decoder support (including `rawler`).
    #[default]
    Uncompressed,
    /// RFC 1950 zlib-wrapped Deflate (`Compression = 8`, `Predictor = 1`).
    Deflate,
}

/// Options controlling Adobe Linear DNG serialization.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DngOutputConfig {
    pub bit_depth: BitDepth,
    pub compression: DngCompression,
    /// Add deterministic TPDF dither in `[-0.5, +0.5]` when quantizing to `U16`.
    pub dither: bool,
    /// Embed an 8-bit sRGB preview thumbnail in IFD0 and store LinearRaw in SubIFD.
    pub embed_preview: bool,
    pub preview_max_dim: usize,
    pub rows_per_strip: usize,
    pub software: String,
}

impl Default for DngOutputConfig {
    fn default() -> Self {
        Self {
            bit_depth: BitDepth::U16,
            compression: DngCompression::Uncompressed,
            dither: true,
            embed_preview: true,
            preview_max_dim: 256,
            rows_per_strip: 32,
            software: concat!("Meissa Photo Lab ", env!("CARGO_PKG_VERSION")).to_string(),
        }
    }
}

/// Writes `img` to `path` as an Adobe DNG 1.4 LinearRaw file (`PhotometricInterpretation = 34892`).
pub fn write_linear_dng(path: &Path, img: &LinearRgbImage, cfg: &DngOutputConfig) -> Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    write_linear_dng_to_writer(&mut writer, img, cfg)
}
