use thiserror::Error;

/// Unified error type for `meissa-core`.
#[derive(Debug, Error)]
pub enum MeissaError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("RAW decode error: {0}")]
    RawDecode(String),

    #[error("unsupported CFA pattern: {0}")]
    UnsupportedCfa(String),

    #[error("unsupported format: {0}")]
    UnsupportedFormat(String),

    #[error("invalid image dimensions ({width}x{height}): {reason}")]
    InvalidDimensions {
        width: usize,
        height: usize,
        reason: String,
    },

    #[error("Dual ISO pattern not detected (confidence={confidence:.3}, estimated_ev={estimated_ev:.2})")]
    DualIsoNotDetected { confidence: f32, estimated_ev: f32 },

    #[error("Dual ISO calibration failed: {0}")]
    CalibrationFailed(String),

    #[error("DNG write error: {0}")]
    DngWrite(String),

    #[error("ONNX model error: {0}")]
    OnnxModel(String),

    #[error("Lensfun error: {0}")]
    Lensfun(String),

    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
}

pub type Result<T> = std::result::Result<T, MeissaError>;
