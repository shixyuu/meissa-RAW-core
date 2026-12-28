// Standard TIFF 6.0 / TIFF-EP / DNG 1.4 / EXIF tag identifiers.
pub const TAG_NEW_SUBFILE_TYPE: u16 = 254;
pub const TAG_IMAGE_WIDTH: u16 = 256;
pub const TAG_IMAGE_LENGTH: u16 = 257;
pub const TAG_BITS_PER_SAMPLE: u16 = 258;
pub const TAG_COMPRESSION: u16 = 259;
pub const TAG_PHOTOMETRIC_INTERPRETATION: u16 = 262;
pub const TAG_MAKE: u16 = 271;
pub const TAG_MODEL: u16 = 272;
pub const TAG_STRIP_OFFSETS: u16 = 273;
pub const TAG_ORIENTATION: u16 = 274;
pub const TAG_SAMPLES_PER_PIXEL: u16 = 277;
pub const TAG_ROWS_PER_STRIP: u16 = 278;
pub const TAG_STRIP_BYTE_COUNTS: u16 = 279;
pub const TAG_PLANAR_CONFIGURATION: u16 = 284;
pub const TAG_SOFTWARE: u16 = 305;
pub const TAG_DATE_TIME: u16 = 306;
pub const TAG_PREDICTOR: u16 = 317;
pub const TAG_SUB_IFDS: u16 = 330;
pub const TAG_SAMPLE_FORMAT: u16 = 339;
pub const TAG_EXIF_IFD: u16 = 34665;

// DNG tags
pub const TAG_DNG_VERSION: u16 = 50706;
pub const TAG_DNG_BACKWARD_VERSION: u16 = 50707;
pub const TAG_UNIQUE_CAMERA_MODEL: u16 = 50708;
pub const TAG_BLACK_LEVEL_REPEAT_DIM: u16 = 50713;
pub const TAG_BLACK_LEVEL: u16 = 50714;
pub const TAG_WHITE_LEVEL: u16 = 50717;
pub const TAG_DEFAULT_SCALE: u16 = 50718;
pub const TAG_DEFAULT_CROP_ORIGIN: u16 = 50719;
pub const TAG_DEFAULT_CROP_SIZE: u16 = 50720;
pub const TAG_COLOR_MATRIX_1: u16 = 50721;
pub const TAG_COLOR_MATRIX_2: u16 = 50722;
pub const TAG_AS_SHOT_NEUTRAL: u16 = 50728;
pub const TAG_BASELINE_EXPOSURE: u16 = 50730;
pub const TAG_LINEAR_RESPONSE_LIMIT: u16 = 50734;
pub const TAG_CALIBRATION_ILLUMINANT_1: u16 = 50778;
pub const TAG_CALIBRATION_ILLUMINANT_2: u16 = 50779;
pub const TAG_ACTIVE_AREA: u16 = 50829;
pub const TAG_NOISE_PROFILE: u16 = 51041;

// EXIF SubIFD tags
pub const TAG_EXIF_EXPOSURE_TIME: u16 = 33434;
pub const TAG_EXIF_F_NUMBER: u16 = 33437;
pub const TAG_EXIF_ISO_SPEED_RATINGS: u16 = 34855;
pub const TAG_EXIF_VERSION: u16 = 36864;
pub const TAG_EXIF_DATE_TIME_ORIGINAL: u16 = 36867;
pub const TAG_EXIF_FOCAL_LENGTH: u16 = 37386;
pub const TAG_EXIF_LENS_MODEL: u16 = 42036;

// TIFF field type codes
pub const TYPE_BYTE: u16 = 1;
pub const TYPE_ASCII: u16 = 2;
pub const TYPE_SHORT: u16 = 3;
pub const TYPE_LONG: u16 = 4;
pub const TYPE_RATIONAL: u16 = 5;
pub const TYPE_UNDEFINED: u16 = 7;
pub const TYPE_SRATIONAL: u16 = 10;
pub const TYPE_DOUBLE: u16 = 12;

// Photometric interpretations
pub const PHOTOMETRIC_RGB: u16 = 2;
pub const PHOTOMETRIC_LINEAR_RAW: u16 = 34892;

// Compression codes
pub const COMPRESSION_NONE: u16 = 1;
pub const COMPRESSION_DEFLATE: u16 = 8;

// Sample format codes
pub const SAMPLE_FORMAT_UINT: u16 = 1;
pub const SAMPLE_FORMAT_IEEE_FLOAT: u16 = 3;

/// Converts a finite non-negative `f32` into an unsigned TIFF `RATIONAL` `(num, denom)`.
#[inline]
pub fn f32_to_urational(value: f32, denom: u32) -> (u32, u32) {
    let clamped = if value.is_finite() && value >= 0.0 {
        value as f64
    } else {
        0.0
    };
    let num = (clamped * denom as f64).round().clamp(0.0, u32::MAX as f64) as u32;
    (num, denom)
}

/// Converts a finite `f32` into a signed TIFF `SRATIONAL` `(num, denom)`.
#[inline]
pub fn f32_to_srational(value: f32, denom: i32) -> (i32, i32) {
    let clamped = if value.is_finite() {
        value as f64
    } else {
        0.0
    };
    let num = (clamped * denom as f64)
        .round()
        .clamp(i32::MIN as f64, i32::MAX as f64) as i32;
    (num, denom)
}
