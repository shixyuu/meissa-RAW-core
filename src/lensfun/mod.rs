pub mod apply;
pub mod db;
pub mod model;

pub use apply::{apply_lens_correction, LensfunConfig, LensfunReport, ResampleKernel};
pub use db::{
    CameraProfile, DistortionCalib, DistortionModel, LensDatabase, LensProfile, TcaCalib, TcaModel,
    VignettingCalib,
};
pub use model::{
    compute_auto_scale, eval_distortion_scale, eval_tca_scales, eval_vignetting_gain,
    interpolate_distortion, interpolate_tca, interpolate_vignetting, ResolvedLensCorrection,
};

use crate::error::Result;
use crate::image::LinearRgbImage;

/// Loads the configured Lensfun XML database, matches camera/lens from EXIF (or overrides),
/// and applies optical corrections in-place to `img`.
///
/// Returns `Ok(None)` when disabled or when no matching lens profile / focal metadata is found.
pub fn apply_lensfun_from_config(
    img: &mut LinearRgbImage,
    cfg: &LensfunConfig,
) -> Result<Option<LensfunReport>> {
    if !cfg.enabled {
        return Ok(None);
    }

    let db = if let Some(ref path) = cfg.db_path {
        LensDatabase::load_path(path)?
    } else {
        LensDatabase::load_system_default()?
    };

    let lens_query = cfg
        .lens_model_override
        .as_deref()
        .or(img.metadata.exif.lens_model.as_deref())
        .unwrap_or("");
    if lens_query.is_empty() {
        log::warn!("Lensfun enabled but no lens model found in EXIF or overrides; skipping");
        return Ok(None);
    }

    let Some(lens_profile) = db.find_lens(&img.metadata.make, lens_query) else {
        log::warn!("Lensfun profile not found for lens '{lens_query}'; skipping");
        return Ok(None);
    };

    let cam_profile = db.find_camera(&img.metadata.make, &img.metadata.model);
    let cam_crop = cfg
        .crop_factor_override
        .map(f64::from)
        .or_else(|| cam_profile.map(|c| c.crop_factor))
        .unwrap_or(lens_profile.crop_factor);

    let focal_mm = cfg
        .focal_length_override
        .map(f64::from)
        .or_else(|| {
            img.metadata
                .exif
                .focal_length
                .filter(|&(_, d)| d > 0)
                .map(|(n, d)| n as f64 / d as f64)
        })
        .unwrap_or(50.0);

    let aperture = cfg
        .aperture_override
        .map(f64::from)
        .or_else(|| {
            img.metadata
                .exif
                .f_number
                .filter(|&(_, d)| d > 0)
                .map(|(n, d)| n as f64 / d as f64)
        })
        .unwrap_or(4.0);

    let resolved = ResolvedLensCorrection::from_profile(
        cam_profile.map(|c| format!("{} {}", c.maker, c.model).trim().to_string()),
        lens_profile,
        focal_mm,
        aperture,
        cam_crop,
    );

    Ok(Some(apply_lens_correction(img, &resolved, cfg)))
}
