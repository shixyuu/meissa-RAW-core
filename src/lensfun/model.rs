use crate::lensfun::db::{DistortionCalib, DistortionModel, LensProfile, TcaCalib, TcaModel, VignettingCalib};

/// Interpolated optical correction parameters for a specific shot configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedLensCorrection {
    pub camera_name: Option<String>,
    pub lens_name: String,
    pub focal_mm: f64,
    pub aperture: f64,
    /// `lens_crop_factor / camera_crop_factor` mapping shot coordinates into lens calibration space.
    pub crop_scale: f64,
    pub distortion: Option<DistortionModel>,
    pub tca: Option<TcaModel>,
    pub vignetting: Option<[f64; 3]>,
}

impl ResolvedLensCorrection {
    /// Interpolates distortion, TCA, and vignetting parameters from a [`LensProfile`].
    pub fn from_profile(
        camera_name: Option<String>,
        profile: &LensProfile,
        focal_mm: f64,
        aperture: f64,
        camera_crop_factor: f64,
    ) -> Self {
        let cam_cf = if camera_crop_factor.is_finite() && camera_crop_factor > 0.0 {
            camera_crop_factor
        } else {
            profile.crop_factor.max(0.1)
        };
        let lens_cf = profile.crop_factor.max(0.1);
        let crop_scale = lens_cf / cam_cf;

        Self {
            camera_name,
            lens_name: profile.model.clone(),
            focal_mm,
            aperture,
            crop_scale,
            distortion: interpolate_distortion(&profile.distortion, focal_mm),
            tca: interpolate_tca(&profile.tca, focal_mm),
            vignetting: interpolate_vignetting(&profile.vignetting, focal_mm, aperture),
        }
    }
}

/// Linearly interpolates distortion model coefficients across focal length stops.
pub fn interpolate_distortion(calibs: &[DistortionCalib], focal: f64) -> Option<DistortionModel> {
    if calibs.is_empty() {
        return None;
    }
    if calibs.len() == 1 || focal <= calibs[0].focal {
        return Some(calibs[0].model);
    }
    if focal >= calibs[calibs.len() - 1].focal {
        return Some(calibs[calibs.len() - 1].model);
    }

    let pos = calibs.partition_point(|c| c.focal < focal);
    let lo = &calibs[pos - 1];
    let hi = &calibs[pos];
    let denom = (hi.focal - lo.focal).max(1e-9);
    let t = ((focal - lo.focal) / denom).clamp(0.0, 1.0);

    Some(match (lo.model, hi.model) {
        (DistortionModel::Poly3 { k1: a }, DistortionModel::Poly3 { k1: b }) => {
            DistortionModel::Poly3 { k1: lerp(a, b, t) }
        }
        (
            DistortionModel::Poly5 { k1: a1, k2: a2 },
            DistortionModel::Poly5 { k1: b1, k2: b2 },
        ) => DistortionModel::Poly5 {
            k1: lerp(a1, b1, t),
            k2: lerp(a2, b2, t),
        },
        (
            DistortionModel::PtLens { a: a0, b: b0, c: c0 },
            DistortionModel::PtLens { a: a1, b: b1, c: c1 },
        ) => DistortionModel::PtLens {
            a: lerp(a0, a1, t),
            b: lerp(b0, b1, t),
            c: lerp(c0, c1, t),
        },
        // Unify Poly3 into PtLens(a=0, b=k1, c=0) when mixing across focal stops.
        (m0, m1) => {
            let p0 = to_ptlens(m0);
            let p1 = to_ptlens(m1);
            if let (Some((a0, b0, c0)), Some((a1, b1, c1))) = (p0, p1) {
                DistortionModel::PtLens {
                    a: lerp(a0, a1, t),
                    b: lerp(b0, b1, t),
                    c: lerp(c0, c1, t),
                }
            } else if t < 0.5 {
                m0
            } else {
                m1
            }
        }
    })
}

fn to_ptlens(m: DistortionModel) -> Option<(f64, f64, f64)> {
    match m {
        DistortionModel::Poly3 { k1 } => Some((0.0, k1, 0.0)),
        DistortionModel::PtLens { a, b, c } => Some((a, b, c)),
        DistortionModel::Poly5 { .. } => None,
    }
}

/// Linearly interpolates TCA model coefficients across focal length stops.
pub fn interpolate_tca(calibs: &[TcaCalib], focal: f64) -> Option<TcaModel> {
    if calibs.is_empty() {
        return None;
    }
    if calibs.len() == 1 || focal <= calibs[0].focal {
        return Some(calibs[0].model);
    }
    if focal >= calibs[calibs.len() - 1].focal {
        return Some(calibs[calibs.len() - 1].model);
    }

    let pos = calibs.partition_point(|c| c.focal < focal);
    let lo = &calibs[pos - 1];
    let hi = &calibs[pos];
    let denom = (hi.focal - lo.focal).max(1e-9);
    let t = ((focal - lo.focal) / denom).clamp(0.0, 1.0);

    Some(match (lo.model, hi.model) {
        (TcaModel::Linear { kr: kr0, kb: kb0 }, TcaModel::Linear { kr: kr1, kb: kb1 }) => {
            TcaModel::Linear {
                kr: lerp(kr0, kr1, t),
                kb: lerp(kb0, kb1, t),
            }
        }
        (m0, m1) => {
            let (vr0, cr0, br0, vb0, cb0, bb0) = to_tca_poly3(m0);
            let (vr1, cr1, br1, vb1, cb1, bb1) = to_tca_poly3(m1);
            TcaModel::Poly3 {
                vr: lerp(vr0, vr1, t),
                cr: lerp(cr0, cr1, t),
                br: lerp(br0, br1, t),
                vb: lerp(vb0, vb1, t),
                cb: lerp(cb0, cb1, t),
                bb: lerp(bb0, bb1, t),
            }
        }
    })
}

fn to_tca_poly3(m: TcaModel) -> (f64, f64, f64, f64, f64, f64) {
    match m {
        TcaModel::Linear { kr, kb } => (kr, 0.0, 0.0, kb, 0.0, 0.0),
        TcaModel::Poly3 { vr, cr, br, vb, cb, bb } => (vr, cr, br, vb, cb, bb),
    }
}

/// Bilinearly interpolates `pa` vignetting `(k1, k2, k3)` across `(focal, aperture)`,
/// preferring entries calibrated at the largest focus distance (≈ infinity).
pub fn interpolate_vignetting(
    calibs: &[VignettingCalib],
    focal: f64,
    aperture: f64,
) -> Option<[f64; 3]> {
    if calibs.is_empty() {
        return None;
    }

    // Group by unique focal lengths, choosing the farthest focus distance per (focal, aperture).
    let mut focals = Vec::new();
    for c in calibs {
        if focals.last().is_none_or(|&f: &f64| (c.focal - f).abs() > 1e-4) {
            focals.push(c.focal);
        }
    }

    let eval_at_focal = |target_f: f64| -> [f64; 3] {
        let mut at_f: Vec<&VignettingCalib> = calibs
            .iter()
            .filter(|c| (c.focal - target_f).abs() <= 1e-4)
            .collect();
        at_f.sort_by(|a, b| a.aperture.total_cmp(&b.aperture));

        // Deduplicate by aperture, keeping the largest focus distance.
        let mut dedup: Vec<&VignettingCalib> = Vec::new();
        for c in at_f {
            if let Some(last) = dedup.last_mut() {
                if (last.aperture - c.aperture).abs() <= 1e-4 {
                    if c.distance >= last.distance {
                        *last = c;
                    }
                    continue;
                }
            }
            dedup.push(c);
        }

        if dedup.len() == 1 || aperture <= dedup[0].aperture {
            return [dedup[0].k1, dedup[0].k2, dedup[0].k3];
        }
        if aperture >= dedup[dedup.len() - 1].aperture {
            let last = dedup[dedup.len() - 1];
            return [last.k1, last.k2, last.k3];
        }
        let pos = dedup.partition_point(|c| c.aperture < aperture);
        let lo = dedup[pos - 1];
        let hi = dedup[pos];
        let t = ((aperture - lo.aperture) / (hi.aperture - lo.aperture).max(1e-9)).clamp(0.0, 1.0);
        [
            lerp(lo.k1, hi.k1, t),
            lerp(lo.k2, hi.k2, t),
            lerp(lo.k3, hi.k3, t),
        ]
    };

    if focals.len() == 1 || focal <= focals[0] {
        return Some(eval_at_focal(focals[0]));
    }
    if focal >= focals[focals.len() - 1] {
        return Some(eval_at_focal(focals[focals.len() - 1]));
    }
    let pos = focals.partition_point(|&f| f < focal);
    let f0 = focals[pos - 1];
    let f1 = focals[pos];
    let t = ((focal - f0) / (f1 - f0).max(1e-9)).clamp(0.0, 1.0);
    let k0 = eval_at_focal(f0);
    let k1 = eval_at_focal(f1);
    Some([
        lerp(k0[0], k1[0], t),
        lerp(k0[1], k1[1], t),
        lerp(k0[2], k1[2], t),
    ])
}

#[inline]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// Evaluates Lensfun distortion scale `r_d / r_u` in Hugin half-short-side coordinates.
#[inline]
pub fn eval_distortion_scale(model: DistortionModel, r_u: f64) -> f64 {
    let r2 = r_u * r_u;
    match model {
        DistortionModel::Poly3 { k1 } => 1.0 - k1 + k1 * r2,
        DistortionModel::Poly5 { k1, k2 } => 1.0 + k1 * r2 + k2 * r2 * r2,
        DistortionModel::PtLens { a, b, c } => a * r2 * r_u + b * r2 + c * r_u + (1.0 - a - b - c),
    }
}

/// Evaluates Lensfun TCA radial multipliers `(m_r, m_b)` relative to green radius `r_g`.
#[inline]
pub fn eval_tca_scales(model: TcaModel, r_g: f64) -> (f64, f64) {
    match model {
        TcaModel::Linear { kr, kb } => (kr, kb),
        TcaModel::Poly3 { vr, cr, br, vb, cb, bb } => {
            let r2 = r_g * r_g;
            (br * r2 + cr * r_g + vr, bb * r2 + cb * r_g + vb)
        }
    }
}

/// Evaluates Lensfun `pa` vignetting gain `1 / (1 + k1*r^2 + k2*r^4 + k3*r^6)`
/// where `r_v` is normalized by the image **half-diagonal**.
#[inline]
pub fn eval_vignetting_gain(k: [f64; 3], r_v: f64) -> f64 {
    let r2 = r_v * r_v;
    let r4 = r2 * r2;
    let r6 = r4 * r2;
    let atten = 1.0 + k[0] * r2 + k[1] * r4 + k[2] * r6;
    1.0 / atten.max(0.05)
}

/// Binary-searches the largest zoom factor `scale <= 1.0` so all distorted output borders
/// map strictly inside `[0, width - 1] x [0, height - 1]` with no black borders.
pub fn compute_auto_scale(
    width: usize,
    height: usize,
    model: DistortionModel,
    crop_scale: f64,
    distortion_strength: f64,
) -> f64 {
    if width < 2 || height < 2 {
        return 1.0;
    }
    let cx = (width as f64 - 1.0) * 0.5;
    let cy = (height as f64 - 1.0) * 0.5;
    let hugin_norm = width.min(height) as f64 * 0.5;

    let mut samples = Vec::with_capacity(164);
    let steps = 40usize;
    for i in 0..=steps {
        let t = i as f64 / steps as f64;
        let x = t * (width as f64 - 1.0);
        let y = t * (height as f64 - 1.0);
        samples.push((x - cx, -cy));
        samples.push((x - cx, cy));
        samples.push((-cx, y - cy));
        samples.push((cx, y - cy));
    }

    let fits = |scale: f64| -> bool {
        for &(dx, dy) in &samples {
            let r_u = (dx * dx + dy * dy).sqrt() / hugin_norm * crop_scale * scale;
            let m_raw = eval_distortion_scale(model, r_u);
            let m = 1.0 + (m_raw - 1.0) * distortion_strength;
            let sx = cx + dx * scale * m;
            let sy = cy + dy * scale * m;
            if sx < 0.0 || sx > (width as f64 - 1.0) || sy < 0.0 || sy > (height as f64 - 1.0) {
                return false;
            }
        }
        true
    };

    if fits(1.0) {
        return 1.0;
    }

    let mut lo = 0.5_f64;
    let mut hi = 1.0_f64;
    for _ in 0..18 {
        let mid = 0.5 * (lo + hi);
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}
