use std::path::{Path, PathBuf};

use quick_xml::events::{BytesStart, Event};
use quick_xml::Reader;
use serde::{Deserialize, Serialize};

use crate::error::{MeissaError, Result};

/// Lensfun camera profile parsed from XML.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraProfile {
    pub maker: String,
    pub model: String,
    pub variant: Option<String>,
    pub mount: String,
    pub crop_factor: f64,
}

/// Supported Lensfun geometric distortion models (Hugin half-short-side coordinates).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum DistortionModel {
    Poly3 { k1: f64 },
    Poly5 { k1: f64, k2: f64 },
    PtLens { a: f64, b: f64, c: f64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DistortionCalib {
    pub focal: f64,
    pub model: DistortionModel,
}

/// Supported Lensfun transverse chromatic aberration (TCA) models.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum TcaModel {
    Linear { kr: f64, kb: f64 },
    Poly3 {
        vr: f64,
        cr: f64,
        br: f64,
        vb: f64,
        cb: f64,
        bb: f64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TcaCalib {
    pub focal: f64,
    pub model: TcaModel,
}

/// Lensfun Pablo D'Angelo (`pa`) vignetting calibration entry (half-diagonal coordinates).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VignettingCalib {
    pub focal: f64,
    pub aperture: f64,
    pub distance: f64,
    pub k1: f64,
    pub k2: f64,
    pub k3: f64,
}

/// Lensfun lens profile containing calibration tables.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LensProfile {
    pub maker: String,
    pub model: String,
    pub mounts: Vec<String>,
    pub crop_factor: f64,
    pub distortion: Vec<DistortionCalib>,
    pub tca: Vec<TcaCalib>,
    pub vignetting: Vec<VignettingCalib>,
}

/// In-memory pure-Rust Lensfun database loaded from one or more XML files.
#[derive(Debug, Clone, Default)]
pub struct LensDatabase {
    pub cameras: Vec<CameraProfile>,
    pub lenses: Vec<LensProfile>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ParseContext {
    Root,
    Camera,
    Lens,
}

impl LensDatabase {
    /// Parses a single Lensfun XML string and merges entries into this database.
    pub fn load_xml_str(&mut self, xml: &str) -> Result<()> {
        let mut reader = Reader::from_str(xml);
        reader.config_mut().trim_text(true);
        let mut buf = Vec::new();
        let mut ctx = ParseContext::Root;
        let mut current_tag = String::new();

        let mut cur_cam: Option<CameraProfile> = None;
        let mut cur_lens: Option<LensProfile> = None;

        loop {
            match reader.read_event_into(&mut buf) {
                Ok(Event::Start(ref e)) => {
                    let name = String::from_utf8_lossy(e.name().as_ref()).into_owned();
                    match name.as_str() {
                        "camera" => {
                            ctx = ParseContext::Camera;
                            cur_cam = Some(CameraProfile {
                                maker: String::new(),
                                model: String::new(),
                                variant: None,
                                mount: String::new(),
                                crop_factor: 1.0,
                            });
                        }
                        "lens" => {
                            ctx = ParseContext::Lens;
                            cur_lens = Some(LensProfile {
                                maker: String::new(),
                                model: String::new(),
                                mounts: Vec::new(),
                                crop_factor: 1.0,
                                distortion: Vec::new(),
                                tca: Vec::new(),
                                vignetting: Vec::new(),
                            });
                        }
                        "distortion" if ctx == ParseContext::Lens => {
                            if let (Some(lens), Some(d)) = (cur_lens.as_mut(), parse_distortion(e)) {
                                lens.distortion.push(d);
                            }
                        }
                        "tca" if ctx == ParseContext::Lens => {
                            if let (Some(lens), Some(t)) = (cur_lens.as_mut(), parse_tca(e)) {
                                lens.tca.push(t);
                            }
                        }
                        "vignetting" if ctx == ParseContext::Lens => {
                            if let (Some(lens), Some(v)) = (cur_lens.as_mut(), parse_vignetting(e)) {
                                lens.vignetting.push(v);
                            }
                        }
                        _ => {}
                    }
                    current_tag = name;
                }
                Ok(Event::Empty(ref e)) => {
                    let name = String::from_utf8_lossy(e.name().as_ref()).into_owned();
                    if ctx == ParseContext::Lens {
                        if let Some(lens) = cur_lens.as_mut() {
                            match name.as_str() {
                                "distortion" => {
                                    if let Some(d) = parse_distortion(e) {
                                        lens.distortion.push(d);
                                    }
                                }
                                "tca" => {
                                    if let Some(t) = parse_tca(e) {
                                        lens.tca.push(t);
                                    }
                                }
                                "vignetting" => {
                                    if let Some(v) = parse_vignetting(e) {
                                        lens.vignetting.push(v);
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                Ok(Event::Text(e)) => {
                    let text = e
                        .unescape()
                        .map_err(|err| MeissaError::Lensfun(format!("XML unescape error: {err}")))?
                        .trim()
                        .to_string();
                    if text.is_empty() {
                        continue;
                    }
                    match (ctx, current_tag.as_str()) {
                        (ParseContext::Camera, tag) => {
                            if let Some(cam) = cur_cam.as_mut() {
                                match tag {
                                    "maker" if cam.maker.is_empty() => cam.maker = text,
                                    "model" if cam.model.is_empty() => cam.model = text,
                                    "variant" if cam.variant.is_none() => cam.variant = Some(text),
                                    "mount" if cam.mount.is_empty() => cam.mount = text,
                                    "cropfactor" => {
                                        if let Ok(cf) = text.parse::<f64>() {
                                            if cf > 0.0 {
                                                cam.crop_factor = cf;
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                        (ParseContext::Lens, tag) => {
                            if let Some(lens) = cur_lens.as_mut() {
                                match tag {
                                    "maker" if lens.maker.is_empty() => lens.maker = text,
                                    "model" if lens.model.is_empty() => lens.model = text,
                                    "mount" => lens.mounts.push(text),
                                    "cropfactor" => {
                                        if let Ok(cf) = text.parse::<f64>() {
                                            if cf > 0.0 {
                                                lens.crop_factor = cf;
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                        _ => {}
                    }
                }
                Ok(Event::End(ref e)) => {
                    let name = String::from_utf8_lossy(e.name().as_ref()).into_owned();
                    match name.as_str() {
                        "camera" => {
                            if let Some(cam) = cur_cam.take() {
                                if !cam.model.is_empty() {
                                    self.cameras.push(cam);
                                }
                            }
                            ctx = ParseContext::Root;
                        }
                        "lens" => {
                            if let Some(mut lens) = cur_lens.take() {
                                if !lens.model.is_empty() {
                                    lens.distortion
                                        .sort_by(|a, b| a.focal.total_cmp(&b.focal));
                                    lens.tca.sort_by(|a, b| a.focal.total_cmp(&b.focal));
                                    lens.vignetting.sort_by(|a, b| {
                                        a.focal
                                            .total_cmp(&b.focal)
                                            .then_with(|| a.aperture.total_cmp(&b.aperture))
                                            .then_with(|| a.distance.total_cmp(&b.distance))
                                    });
                                    self.lenses.push(lens);
                                }
                            }
                            ctx = ParseContext::Root;
                        }
                        _ => {}
                    }
                    current_tag.clear();
                }
                Ok(Event::Eof) => break,
                Err(err) => {
                    return Err(MeissaError::Lensfun(format!("XML parse error: {err}")));
                }
                _ => {}
            }
            buf.clear();
        }
        Ok(())
    }

    /// Loads a Lensfun XML file or recursively loads all `.xml` files in a directory.
    pub fn load_path(path: &Path) -> Result<Self> {
        let mut db = Self::default();
        if !path.exists() {
            return Err(MeissaError::Lensfun(format!(
                "Lensfun database path does not exist: {}",
                path.display()
            )));
        }
        if path.is_file() {
            let xml = std::fs::read_to_string(path)?;
            db.load_xml_str(&xml)?;
        } else if path.is_dir() {
            let mut xml_files = Vec::new();
            collect_xml_files(path, &mut xml_files)?;
            xml_files.sort();
            for file in xml_files {
                if let Ok(xml) = std::fs::read_to_string(&file) {
                    if let Err(err) = db.load_xml_str(&xml) {
                        log::warn!("Skipping unreadable Lensfun XML {}: {err}", file.display());
                    }
                }
            }
        }
        Ok(db)
    }

    /// Searches standard system Lensfun database directories.
    pub fn load_system_default() -> Result<Self> {
        let candidates = [
            PathBuf::from("/usr/share/lensfun/version_2"),
            PathBuf::from("/usr/share/lensfun/version_1"),
            PathBuf::from("/usr/local/share/lensfun/version_2"),
            PathBuf::from("/usr/local/share/lensfun/version_1"),
            PathBuf::from("/opt/homebrew/share/lensfun/version_2"),
            PathBuf::from("/opt/homebrew/share/lensfun/version_1"),
        ];
        for path in &candidates {
            if path.is_dir() {
                let db = Self::load_path(path)?;
                if !db.lenses.is_empty() || !db.cameras.is_empty() {
                    return Ok(db);
                }
            }
        }
        Err(MeissaError::Lensfun(
            "no system Lensfun XML database found; specify --lensfun-db <path>".to_string(),
        ))
    }

    /// Finds the best-matching camera profile by normalized token overlap.
    pub fn find_camera(&self, make: &str, model: &str) -> Option<&CameraProfile> {
        let query = normalize_name(&format!("{make} {model}"));
        let model_q = normalize_name(model);
        if model_q.is_empty() {
            return None;
        }
        self.cameras
            .iter()
            .filter_map(|cam| {
                let target = normalize_name(&format!("{} {}", cam.maker, cam.model));
                let target_m = normalize_name(&cam.model);
                let score = match_score(&model_q, &target_m)
                    .max(match_score(&query, &target));
                (score >= 0.7).then_some((score, cam))
            })
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, cam)| cam)
    }

    /// Finds the best-matching lens profile by normalized name / token overlap.
    pub fn find_lens(&self, make_hint: &str, lens_model: &str) -> Option<&LensProfile> {
        let model_q = normalize_name(lens_model);
        if model_q.is_empty() {
            return None;
        }
        let make_q = normalize_name(make_hint);
        self.lenses
            .iter()
            .filter_map(|lens| {
                let t_model = normalize_name(&lens.model);
                let t_full = normalize_name(&format!("{} {}", lens.maker, lens.model));
                let mut score = match_score(&model_q, &t_model).max(match_score(&model_q, &t_full));
                if !make_q.is_empty() {
                    let lm = normalize_name(&lens.maker);
                    if !lm.is_empty() && (lm.contains(&make_q) || make_q.contains(&lm)) {
                        score += 0.05;
                    }
                }
                (score >= 0.65).then_some((score, lens))
            })
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, lens)| lens)
    }
}

fn collect_xml_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let p = entry.path();
        if p.is_dir() {
            collect_xml_files(&p, out)?;
        } else if p
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("xml"))
        {
            out.push(p);
        }
    }
    Ok(())
}

fn attr_str(e: &BytesStart<'_>, key: &str) -> Option<String> {
    for a in e.attributes().flatten() {
        if a.key.as_ref() == key.as_bytes() {
            return String::from_utf8(a.value.into_owned()).ok();
        }
    }
    None
}

fn attr_f64(e: &BytesStart<'_>, key: &str) -> Option<f64> {
    attr_str(e, key)?.trim().parse::<f64>().ok()
}

fn parse_distortion(e: &BytesStart<'_>) -> Option<DistortionCalib> {
    let focal = attr_f64(e, "focal")?;
    let model_name = attr_str(e, "model")?;
    let model = match model_name.as_str() {
        "poly3" => DistortionModel::Poly3 {
            k1: attr_f64(e, "k1").unwrap_or(0.0),
        },
        "poly5" => DistortionModel::Poly5 {
            k1: attr_f64(e, "k1").unwrap_or(0.0),
            k2: attr_f64(e, "k2").unwrap_or(0.0),
        },
        "ptlens" => DistortionModel::PtLens {
            a: attr_f64(e, "a").unwrap_or(0.0),
            b: attr_f64(e, "b").unwrap_or(0.0),
            c: attr_f64(e, "c").unwrap_or(0.0),
        },
        _ => return None,
    };
    Some(DistortionCalib { focal, model })
}

fn parse_tca(e: &BytesStart<'_>) -> Option<TcaCalib> {
    let focal = attr_f64(e, "focal")?;
    let model_name = attr_str(e, "model")?;
    let model = match model_name.as_str() {
        "linear" => TcaModel::Linear {
            kr: attr_f64(e, "kr").unwrap_or(1.0),
            kb: attr_f64(e, "kb").unwrap_or(1.0),
        },
        "poly3" => TcaModel::Poly3 {
            vr: attr_f64(e, "vr").unwrap_or(1.0),
            cr: attr_f64(e, "cr").unwrap_or(0.0),
            br: attr_f64(e, "br").unwrap_or(0.0),
            vb: attr_f64(e, "vb").unwrap_or(1.0),
            cb: attr_f64(e, "cb").unwrap_or(0.0),
            bb: attr_f64(e, "bb").unwrap_or(0.0),
        },
        _ => return None,
    };
    Some(TcaCalib { focal, model })
}

fn parse_vignetting(e: &BytesStart<'_>) -> Option<VignettingCalib> {
    let model_name = attr_str(e, "model")?;
    if model_name != "pa" {
        return None;
    }
    Some(VignettingCalib {
        focal: attr_f64(e, "focal")?,
        aperture: attr_f64(e, "aperture")?,
        distance: attr_f64(e, "distance").unwrap_or(1000.0),
        k1: attr_f64(e, "k1").unwrap_or(0.0),
        k2: attr_f64(e, "k2").unwrap_or(0.0),
        k3: attr_f64(e, "k3").unwrap_or(0.0),
    })
}

fn normalize_name(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut last_space = true;
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() || ch == '.' {
            out.push(ch.to_ascii_lowercase());
            last_space = false;
        } else if !last_space {
            out.push(' ');
            last_space = true;
        }
    }
    out.trim().to_string()
}

fn match_score(query: &str, target: &str) -> f64 {
    if query == target {
        return 1.0;
    }
    if query.is_empty() || target.is_empty() {
        return 0.0;
    }
    let qt: Vec<&str> = query.split_whitespace().collect();
    let tt: Vec<&str> = target.split_whitespace().collect();
    if qt.is_empty() || tt.is_empty() {
        return 0.0;
    }
    let hits = qt.iter().filter(|tok| tt.contains(tok)).count() as f64;
    let precision = hits / tt.len() as f64;
    let recall = hits / qt.len() as f64;
    if precision + recall == 0.0 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    }
}
