//! Canonical bidirectional `.figure.json` v2 (`rev: 2`) contract shared across
//! Desktop GUI, CLI (`tmv figure`), MCP (`tmv_figure`), and portable offline bundles.

use std::io::Read;
use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

pub const SCHEMA: &str = "tmv.figure.v2";
pub const REV: u32 = 2;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct SourceSpec {
    pub path: String,
    pub dims: [u32; 3],
    pub apix_a: [f32; 3],
    pub origin_a: [f32; 3],
    pub stats: Value,
    pub fingerprint: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ThresholdSpec {
    /// `"sigma"` | `"volume"` | `"level"`
    pub mode: String,
    pub sigma: Option<f32>,
    pub level: Option<f32>,
    pub requested_level: Option<f32>,
    pub volume_frac: Option<f32>,
    pub invert: bool,
}

impl Default for ThresholdSpec {
    fn default() -> Self {
        Self {
            mode: "sigma".into(),
            sigma: Some(1.5),
            level: None,
            requested_level: None,
            volume_frac: None,
            invert: true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct SurfaceSpec {
    pub enabled: bool,
    pub threshold: ThresholdSpec,
    pub smooth_sigma: f32,
    pub stride: usize,
    pub cap: bool,
    pub roi: Option<[usize; 6]>,
    pub bin: Option<usize>,
    pub dust: Value,
}

impl Default for SurfaceSpec {
    fn default() -> Self {
        Self {
            enabled: true,
            threshold: ThresholdSpec::default(),
            smooth_sigma: 0.75,
            stride: 1,
            cap: false,
            roi: None,
            bin: None,
            dust: json!({ "metric": "size", "limit": 0.0, "hidden": [] }),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ColorSpec {
    pub mode: String,
    pub labels_path: Option<String>,
    pub zone_radius_a: f32,
    pub colormap: String,
    pub scalar_kind: Option<String>,
    pub scalar_volume_path: Option<String>,
    pub scalar_range: Option<[f32; 2]>,
    pub scalar_label: Option<String>,
    pub scalar_unit: Option<String>,
    pub other_rgb: [u8; 3],
    pub zones: Value,
}

impl Default for ColorSpec {
    fn default() -> Self {
        Self {
            mode: "uniform".into(),
            labels_path: None,
            zone_radius_a: 18.0,
            colormap: "viridis".into(),
            scalar_kind: None,
            scalar_volume_path: None,
            scalar_range: None,
            scalar_label: None,
            scalar_unit: None,
            other_rgb: [214, 210, 202],
            zones: Value::Array(vec![]),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct MoleculeSpec {
    pub path: String,
    pub repr: String,
    pub surface_res_a: f32,
    pub color_mode: String,
    pub radius_a: f32,
    pub transform_a: Option<[[f64; 4]; 4]>,
    pub fit: Value,
}

impl Default for MoleculeSpec {
    fn default() -> Self {
        Self {
            path: String::new(),
            repr: "cartoon".into(),
            surface_res_a: 6.0,
            color_mode: "chain".into(),
            radius_a: 2.5,
            transform_a: None,
            fit: Value::Null,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct CameraSpec {
    pub projection: String,
    pub yaw: f64,
    pub pitch: f64,
    pub right: Option<[f64; 3]>,
    pub up: Option<[f64; 3]>,
    pub back: Option<[f64; 3]>,
    pub target_a: [f64; 3],
    pub ortho_height_a: Option<f64>,
    pub z_scale: f64,
}

impl Default for CameraSpec {
    fn default() -> Self {
        Self {
            projection: "ortho".into(),
            yaw: 0.55,
            pitch: 0.42,
            right: None,
            up: None,
            back: None,
            target_a: [0.0, 0.0, 0.0],
            ortho_height_a: None,
            z_scale: 1.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ClipSpec {
    pub z_min: f32,
    pub z_max: f32,
}

impl Default for ClipSpec {
    fn default() -> Self {
        Self { z_min: 0.0, z_max: 1.0 }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct SliceSpec {
    pub enabled: bool,
    pub position: f32,
}

impl Default for SliceSpec {
    fn default() -> Self {
        Self { enabled: false, position: 0.5 }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct StyleSpec {
    pub preset: String,
    pub fig: Value,
}

impl Default for StyleSpec {
    fn default() -> Self {
        Self { preset: "soft".into(), fig: json!({}) }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct AnnotationsSpec {
    pub scale_bar: bool,
    pub legend: bool,
    pub triad: bool,
    pub transparent_bg: bool,
}

impl Default for AnnotationsSpec {
    fn default() -> Self {
        Self { scale_bar: true, legend: true, triad: true, transparent_bg: false }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct OutputSpec {
    /// `"single"` | `"panorama"`
    pub kind: String,
    pub long_side_px: u32,
    pub crop: bool,
    pub supersample: u32,
}

impl Default for OutputSpec {
    fn default() -> Self {
        Self { kind: "single".into(), long_side_px: 2400, crop: true, supersample: 2 }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct LocksSpec {
    pub camera: bool,
    pub threshold: bool,
    pub appearance: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct DockInstanceSpec {
    pub id: usize,
    pub mol_to_pixel: [f32; 16],
    pub mol_normal_mat: [f32; 9],
    pub score: f64,
    pub status: String,
    pub pick_id: u32,
}

impl Default for DockInstanceSpec {
    fn default() -> Self {
        Self {
            id: 0,
            mol_to_pixel: [
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                0.0, 0.0, 0.0, 1.0,
            ],
            mol_normal_mat: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            score: 0.0,
            status: "exploratory_candidate".into(),
            pick_id: 1,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct DockSceneSpec {
    pub manifest_path: String,
    pub model_name: String,
    pub outcome: String,
    pub certification_locked_p0: bool,
    pub instances: Vec<DockInstanceSpec>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct FigureSpecV2 {
    pub schema: String,
    pub rev: u32,
    pub source: SourceSpec,
    pub surface: SurfaceSpec,
    pub color: ColorSpec,
    pub molecule: Option<MoleculeSpec>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dock: Option<DockSceneSpec>,
    pub camera: CameraSpec,
    pub clip: ClipSpec,
    pub slice: SliceSpec,
    pub style: StyleSpec,
    pub annotations: AnnotationsSpec,
    pub output: OutputSpec,
    pub locks: LocksSpec,
    pub provenance: Value,
}

impl Default for FigureSpecV2 {
    fn default() -> Self {
        Self {
            schema: SCHEMA.into(),
            rev: REV,
            source: SourceSpec::default(),
            surface: SurfaceSpec::default(),
            color: ColorSpec::default(),
            molecule: None,
            dock: None,
            camera: CameraSpec::default(),
            clip: ClipSpec::default(),
            slice: SliceSpec::default(),
            style: StyleSpec::default(),
            annotations: AnnotationsSpec::default(),
            output: OutputSpec::default(),
            locks: LocksSpec::default(),
            provenance: json!({}),
        }
    }
}

/// Fast content fingerprint for multi-GB tomograms: file length + first 1 MiB SHA-256.
pub fn fast_file_fingerprint(path: &Path) -> String {
    let Ok(meta) = std::fs::metadata(path) else {
        return String::new();
    };
    let mut f = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(_) => return String::new(),
    };
    let mut buf = vec![0u8; (1 << 20).min(meta.len() as usize)];
    let n = f.read(&mut buf).unwrap_or(0);
    let mut h = Sha256::new();
    h.update(meta.len().to_le_bytes());
    h.update(&buf[..n]);
    format!("{:x}", h.finalize())[..16].to_string()
}

/// Loads either canonical `tmv.figure.v2` (`rev: 2`) or legacy v2 (without `rev`).
pub fn load_figure_spec(path: &Path) -> Result<(FigureSpecV2, Vec<String>)> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read figure spec `{}`", path.display()))?;
    let val: Value = serde_json::from_str(&text)
        .with_context(|| format!("invalid JSON in `{}`", path.display()))?;
    parse_figure_spec_value(&val)
}

pub fn parse_figure_spec_value(val: &Value) -> Result<(FigureSpecV2, Vec<String>)> {
    let Some(obj) = val.as_object() else {
        bail!("figure spec must be a JSON object");
    };
    let mut warnings = Vec::new();
    if obj.get("rev").is_some() || obj.get("revision").is_some() {
        let mut spec: FigureSpecV2 = serde_json::from_value(val.clone())
            .context("failed to deserialize tmv.figure.v2 spec")?;
        spec.schema = SCHEMA.into();
        spec.rev = REV;
        return Ok((spec, warnings));
    }
    // Legacy rev-1 importer
    warnings.push("loaded legacy .figure.json (no `rev` field); converted to rev 2".into());
    let mut spec = FigureSpecV2::default();
    if let Some(p) = obj.get("preset").and_then(Value::as_str) {
        spec.style.preset = p.into();
    }
    if let Some(st) = obj.get("style") {
        spec.style.fig = st.clone();
    }
    if let Some(iso) = obj.get("iso") {
        if let Some(s) = iso.get("sigma").and_then(Value::as_f64) {
            spec.surface.threshold.sigma = Some(s as f32);
        }
        if let Some(l) = iso.get("level").and_then(Value::as_f64) {
            spec.surface.threshold.level = Some(l as f32);
        }
        if let Some(sm) = iso.get("smoothSigma").and_then(Value::as_f64) {
            spec.surface.smooth_sigma = sm as f32;
        }
        if let Some(c) = iso.get("cap").and_then(Value::as_bool) {
            spec.surface.cap = c;
        }
        if let Some(cm) = iso.get("colorMode").and_then(Value::as_str) {
            spec.color.mode = cm.into();
        }
    }
    if let Some(cam) = obj.get("camera") {
        if let Some(y) = cam.get("yaw").and_then(Value::as_f64) {
            spec.camera.yaw = y;
        }
        if let Some(p) = cam.get("pitch").and_then(Value::as_f64) {
            spec.camera.pitch = p;
        }
        if let Some(z) = cam.get("zScale").and_then(Value::as_f64) {
            spec.camera.z_scale = z;
        }
    }
    if obj.get("kind").and_then(Value::as_str) == Some("panorama_xy_xz_yz") {
        spec.output.kind = "panorama".into();
        spec.output.crop = false;
    }
    Ok((spec, warnings))
}

/// Computes a deterministic semantic scene hash (excluding timestamps/provenance/file paths).
pub fn semantic_scene_hash(spec: &FigureSpecV2) -> String {
    let canonical = json!({
        "rev": spec.rev,
        "surface": spec.surface,
        "color": {
            "mode": spec.color.mode,
            "zoneRadiusA": spec.color.zone_radius_a,
            "colormap": spec.color.colormap,
            "scalarRange": spec.color.scalar_range,
            "otherRgb": spec.color.other_rgb,
        },
        "camera": spec.camera,
        "clip": spec.clip,
        "slice": spec.slice,
        "style": spec.style,
        "annotations": spec.annotations,
        "output": spec.output,
    });
    let bytes = serde_json::to_vec(&canonical).unwrap_or_default();
    format!("{:x}", Sha256::digest(&bytes))[..16].to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn figure_spec_v2_roundtrip_and_legacy_import() {
        let mut s = FigureSpecV2::default();
        s.style.preset = "goodsell".into();
        s.surface.threshold.mode = "volume".into();
        s.surface.threshold.volume_frac = Some(0.08);
        s.camera.target_a = [12.5, -4.0, 2.0];
        s.camera.ortho_height_a = Some(640.0);
        let txt = serde_json::to_string_pretty(&s).unwrap();
        let (back, warns) = parse_figure_spec_value(&serde_json::from_str(&txt).unwrap()).unwrap();
        assert!(warns.is_empty());
        assert_eq!(back.style.preset, "goodsell");
        assert_eq!(back.surface.threshold.mode, "volume");
        assert!((back.camera.ortho_height_a.unwrap() - 640.0).abs() < 1e-6);
        assert_eq!(semantic_scene_hash(&s), semantic_scene_hash(&back));

        let legacy = json!({
            "schema": "tmv.figure.v2",
            "preset": "glass",
            "kind": "panorama_xy_xz_yz",
            "iso": { "sigma": 2.1, "cap": true, "colorMode": "labels" },
            "camera": { "yaw": 0.4, "pitch": 0.3, "zScale": 1.0 }
        });
        let (conv, lwarns) = parse_figure_spec_value(&legacy).unwrap();
        assert!(!lwarns.is_empty());
        assert_eq!(conv.style.preset, "glass");
        assert_eq!(conv.output.kind, "panorama");
        assert!((conv.surface.threshold.sigma.unwrap() - 2.1).abs() < 1e-5);
    }

    #[test]
    fn shared_golden_fixture_matches_rust_and_js_contract() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/figure_v2.json");
        let (spec, warns) = load_figure_spec(&p).unwrap();
        assert!(warns.is_empty());
        assert_eq!(spec.schema, SCHEMA);
        assert_eq!(spec.rev, REV);
        assert_eq!(spec.style.preset, "goodsell");
        assert_eq!(spec.output.kind, "panorama");
        assert_eq!(spec.surface.threshold.mode, "sigma");
        assert_eq!(spec.surface.roi, Some([384, 384, 40, 1152, 1152, 280]));
        assert_eq!(spec.color.mode, "labels");
        assert!(spec.locks.threshold);
    }
}
