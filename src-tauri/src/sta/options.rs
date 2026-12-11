//! Advanced per-project STA options kept in `<out>/options.json`:
//! point-group symmetry (C1/Cn/Dn/T/O/I), particle cap (`maxParticles`),
//! optional custom particle size in Å for shapes, and 2D tilt-image pose
//! refinement toggle.

use std::path::{Path, PathBuf};

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use super::IDENTITY;
use crate::spa::geom::{symmetry, Mat};

pub const DEFAULT_MAX_PARTICLES: usize = 3000;
pub const MIN_MAX_PARTICLES: usize = 20;
pub const MAX_MAX_PARTICLES: usize = 50_000;

fn default_symmetry() -> String {
    "C1".into()
}
fn default_max_particles() -> usize {
    DEFAULT_MAX_PARTICLES
}
fn default_true() -> bool {
    true
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PickOn {
    /// Legacy default: raw/legacy-look inputs search raw; explicit non-look derived entries search themselves.
    #[default]
    Auto,
    /// Force searching on the raw tomogram.
    Raw,
    /// Search on the source's `look` companion when present.
    Look,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GoldMode {
    /// Tier 0 (raw companion projection) when raw exists; Tier 2 FailOpen + warning on standalone enhanced volumes.
    #[default]
    Auto,
    /// Disable gold exclusion (borders + exact blank only).
    Off,
    /// Legacy `median - 10 * MAD` directly on the searched volume (for ablation/comparison).
    Legacy,
    /// Explicit 3D binary mask MRC (nonzero voxels treated as gold core).
    Mask(String),
}

impl GoldMode {
    pub fn parse(s: &str) -> Result<Self> {
        let t = s.trim();
        match t.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "off" => Ok(Self::Off),
            "legacy" => Ok(Self::Legacy),
            _ => {
                if let Some(p) = t.strip_prefix("mask:").or_else(|| t.strip_prefix("MASK:")) {
                    let p = p.trim();
                    if p.is_empty() {
                        bail!("--gold mask:<path> requires a non-empty mask file path");
                    }
                    Ok(Self::Mask(p.to_string()))
                } else {
                    bail!("--gold `{s}`: expected auto, off, legacy, or mask:<path>");
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WedgeMode {
    /// Single-axis missing-wedge mask from the source's tilt range (default).
    #[default]
    Single,
    /// Full unmasked Fourier support (`[-90, 90]`, for dewedged ablation / explicit override).
    Full,
}

impl WedgeMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "single" => Ok(Self::Single),
            "full" => Ok(Self::Full),
            _ => bail!("--wedge `{s}`: expected single or full"),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WhitenMode {
    /// Clean-cube mean + mid-band-anchored Tikhonov whitening with 13³ FIR gain verification (default).
    #[default]
    Tikhonov,
    /// Legacy `1e-6 * most` whitening (for ablation/comparison).
    Legacy,
    /// Disable spectral whitening (zero-mean only).
    Off,
}

impl WhitenMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "tikhonov" => Ok(Self::Tikhonov),
            "legacy" => Ok(Self::Legacy),
            "off" => Ok(Self::Off),
            _ => bail!("--whiten `{s}`: expected tikhonov, legacy, or off"),
        }
    }
}

/// Picking provenance, exclusion, whitening, and reporting controls (`tmv sta --marks`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PickingOptions {
    #[serde(default)]
    pub pick_on: PickOn,
    /// Single-source explicit override of the picking volume (`--pick-on <path>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pick_path: Option<String>,
    /// Single-source explicit raw reconstruction path (`--raw <file>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_path: Option<String>,
    /// Multi-source directory containing sibling raw reconstructions (`--raw-dir <dir>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_dir: Option<String>,
    #[serde(default)]
    pub gold: GoldMode,
    #[serde(default)]
    pub wedge: WedgeMode,
    #[serde(default)]
    pub whiten: WhitenMode,
    /// Stop after picking + writing `found.json` / `picks.report.json` (do not run STA averaging).
    #[serde(default)]
    pub pick_only: bool,
    /// Optional explicit output path for `picks.report.json`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub report_path: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Options {
    #[serde(default = "default_symmetry")]
    pub symmetry: String,
    #[serde(default = "default_max_particles")]
    pub max_particles: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_size_a: Option<f64>,
    #[serde(default = "default_true")]
    pub refine_2d_poses: bool,
    /// Picking provenance, exclusion, and whitening controls.
    #[serde(default)]
    pub picking: PickingOptions,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            symmetry: default_symmetry(),
            max_particles: DEFAULT_MAX_PARTICLES,
            custom_size_a: None,
            refine_2d_poses: true,
            picking: Default::default(),
        }
    }
}

fn file_of(dir: &Path) -> PathBuf {
    dir.join("options.json")
}

/// Reads `<dir>/options.json`, or falls back to parent/grandparent folders
/// (since route outputs live in `<out>/drawn`, `<out>/circled`, `<out>/kinds/kept`).
pub fn load(dir: &Path) -> Options {
    for anc in [Some(dir), dir.parent(), dir.parent().and_then(Path::parent)].into_iter().flatten() {
        if let Ok(bytes) = std::fs::read(file_of(anc)) {
            if let Ok(mut o) = serde_json::from_slice::<Options>(&bytes) {
                o.symmetry = normalize_sym(&o.symmetry).unwrap_or_else(|_| "C1".into());
                o.max_particles = o.max_particles.clamp(MIN_MAX_PARTICLES, MAX_MAX_PARTICLES);
                if o.custom_size_a.is_some_and(|v| !v.is_finite() || v < 40.0 || v > 2000.0) {
                    o.custom_size_a = None;
                }
                return o;
            }
        }
    }
    Options::default()
}

pub fn normalize_sym(s: &str) -> Result<String> {
    let clean = s.trim().to_ascii_uppercase();
    let name = if clean.is_empty() { "C1".to_string() } else { clean };
    let _ = symmetry(&name)?;
    Ok(name)
}

pub fn save(out: &Path, opts: &Options) -> Result<Options> {
    let sym = normalize_sym(&opts.symmetry)?;
    if !(MIN_MAX_PARTICLES..=MAX_MAX_PARTICLES).contains(&opts.max_particles) {
        bail!("颗粒上限需在 {MIN_MAX_PARTICLES} 到 {MAX_MAX_PARTICLES} 之间");
    }
    let custom_size_a = match opts.custom_size_a {
        Some(v) => {
            if !v.is_finite() || !(40.0..=2000.0).contains(&v) {
                bail!("自定义颗粒大小需在 40 到 2000 Å（4 到 200 nm）之间");
            }
            Some(v)
        }
        None => None,
    };
    let clean = Options {
        symmetry: sym,
        max_particles: opts.max_particles,
        custom_size_a,
        refine_2d_poses: opts.refine_2d_poses,
        picking: opts.picking.clone(),
    };
    std::fs::create_dir_all(out)?;
    std::fs::write(file_of(out), serde_json::to_vec_pretty(&clean)?)?;
    Ok(clean)
}

/// Symmetry matrices for `dir` (falls back to `[IDENTITY]` on C1 or missing file).
pub fn symmetry_group(dir: &Path) -> Vec<Mat> {
    let o = load(dir);
    if o.symmetry == "C1" {
        return vec![IDENTITY];
    }
    symmetry(&o.symmetry).unwrap_or_else(|_| vec![IDENTITY])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_round_trip_and_inherit_from_parent() {
        let dir = tempfile::tempdir().unwrap();
        let saved = save(dir.path(), &Options { symmetry: "c6".into(), max_particles: 8000, custom_size_a: Some(180.0), refine_2d_poses: true, picking: Default::default() }).unwrap();
        assert_eq!(saved.symmetry, "C6");
        let sub = dir.path().join("drawn");
        std::fs::create_dir_all(&sub).unwrap();
        let got = load(&sub);
        assert_eq!(got, saved);
        assert_eq!(symmetry_group(&sub).len(), 6);
        assert!(save(dir.path(), &Options { symmetry: "Z9".into(), ..Default::default() }).is_err());
        assert!(save(dir.path(), &Options { max_particles: 5, ..Default::default() }).is_err());
    }

    #[test]
    fn picking_options_parse_and_round_trip() {
        assert_eq!(GoldMode::parse("auto").unwrap(), GoldMode::Auto);
        assert_eq!(GoldMode::parse("off").unwrap(), GoldMode::Off);
        assert_eq!(GoldMode::parse("legacy").unwrap(), GoldMode::Legacy);
        assert_eq!(GoldMode::parse("mask:/tmp/m.mrc").unwrap(), GoldMode::Mask("/tmp/m.mrc".into()));
        assert!(GoldMode::parse("mask:").is_err());
        assert!(GoldMode::parse("bogus").is_err());
        assert_eq!(WedgeMode::parse("single").unwrap(), WedgeMode::Single);
        assert_eq!(WedgeMode::parse("full").unwrap(), WedgeMode::Full);
        assert!(WedgeMode::parse("half").is_err());
        assert_eq!(WhitenMode::parse("tikhonov").unwrap(), WhitenMode::Tikhonov);
        assert_eq!(WhitenMode::parse("legacy").unwrap(), WhitenMode::Legacy);
        assert_eq!(WhitenMode::parse("off").unwrap(), WhitenMode::Off);
        assert!(WhitenMode::parse("wiener").is_err());
        let dir = tempfile::tempdir().unwrap();
        let picking = PickingOptions {
            pick_on: PickOn::Look,
            gold: GoldMode::Mask("/tmp/g.mrc".into()),
            wedge: WedgeMode::Full,
            whiten: WhitenMode::Tikhonov,
            pick_only: true,
            ..Default::default()
        };
        let saved = save(dir.path(), &Options { picking: picking.clone(), ..Default::default() }).unwrap();
        assert_eq!(load(dir.path()).picking, picking);
        assert_eq!(saved.picking, picking);
    }
}
