//! Artifact provenance sidecar (`.tmv-meta.json`), physical `VolumeFrame`,
//! observation-split `HalfOrigin`, and streaming full-content SHA-256 digests.
//!
//! Deliberately uses `.tmv-meta.json` so it NEVER collides with CLI `<input>.tmv.json`.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::safety::atomic_write_json;

pub const META_SCHEMA: &str = "tmv-meta-v1";

/// Scientific role of a stored artifact.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactRole {
    Raw,
    Display,
    HalfEven,
    HalfOdd,
    Labels,
    ScoreField,
    LogOdds,
    ScalarMap,
    Model,
    Mesh,
    Figure,
    QcView,
    Report,
}

/// How an even/odd half pair was formed.
/// Only genuine independent splits (`TrueTiltSplit`, `TrueMovieFrameSplit`, `ManualHalfFiles`)
/// are scientifically valid inputs for FSC resolution measurement.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HalfOrigin {
    TrueTiltSplit,
    TrueMovieFrameSplit,
    ManualHalfFiles,
    ZInterleaved,
    AdjacentSliceShift,
    Unavailable,
}

impl Default for HalfOrigin {
    fn default() -> Self {
        Self::Unavailable
    }
}

impl HalfOrigin {
    pub fn allows_resolution_fsc(&self) -> bool {
        matches!(
            self,
            Self::TrueTiltSplit | Self::TrueMovieFrameSplit | Self::ManualHalfFiles
        )
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::TrueTiltSplit => "true_tilt_split",
            Self::TrueMovieFrameSplit => "true_movie_frame_split",
            Self::ManualHalfFiles => "manual_half_files",
            Self::ZInterleaved => "z_interleaved",
            Self::AdjacentSliceShift => "adjacent_slice_shift",
            Self::Unavailable => "unavailable",
        }
    }
}

/// Physical coordinate frame of a 3D volume or label stack.
/// Used to statically & dynamically reject mismatched shapes, uncalibrated spacings,
/// or same-shape shifted ROI overlays (`E_FRAME_MISMATCH`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VolumeFrame {
    pub dims: [usize; 3],
    pub voxel_size_a: [f64; 3],
    pub spacing_calibrated: bool,
    #[serde(default)]
    pub origin_a: [f64; 3],
    #[serde(default)]
    pub roi_origin_vox: [usize; 3],
    #[serde(default)]
    pub y_slope: f64,
    #[serde(default = "default_role")]
    pub role: ArtifactRole,
    #[serde(default)]
    pub half_origin: HalfOrigin,
}

fn default_role() -> ArtifactRole {
    ArtifactRole::Display
}

impl VolumeFrame {
    pub fn isotropic(dims: [usize; 3], pixel_a: f64, calibrated: bool) -> Self {
        let px = if pixel_a.is_finite() && pixel_a > 0.0 { pixel_a } else { 0.0 };
        Self {
            dims,
            voxel_size_a: [px, px, px],
            spacing_calibrated: calibrated && px > 0.0,
            origin_a: [0.0, 0.0, 0.0],
            roi_origin_vox: [0, 0, 0],
            y_slope: 0.0,
            role: ArtifactRole::Display,
            half_origin: HalfOrigin::Unavailable,
        }
    }

    /// Strict voxel-grid co-registration check (rejects shifted ROIs even when `dims` match!).
    pub fn check_compatible_with(&self, other: &Self, context_label: &str) -> Result<()> {
        if self.dims != other.dims {
            bail!(
                "E_FRAME_MISMATCH ({context_label}): dims {:?} != {:?}",
                self.dims,
                other.dims
            );
        }
        if self.roi_origin_vox != other.roi_origin_vox {
            bail!(
                "E_FRAME_MISMATCH ({context_label}): ROI voxel origin {:?} != {:?} (same shape but shifted physical subvolume!)",
                self.roi_origin_vox,
                other.roi_origin_vox
            );
        }
        if self.spacing_calibrated && other.spacing_calibrated {
            for ax in 0..3 {
                let a = self.voxel_size_a[ax];
                let b = other.voxel_size_a[ax];
                let tol = 1e-3 * a.max(b).max(1.0);
                if (a - b).abs() > tol {
                    bail!(
                        "E_FRAME_MISMATCH ({context_label}): voxel spacing axis {ax} ({a:.4} Å != {b:.4} Å)"
                    );
                }
            }
        }
        for ax in 0..3 {
            let tol = 0.25 * self.voxel_size_a[ax].max(1.0);
            if (self.origin_a[ax] - other.origin_a[ax]).abs() > tol {
                bail!(
                    "E_FRAME_MISMATCH ({context_label}): physical origin axis {ax} ({:.2} Å != {:.2} Å)",
                    self.origin_a[ax],
                    other.origin_a[ax]
                );
            }
        }
        if (self.y_slope - other.y_slope).abs() > 1e-4 {
            bail!(
                "E_FRAME_MISMATCH ({context_label}): lamella y_slope mismatch ({:.5} != {:.5})",
                self.y_slope,
                other.y_slope
            );
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ParentRef {
    pub path: String,
    pub sha256: Option<String>,
    pub role: String,
}

/// Complete provenance record written beside every generated artifact as `<path>.tmv-meta.json`.
/// Aligned with `experiment_provenance.yaml` requirements (commit, hardware, wall-clock, digest).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArtifactMeta {
    pub schema: String,
    pub artifact: String,
    pub sha256: String,
    pub byte_size: u64,
    pub created_utc_s: u64,
    pub tmv_version: String,
    pub tool: String,
    pub role: ArtifactRole,
    pub non_default_config: bool,
    pub resolved_params: Value,
    #[serde(default)]
    pub parents: Vec<ParentRef>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame: Option<VolumeFrame>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hardware: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seconds: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pipeline_dag: Option<Value>,
    #[serde(default)]
    pub warnings: Vec<String>,
    #[serde(default)]
    pub metrics: Value,
}

/// Returns `<artifact>.tmv-meta.json` (never colliding with `<input>.tmv.json`).
pub fn meta_path_for(artifact: &Path) -> PathBuf {
    let mut s = artifact.as_os_str().to_os_string();
    s.push(".tmv-meta.json");
    PathBuf::from(s)
}

/// Streaming full-file SHA-256 digest (1 MiB buffer — safe for multi-GiB MRC volumes,
/// unlike truncated `fast_file_fingerprint`).
pub fn sha256_file(path: &Path) -> Result<(String, u64)> {
    let f = File::open(path).with_context(|| format!("cannot open `{}` for sha256", path.display()))?;
    let mut reader = BufReader::with_capacity(1 << 20, f);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut total = 0u64;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((format!("{:x}", hasher.finalize()), total))
}

pub fn sha256_bytes(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub fn now_utc_s() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn write_meta(artifact: &Path, meta: &ArtifactMeta) -> Result<PathBuf> {
    let mp = meta_path_for(artifact);
    atomic_write_json(&mp, meta, true)?;
    Ok(mp)
}

pub fn read_meta(artifact: &Path) -> Result<ArtifactMeta> {
    let mp = meta_path_for(artifact);
    let data = std::fs::read(&mp).with_context(|| format!("failed to read `{}`", mp.display()))?;
    serde_json::from_slice(&data).with_context(|| format!("invalid meta json `{}`", mp.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volume_frame_rejects_shifted_same_shape_roi() {
        let mut a = VolumeFrame::isotropic([64, 64, 32], 10.0, true);
        let mut b = a.clone();
        assert!(a.check_compatible_with(&b, "identical").is_ok());

        b.roi_origin_vox = [8, 0, 0];
        let err = a.check_compatible_with(&b, "shifted_roi").unwrap_err().to_string();
        assert!(err.contains("E_FRAME_MISMATCH"), "got: {err}");

        b.roi_origin_vox = [0, 0, 0];
        b.origin_a = [50.0, 0.0, 0.0];
        assert!(a.check_compatible_with(&b, "shifted_origin").is_err());

        a.half_origin = HalfOrigin::ZInterleaved;
        assert!(!a.half_origin.allows_resolution_fsc());
        assert!(!HalfOrigin::AdjacentSliceShift.allows_resolution_fsc());
        assert!(HalfOrigin::TrueTiltSplit.allows_resolution_fsc());
    }

    #[test]
    fn meta_sidecar_uses_distinct_suffix_and_full_sha256() {
        let tmp = tempfile::tempdir().unwrap();
        let art = tmp.path().join("vol.mrc");
        std::fs::write(&art, b"hello-mrc-payload").unwrap();
        let mp = meta_path_for(&art);
        assert!(mp.to_string_lossy().ends_with("vol.mrc.tmv-meta.json"));
        assert!(!mp.to_string_lossy().ends_with("vol.mrc.tmv.json"));

        let (sha, len) = sha256_file(&art).unwrap();
        assert_eq!(len, 17);
        assert_eq!(sha.len(), 64);
        assert_eq!(sha, sha256_bytes(b"hello-mrc-payload"));
    }
}
