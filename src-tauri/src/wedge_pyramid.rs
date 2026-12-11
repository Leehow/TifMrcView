//! Compile-time Check-safe multi-scale OctaWedge pyramid companion export (`04_final_design.md §3.1`).
//!
//! [`FullPair`] has private fields and can ONLY be constructed from full-tilt-series halves
//! (never held-out `Check` halves), preventing held-out view leakage into persisted `x2`/`x4`
//! companion volumes.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use crate::autoseg::scale_stack::{
    fast_file_fingerprint, manifest_path_for_target, write_manifest_atomic_and_gc,
    ExportLevelStatus, ManifestLevel, ManifestTarget, PyramidManifest, PYRAMID_MANIFEST_SCHEMA,
};

/// Policy controlling whether OctaWedge persists its intermediate `x2`/`x4` restored pyramid levels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum EmitPyramid {
    /// Save Self-Wiener display-filtered coarse levels (default; +14.06% disk, highest autoseg SNR).
    Wiener,
    /// Save full-bandwidth `0.5*(even+odd)` coarse levels (+14.06% disk).
    RawHf,
    /// Do not persist intermediate pyramid levels.
    Off,
}

impl Default for EmitPyramid {
    fn default() -> Self {
        Self::Wiener
    }
}

impl EmitPyramid {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "wiener" | "on" | "1" | "true" | "auto" => Ok(Self::Wiener),
            "raw" | "rawhf" | "raw_hf" => Ok(Self::RawHf),
            "off" | "none" | "0" | "false" => Ok(Self::Off),
            other => bail!("invalid --emit-pyramid `{other}` (use wiener|raw|off)"),
        }
    }
}

/// Compile-time capability wrapper proving coarse restored halves came from the FULL tilt series
/// (never held-out `Check` halves). Fields are private to this module (`CR-8`).
pub struct FullPair<'a> {
    even: &'a [f32],
    odd: &'a [f32],
}

impl<'a> FullPair<'a> {
    /// Constructs a `FullPair` strictly on full-data OctaWedge inference paths.
    pub(crate) fn from_full_halves(even: &'a [f32], odd: &'a [f32]) -> Self {
        debug_assert_eq!(even.len(), odd.len());
        Self { even, odd }
    }

    #[inline]
    pub(crate) fn even(&self) -> &[f32] {
        self.even
    }

    #[inline]
    pub(crate) fn odd(&self) -> &[f32] {
        self.odd
    }
}

/// Deferred coarse pyramid capture held in scratch-backed [`crate::bigbuf::Buf`] until primary
/// training drops its GPU network & full-resolution buffers (`CR-13`).
pub(crate) struct CapturedCoarseStage {
    pub rel_factor: u8,
    pub dims: [usize; 3],
    pub f_cut_train: f32,
    pub status: ExportLevelStatus,
    pub pred_out: Option<[crate::bigbuf::Buf; 2]>,
}

impl CapturedCoarseStage {
    pub(crate) fn emitted(
        rel_factor: u8,
        dims: [usize; 3],
        f_cut_train: f32,
        pair: FullPair<'_>,
    ) -> Self {
        let pe = crate::bigbuf::Buf::from_fn(pair.even().len(), |i| pair.even()[i]);
        let po = crate::bigbuf::Buf::from_fn(pair.odd().len(), |i| pair.odd()[i]);
        Self {
            rel_factor,
            dims,
            f_cut_train,
            status: ExportLevelStatus::Emitted,
            pred_out: Some([pe, po]),
        }
    }

    pub(crate) fn abstained(rel_factor: u8, dims: [usize; 3], status: ExportLevelStatus) -> Self {
        Self {
            rel_factor,
            dims,
            f_cut_train: 0.0,
            status,
            pred_out: None,
        }
    }

    /// Finalizes this captured coarse level into a [`PyramidLevelOut`] after training frees GPU/host RAM.
    pub(crate) fn finalize(self, emit: EmitPyramid) -> PyramidLevelOut {
        if self.status != ExportLevelStatus::Emitted || emit == EmitPyramid::Off {
            return PyramidLevelOut {
                rel_factor: self.rel_factor,
                dims: self.dims,
                f_cut_train: self.f_cut_train,
                status: self.status,
                flavor: match emit {
                    EmitPyramid::Wiener => "wiener".into(),
                    EmitPyramid::RawHf | EmitPyramid::Off => "rawHF".into(),
                },
                volume: None,
            };
        }
        let Some([pe, po]) = self.pred_out else {
            return PyramidLevelOut {
                rel_factor: self.rel_factor,
                dims: self.dims,
                f_cut_train: self.f_cut_train,
                status: ExportLevelStatus::Abstained,
                flavor: "rawHF".into(),
                volume: None,
            };
        };
        let avg = average_halves_buf(&pe, &po);
        if emit == EmitPyramid::Wiener {
            let fsc = crate::wedge::measure_cross_half_fsc(&pe, &po, self.dims);
            drop(pe);
            drop(po);
            if !fsc.is_empty() && fsc.iter().any(|&v| v.is_finite() && v > 0.05) {
                let sw = crate::wedge::apply_self_wiener_buf(&avg, self.dims, &fsc);
                drop(avg);
                return PyramidLevelOut {
                    rel_factor: self.rel_factor,
                    dims: self.dims,
                    f_cut_train: self.f_cut_train,
                    status: ExportLevelStatus::Emitted,
                    flavor: "wiener".into(),
                    volume: Some(sw),
                };
            }
        }
        PyramidLevelOut {
            rel_factor: self.rel_factor,
            dims: self.dims,
            f_cut_train: self.f_cut_train,
            status: ExportLevelStatus::Emitted,
            flavor: "rawHF".into(),
            volume: Some(avg),
        }
    }
}

/// Finalized coarse pyramid companion returned inside [`crate::wedge::HalvesDual`].
pub struct PyramidLevelOut {
    /// Relative integer downsampling vs primary output (`2` or `4`).
    pub rel_factor: u8,
    pub dims: [usize; 3],
    pub f_cut_train: f32,
    pub status: ExportLevelStatus,
    /// Actual persisted flavor (`"wiener"` or `"rawHF"` if Wiener fell back or RawHf requested).
    pub flavor: String,
    /// Finalized physical-unit restored volume (`None` when abstained).
    pub volume: Option<crate::bigbuf::Buf>,
}

/// Atomically writes all emitted coarse pyramid MRC files into
/// `<base>.pyramid/<run_id>/x{rel}_{flavor}.mrc` and commits a single shared
/// `<base>.pyramid.json` manifest binding BOTH `raw_path` and optional `wiener_path` (`CR-13`, `CR-15`).
pub fn commit_pyramid_outputs(
    raw_path: &Path,
    wiener_path: Option<&Path>,
    target_dims: [usize; 3],
    target_px_a: f64,
    check_active: bool,
    levels: &[PyramidLevelOut],
) -> Result<Option<PathBuf>> {
    if levels.is_empty() {
        return Ok(None);
    }
    let any_emitted = levels
        .iter()
        .any(|l| l.status == ExportLevelStatus::Emitted && l.volume.is_some());
    if !any_emitted {
        return Ok(None);
    }

    let manifest_path = manifest_path_for_target(raw_path);
    let base_dir = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let manifest_stem = manifest_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("wedge.pyramid.json")
        .strip_suffix(".pyramid.json")
        .unwrap_or("wedge");
    let pyr_root = base_dir.join(format!("{manifest_stem}.pyramid"));
    fs::create_dir_all(&pyr_root)?;

    // Sweep orphaned `.tmp_*` staging directories from any previous crashed run
    if let Ok(rd) = fs::read_dir(&pyr_root) {
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() && ent.file_name().to_string_lossy().starts_with(".tmp_") {
                let _ = fs::remove_dir_all(&p);
            }
        }
    }

    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let run_id = format!("r{ts}_{}", std::process::id());
    let tmp_dir = pyr_root.join(format!(".tmp_{run_id}"));
    let final_dir = pyr_root.join(&run_id);
    fs::create_dir_all(&tmp_dir)?;

    let target_origin = crate::formats::mrc::read_mrc_origin(raw_path);

    let mut manifest_levels = Vec::with_capacity(levels.len());
    for lv in levels {
        let sp = (target_px_a * lv.rel_factor as f64) as f32;
        if lv.status != ExportLevelStatus::Emitted || lv.volume.is_none() {
            manifest_levels.push(ManifestLevel {
                rel_factor: lv.rel_factor,
                path: None,
                flavor: lv.flavor.clone(),
                dims: lv.dims,
                spacing_a: [sp, sp, sp],
                origin_a: target_origin,
                f_cut_train: lv.f_cut_train,
                status: lv.status.clone(),
                fp: None,
            });
            continue;
        }
        let vol = lv.volume.as_ref().unwrap();
        let fname = format!("x{}_{}.mrc", lv.rel_factor, lv.flavor);
        let tmp_mrc = tmp_dir.join(&fname);
        if let Err(e) = crate::tomo::output::write_mrc(
            &tmp_mrc.to_string_lossy(),
            vol,
            lv.dims,
            target_px_a * lv.rel_factor as f64,
            false,
        ) {
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err(e);
        }
        // Preserve exact target MRC ORIGIN in exported coarse companion header
        if target_origin.iter().any(|&v| v.abs() > 1e-6) {
            let _ = patch_mrc_origin(&tmp_mrc, target_origin);
        }
        let fp = fast_file_fingerprint(&tmp_mrc)?;
        let rel_path = format!("{manifest_stem}.pyramid/{run_id}/{fname}");
        manifest_levels.push(ManifestLevel {
            rel_factor: lv.rel_factor,
            path: Some(rel_path),
            flavor: lv.flavor.clone(),
            dims: lv.dims,
            spacing_a: [sp, sp, sp],
            origin_a: target_origin,
            f_cut_train: lv.f_cut_train,
            status: ExportLevelStatus::Emitted,
            fp: Some(fp),
        });
    }

    // Atomic directory promotion before writing manifest commit point
    fs::rename(&tmp_dir, &final_dir)?;

    let mut targets = Vec::new();
    let raw_fp = fast_file_fingerprint(raw_path)?;
    targets.push(ManifestTarget {
        path: raw_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("wedge.mrc")
            .to_string(),
        flavor: "rawHF".into(),
        dims: target_dims,
        spacing_a: [target_px_a as f32; 3],
        origin_a: target_origin,
        fp: raw_fp,
    });
    if let Some(wp) = wiener_path {
        if wp.is_file() {
            let w_fp = fast_file_fingerprint(wp)?;
            targets.push(ManifestTarget {
                path: wp
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("wedge_wiener.mrc")
                    .to_string(),
                flavor: "wiener".into(),
                dims: target_dims,
                spacing_a: [target_px_a as f32; 3],
                origin_a: target_origin,
                fp: w_fp,
            });
        }
    }

    let manifest = PyramidManifest {
        schema: PYRAMID_MANIFEST_SCHEMA.into(),
        run_id,
        targets,
        check_active,
        exported_from: if check_active {
            "apply_physical_full".into()
        } else {
            "train_pyramid_full".into()
        },
        levels: manifest_levels,
    };
    write_manifest_atomic_and_gc(&manifest_path, &pyr_root, &manifest)?;
    Ok(Some(manifest_path))
}

fn patch_mrc_origin(path: &Path, origin_a: [f32; 3]) -> Result<()> {
    use std::io::{Seek, SeekFrom, Write};
    let mut f = fs::OpenOptions::new().read(true).write(true).open(path)?;
    f.seek(SeekFrom::Start(196))?;
    for v in origin_a {
        f.write_all(&v.to_le_bytes())?;
    }
    f.sync_all()?;
    Ok(())
}

/// Computes `0.5 * (even + odd)` into a scratch-backed `Buf`.
pub(crate) fn average_halves_buf(a: &[f32], b: &[f32]) -> crate::bigbuf::Buf {
    crate::bigbuf::Buf::from_fn(a.len(), |i| 0.5 * (a[i] + b[i]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autoseg::scale_stack::find_matching_manifest;

    #[test]
    fn commit_pyramid_outputs_binds_dual_targets_and_gcs_stale_runs() {
        let dir = std::env::temp_dir().join(format!("tmv_wp_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let raw_p = dir.join("sample_wedge.mrc");
        let wie_p = dir.join("sample_wedge_wiener.mrc");
        let dims = [16usize, 16, 8];
        let v_raw = vec![1.0f32; 16 * 16 * 8];
        let v_wie = vec![2.0f32; 16 * 16 * 8];
        crate::tomo::output::write_mrc(&raw_p.to_string_lossy(), &v_raw, dims, 7.626, false).unwrap();
        crate::tomo::output::write_mrc(&wie_p.to_string_lossy(), &v_wie, dims, 7.626, false).unwrap();

        // Seed a stale run directory & orphaned `.tmp_*` directory to verify GC
        let pyr_root = dir.join("sample_wedge.pyramid");
        let stale_dir = pyr_root.join("r_old_stale");
        let orphan_tmp = pyr_root.join(".tmp_crashed");
        fs::create_dir_all(&stale_dir).unwrap();
        fs::create_dir_all(&orphan_tmp).unwrap();
        fs::write(stale_dir.join("old.mrc"), b"stale").unwrap();

        let lv = PyramidLevelOut {
            rel_factor: 2,
            dims: [8, 8, 4],
            f_cut_train: 0.25,
            status: ExportLevelStatus::Emitted,
            flavor: "wiener".into(),
            volume: Some(crate::bigbuf::Buf::from_fn(8 * 8 * 4, |i| (i as f32) * 0.01)),
        };
        let mpath = commit_pyramid_outputs(&raw_p, Some(&wie_p), dims, 7.626, false, &[lv])
            .unwrap()
            .expect("manifest must be written");
        assert!(mpath.is_file());
        assert!(!stale_dir.exists(), "stale run_id directory must be GC'd");
        assert!(!orphan_tmp.exists(), "orphaned .tmp_* directory must be swept");

        // BOTH rawHF and wiener targets MUST resolve to the single shared manifest!
        let (_, m1, matched1) = find_matching_manifest(&raw_p)
            .unwrap()
            .expect("raw target must match manifest");
        let (_, m2, matched2) = find_matching_manifest(&wie_p)
            .unwrap()
            .expect("wiener target must match manifest");
        assert!(matched1 && matched2, "fingerprints must match both raw and wiener targets");
        assert_eq!(m1.run_id, m2.run_id);
        assert_eq!(m1.targets.len(), 2);
        assert_eq!(m1.levels.len(), 1);
        let rel = m1.levels[0].path.as_ref().unwrap();
        assert!(dir.join(rel).is_file(), "exported coarse MRC must exist at {rel}");

        let _ = fs::remove_dir_all(&dir);
    }
}
