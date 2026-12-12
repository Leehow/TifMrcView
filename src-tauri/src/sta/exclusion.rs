//! Unified specimen exclusion masking (`gold`, `blank`, X/Y borders) with
//! strict Tier 0 (`Raw` / `RawCompanion`) vs Tier 2 (`FailOpen`) separation
//! and per-run scoped caching (no global mutable static cache).

use std::collections::HashMap;
use std::sync::Arc;
use std::time::SystemTime;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use super::input::{ResolvedInput, VolumeDomain};
use super::options::GoldMode;
use super::project::{allowed_on_look, binned_by, nearest_bin};
use super::search::{allowed_but, allowed_from_seeds, blank, gold};
use crate::tomo::pipeline;

/// Voxel size (Å) at which gold beads are detected on raw reconstructions
/// (beads of ~100 Å stand out here before coarse-grid averaging blurs them).
pub const GOLD_VOXEL: f64 = 16.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GoldTier {
    /// Input itself is a verified raw reconstruction (legacy rule, bit-identical).
    Raw,
    /// Picking volume is enhanced (`denoised`/`wedge`/`deconvolved`), mask computed
    /// strictly on verified raw companion and projected via `allowed_on_look`.
    RawCompanion,
    /// Standalone enhanced volume with no raw companion: fail-open (border + exact
    /// blank only, zero automatic gold hard-exclusion) + `W_NO_RAW_GOLD_UNMASKED`.
    FailOpen,
    /// Explicit external binary exclusion mask (`--gold mask:<path>`).
    Mask,
    /// Explicit `--gold off` (borders + exact blank only).
    Off,
    /// Explicit `--gold legacy` (ablation/comparison only).
    Legacy,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExclusionReport {
    pub tier: String,
    pub pick_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw_path: Option<String>,
    pub grid_dims: [usize; 3],
    pub voxel_a: f64,
    pub border_frac: f64,
    pub blank_frac: f64,
    pub gold_seed_count: usize,
    pub gold_dilated_frac: f64,
    pub total_excluded_frac: f64,
    pub example_overlap_count: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

#[derive(Clone)]
pub struct Exclusion {
    pub ok: Arc<Vec<bool>>,
    pub dims: [usize; 3],
    pub tier: GoldTier,
    pub report: ExclusionReport,
}

type FileStamp = (String, u64, Option<SystemTime>);

fn file_stamp(path: &str) -> FileStamp {
    let meta = std::fs::metadata(path).ok();
    (path.to_string(), meta.as_ref().map_or(0, |m| m.len()), meta.and_then(|m| m.modified().ok()))
}

fn gold_mode_key(mode: &GoldMode) -> String {
    match mode {
        GoldMode::Auto => "auto".into(),
        GoldMode::Off => "off".into(),
        GoldMode::Legacy => "legacy".into(),
        GoldMode::Mask(p) => format!("mask:{p}"),
    }
}

/// Per-run scoped cache for fine raw gold coordinates and grid exclusion masks.
/// Replaces the old global `static KEPT` mutex so policy or raw switches can
/// never serve stale masks across runs.
#[derive(Default)]
pub struct ExclusionCache {
    fine_gold: HashMap<(FileStamp, usize), Arc<Vec<[usize; 3]>>>,
    masks: HashMap<(FileStamp, Option<FileStamp>, [usize; 3], usize, u64, String), Exclusion>,
}

impl ExclusionCache {
    pub fn new() -> Self {
        Self::default()
    }

    fn fine_gold_of(&mut self, path: &str, raw_px: f64, target_bin: usize) -> Result<Arc<Vec<[usize; 3]>>> {
        let fine = nearest_bin(raw_px, GOLD_VOXEL);
        if fine >= target_bin {
            return Ok(Arc::new(Vec::new()));
        }
        let key = (file_stamp(path), fine);
        if let Some(hit) = self.fine_gold.get(&key) {
            return Ok(hit.clone());
        }
        let (v, dims, _, got_fine) = binned_by(path, fine, raw_px)?;
        let coords: Vec<[usize; 3]> = gold(&v, dims)
            .into_iter()
            .map(|p| p.map(|x| x * got_fine + got_fine / 2))
            .collect();
        eprintln!("sta: {} voxels of gold at {:.1} Å voxels in {path}", coords.len(), got_fine as f64 * raw_px);
        let arc = Arc::new(coords);
        self.fine_gold.insert(key, arc.clone());
        Ok(arc)
    }
}

fn border_mask_count(dims: [usize; 3], radius: f64) -> usize {
    let [nx, ny, nz] = dims;
    let mut n = 0usize;
    for y in 0..ny {
        let ey = (y as f64) < radius || ((ny - 1 - y) as f64) < radius;
        for x in 0..nx {
            let ex = (x as f64) < radius || ((nx - 1 - x) as f64) < radius;
            if ex || ey {
                n += nz;
            }
        }
    }
    n
}

fn read_external_gold_mask(mask_path: &str, pick_dims: [usize; 3], pick_bin: usize) -> Result<Vec<[usize; 3]>> {
    let img = pipeline::open(mask_path).with_context(|| format!("--gold mask:{mask_path}: cannot open"))?;
    let info = img.info();
    let m_dims = [info.width, info.height, info.size_z];
    let (v, dims) = if m_dims == pick_dims {
        let (v, d, _, _) = binned_by(mask_path, 1, 1.0)?;
        (v, d)
    } else if [m_dims[0] / pick_bin, m_dims[1] / pick_bin, m_dims[2] / pick_bin] == pick_dims {
        let (v, d, _, _) = binned_by(mask_path, pick_bin, 1.0)?;
        (v, d)
    } else {
        bail!(
            "--gold mask:{mask_path}: mask dimensions {:?} do not match picking grid {:?} (bin {})",
            m_dims, pick_dims, pick_bin
        );
    };
    let [nx, ny, _] = dims;
    let seeds: Vec<[usize; 3]> = v
        .iter()
        .enumerate()
        .filter_map(|(i, &x)| (x != 0.0 && x.is_finite()).then_some([i % nx, (i / nx) % ny, i / (nx * ny)]))
        .collect();
    Ok(seeds)
}

/// Builds (or retrieves from `cache`) the geometric exclusion mask for one
/// search grid. Never calls `gold_limit()` on an enhanced `pick` volume unless
/// the caller explicitly requested `GoldMode::Legacy`.
#[allow(clippy::too_many_arguments)]
pub fn build(
    res: &ResolvedInput,
    pick_v: &[f32],
    pick_dims: [usize; 3],
    pick_voxel_a: f64,
    pick_bin: usize,
    radius_vox: f64,
    gold_mode: &GoldMode,
    cache: &mut ExclusionCache,
) -> Result<Exclusion> {
    let pick_path = &res.pick.at.path;
    let raw_path_opt = res.evidence.raw().map(|r| r.path().to_string());
    let cache_key = (
        file_stamp(pick_path),
        raw_path_opt.as_deref().map(file_stamp),
        pick_dims,
        pick_bin,
        radius_vox.to_bits(),
        gold_mode_key(gold_mode),
    );
    if let Some(hit) = cache.masks.get(&cache_key) {
        return Ok(hit.clone());
    }

    let n_vox = pick_dims[0] * pick_dims[1] * pick_dims[2];
    let n_vox_f = n_vox.max(1) as f64;
    let border_n = border_mask_count(pick_dims, radius_vox);
    let mut warnings = Vec::new();

    let (ok, tier, gold_seed_count, blank_n, no_gold_ok) = match gold_mode {
        GoldMode::Off => {
            let bl = blank(pick_v, pick_dims);
            let bn = bl.iter().filter(|&&b| b).count();
            let ok = allowed_from_seeds(pick_dims, &bl, radius_vox, &[]);
            (ok.clone(), GoldTier::Off, 0, bn, ok)
        }
        GoldMode::Mask(mask_path) => {
            let bl = blank(pick_v, pick_dims);
            let bn = bl.iter().filter(|&&b| b).count();
            let seeds = read_external_gold_mask(mask_path, pick_dims, pick_bin)?;
            let sc = seeds.len();
            let no_gold = allowed_from_seeds(pick_dims, &bl, radius_vox, &[]);
            let ok = allowed_from_seeds(pick_dims, &bl, radius_vox, &seeds);
            (ok, GoldTier::Mask, sc, bn, no_gold)
        }
        GoldMode::Legacy => {
            let bl = blank(pick_v, pick_dims);
            let bn = bl.iter().filter(|&&b| b).count();
            let fine_gold = cache.fine_gold_of(pick_path, res.pick.pixel_a, pick_bin)?;
            let mapped: Vec<[usize; 3]> = fine_gold.iter().map(|p| p.map(|x| x / pick_bin)).collect();
            let no_gold = allowed_from_seeds(pick_dims, &bl, radius_vox, &[]);
            let ok = allowed_but(pick_v, pick_dims, radius_vox, &mapped);
            let coarse_gold_n = if fine_gold.is_empty() { gold(pick_v, pick_dims).len() } else { fine_gold.len() };
            (ok, GoldTier::Legacy, coarse_gold_n, bn, no_gold)
        }
        GoldMode::Auto => {
            if res.pick.domain == VolumeDomain::Raw {
                // Tier 0 (Raw): exact legacy behavior (bit-identical baseline).
                let bl = blank(pick_v, pick_dims);
                let bn = bl.iter().filter(|&&b| b).count();
                let fine_gold = cache.fine_gold_of(pick_path, res.pick.pixel_a, pick_bin)?;
                let mapped: Vec<[usize; 3]> = fine_gold.iter().map(|p| p.map(|x| x / pick_bin)).collect();
                let no_gold = allowed_from_seeds(pick_dims, &bl, radius_vox, &[]);
                let ok = allowed_but(pick_v, pick_dims, radius_vox, &mapped);
                let seed_n = if fine_gold.is_empty() { gold(pick_v, pick_dims).len() } else { fine_gold.len() };
                (ok, GoldTier::Raw, seed_n, bn, no_gold)
            } else if let Some(raw_ref) = res.evidence.raw() {
                // Tier 0 (RawCompanion): compute gold + blank strictly on raw, project via allowed_on_look.
                let raw_path = raw_ref.path();
                let raw_px = res.ref_pixel_a;
                let raw_bin = nearest_bin(raw_px, pick_voxel_a);
                let (raw_v, raw_dims, raw_voxel_a, raw_bin) = binned_by(raw_path, raw_bin, raw_px)?;
                let raw_bl = blank(&raw_v, raw_dims);
                let fine_gold = cache.fine_gold_of(raw_path, raw_px, raw_bin)?;
                let mapped_raw_gold: Vec<[usize; 3]> = fine_gold.iter().map(|p| p.map(|x| x / raw_bin)).collect();
                let raw_radius = radius_vox * pick_voxel_a / raw_voxel_a;
                let raw_no_gold = allowed_from_seeds(raw_dims, &raw_bl, raw_radius, &[]);
                let raw_ok = allowed_but(&raw_v, raw_dims, raw_radius, &mapped_raw_gold);

                let proj_no_gold = allowed_on_look(&raw_no_gold, raw_dims, 1, raw_bin, pick_dims, 1, pick_bin, &res.pick.at, radius_vox);
                let proj_ok = allowed_on_look(&raw_ok, raw_dims, 1, raw_bin, pick_dims, 1, pick_bin, &res.pick.at, radius_vox);

                // Also respect exact blank voxels if present on pick itself (never calls gold_limit).
                let pick_bl = blank(pick_v, pick_dims);
                let pick_bl_ok = allowed_from_seeds(pick_dims, &pick_bl, radius_vox, &[]);
                let ok: Vec<bool> = proj_ok.iter().zip(&pick_bl_ok).map(|(&a, &b)| a && b).collect();
                let no_gold: Vec<bool> = proj_no_gold.iter().zip(&pick_bl_ok).map(|(&a, &b)| a && b).collect();
                let bn = raw_bl.iter().filter(|&&b| b).count();
                let raw_n = (raw_dims[0] * raw_dims[1] * raw_dims[2]).max(1);
                let scaled_bn = (bn as f64 / raw_n as f64 * n_vox_f).round() as usize;
                let seed_n = if fine_gold.is_empty() { gold(&raw_v, raw_dims).len() } else { fine_gold.len() };
                (ok, GoldTier::RawCompanion, seed_n, scaled_bn, no_gold)
            } else {
                // Tier 2 (FailOpen): standalone enhanced volume with no raw companion.
                let bl = blank(pick_v, pick_dims);
                let bn = bl.iter().filter(|&&b| b).count();
                let ok = allowed_from_seeds(pick_dims, &bl, radius_vox, &[]);
                let msg = format!(
                    "W_NO_RAW_GOLD_UNMASKED: {pick_path} ({}) has no raw companion; gold exclusion disabled (fail-open, borders+blank only). Pass --raw/--raw-dir or --gold mask:<path> to enable Tier 0 gold masking.",
                    res.pick.domain.as_str()
                );
                eprintln!("sta: warning: {msg}");
                warnings.push(msg);
                (ok.clone(), GoldTier::FailOpen, 0, bn, ok)
            }
        }
    };

    let total_excl = ok.iter().filter(|&&v| !v).count();
    let gold_only_excl = no_gold_ok.iter().zip(&ok).filter(|(&ng, &g)| ng && !g).count();
    let tier_str = serde_json::to_value(tier).ok().and_then(|v| v.as_str().map(str::to_string)).unwrap_or_else(|| format!("{tier:?}"));

    let excl = Exclusion {
        ok: Arc::new(ok),
        dims: pick_dims,
        tier,
        report: ExclusionReport {
            tier: tier_str,
            pick_path: pick_path.clone(),
            raw_path: raw_path_opt,
            grid_dims: pick_dims,
            voxel_a: pick_voxel_a,
            border_frac: border_n as f64 / n_vox_f,
            blank_frac: blank_n as f64 / n_vox_f,
            gold_seed_count,
            gold_dilated_frac: gold_only_excl as f64 / n_vox_f,
            total_excluded_frac: total_excl as f64 / n_vox_f,
            example_overlap_count: 0,
            warnings,
        },
    };
    cache.masks.insert(cache_key, excl.clone());
    Ok(excl)
}

/// Checks whether any user-circled example center (in grid coordinates) falls
/// inside a gold/blank excluded region (excluding normal X/Y borders), returning
/// the number of overlaps and emitting a diagnostic warning.
pub fn check_example_overlaps(excl: &mut Exclusion, centers: &[[f64; 3]], radius_vox: f64) -> usize {
    let [nx, ny, nz] = excl.dims;
    let mut overlaps = 0usize;
    for c in centers {
        let x = c[0].round() as isize;
        let y = c[1].round() as isize;
        let z = c[2].round() as isize;
        if x < 0 || y < 0 || z < 0 || x >= nx as isize || y >= ny as isize || z >= nz as isize {
            continue;
        }
        let edge = (x as f64) < radius_vox
            || ((nx - 1 - x as usize) as f64) < radius_vox
            || (y as f64) < radius_vox
            || ((ny - 1 - y as usize) as f64) < radius_vox;
        if edge {
            continue;
        }
        let i = (z as usize * ny + y as usize) * nx + x as usize;
        if !excl.ok[i] {
            overlaps += 1;
        }
    }
    if overlaps > 0 {
        let msg = format!(
            "W_GOLD_OVERLAPS_EXAMPLE: {overlaps} circled example centre(s) fall inside the exclusion mask of {}",
            excl.report.pick_path
        );
        eprintln!("sta: warning: {msg}");
        excl.report.example_overlap_count = overlaps;
        excl.report.warnings.push(msg);
    }
    overlaps
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spa::Rng;
    use crate::sta::input::{resolve_all, StaEvidence, VolumeDomain};
    use crate::sta::options::PickingOptions;
    use crate::sta::project::Source;
    use crate::tomo::dataset::{Dataset, Optics, Tomogram, VERSION};
    use crate::tomo::output::write_mrc;

    fn make_asymmetric_particles(dims: [usize; 3], seed: u64, noise_sd: f64, particle_amp: f32) -> (Vec<f32>, Vec<[usize; 3]>) {
        let [nx, ny, nz] = dims;
        let mut rng = Rng(seed);
        let mut v: Vec<f32> = (0..nx * ny * nz).map(|_| (noise_sd * rng.gauss()) as f32).collect();
        let centers: Vec<[usize; 3]> = vec![[12, 14, 10], [34, 15, 12], [16, 33, 20], [35, 34, 22], [24, 24, 16]];
        for &[cx, cy, cz] in &centers {
            for z in cz.saturating_sub(2)..=(cz + 2).min(nz - 1) {
                for y in cy.saturating_sub(2)..=(cy + 2).min(ny - 1) {
                    for x in cx.saturating_sub(2)..=(cx + 2).min(nx - 1) {
                        let d2 = ((x as f64 - cx as f64).powi(2) + (y as f64 - cy as f64).powi(2) + (z as f64 - cz as f64).powi(2)) as f32;
                        if d2 <= 5.0 {
                            v[(z * ny + y) * nx + x] -= particle_amp * (-d2 / 3.0).exp();
                        }
                    }
                }
            }
        }
        (v, centers)
    }

    fn write_min_dataset(dir: &std::path::Path, tomograms: Vec<Tomogram>) {
        let ds = Dataset {
            version: VERSION,
            stack: dir.join("ts.mrcs").to_string_lossy().into_owned(),
            even: None,
            odd: None,
            angles: vec![-60.0, 0.0, 60.0],
            pre_exposure: vec![],
            axis_hint: None,
            optics: Optics { pixel_a: Some(2.5), ..Default::default() },
            alignment: None,
            ctf: None,
            tomograms,
            checks: vec![],
            picks: Default::default(),
            verdict: None,
            take: None,
            aligned: None,
            made: Default::default(),
            made_steps: Default::default(),
            fine_aligned: None,
            doses: vec![],
            prior_doses: vec![],
            dual_partner: None,
            dual_registration: None,
        };
        std::fs::write(dir.join("ts.tomo.json"), serde_json::to_vec_pretty(&ds).unwrap()).unwrap();
    }

    #[test]
    fn raw_companion_mask_ignores_denoised_intensity_collapse() {
        let dir = tempfile::tempdir().unwrap();
        let dims = [48usize, 48, 32];
        let (mut raw, centers) = make_asymmetric_particles(dims, 101, 1.0, 2.5);
        // Plant one true dark gold bead far from particle centers.
        let gpos = [10usize, 36, 10];
        for z in gpos[2]..gpos[2] + 3 {
            for y in gpos[1]..gpos[1] + 3 {
                for x in gpos[0]..gpos[0] + 3 {
                    raw[(z * dims[1] + y) * dims[0] + x] = -25.0;
                }
            }
        }
        // Strongly denoised copy: noise collapsed x0.15 + CNN jitter 1e-3, particle amplitude intact (-2.5).
        // Under legacy `med - 10*MAD` on the denoised volume, -2.5 / 0.15 = -16.7 sigma falsely kills particles!
        let (mut denoised, _) = make_asymmetric_particles(dims, 101, 0.15, 2.5);
        let mut jrng = Rng(202);
        for (i, d) in denoised.iter_mut().enumerate() {
            if raw[i] <= -20.0 {
                *d = -18.0;
            }
            *d += (1e-3 * jrng.gauss()) as f32;
        }
        let legacy_false_gold = gold(&denoised, dims);
        assert!(legacy_false_gold.len() > 45, "fixture must reproduce legacy false-gold collapse on particles (>27 true gold), got {}", legacy_false_gold.len());

        let raw_p = dir.path().join("ts_b4.mrc").to_string_lossy().into_owned();
        let den_p = dir.path().join("ts_b4_icosym.mrc").to_string_lossy().into_owned();
        write_mrc(&raw_p, &raw, dims, 10.0, false).unwrap();
        write_mrc(&den_p, &denoised, dims, 10.0, false).unwrap();
        write_min_dataset(
            dir.path(),
            vec![
                Tomogram { path: raw_p.clone(), kind: "full".into(), bin: 4, thickness: 32, method: "sart".into(), phase_flipped: false, halves: None, look: None, z_offset: Some(0.0), sloped: None, trust: None, pyramid_manifest: None, raw: None },
                Tomogram { path: den_p.clone(), kind: "denoised".into(), bin: 4, thickness: 32, method: "icosym".into(), phase_flipped: false, halves: None, look: None, z_offset: Some(0.0), sloped: None, trust: None, pyramid_manifest: None, raw: Some(raw_p.clone()) },
            ],
        );

        let src_raw = vec![Source { path: raw_p.clone(), tilts: [-60.0, 60.0], look: None, series: None }];
        let src_den = vec![Source { path: den_p.clone(), tilts: [-60.0, 60.0], look: None, series: None }];
        let opts = PickingOptions::default();
        let res_raw = resolve_all(&[raw_p.clone()], &src_raw, &opts).unwrap();
        let res_den = resolve_all(&[den_p.clone()], &src_den, &opts).unwrap();
        assert_eq!(res_den[0].pick.domain, VolumeDomain::Denoised);
        assert!(res_den[0].evidence.raw().is_some());

        let mut cache = ExclusionCache::new();
        let ex_raw = build(&res_raw[0], &raw, dims, 10.0, 1, 3.0, &GoldMode::Auto, &mut cache).unwrap();
        let ex_den = build(&res_den[0], &denoised, dims, 10.0, 1, 3.0, &GoldMode::Auto, &mut cache).unwrap();
        assert_eq!(ex_raw.tier, GoldTier::Raw);
        assert_eq!(ex_den.tier, GoldTier::RawCompanion);
        assert_eq!(ex_den.report.gold_seed_count, ex_raw.report.gold_seed_count);
        assert_eq!(*ex_den.ok, *ex_raw.ok, "Tier 0 projected mask must match raw mask bit-for-bit");

        // All particle centers away from the gold bead stay allowed.
        for &[cx, cy, cz] in &centers {
            let idx = (cz * dims[1] + cy) * dims[0] + cx;
            assert!(ex_den.ok[idx], "particle at [{cx},{cy},{cz}] was falsely excluded");
        }
        // Gold bead center is excluded.
        let gidx = ((gpos[2] + 1) * dims[1] + (gpos[1] + 1)) * dims[0] + (gpos[0] + 1);
        assert!(!ex_den.ok[gidx], "true gold bead must remain excluded");

        // Scoped cache isolates different GoldMode policies cleanly.
        let ex_off = build(&res_den[0], &denoised, dims, 10.0, 1, 3.0, &GoldMode::Off, &mut cache).unwrap();
        assert_eq!(ex_off.tier, GoldTier::Off);
        assert!(ex_off.ok[gidx]);
    }

    #[test]
    fn standalone_enhanced_defaults_to_fail_open_with_warning() {
        let dir = tempfile::tempdir().unwrap();
        let dims = [48usize, 48, 32];
        // Denoised lamella with no gold beads, noise=0.15, dark particles at -2.0 (>13 sigma below median).
        let (denoised, centers) = make_asymmetric_particles(dims, 303, 0.15, 2.0);
        let den_p = dir.path().join("ts_b4_icosym.mrc").to_string_lossy().into_owned();
        write_mrc(&den_p, &denoised, dims, 10.0, false).unwrap();
        write_min_dataset(
            dir.path(),
            vec![Tomogram {
                path: den_p.clone(),
                kind: "denoised".into(),
                bin: 4,
                thickness: 32,
                method: "icosym".into(),
                phase_flipped: false,
                halves: None,
                look: None,
                z_offset: Some(0.0),
                sloped: None,
                trust: None,
                pyramid_manifest: None,
                raw: None,
            }],
        );

        let src = vec![Source { path: den_p.clone(), tilts: [-60.0, 60.0], look: None, series: None }];
        let res = resolve_all(&[den_p.clone()], &src, &PickingOptions::default()).unwrap();
        assert!(matches!(res[0].evidence, StaEvidence::PickOnly));

        let mut cache = ExclusionCache::new();
        let ex = build(&res[0], &denoised, dims, 10.0, 1, 3.0, &GoldMode::Auto, &mut cache).unwrap();
        assert_eq!(ex.tier, GoldTier::FailOpen);
        assert_eq!(ex.report.gold_seed_count, 0);
        assert_eq!(ex.report.gold_dilated_frac, 0.0);
        assert!(ex.report.warnings.iter().any(|w| w.contains("W_NO_RAW_GOLD_UNMASKED")), "{:?}", ex.report.warnings);
        for &[cx, cy, cz] in &centers {
            let idx = (cz * dims[1] + cy) * dims[0] + cx;
            assert!(ex.ok[idx], "fail-open must never kill dark particle at [{cx},{cy},{cz}]");
        }

        // Explicit `--gold mask:<path>` excludes exactly the masked core + 2*radius dilation.
        let mut mask = vec![0f32; dims[0] * dims[1] * dims[2]];
        let seed = [24usize, 24, 16];
        mask[(seed[2] * dims[1] + seed[1]) * dims[0] + seed[0]] = 1.0;
        let mask_p = dir.path().join("gold_mask.mrc").to_string_lossy().into_owned();
        write_mrc(&mask_p, &mask, dims, 10.0, false).unwrap();
        let ex_mask = build(&res[0], &denoised, dims, 10.0, 1, 3.0, &GoldMode::Mask(mask_p), &mut cache).unwrap();
        assert_eq!(ex_mask.tier, GoldTier::Mask);
        assert_eq!(ex_mask.report.gold_seed_count, 1);
        assert!(!ex_mask.ok[(seed[2] * dims[1] + seed[1]) * dims[0] + seed[0]]);
        assert!(!ex_mask.ok[(seed[2] * dims[1] + seed[1]) * dims[0] + (seed[0] + 4)], "within 2*radius=6 must be excluded");
        assert!(ex_mask.ok[(10 * dims[1] + 14) * dims[0] + 12], "far particle must remain allowed");
    }
}
