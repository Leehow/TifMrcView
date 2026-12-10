//! Fully automated 3D Cryo-ET morphological segmentation pipeline (`autoseg`).
//!
//! Combines physical-scale 3D detectors + MemBrain-seg (with out-of-domain credibility check
//! and pure-math 3D Hessian sheetness fallback) + bounded zero-click SAM 2.1/3.1 residual
//! discovery & 3D lifting to produce isolated, provenance-tagged `.labels.tif` stacks that
//! drive Uniform-Threshold Raw-Density Color Zone publication figures with ZERO manual painting.

pub mod eval;
pub mod features3d;
pub mod grid;
pub mod ncc;
pub mod particles;
pub mod rods;
pub mod sam_auto;
pub mod scale_space;
pub mod segnet;
pub mod sheets;

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::labels::Labels;
use crate::membrane::vesicles;
use sam_auto::SamPolicy;
use scale_space::robust_median_mad;

/// Global cancellation flag for desktop UI auto-segmentation jobs.
pub static CANCEL: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum AutoSegProfile {
    /// Automatic general Cryo-ET cellular/macromolecular scene.
    Auto,
    /// Cryo-FIB cellular lamella (membranes, vesicles, microtubules, thin filament bundles, particles).
    Cell,
    /// Macromolecular / viral / basal-body complex (sheets, tubes/bundles, particles, optional residual SAM).
    Complex,
    /// Plastic-section / resin / heavy-metal dual-axis tomograms (stricter MemBrain gate, paired-sheet Hessian + SAM).
    Resin,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum AutoSegQuality {
    Fast,
    Standard,
    Full,
}

#[derive(Clone, Debug)]
pub struct AutoSegOpts {
    pub profile: AutoSegProfile,
    pub quality: AutoSegQuality,
    pub sam: SamPolicy,
    pub classes: Option<Vec<String>>,
    pub membrane_model: Option<PathBuf>,
    pub disable_membrain: bool,
    pub pixel_a_override: Option<f32>,
    pub bright_density: bool,
    pub budget_s: f64,
    pub require: Vec<String>,
    pub rename: HashMap<String, String>,
}

impl Default for AutoSegOpts {
    fn default() -> Self {
        Self {
            profile: AutoSegProfile::Auto,
            quality: AutoSegQuality::Standard,
            sam: SamPolicy::Off,
            classes: None,
            membrane_model: None,
            disable_membrain: false,
            pixel_a_override: None,
            bright_density: false,
            budget_s: 120.0,
            require: vec![],
            rename: HashMap::new(),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ClassReport {
    pub label: u16,
    pub name: String,
    pub morphological_kind: String,
    pub rgb: [u8; 3],
    pub detector: String,
    pub voxels: usize,
    pub objects: usize,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SkippedStage {
    pub stage: String,
    pub reason: String,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AutoSegReport {
    pub command: String,
    pub input: String,
    pub labels: String,
    pub manifest: String,
    pub vesicles_csv: Option<String>,
    pub profile: AutoSegProfile,
    pub quality: AutoSegQuality,
    pub dims: [usize; 3],
    pub apix_a: [f32; 3],
    pub mrc_origin_a: [f32; 3],
    pub job_id: u64,
    pub quality_state: String,
    pub classes: Vec<ClassReport>,
    pub unassigned_fraction: f32,
    pub vesicles_count: usize,
    pub microtubules_count: usize,
    pub lumen_checked: bool,
    pub sam21_encodes: usize,
    pub sam31_encodes: usize,
    pub skipped: Vec<SkippedStage>,
    pub warnings: Vec<String>,
    pub stage_timings_ms: BTreeMap<String, f64>,
    pub peak_rss_mib: Option<f64>,
    pub seconds: f64,
}

/// Curated Goodsell-friendly publication RGB palette per morphological class.
const COL_MEMBRANE: [u8; 3] = [88, 174, 224];     // crisp sky blue
const COL_VESICLE: [u8; 3] = [118, 196, 108];     // sage green
const COL_MICROTUBULE: [u8; 3] = [238, 132, 62];  // warm tangerine
const COL_TUBE_BUNDLE: [u8; 3] = [228, 166, 74];  // golden amber
const COL_THIN_FIL: [u8; 3] = [224, 98, 126];     // rose coral
const COL_MEM_PARTICLE: [u8; 3] = [174, 134, 228];// lavender
const COL_PARTICLE_LG: [u8; 3] = [242, 192, 72];  // warm gold
const COL_PARTICLE_SM: [u8; 3] = [86, 202, 186];  // seafoam teal

fn class_enabled(opts: &AutoSegOpts, key: &str) -> bool {
    match &opts.classes {
        None => true,
        Some(list) => list.iter().any(|s| s.eq_ignore_ascii_case(key)),
    }
}

fn check_cancel(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::SeqCst) {
        bail!("已取消");
    }
    Ok(())
}

/// Runs the full automated 3D Cryo-ET morphological segmentation pipeline on an in-memory volume
/// and returns a fresh `Labels` stack + structured report (never mutating source directories!).
pub fn segment_volume(
    raw_vol: &[f32],
    dims: [usize; 3],
    apix_a: [f32; 3],
    input_name: &str,
    opts: &AutoSegOpts,
    cancel: &AtomicBool,
    progress: &(dyn Fn(&str, usize, usize) + Sync),
) -> Result<(Labels, Vec<vesicles::Vesicle>, AutoSegReport)> {
    let t0 = Instant::now();
    let job_id = grid::SegJobToken::new(None).job_id;
    let mut stage_timings_ms: BTreeMap<String, f64> = BTreeMap::new();
    let total = dims[0] * dims[1] * dims[2];
    if raw_vol.len() != total {
        bail!("autoseg: volume length {} != dims {:?}", raw_vol.len(), dims);
    }
    if dims[2] < 4 {
        bail!("自动三维分割需要至少 4 层 Z 切片");
    }
    if apix_a.iter().any(|&p| !p.is_finite() || p <= 0.0) {
        bail!("体数据物理像素尺寸无效: {:?}", apix_a);
    }
    let mean_px = (apix_a[0] + apix_a[1] + apix_a[2]) / 3.0;
    let uncalibrated_one = (apix_a[0] - 1.0).abs() < 1e-6
        && (apix_a[1] - 1.0).abs() < 1e-6
        && (apix_a[2] - 1.0).abs() < 1e-6;
    if uncalibrated_one && opts.pixel_a_override.is_none() {
        bail!("体数据缺少物理像素尺寸 (Å/px)，请通过 --pixel <Å> 指定");
    }

    // Preflight `--require` capability checks
    let mb_model = if opts.disable_membrain {
        None
    } else {
        opts.membrane_model.clone().or_else(crate::membrane::model_path)
    };
    for req in &opts.require {
        match req.to_ascii_lowercase().as_str() {
            "membrain" if !mb_model.as_ref().is_some_and(|p| p.is_file()) => {
                bail!("--require membrain: MemBrain-seg checkpoint not found")
            }
            "sam21" | "sam2.1" | "sam31" | "sam3.1" => {
                bail!("--require {req}: SAM 2.1/3.1 has been removed from TmvSeg v2 3D autoseg")
            }
            _ => {}
        }
    }

    progress("自动分割：标准化体数据", 0, 6);
    let t_norm = Instant::now();
    let (med, sd) = robust_median_mad(raw_vol);
    let sign = if opts.bright_density { 1.0f32 } else { -1.0f32 };
    let pos_std: Vec<f32> = raw_vol
        .par_iter()
        .map(|&x| if x.is_finite() { sign * (x - med) / sd } else { 0.0 })
        .collect();
    stage_timings_ms.insert("normalize".into(), t_norm.elapsed().as_secs_f64() * 1e3);
    check_cancel(cancel)?;

    let mut warnings = Vec::new();
    let mut skipped = Vec::new();
    let resin_mode = opts.profile == AutoSegProfile::Resin;
    let mb_pass = match opts.quality {
        AutoSegQuality::Fast => crate::membrane::Pass::Copies(1),
        AutoSegQuality::Standard => crate::membrane::Pass::Budget(60.0),
        AutoSegQuality::Full => crate::membrane::Pass::Official,
    };

    // Stage 1: Membranes / Sheets + Spherical Vesicles
    let t_mem = Instant::now();
    let want_mem = class_enabled(opts, "membrane") || class_enabled(opts, "vesicle");
    let sheet_res = if want_mem {
        sheets::detect_membranes(
            raw_vol,
            &pos_std,
            dims,
            apix_a,
            mb_model.as_deref(),
            resin_mode,
            mb_pass,
            cancel,
            progress,
        )?
    } else {
        skipped.push(SkippedStage { stage: "membrane".into(), reason: "disabled by --classes".into() });
        sheets::SheetResult {
            mask: vec![false; total],
            detector: "none".into(),
            components: 0,
            fraction: 0.0,
            sheetness_ratio: 0.0,
            warnings: vec![],
        }
    };
    stage_timings_ms.insert("membranes".into(), t_mem.elapsed().as_secs_f64() * 1e3);
    warnings.extend(sheet_res.warnings.iter().cloned());
    check_cancel(cancel)?;

    let t_ves = Instant::now();
    let (ves_list, is_ves) = if class_enabled(opts, "vesicle") && sheet_res.fraction > 0.0 {
        progress("自动分割：球面囊泡 RANSAC 分离", 2, 6);
        vesicles::find(&sheet_res.mask, dims, mean_px)
    } else {
        (vec![], vec![false; total])
    };
    stage_timings_ms.insert("vesicles".into(), t_ves.elapsed().as_secs_f64() * 1e3);
    check_cancel(cancel)?;

    // Stage 2: Microtubules (hollow), Tube Bundles, and Thin Filaments / Bundles
    let t_rods = Instant::now();
    let want_mt = class_enabled(opts, "microtubule") || class_enabled(opts, "bundle");
    let want_thin = class_enabled(opts, "filament") && opts.profile != AutoSegProfile::Resin;
    let rod_res = if want_mt || want_thin {
        rods::detect_rods(
            raw_vol,
            &pos_std,
            dims,
            apix_a,
            !opts.bright_density,
            &sheet_res.mask,
            want_thin,
            progress,
        )
    } else {
        rods::RodResult {
            microtubules_mask: vec![false; total],
            microtubules_count: 0,
            microtubules_lengths_nm: vec![],
            lumen_checked: false,
            tube_bundles_mask: vec![false; total],
            tube_bundles_count: 0,
            thin_filaments_mask: vec![false; total],
            thin_filaments_components: 0,
            thin_is_bundle: true,
        }
    };
    stage_timings_ms.insert("filaments".into(), t_rods.elapsed().as_secs_f64() * 1e3);
    check_cancel(cancel)?;

    // Memory-compact P0 fusion buffer: collapse canonical boolean masks into one compact u8
    // volume immediately (1=MT, 2=Vesicle, 3=Membrane, 4=TubeBundle, 5=ThinFilament) and drop
    // redundant boolean arrays before running particle & optional SAM stages.
    const TAG_MT: u8 = 1;
    const TAG_VES: u8 = 2;
    const TAG_MEM: u8 = 3;
    const TAG_TB: u8 = 4;
    const TAG_THIN: u8 = 5;
    let mut class_tag = vec![0u8; total];
    for i in 0..total {
        class_tag[i] = if rod_res.microtubules_mask[i] {
            TAG_MT
        } else if is_ves[i] {
            TAG_VES
        } else if sheet_res.mask[i] {
            TAG_MEM
        } else if rod_res.tube_bundles_mask[i] {
            TAG_TB
        } else if rod_res.thin_filaments_mask[i] {
            TAG_THIN
        } else {
            0
        };
    }
    let sheet_detector = sheet_res.detector;
    let sheet_components = sheet_res.components;
    let sheet_fraction = sheet_res.fraction;
    let mt_count = rod_res.microtubules_count;
    let tb_count = rod_res.tube_bundles_count;
    let thin_components = rod_res.thin_filaments_components;
    let thin_is_bundle = rod_res.thin_is_bundle;
    let lumen_checked = rod_res.lumen_checked;
    drop(is_ves);
    drop(rod_res.microtubules_mask);
    drop(rod_res.tube_bundles_mask);
    drop(rod_res.thin_filaments_mask);

    // Stage 3: Compact Macromolecular Particles (DoG + Hessian isotropy)
    let t_part = Instant::now();
    let canon_excl: Vec<bool> = class_tag.iter().map(|&t| t != 0).collect();
    let want_particles = class_enabled(opts, "particle") && opts.profile != AutoSegProfile::Resin;
    let part_res = if want_particles {
        particles::detect_particles(&pos_std, dims, apix_a, &sheet_res.mask, &canon_excl, progress)
    } else {
        particles::ParticleResult {
            class_map: vec![0u16; total],
            groups: vec![],
            particles: vec![],
        }
    };
    drop(sheet_res.mask);
    drop(canon_excl);
    drop(pos_std);
    stage_timings_ms.insert("particles".into(), t_part.elapsed().as_secs_f64() * 1e3);
    check_cancel(cancel)?;

    if !matches!(opts.sam, SamPolicy::Off | SamPolicy::Auto) {
        warnings.push("SAM 2.1/3.1 has been removed from TmvSeg v2 3D autoseg; ignoring --sam request".into());
    }

    // Stage 4: Instance-Aware Priority Fusion -> Labels Stack
    let t_fuse = Instant::now();
    progress("自动分割：融合生成语义标签", 5, 6);
    let mut labels = Labels::new(dims[0], dims[1], dims[2]);
    let mut class_reports: Vec<ClassReport> = Vec::new();
    let register = |labels: &mut Labels, default_name: &str, kind: &str, rgb: [u8; 3], source: &str| -> u16 {
        let name = opts
            .rename
            .get(default_name)
            .or_else(|| opts.rename.get(kind))
            .cloned()
            .unwrap_or_else(|| default_name.to_string());
        let id = labels.material_label(&name, rgb);
        if let Some(m) = labels.materials.iter_mut().find(|m| m.label == id) {
            m.source = source.to_string();
        }
        id
    };

    let has_mt = mt_count > 0 && class_enabled(opts, "microtubule");
    let has_ves = !ves_list.is_empty() && class_enabled(opts, "vesicle");
    let has_mem = sheet_fraction > 0.0 && class_enabled(opts, "membrane");
    let has_tb = tb_count > 0 && class_enabled(opts, "bundle");
    let has_thin = thin_components > 0 && want_thin;

    let id_mt = if has_mt { register(&mut labels, "微管", "microtubule", COL_MICROTUBULE, "filaments") } else { 0 };
    let id_ves = if has_ves { register(&mut labels, "囊泡", "vesicle", COL_VESICLE, "ransac-vesicle") } else { 0 };
    let id_mem = if has_mem { register(&mut labels, "膜", "membrane", COL_MEMBRANE, &sheet_detector) } else { 0 };
    let id_tb = if has_tb { register(&mut labels, "管状束", "bundle", COL_TUBE_BUNDLE, "filaments-bundle") } else { 0 };
    let thin_name = if thin_is_bundle { "丝束" } else { "细丝" };
    let id_thin = if has_thin { register(&mut labels, thin_name, "filament", COL_THIN_FIL, "hessian-rod") } else { 0 };

    let mut part_id_map: HashMap<u16, (u16, String, [u8; 3], usize)> = HashMap::new();
    for (sub_id, name, cnt) in &part_res.groups {
        let rgb = match sub_id {
            1 => COL_MEM_PARTICLE,
            2 => COL_PARTICLE_LG,
            _ => COL_PARTICLE_SM,
        };
        let lid = register(&mut labels, name, "particle", rgb, "dog-blob");
        part_id_map.insert(*sub_id, (lid, name.clone(), rgb, *cnt));
    }

    let plane = dims[0] * dims[1];
    let mut vox_counts: HashMap<u16, usize> = HashMap::new();
    let mut classes_by_z: Vec<(usize, Vec<u16>)> = Vec::new();
    for z in 0..dims[2] {
        let base = z * plane;
        let mut slice_u16 = vec![0u16; plane];
        let mut any = false;
        for i in 0..plane {
            let g = base + i;
            let lid = match class_tag[g] {
                TAG_MT if id_mt != 0 => id_mt,
                TAG_VES if id_ves != 0 => id_ves,
                TAG_MEM if id_mem != 0 => id_mem,
                TAG_TB if id_tb != 0 => id_tb,
                TAG_THIN if id_thin != 0 => id_thin,
                _ if part_res.class_map[g] != 0 => {
                    part_id_map.get(&part_res.class_map[g]).map(|x| x.0).unwrap_or(0)
                }
                _ => 0,
            };
            if lid != 0 {
                slice_u16[i] = lid;
                *vox_counts.entry(lid).or_insert(0) += 1;
                any = true;
            }
        }
        if any {
            classes_by_z.push((z, slice_u16));
        }
    }
    labels.apply_classes(&classes_by_z, 0);
    stage_timings_ms.insert("fusion".into(), t_fuse.elapsed().as_secs_f64() * 1e3);

    let mut add_rep = |lid: u16, kind: &str, det: &str, rgb: [u8; 3], objs: usize| {
        if lid == 0 {
            return;
        }
        let vox = *vox_counts.get(&lid).unwrap_or(&0);
        if vox == 0 {
            return;
        }
        let name = labels
            .materials
            .iter()
            .find(|m| m.label == lid)
            .map(|m| m.name.clone())
            .unwrap_or_else(|| kind.to_string());
        class_reports.push(ClassReport {
            label: lid,
            name,
            morphological_kind: kind.into(),
            rgb,
            detector: det.into(),
            voxels: vox,
            objects: objs,
        });
    };
    add_rep(id_mt, "microtubule", "filaments", COL_MICROTUBULE, mt_count);
    add_rep(id_ves, "vesicle", "ransac-vesicle", COL_VESICLE, ves_list.len());
    add_rep(id_mem, "membrane", &sheet_detector, COL_MEMBRANE, sheet_components);
    add_rep(id_tb, "bundle", "filaments-bundle", COL_TUBE_BUNDLE, tb_count);
    add_rep(id_thin, "filament", "hessian-rod", COL_THIN_FIL, thin_components);
    for (_, (lid, _, rgb, cnt)) in &part_id_map {
        add_rep(*lid, "particle", "dog-blob", *rgb, *cnt);
    }
    class_reports.sort_by_key(|c| c.label);

    let assigned: usize = vox_counts.values().sum();
    let unassigned_fraction = 1.0 - (assigned as f32 / total.max(1) as f32);
    let quality_state = if class_reports.is_empty() {
        "noAcceptedObjects"
    } else if !skipped.is_empty() {
        "partial"
    } else {
        "complete"
    };

    let report = AutoSegReport {
        command: "autoseg".into(),
        input: input_name.into(),
        labels: String::new(),
        manifest: String::new(),
        vesicles_csv: None,
        profile: opts.profile,
        quality: opts.quality,
        dims,
        apix_a,
        mrc_origin_a: [0.0, 0.0, 0.0],
        job_id,
        quality_state: quality_state.into(),
        classes: class_reports,
        unassigned_fraction,
        vesicles_count: ves_list.len(),
        microtubules_count: mt_count,
        lumen_checked,
        sam21_encodes: 0,
        sam31_encodes: 0,
        skipped,
        warnings,
        stage_timings_ms,
        peak_rss_mib: grid::peak_rss_mib(),
        seconds: t0.elapsed().as_secs_f64(),
    };
    Ok((labels, ves_list, report))
}

/// File-to-file `tmv autoseg` entry point writing strictly to isolated output destinations
/// (never mutating raw source folders or overwriting user manual `.labels.tif` unless explicitly allowed).
pub fn segment_file(
    input_path: &str,
    out_labels_path: &Path,
    opts: &AutoSegOpts,
    allow_overwrite_source_labels: bool,
    cancel: &AtomicBool,
    progress: &(dyn Fn(&str, usize, usize) + Sync),
) -> Result<AutoSegReport> {
    let default_manual = PathBuf::from(crate::labels::labels_path(input_path, 0));
    if !allow_overwrite_source_labels && out_labels_path == default_manual {
        bail!(
            "refusing to overwrite manual label path `{}` without --merge-into-labels; pass --out <new_path.labels.tif>",
            out_labels_path.display()
        );
    }
    let t_load = Instant::now();
    let img = crate::tomo::pipeline::open(input_path)
        .with_context(|| format!("failed to open tomogram header `{input_path}`"))?;
    let affine = grid::VolumeAffine::from_image(&img, opts.pixel_a_override)?;
    if !affine.spacing_calibrated {
        bail!("体数据缺少物理像素尺寸 (Å/px)，请通过 --pixel <Å> 指定");
    }
    let (v, dims, _px_file) = crate::tomo::pipeline::load(input_path)
        .with_context(|| format!("failed to load tomogram `{input_path}`"))?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
    let (mut labels, ves_list, mut report) =
        segment_volume(&v, dims, affine.spacing_a, input_path, opts, cancel, progress)?;
    report.mrc_origin_a = affine.origin_a;
    report.stage_timings_ms.insert("load".into(), load_ms);

    let t_write = Instant::now();
    if let Some(parent) = out_labels_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    labels.write_stack(out_labels_path)?;
    report.labels = out_labels_path.to_string_lossy().into_owned();

    let stem = out_labels_path.to_string_lossy();
    let manifest_path = format!("{stem}.autoseg.json");
    report.manifest = manifest_path.clone();

    if !ves_list.is_empty() {
        let csv_path = format!("{stem}.vesicles.csv");
        let mut csv = String::from("id,x_px,y_px,z_px,diameter_nm,voxels\n");
        for (i, ve) in ves_list.iter().enumerate() {
            csv += &format!(
                "{},{:.1},{:.1},{:.1},{:.2},{}\n",
                i + 1, ve.center[0], ve.center[1], ve.center[2], ve.diameter, ve.voxels
            );
        }
        std::fs::write(&csv_path, csv)?;
        report.vesicles_csv = Some(csv_path);
    }
    report.stage_timings_ms.insert("write".into(), t_write.elapsed().as_secs_f64() * 1e3);
    report.peak_rss_mib = grid::peak_rss_mib();

    std::fs::write(&manifest_path, serde_json::to_vec_pretty(&report)?)?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hessian_sheet_and_particles_separate_cleanly_on_synthetic_phantom() {
        // 64x64x48 phantom at 10 Å/px (1 nm/vox): dark horizontal bilayer sheet at z=12 + 3 dark spheres (14 nm)
        let dims = [64, 64, 48];
        let n = dims[0] * dims[1] * dims[2];
        let mut vol = vec![0.0f32; n];
        // Flat sheet at z = 12..14 (thickness 2.5 nm)
        for z in 0..dims[2] {
            for y in 4..60 {
                for x in 4..60 {
                    let dz = (z as f32 - 12.0).abs();
                    vol[(z * dims[1] + y) * dims[0] + x] -= 5.0 * (-dz * dz / 2.5).exp();
                }
            }
        }
        // Three compact spheres (radius 7 nm -> diameter 14 nm) well above the sheet
        for &(cx, cy, cz) in &[(18.0f32, 18.0, 32.0), (44.0, 22.0, 32.0), (30.0, 44.0, 32.0)] {
            for z in 0..dims[2] {
                for y in 0..dims[1] {
                    for x in 0..dims[0] {
                        let d2 = (x as f32 - cx).powi(2) + (y as f32 - cy).powi(2) + (z as f32 - cz).powi(2);
                        vol[(z * dims[1] + y) * dims[0] + x] -= 6.0 * (-d2 / (2.0 * 4.2 * 4.2)).exp();
                    }
                }
            }
        }
        let opts = AutoSegOpts {
            profile: AutoSegProfile::Cell,
            quality: AutoSegQuality::Fast,
            sam: SamPolicy::Off,
            membrane_model: None,
            disable_membrain: true, // explicitly test pure-math Hessian sheetness fallback!
            pixel_a_override: Some(10.0),
            ..Default::default()
        };
        let cancel = AtomicBool::new(false);
        let (_labels, _ves, rep) = segment_volume(&vol, dims, [10.0; 3], "phantom.mrc", &opts, &cancel, &|_, _, _| {}).unwrap();
        assert!(
            rep.classes.iter().any(|c| c.morphological_kind == "membrane" && c.detector == "hessian-sheet"),
            "expected hessian-sheet membrane class, got {:?}",
            rep.classes
        );
        assert!(
            rep.classes.iter().any(|c| c.morphological_kind == "particle"),
            "expected detected compact particles, got {:?}",
            rep.classes
        );
    }

    #[test]
    fn ncc_identifies_identical_inverted_and_constant_regions() {
        let dims = [24, 24, 16];
        let n = dims[0] * dims[1] * dims[2];
        let mut a = vec![0.0f32; n];
        for z in 0..dims[2] {
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    let v = (x as f32 * 0.7).sin() + (y as f32 * 0.5).cos() + (z as f32 * 0.9).sin();
                    a[(z * dims[1] + y) * dims[0] + x] = v;
                }
            }
        }
        // Identical halves -> NCC == +1.0
        let (r_same, _) = ncc::compute_local_ncc(&a, &a, dims, [10.0; 3], 40.0).unwrap();
        let mid = (8 * 24 + 12) * 24 + 12;
        assert!((r_same[mid] - 1.0).abs() < 1e-4, "identical halves NCC expected 1.0, got {}", r_same[mid]);

        // Inverted halves -> NCC == -1.0
        let neg: Vec<f32> = a.iter().map(|&x| -x).collect();
        let (r_neg, _) = ncc::compute_local_ncc(&a, &neg, dims, [10.0; 3], 40.0).unwrap();
        assert!((r_neg[mid] + 1.0).abs() < 1e-4, "inverted halves NCC expected -1.0, got {}", r_neg[mid]);

        // Constant field -> NaN (no-data!)
        let zero = vec![5.0f32; n];
        let (r_const, _) = ncc::compute_local_ncc(&zero, &zero, dims, [10.0; 3], 40.0).unwrap();
        assert!(r_const[mid].is_nan(), "constant halves must produce NaN, got {}", r_const[mid]);
    }
}
