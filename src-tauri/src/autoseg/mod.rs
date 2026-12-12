//! Fully automated 3D Cryo-ET morphological segmentation pipeline (`autoseg`).
//!
//! Combines physical-scale 3D detectors + MemBrain-seg (with out-of-domain credibility check
//! and pure-math 3D Hessian sheetness fallback) + bounded zero-click SAM 2.1/3.1 residual
//! discovery & 3D lifting to produce isolated, provenance-tagged `.labels.tif` stacks that
//! drive Uniform-Threshold Raw-Density Color Zone publication figures with ZERO manual painting.

pub mod bridge;
pub mod eval;
pub mod features3d;
pub mod filament_net;
pub mod grid;
pub mod lumen;
pub mod matching;
pub mod ncc;
pub mod objects;
pub mod particles;
pub mod pyramid;
pub mod register;
pub mod rods;
pub mod sam_auto;
pub mod scale_space;
pub mod scale_stack;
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

#[derive(Clone, Debug, PartialEq)]
pub enum FilamentAnchorOpt {
    None,
    Lumen,
    Shell { lo_nm: f32, hi_nm: f32 },
    Mask(PathBuf),
}

impl FilamentAnchorOpt {
    pub fn parse_spec(s: &str) -> Result<Self> {
        let t = s.trim();
        let low = t.to_ascii_lowercase();
        if low.is_empty() || low == "none" || low == "off" {
            return Ok(Self::None);
        }
        if low == "lumen" || low == "tube_lumen" {
            return Ok(Self::Lumen);
        }
        if let Some(rest) = low.strip_prefix("shell:") {
            let clean = rest.trim_end_matches("nm").trim();
            let (a, b) = clean
                .split_once("..")
                .ok_or_else(|| anyhow::anyhow!("--filament-anchor shell syntax: shell:<lo>..<hi>nm (e.g. shell:0..40nm)"))?;
            let lo: f32 = a.trim().parse().context("invalid shell lo_nm")?;
            let hi: f32 = b.trim().parse().context("invalid shell hi_nm")?;
            if !lo.is_finite() || !hi.is_finite() || lo < 0.0 || hi <= lo {
                bail!("--filament-anchor shell requires 0 <= lo < hi");
            }
            return Ok(Self::Shell { lo_nm: lo, hi_nm: hi });
        }
        if let Some(rest) = t.strip_prefix("mask:").or_else(|| t.strip_prefix("MASK:")) {
            let p = PathBuf::from(rest.trim());
            if !p.is_file() {
                bail!("--filament-anchor mask file not found: {}", p.display());
            }
            return Ok(Self::Mask(p));
        }
        bail!("--filament-anchor: unknown `{s}` (use none|lumen|shell:0..40nm|mask:<path>)")
    }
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
    pub filament_bridge: rods::BridgeMode,
    pub filament_pyramid: rods::PyramidMode,
    pub filament_anchor: FilamentAnchorOpt,
    pub pyramid_volumes: scale_stack::PyramidVolumeOpts,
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
            filament_bridge: rods::BridgeMode::Auto,
            filament_pyramid: rods::PyramidMode::Auto,
            filament_anchor: FilamentAnchorOpt::None,
            pyramid_volumes: scale_stack::PyramidVolumeOpts::default(),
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tracks_json: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub membrane_prov_tif: Option<String>,
    pub vesicles_csv: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pyramid: Option<scale_stack::ScaleStackReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dropped_trunks: Option<usize>,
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
        Some(list) => list.iter().any(|s| {
            let lower = s.trim().to_ascii_lowercase();
            let norm = match lower.as_str() {
                "membranes" | "mem" => "membrane",
                "vesicles" | "ves" => "vesicle",
                "microtubules" | "mt" => "microtubule",
                "bundles" | "tube_bundles" => "bundle",
                "filaments" | "thin_filaments" | "thin_filament" | "actin" | "f-actin" => "filament",
                "particles" | "ribosome" | "ribosomes" => "particle",
                other => other,
            };
            norm.eq_ignore_ascii_case(key)
        }),
    }
}

fn check_cancel(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::SeqCst) {
        bail!("已取消");
    }
    Ok(())
}

/// Runs `autoseg` for Desktop UI: automatically discovers & validates sibling multi-scale
/// OctaWedge volumes (`bin4 + bin2 + bin1`) when `input_path` exists on disk, falling back
/// cleanly to single-volume execution with zero API or accuracy regression.
#[allow(clippy::too_many_arguments)]
pub fn segment_in_memory_or_multiscale(
    raw_vol: &[f32],
    dims: [usize; 3],
    apix_a: [f32; 3],
    input_path: &str,
    opts: &AutoSegOpts,
    cancel: &AtomicBool,
    progress: &(dyn Fn(&str, usize, usize) + Sync),
) -> Result<(Labels, Vec<vesicles::Vesicle>, AutoSegReport)> {
    let in_p = Path::new(input_path);
    if in_p.is_file() && (opts.pyramid_volumes.auto_discover || !opts.pyramid_volumes.explicit.is_empty()) {
        let origin_a = crate::formats::mrc::read_mrc_origin(in_p);
        let uncal = (apix_a[0] - 1.0).abs() < 1e-6
            && (apix_a[1] - 1.0).abs() < 1e-6
            && (apix_a[2] - 1.0).abs() < 1e-6
            && opts.pixel_a_override.is_none();
        if let Ok(affine) = grid::VolumeAffine::new(dims, apix_a, origin_a, !uncal) {
            if affine.spacing_calibrated {
                let target_src = std::sync::Arc::new(scale_stack::SlabSource::from_in_memory(
                    in_p.to_path_buf(),
                    dims,
                    std::sync::Arc::new(raw_vol.to_vec()),
                ));
                if let Ok(stack) = register::resolve_and_register(in_p, target_src, affine, &opts.pyramid_volumes) {
                    if stack.has_any_external() {
                        let src_hash = scale_stack::fast_file_fingerprint(in_p).ok();
                        let (lbl, vf, rep, _tr, _pv) =
                            segment_multiscale_stack(&stack, src_hash, input_path, opts, cancel, progress)?;
                        let ves: Vec<vesicles::Vesicle> = vf.into_iter().map(|(v, _)| v).collect();
                        return Ok((lbl, ves, rep));
                    } else {
                        let (lbl, ves, mut rep, _tr) = segment_volume_with_provenance(
                            raw_vol,
                            dims,
                            apix_a,
                            origin_a,
                            scale_stack::fast_file_fingerprint(in_p).ok(),
                            input_path,
                            opts,
                            cancel,
                            progress,
                        )?;
                        rep.pyramid = Some(stack.report());
                        return Ok((lbl, ves, rep));
                    }
                }
            }
        }
    }
    segment_volume(raw_vol, dims, apix_a, input_path, opts, cancel, progress)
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
    let (labels, ves, rep, _tracks_v2) = segment_volume_with_provenance(
        raw_vol,
        dims,
        apix_a,
        [0.0, 0.0, 0.0],
        None,
        input_name,
        opts,
        cancel,
        progress,
    )?;
    Ok((labels, ves, rep))
}

#[allow(clippy::too_many_arguments)]
pub fn segment_volume_with_provenance(
    raw_vol: &[f32],
    dims: [usize; 3],
    apix_a: [f32; 3],
    origin_a: [f32; 3],
    source_sha256: Option<String>,
    input_name: &str,
    opts: &AutoSegOpts,
    cancel: &AtomicBool,
    progress: &(dyn Fn(&str, usize, usize) + Sync),
) -> Result<(Labels, Vec<vesicles::Vesicle>, AutoSegReport, Option<serde_json::Value>)> {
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
            opts.bright_density,
            mb_pass,
            cancel,
            progress,
        )?
    } else {
        skipped.push(SkippedStage { stage: "membrane".into(), reason: "disabled by --classes".into() });
        sheets::SheetResult {
            mask: vec![false; total],
            prov: None,
            coarse_only_voxels: 0,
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

    // Stage 2: Microtubules (hollow), Tube Bundles, and Thin Filaments / Bundles (Pillar 0 + 1)
    let t_rods = Instant::now();
    let want_mt = class_enabled(opts, "microtubule") || class_enabled(opts, "bundle");
    let want_thin = class_enabled(opts, "filament") && opts.profile != AutoSegProfile::Resin;
    let thin_opts = rods::ThinFilamentOpts {
        pyramid_mode: opts.filament_pyramid,
        bridge_mode: opts.filament_bridge,
        filament_class: bridge::FilamentClass::Actin,
        origin_a,
        source_sha256,
    };
    let mut rod_res = if want_mt || want_thin {
        rods::detect_rods_with_opts(
            raw_vol,
            &pos_std,
            dims,
            apix_a,
            !opts.bright_density,
            &sheet_res.mask,
            want_thin,
            &thin_opts,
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
            thin_polylines: Vec::new(),
            thin_is_bundle: true,
            thin_detector: "none".into(),
            thin_graph: None,
        }
    };
    stage_timings_ms.insert("filaments".into(), t_rods.elapsed().as_secs_f64() * 1e3);
    check_cancel(cancel)?;

    // Optional Pillar 2: Universal Three-State Anatomical Anchoring (default None -> zero overfitting!)
    let effective_anchor = if opts.filament_anchor != FilamentAnchorOpt::None {
        opts.filament_anchor.clone()
    } else if let Ok(env_a) = std::env::var("TMV_FILAMENT_ANCHOR") {
        FilamentAnchorOpt::parse_spec(&env_a).unwrap_or(FilamentAnchorOpt::None)
    } else {
        FilamentAnchorOpt::None
    };

    let mut tracks_v2_json: Option<serde_json::Value> = rod_res
        .thin_graph
        .as_ref()
        .and_then(|g| serde_json::to_value(g).ok());

    if effective_anchor != FilamentAnchorOpt::None {
        if let Some(ref graph) = rod_res.thin_graph {
            let t_anch = Instant::now();
            let region_opt = match &effective_anchor {
                FilamentAnchorOpt::None => None,
                FilamentAnchorOpt::Lumen => {
                    if sheet_res.fraction > 0.0 {
                        Some(lumen::geom_tube_lumen_with_vol(
                            &sheet_res.mask,
                            Some(&pos_std),
                            dims,
                            apix_a,
                            origin_a,
                            &lumen::TubeLumenCfg::default(),
                        ))
                    } else {
                        warnings.push("filament-anchor=lumen requested but no membranes were detected".into());
                        None
                    }
                }
                FilamentAnchorOpt::Shell { lo_nm, hi_nm } => {
                    if sheet_res.fraction > 0.0 {
                        Some(lumen::geom_shell(
                            &sheet_res.mask,
                            dims,
                            apix_a,
                            origin_a,
                            *lo_nm,
                            *hi_nm,
                        ))
                    } else {
                        warnings.push("filament-anchor=shell requested but no membranes were detected".into());
                        None
                    }
                }
                FilamentAnchorOpt::Mask(path) => {
                    let (u, mdims) = eval::load_labels_u16(path)?;
                    if mdims != dims {
                        bail!("--filament-anchor mask dims {:?} != volume dims {:?}", mdims, dims);
                    }
                    let bmask: Vec<bool> = u.into_iter().map(|v| v > 0).collect();
                    Some(lumen::geom_region(&bmask, dims, apix_a, origin_a))
                }
            };
            if let Some(region) = region_opt {
                let table = lumen::fil_measure(graph, &region);
                let seed = lumen::fil_select(&table, &lumen::SelectCfg::default());
                let reached = lumen::fil_reach(graph, &table, &seed, &lumen::ReachCfg::default());
                let paint_r = if mean_px < 11.5 { 2.0 } else { 2.5 };
                let mut anchored_mask = bridge::rasterize_filament_graph(
                    graph,
                    Some(&reached.selected_ids),
                    paint_r,
                    bridge::RasterProv::AllVerified,
                );
                for i in 0..total {
                    if sheet_res.mask[i] || rod_res.microtubules_mask[i] {
                        anchored_mask[i] = false;
                    }
                }
                rod_res.thin_filaments_mask = anchored_mask;
                rod_res.thin_filaments_components = reached.selected_ids.len();
                if let Some(serde_json::Value::Object(ref mut obj)) = tracks_v2_json {
                    if let Ok(sel_v) = serde_json::to_value(&reached) {
                        obj.insert("selection".into(), sel_v);
                    }
                    if let Ok(rc_v) = serde_json::to_value(&region.construction) {
                        obj.insert("anchorConstruction".into(), rc_v);
                    }
                }
            }
            stage_timings_ms.insert("filament_anchor".into(), t_anch.elapsed().as_secs_f64() * 1e3);
        }
    }

    // Memory-compact P0 fusion buffer: collapse canonical boolean masks into one compact u8
    // volume immediately (1=MT, 2=Vesicle, 3=Membrane, 4=TubeBundle, 5=ThinFilament) and drop
    // redundant boolean arrays before running particle & optional SAM stages.
    const TAG_MT: u8 = 1;
    const TAG_VES: u8 = 2;
    const TAG_MEM: u8 = 3;
    const TAG_TB: u8 = 4;
    const TAG_THIN: u8 = 5;
    let mut class_tag = vec![0u8; total];
    let has_ves = is_ves.len() == total;
    for i in 0..total {
        class_tag[i] = if rod_res.microtubules_mask[i] {
            TAG_MT
        } else if has_ves && is_ves[i] {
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
    let thin_detector = rod_res.thin_detector;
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
    let id_thin = if has_thin { register(&mut labels, thin_name, "filament", COL_THIN_FIL, &thin_detector) } else { 0 };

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
    add_rep(id_thin, "filament", &thin_detector, COL_THIN_FIL, thin_components);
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
        tracks_json: None,
        membrane_prov_tif: None,
        vesicles_csv: None,
        pyramid: None,
        dropped_trunks: None,
        profile: opts.profile,
        quality: opts.quality,
        dims,
        apix_a,
        mrc_origin_a: origin_a,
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
    Ok((labels, ves_list, report, tracks_v2_json))
}

/// Writes a sparse `u8` 3D membrane provenance volume as a Deflate-compressed multipage TIFF
/// (`CR-7`: ~2–4 MB instead of 512 MB uncompressed on `1024×1024×512`).
fn write_u8_deflate_tiff(path: &Path, data: &[u8], dims: [usize; 3]) -> Result<()> {
    use std::io::BufWriter;
    use tiff::encoder::{colortype::Gray8, compression::DeflateLevel, Compression, TiffEncoder};

    let [nx, ny, nz] = dims;
    let file = std::fs::File::create(path)?;
    let mut enc = TiffEncoder::new(BufWriter::new(file))?
        .with_compression(Compression::Deflate(DeflateLevel::Fast));
    let plane = nx * ny;
    for z in 0..nz {
        let slice = &data[z * plane..(z + 1) * plane];
        enc.write_image::<Gray8>(nx as u32, ny as u32, slice)?;
    }
    Ok(())
}

/// True multi-volume (`bin4 + bin2 + bin1`) cascading `autoseg` execution when at least one
/// coarser OctaWedge companion passed `G1–G6` (`04_final_design.md §2–§3`).
#[allow(clippy::too_many_arguments)]
fn segment_multiscale_stack(
    stack: &scale_stack::ScaleStack,
    source_sha256: Option<String>,
    input_name: &str,
    opts: &AutoSegOpts,
    cancel: &AtomicBool,
    progress: &(dyn Fn(&str, usize, usize) + Sync),
) -> Result<(
    Labels,
    Vec<(vesicles::Vesicle, bool)>,
    AutoSegReport,
    Option<serde_json::Value>,
    Option<Vec<u8>>,
)> {
    let t0 = Instant::now();
    let job_id = grid::SegJobToken::new(None).job_id;
    let mut stage_timings_ms: BTreeMap<String, f64> = BTreeMap::new();
    let dims = stack.target_affine.dims;
    let apix_a = stack.target_affine.spacing_a;
    let origin_a = stack.target_affine.origin_a;
    let mean_px = stack.target_affine.mean_spacing_a();
    let total = dims[0] * dims[1] * dims[2];

    if dims[2] < 4 {
        bail!("自动三维分割需要至少 4 层 Z 切片");
    }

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

    progress("多尺度自动分割：采样目标标准化统计量", 0, 6);
    let t_norm = Instant::now();
    let target_med_sd = stack.target_source.robust_median_mad_sampled()?;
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

    // Stage 1: Multi-Volume Cascading Membranes (`W` 10 Å fusion + hardened CoarseOnly Z-caps + bin1 tile sharpen)
    let t_mem = Instant::now();
    let want_mem = class_enabled(opts, "membrane") || class_enabled(opts, "vesicle");
    let sheet_res = if want_mem {
        sheets::detect_membranes_multiscale(
            stack,
            target_med_sd,
            mb_model.as_deref(),
            resin_mode,
            opts.bright_density,
            mb_pass,
            cancel,
            progress,
        )?
    } else {
        skipped.push(SkippedStage { stage: "membrane".into(), reason: "disabled by --classes".into() });
        sheets::SheetResult {
            mask: vec![false; total],
            prov: None,
            coarse_only_voxels: 0,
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

    // Dual-mode vesicle closure audit (`CR-10`: check closure with & without CoarseOnly Z-caps!)
    let t_ves = Instant::now();
    let (ves_flagged, is_ves) = if class_enabled(opts, "vesicle") && sheet_res.fraction > 0.0 {
        progress("多尺度自动分割：球面囊泡 RANSAC 分离与封口审计", 2, 6);
        let (v_all, is_v) = vesicles::find(&sheet_res.mask, dims, mean_px);
        let v_verified_only = if sheet_res.coarse_only_voxels > 0 && !v_all.is_empty() {
            vesicles::find(&sheet_res.verified_exclusion_mask(), dims, mean_px).0
        } else {
            Vec::new()
        };
        let flagged: Vec<(vesicles::Vesicle, bool)> = v_all
            .into_iter()
            .map(|ve| {
                if sheet_res.coarse_only_voxels == 0 {
                    (ve, false)
                } else {
                    let matched = v_verified_only.iter().any(|vv| {
                        let dx = (ve.center[0] - vv.center[0]) as f64 * (apix_a[0] as f64 * 0.1);
                        let dy = (ve.center[1] - vv.center[1]) as f64 * (apix_a[1] as f64 * 0.1);
                        let dz = (ve.center[2] - vv.center[2]) as f64 * (apix_a[2] as f64 * 0.1);
                        (dx * dx + dy * dy + dz * dz).sqrt() <= (ve.diameter as f64 * 0.35).max(8.0)
                    });
                    (ve, !matched)
                }
            })
            .collect();
        (flagged, is_v)
    } else {
        (Vec::new(), Vec::new())
    };
    stage_timings_ms.insert("vesicles".into(), t_ves.elapsed().as_secs_f64() * 1e3);
    check_cancel(cancel)?;

    // Stage 2: Multi-Volume Filaments (strictly uses `verified_exclusion_mask` excluding `CoarseOnly`!)
    let t_rods = Instant::now();
    let want_mt = class_enabled(opts, "microtubule") || class_enabled(opts, "bundle");
    let want_thin = class_enabled(opts, "filament") && opts.profile != AutoSegProfile::Resin;
    let thin_opts = rods::ThinFilamentOpts {
        pyramid_mode: opts.filament_pyramid,
        bridge_mode: opts.filament_bridge,
        filament_class: bridge::FilamentClass::Actin,
        origin_a,
        source_sha256,
    };
    let (mut rod_res, dropped_trunks, coarse_demoted) = if want_mt || want_thin {
        let excl_ver = sheet_res.verified_exclusion_mask();
        rods::detect_rods_multiscale(
            stack,
            target_med_sd,
            opts.bright_density,
            &excl_ver,
            want_mt,
            want_thin,
            &thin_opts,
            progress,
        )?
    } else {
        (
            rods::RodResult {
                microtubules_mask: vec![false; total],
                microtubules_count: 0,
                microtubules_lengths_nm: vec![],
                lumen_checked: false,
                tube_bundles_mask: vec![false; total],
                tube_bundles_count: 0,
                thin_filaments_mask: vec![false; total],
                thin_filaments_components: 0,
                thin_polylines: Vec::new(),
                thin_is_bundle: false,
                thin_detector: "none".into(),
                thin_graph: None,
            },
            0,
            false,
        )
    };
    if coarse_demoted {
        warnings.push(
            "External coarse (bin4) filament trunks failed 16-decoy level replication check; demoted L0 to synthetic box_bin".into(),
        );
    }
    stage_timings_ms.insert("filaments".into(), t_rods.elapsed().as_secs_f64() * 1e3);
    check_cancel(cancel)?;

    let effective_anchor = if opts.filament_anchor != FilamentAnchorOpt::None {
        opts.filament_anchor.clone()
    } else if let Ok(env_a) = std::env::var("TMV_FILAMENT_ANCHOR") {
        FilamentAnchorOpt::parse_spec(&env_a).unwrap_or(FilamentAnchorOpt::None)
    } else {
        FilamentAnchorOpt::None
    };

    let mut tracks_v2_json: Option<serde_json::Value> = rod_res
        .thin_graph
        .as_ref()
        .and_then(|g| serde_json::to_value(g).ok());

    if effective_anchor != FilamentAnchorOpt::None {
        if let Some(ref graph) = rod_res.thin_graph {
            let t_anch = Instant::now();
            let region_opt = match &effective_anchor {
                FilamentAnchorOpt::None => None,
                FilamentAnchorOpt::Lumen => {
                    if sheet_res.fraction > 0.0 {
                        Some(lumen::geom_tube_lumen_with_vol(
                            &sheet_res.mask,
                            None,
                            dims,
                            apix_a,
                            origin_a,
                            &lumen::TubeLumenCfg::default(),
                        ))
                    } else {
                        warnings.push("filament-anchor=lumen requested but no membranes were detected".into());
                        None
                    }
                }
                FilamentAnchorOpt::Shell { lo_nm, hi_nm } => {
                    if sheet_res.fraction > 0.0 {
                        Some(lumen::geom_shell(&sheet_res.mask, dims, apix_a, origin_a, *lo_nm, *hi_nm))
                    } else {
                        warnings.push("filament-anchor=shell requested but no membranes were detected".into());
                        None
                    }
                }
                FilamentAnchorOpt::Mask(path) => {
                    let (u, mdims) = eval::load_labels_u16(path)?;
                    if mdims != dims {
                        bail!("--filament-anchor mask dims {:?} != volume dims {:?}", mdims, dims);
                    }
                    let b: Vec<bool> = u.into_iter().map(|v| v != 0).collect();
                    Some(lumen::geom_region(&b, dims, apix_a, origin_a))
                }
            };
            if let Some(region) = region_opt {
                let table = lumen::fil_measure(graph, &region);
                let seed = lumen::fil_select(&table, &lumen::SelectCfg::default());
                let reached = lumen::fil_reach(graph, &table, &seed, &lumen::ReachCfg::default());
                let mut anchored_mask = bridge::rasterize_filament_graph(
                    graph,
                    Some(&reached.selected_ids),
                    if mean_px < 11.5 { 2.0 } else { 2.5 },
                    bridge::RasterProv::AllVerified,
                );
                for i in 0..anchored_mask.len() {
                    if sheet_res.mask[i] || rod_res.microtubules_mask[i] {
                        anchored_mask[i] = false;
                    }
                }
                rod_res.thin_filaments_mask = anchored_mask;
                rod_res.thin_filaments_components = reached.selected_ids.len();
                if let Some(serde_json::Value::Object(ref mut obj)) = tracks_v2_json {
                    if let Ok(sel_v) = serde_json::to_value(&reached) {
                        obj.insert("selection".into(), sel_v);
                    }
                    if let Ok(rc_v) = serde_json::to_value(&region.construction) {
                        obj.insert("anchorConstruction".into(), rc_v);
                    }
                }
            }
            stage_timings_ms.insert("filament_anchor".into(), t_anch.elapsed().as_secs_f64() * 1e3);
        }
    }

    // Memory-compact tag collapse (identical priority to single-file path)
    const TAG_MT: u8 = 1;
    const TAG_VES: u8 = 2;
    const TAG_MEM: u8 = 3;
    const TAG_TB: u8 = 4;
    const TAG_THIN: u8 = 5;
    let mut class_tag = vec![0u8; total];
    let has_ves = is_ves.len() == total;
    for i in 0..total {
        class_tag[i] = if rod_res.microtubules_mask[i] {
            TAG_MT
        } else if has_ves && is_ves[i] {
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
    let sheet_prov = sheet_res.prov;
    let mt_count = rod_res.microtubules_count;
    let tb_count = rod_res.tube_bundles_count;
    let thin_components = rod_res.thin_filaments_components;
    let thin_is_bundle = rod_res.thin_is_bundle;
    let thin_detector = rod_res.thin_detector;
    let lumen_checked = rod_res.lumen_checked;
    drop(is_ves);
    drop(rod_res.microtubules_mask);
    drop(rod_res.tube_bundles_mask);
    drop(rod_res.thin_filaments_mask);

    // Stage 3: Particles (only read volume if explicitly enabled)
    let t_part = Instant::now();
    let want_particles = class_enabled(opts, "particle") && opts.profile != AutoSegProfile::Resin;
    let part_res = if want_particles {
        let canon_excl: Vec<bool> = class_tag.iter().map(|&t| t != 0).collect();
        let (pm, p_apix) = scale_space::work_grid_dims(dims, apix_a, 10.0, 64_000_000);
        let mut p_vol = stack.target_source.resample_box_streamed(pm)?;
        let sign = if opts.bright_density { 1.0f32 } else { -1.0f32 };
        let (t_med, t_sd) = target_med_sd;
        p_vol.par_iter_mut().for_each(|x| {
            *x = if x.is_finite() { sign * (*x - t_med) / t_sd.max(1e-6) } else { 0.0 };
        });
        let p_mem = if pm == dims {
            sheet_res.mask.clone()
        } else {
            let p_aff = grid::VolumeAffine::new(pm, p_apix, origin_a, true)?;
            let mut m = vec![false; pm[0] * pm[1] * pm[2]];
            for z in 0..pm[2] {
                let sz = (z * dims[2] / pm[2]).min(dims[2] - 1);
                for y in 0..pm[1] {
                    let sy = (y * dims[1] / pm[1]).min(dims[1] - 1);
                    for x in 0..pm[0] {
                        let sx = (x * dims[0] / pm[0]).min(dims[0] - 1);
                        m[(z * pm[1] + y) * pm[0] + x] = sheet_res.mask[(sz * dims[1] + sy) * dims[0] + sx];
                    }
                }
            }
            let _ = p_aff;
            m
        };
        let p_ex = if pm == dims {
            canon_excl
        } else {
            let mut m = vec![false; pm[0] * pm[1] * pm[2]];
            for z in 0..pm[2] {
                let sz = (z * dims[2] / pm[2]).min(dims[2] - 1);
                for y in 0..pm[1] {
                    let sy = (y * dims[1] / pm[1]).min(dims[1] - 1);
                    for x in 0..pm[0] {
                        let sx = (x * dims[0] / pm[0]).min(dims[0] - 1);
                        m[(z * pm[1] + y) * pm[0] + x] = canon_excl[(sz * dims[1] + sy) * dims[0] + sx];
                    }
                }
            }
            m
        };
        let mut pr = particles::detect_particles(&p_vol, pm, p_apix, &p_mem, &p_ex, progress);
        if pm != dims {
            // Map coarse particle class_map back to native dims
            let mut full_cm = vec![0u16; total];
            full_cm.par_chunks_mut(dims[0] * dims[1]).enumerate().for_each(|(z, plane)| {
                let cz = (z * pm[2] / dims[2]).min(pm[2] - 1);
                for y in 0..dims[1] {
                    let cy = (y * pm[1] / dims[1]).min(pm[1] - 1);
                    let row = y * dims[0];
                    for x in 0..dims[0] {
                        let cx = (x * pm[0] / dims[0]).min(pm[0] - 1);
                        plane[row + x] = pr.class_map[(cz * pm[1] + cy) * pm[0] + cx];
                    }
                }
            });
            pr.class_map = full_cm;
        }
        pr
    } else {
        particles::ParticleResult {
            class_map: vec![0u16; total],
            groups: vec![],
            particles: vec![],
        }
    };
    drop(sheet_res.mask);
    stage_timings_ms.insert("particles".into(), t_part.elapsed().as_secs_f64() * 1e3);
    check_cancel(cancel)?;

    // Stage 4: Unified Priority Label Fusion
    let t_fuse = Instant::now();
    progress("多尺度自动分割：融合生成语义标签", 5, 6);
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
    let has_ves = !ves_flagged.is_empty() && class_enabled(opts, "vesicle");
    let has_mem = sheet_fraction > 0.0 && class_enabled(opts, "membrane");
    let has_tb = tb_count > 0 && class_enabled(opts, "bundle");
    let has_thin = thin_components > 0 && want_thin;

    let id_mt = if has_mt { register(&mut labels, "微管", "microtubule", COL_MICROTUBULE, "filaments") } else { 0 };
    let id_ves = if has_ves { register(&mut labels, "囊泡", "vesicle", COL_VESICLE, "ransac-vesicle") } else { 0 };
    let id_mem = if has_mem { register(&mut labels, "膜", "membrane", COL_MEMBRANE, &sheet_detector) } else { 0 };
    let id_tb = if has_tb { register(&mut labels, "管状束", "bundle", COL_TUBE_BUNDLE, "filaments-bundle") } else { 0 };
    let thin_name = if thin_is_bundle { "丝束" } else { "细丝" };
    let id_thin = if has_thin { register(&mut labels, thin_name, "filament", COL_THIN_FIL, &thin_detector) } else { 0 };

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
        if lid == 0 { return; }
        let vox = *vox_counts.get(&lid).unwrap_or(&0);
        if vox == 0 { return; }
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
    add_rep(id_ves, "vesicle", "ransac-vesicle", COL_VESICLE, ves_flagged.len());
    add_rep(id_mem, "membrane", &sheet_detector, COL_MEMBRANE, sheet_components);
    add_rep(id_tb, "bundle", "filaments-bundle", COL_TUBE_BUNDLE, tb_count);
    add_rep(id_thin, "filament", &thin_detector, COL_THIN_FIL, thin_components);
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
        tracks_json: None,
        membrane_prov_tif: None,
        vesicles_csv: None,
        pyramid: Some(stack.report()),
        dropped_trunks: Some(dropped_trunks),
        profile: opts.profile,
        quality: opts.quality,
        dims,
        apix_a,
        mrc_origin_a: origin_a,
        job_id,
        quality_state: quality_state.into(),
        classes: class_reports,
        unassigned_fraction,
        vesicles_count: ves_flagged.len(),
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
    Ok((labels, ves_flagged, report, tracks_v2_json, sheet_prov))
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
    let guarded_out = crate::artifacts::guard_output(
        None,
        out_labels_path,
        Some(Path::new(input_path)),
        allow_overwrite_source_labels,
    )?;
    let out_labels_path = guarded_out.as_path();
    let t_load = Instant::now();
    let in_p = Path::new(input_path);
    let (target_src, affine) = scale_stack::SlabSource::open(in_p, opts.pixel_a_override, false)
        .with_context(|| format!("failed to open tomogram `{input_path}`"))?;
    if !affine.spacing_calibrated {
        bail!("体数据缺少物理像素尺寸 (Å/px)，请通过 --pixel <Å> 指定");
    }
    let target_src = std::sync::Arc::new(target_src);

    // Resolve & validate true multi-volume OctaWedge pyramid companions (`G1–G6`)
    let t_reg = Instant::now();
    let stack = register::resolve_and_register(in_p, target_src.clone(), affine, &opts.pyramid_volumes)?;
    let reg_ms = t_reg.elapsed().as_secs_f64() * 1e3;
    let src_hash = scale_stack::fast_file_fingerprint(in_p).ok();

    let (mut labels, ves_flagged, mut report, tracks_v2_json, sheet_prov) = if stack.has_any_external() {
        let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
        let (lbl, vf, mut rep, tr, pv) =
            segment_multiscale_stack(&stack, src_hash, input_path, opts, cancel, progress)?;
        rep.stage_timings_ms.insert("load".into(), load_ms);
        rep.stage_timings_ms.insert("register".into(), reg_ms);
        (lbl, vf, rep, tr, pv)
    } else {
        // Exact single-file zero-drift fallback (`CR-5`): runs untouched existing pipeline!
        let dims = affine.dims;
        let v = target_src.read_box_xyz([0, 0, 0], dims)?;
        let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
        let (lbl, ves_list, mut rep, tr) = segment_volume_with_provenance(
            &v,
            dims,
            affine.spacing_a,
            affine.origin_a,
            src_hash,
            input_path,
            opts,
            cancel,
            progress,
        )?;
        rep.mrc_origin_a = affine.origin_a;
        rep.pyramid = Some(stack.report());
        rep.stage_timings_ms.insert("load".into(), load_ms);
        rep.stage_timings_ms.insert("register".into(), reg_ms);
        let vf = ves_list.into_iter().map(|ve| (ve, false)).collect();
        (lbl, vf, rep, tr, None)
    };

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

    if let Some(prov) = sheet_prov {
        let prov_path = PathBuf::from(format!("{stem}.membrane_prov.tif"));
        write_u8_deflate_tiff(&prov_path, &prov, affine.dims)?;
        report.membrane_prov_tif = Some(prov_path.to_string_lossy().into_owned());
    }

    if let Some(v2) = tracks_v2_json {
        let tr_path = format!("{stem}.tracks.json");
        std::fs::write(&tr_path, serde_json::to_vec_pretty(&v2)?)?;
        report.tracks_json = Some(tr_path);
    }

    if !ves_flagged.is_empty() {
        let csv_path = format!("{stem}.vesicles.csv");
        let mut csv = String::from("id,x_px,y_px,z_px,diameter_nm,voxels,closed_by_coarse_only\n");
        for (i, (ve, co)) in ves_flagged.iter().enumerate() {
            csv += &format!(
                "{},{:.1},{:.1},{:.1},{:.2},{},{}\n",
                i + 1, ve.center[0], ve.center[1], ve.center[2], ve.diameter, ve.voxels,
                if *co { "true" } else { "false" }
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
