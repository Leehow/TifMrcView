//! Multi-scale volume pyramid discovery, coarsest-qualified raw evidence selection
//! (`pick_evidence_level`), explicit `ctf_3d` / first-CTF-zero bandlimiting, and
//! global byte-reservation `MemBudget` (`04_final_design.md` §3.1, §4.1).

use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use super::geom::{compute_fft_box, LevelGeom};
use super::roi_stream::MrcStreamHeader;
use crate::sta::input::{verify_alignment_3d_cc, CcVerifyReport, VolumeDomain};
use crate::sta::project::{LookSource, Source};
use crate::tomo::dataset::{Dataset, Tomogram};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MultiscaleMode {
    #[default]
    Auto,
    Off,
    Require,
}

impl MultiscaleMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "off" | "single" | "false" => Ok(Self::Off),
            "require" | "multi" | "on" | "true" => Ok(Self::Require),
            other => bail!("--multiscale: unknown `{other}` (use auto|off|require)"),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CtfFlippedMode {
    #[default]
    Auto,
    True,
    False,
}

impl CtfFlippedMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "true" | "yes" | "on" | "1" => Ok(Self::True),
            "false" | "no" | "off" | "0" => Ok(Self::False),
            other => bail!("--ctf-flipped: unknown `{other}` (use auto|true|false)"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SupplementMode {
    Off,
    Roi,
    RangeNm(f64, f64),
}

impl Default for SupplementMode {
    fn default() -> Self {
        Self::Off
    }
}

impl SupplementMode {
    pub fn parse(s: &str) -> Result<Self> {
        let t = s.trim().to_ascii_lowercase();
        if t == "off" || t == "none" {
            return Ok(Self::Off);
        }
        if t == "roi" || t == "auto" {
            return Ok(Self::Roi);
        }
        if let Some((a, b)) = t.split_once(':') {
            let lo: f64 = a.parse().with_context(|| format!("--supplement `{s}`"))?;
            let hi: f64 = b.parse().with_context(|| format!("--supplement `{s}`"))?;
            if lo < 4.0 || hi > 15.0 || lo >= hi {
                bail!("--supplement `{s}`: expected 4 <= lo < hi <= 15 nm");
            }
            return Ok(Self::RangeNm(lo, hi));
        }
        bail!("--supplement: unknown `{s}` (use off|roi|lo:hi, e.g. 6:14)")
    }
}

/// Unified pipeline-wide byte-reservation budget covering Stage 1, Tier-0 masks,
/// `RoiStream` slabs, and `RoiKernel` workspace (`C-B5`, `B-B2`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MemBudget {
    pub host_limit_bytes: usize,
    pub vram_limit_bytes: usize,
    pub reserved_host_bytes: usize,
    pub peak_host_bytes: usize,
}

impl MemBudget {
    pub fn new(host_limit_gb: f64, vram_limit_gb: f64) -> Self {
        let host_limit_bytes = ((host_limit_gb.clamp(0.5, 64.0)) * (1024.0 * 1024.0 * 1024.0)) as usize;
        let vram_limit_bytes = ((vram_limit_gb.clamp(0.5, 48.0)) * (1024.0 * 1024.0 * 1024.0)) as usize;
        Self {
            host_limit_bytes,
            vram_limit_bytes,
            reserved_host_bytes: 0,
            peak_host_bytes: 0,
        }
    }

    pub fn remaining_host(&self) -> usize {
        self.host_limit_bytes.saturating_sub(self.reserved_host_bytes)
    }

    pub fn try_reserve_host(&mut self, bytes: usize, label: &str) -> Result<()> {
        let next = self.reserved_host_bytes.saturating_add(bytes);
        if next > self.host_limit_bytes {
            bail!(
                "E_MEM_BUDGET: reserving {:.1} MiB for `{label}` exceeds host budget {:.1} MiB (currently {:.1} MiB)",
                bytes as f64 / (1024.0 * 1024.0),
                self.host_limit_bytes as f64 / (1024.0 * 1024.0),
                self.reserved_host_bytes as f64 / (1024.0 * 1024.0),
            );
        }
        self.reserved_host_bytes = next;
        self.peak_host_bytes = self.peak_host_bytes.max(next);
        Ok(())
    }

    pub fn release_host(&mut self, bytes: usize) {
        self.reserved_host_bytes = self.reserved_host_bytes.saturating_sub(bytes);
    }

    /// Computes safe Z-slab slice thickness from remaining host budget (never hardcoding 64 slices!).
    pub fn max_slab_slices(&self, nx: usize, ny: usize, bytes_per_vox: usize, min_slices: usize) -> usize {
        let plane_bytes = nx.saturating_mul(ny).saturating_mul(bytes_per_vox).max(1);
        // Reserve at most 45% of remaining host budget for a single active slab so FFT workspaces stay safe.
        let avail = (self.remaining_host() as f64 * 0.45) as usize;
        (avail / plane_bytes).max(min_slices)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum DegradeKind {
    FullPyramid,
    MidPyramid,
    SameBinDualDomain,
    RawSelfPyramid,
    ProposalOnlyNoRaw,
    LegacySingleScale,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LevelCandidate {
    pub path: String,
    pub bin: usize,
    pub domain: VolumeDomain,
    pub geom: LevelGeom,
    pub phase_flipped: bool,
    pub ctf_3d: bool,
    pub look_to_parent: Option<LookSource>,
}

/// Complete, immutable multi-scale picking plan for one tomogram source.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PickPyramid {
    pub source_idx: usize,
    pub input_path: String,
    pub degrade: DegradeKind,
    /// Volume used for Stage 1 coarse high-recall proposal (OctaWedge/IcoSym/Raw).
    pub proposal: LevelCandidate,
    /// Target working voxel spacing for Stage 1 proposal (`clamp(D/20, a_ow, 12 Å)`).
    pub proposal_work_apix_a: f64,
    /// Coarsest qualified Raw evidence volume (None iff `ProposalOnlyNoRaw`).
    pub evidence: Option<LevelCandidate>,
    /// True iff raw tilt series or raw 3D volume permits downstream Gold-Standard STA.
    pub sta_eligible: bool,
    pub tilts_deg: [f64; 2],
    pub tilt_axis_deg: f64,
    pub has_tilt_metadata: bool,
    /// Frequency band definitions (Å): `band_lo_a >= band_sel_a > band_hi_a`.
    pub band_lo_a: f64,
    pub band_sel_a: f64,
    pub band_hi_a: f64,
    pub band_limited_by_ctf: bool,
    pub ctf_first_zero_a: Option<f64>,
    pub n_eff: usize,
    pub apix_eff_a: f64,
    pub search_r_nm: f64,
    pub bio_roi_path: Option<String>,
    pub even_odd_halves: Option<[String; 2]>,
    pub cc_verify: Option<CcVerifyReport>,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct PlanConfig {
    pub mode: MultiscaleMode,
    pub target_diam_nm: f64,
    pub band_lo_a: f64,
    pub band_sel_a: f64,
    pub band_hi_a: f64,
    pub ctf_flipped: CtfFlippedMode,
    pub proposal_override: Option<String>,
    pub fine_raw_override: Option<String>,
    pub bio_roi_path: Option<String>,
    pub deblend: bool,
    pub supplement: SupplementMode,
    pub host_ram_gb: f64,
    pub vram_gb: f64,
}

impl Default for PlanConfig {
    fn default() -> Self {
        Self {
            mode: MultiscaleMode::Auto,
            target_diam_nm: 28.0,
            // `0.0` = auto physical low-frequency cutoff `max(120 Å, 1.5 * D_Å)` so the full
            // particle mass envelope is preserved while removing DC / ice thickness ramps!
            band_lo_a: 0.0,
            band_sel_a: 30.0,
            band_hi_a: 14.0,
            ctf_flipped: CtfFlippedMode::Auto,
            proposal_override: None,
            fine_raw_override: None,
            bio_roi_path: None,
            deblend: true,
            supplement: SupplementMode::Off,
            host_ram_gb: 3.5,
            vram_gb: 5.5,
        }
    }
}

/// Relativistic electron wavelength in Å for accelerating voltage `kv` (kV).
pub fn electron_wavelength_a(kv: f64) -> f64 {
    let v = kv.clamp(80.0, 400.0) * 1000.0;
    12.2639 / (v + 0.97845e-6 * v * v).sqrt()
}

/// Conservative first CTF zero spatial wavelength (Å) at defocus `defocus_um` (µm) and voltage `kv` (kV):
/// `d_zero = 1.1 * sqrt(λ * Δf)` (returns ~26–31 Å at 300 kV, 3–4 µm).
pub fn first_ctf_zero_a(defocus_um: f64, kv: f64) -> f64 {
    let lam = electron_wavelength_a(kv);
    let df_a = defocus_um.abs().max(0.5) * 10_000.0;
    1.1 * (lam * df_a).sqrt()
}

fn domain_of_tomogram(t: &Tomogram) -> VolumeDomain {
    match t.kind.to_ascii_lowercase().as_str() {
        "full" => VolumeDomain::Raw,
        "wedge" => VolumeDomain::Restored,
        "denoised" => VolumeDomain::Denoised,
        "deconvolved" => VolumeDomain::Deconvolved,
        _ => VolumeDomain::Unknown,
    }
}

fn infer_domain_from_filename(path: &str) -> VolumeDomain {
    let name = Path::new(path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if name.contains("wedge") || name.contains("octawedge") || name.contains("isonet") {
        VolumeDomain::Restored
    } else if name.contains("icosym") || name.contains("denoise") || name.contains("n2n") || name.contains("nad") {
        VolumeDomain::Denoised
    } else if name.contains("deconv") || name.contains("wiener") {
        VolumeDomain::Deconvolved
    } else {
        VolumeDomain::Raw
    }
}

fn load_level_candidate(
    path: &str,
    bin_hint: Option<usize>,
    domain: VolumeDomain,
    fallback_pixel_a: Option<f64>,
    phase_flipped: bool,
    ctf_3d: bool,
    look_to_parent: Option<LookSource>,
) -> Result<LevelCandidate> {
    let hdr = MrcStreamHeader::open(path)?;
    let mut apix_a = hdr.apix_a;
    if apix_a.iter().any(|&a| !a.is_finite() || a <= 0.0 || (a - 1.0).abs() < 1e-6) {
        if let Some(fb) = fallback_pixel_a.filter(|&p| p > 0.0) {
            apix_a = [fb, fb, fb];
        }
    }
    if apix_a.iter().any(|&a| !a.is_finite() || a <= 0.0) {
        bail!("E_PIXEL_MISSING: `{path}` has invalid voxel size {:?}", apix_a);
    }
    let bin = bin_hint.unwrap_or(1).max(1);
    let geom = LevelGeom::from_apix_a(hdr.dims, apix_a, hdr.origin_a, bin)?;
    Ok(LevelCandidate {
        path: path.to_string(),
        bin,
        domain,
        geom,
        phase_flipped,
        ctf_3d,
        look_to_parent,
    })
}

/// Selects the **coarsest** Raw sibling satisfying `apix <= d_hi / 2.5` (`B-B1`).
/// If none meets `d_hi / 2.5`, falls back to the finest Raw sibling available.
pub fn pick_evidence_level<'a>(
    raw_siblings: &'a [LevelCandidate],
    target_d_hi_a: f64,
) -> Option<&'a LevelCandidate> {
    if raw_siblings.is_empty() {
        return None;
    }
    let req_apix = target_d_hi_a / 2.5;
    let mut qualified: Vec<&LevelCandidate> = raw_siblings
        .iter()
        .filter(|c| c.geom.mean_apix_a() <= req_apix + 1e-6)
        .collect();
    if !qualified.is_empty() {
        // Choose COARSEST qualified (largest apix_a) to avoid unnecessary 50 GB bin1 reads
        qualified.sort_by(|a, b| b.geom.mean_apix_a().total_cmp(&a.geom.mean_apix_a()));
        return qualified.first().copied();
    }
    // Otherwise choose FINEST available raw sibling
    raw_siblings
        .iter()
        .min_by(|a, b| a.geom.mean_apix_a().total_cmp(&b.geom.mean_apix_a()))
}

fn pick_proposal_level<'a>(
    candidates: &'a [LevelCandidate],
    target_diam_nm: f64,
    evidence_apix_a: Option<f64>,
) -> Option<&'a LevelCandidate> {
    if candidates.is_empty() {
        return None;
    }
    let target_a = (target_diam_nm * 10.0 / 20.0).clamp(4.0, 12.0);
    // Prefer Restored (OctaWedge) > Denoised (IcoSym) > Deconvolved > Raw, and closest to target_a
    // while not finer than evidence_apix_a if possible.
    let domain_rank = |d: VolumeDomain| -> u8 {
        match d {
            VolumeDomain::Restored => 0,
            VolumeDomain::Denoised => 1,
            VolumeDomain::Deconvolved => 2,
            VolumeDomain::Raw => 3,
            VolumeDomain::Unknown => 4,
        }
    };
    candidates.iter().min_by(|a, b| {
        let ra = domain_rank(a.domain);
        let rb = domain_rank(b.domain);
        ra.cmp(&rb).then_with(|| {
            let ea = evidence_apix_a.unwrap_or(0.0);
            let pen_a = if a.geom.mean_apix_a() + 1e-3 < ea { 100.0 } else { 0.0 };
            let pen_b = if b.geom.mean_apix_a() + 1e-3 < ea { 100.0 } else { 0.0 };
            let da = (a.geom.mean_apix_a() - target_a).abs() + pen_a;
            let db = (b.geom.mean_apix_a() - target_a).abs() + pen_b;
            da.total_cmp(&db)
        })
    })
}

/// Resolves a multi-scale `PickPyramid` for one source from `.tomo.json`, CLI overrides,
/// and cross-file 3D CC alignment verification.
pub fn resolve_pyramid(
    source_idx: usize,
    src: &Source,
    dataset: Option<&Dataset>,
    cfg: &PlanConfig,
) -> Result<PickPyramid> {
    let mut warnings = Vec::new();
    let tilts_deg = src.tilts;
    let mut tilt_axis_deg = 0.0f64;
    let mut has_tilt_metadata = false;
    let mut kv = 300.0f64;
    let mut max_defocus_um = 4.0f64;
    let mut even_odd_halves: Option<[String; 2]> = None;

    let mut raw_siblings: Vec<LevelCandidate> = Vec::new();
    let mut enhanced_siblings: Vec<LevelCandidate> = Vec::new();

    if let Some(d) = dataset {
        has_tilt_metadata = !d.angles.is_empty();
        if let Some(a) = &d.alignment {
            tilt_axis_deg = a.axis;
        }
        if d.optics.kv > 0.0 {
            kv = d.optics.kv;
        }
        if let Some(ctf) = &d.ctf {
            let max_df = ctf
                .tilts
                .iter()
                .map(|t| (0.5 * (t.df1 + t.df2)).abs() * 1e-4)
                .fold(0.0f64, f64::max);
            if max_df > 0.2 {
                max_defocus_um = max_df;
            }
        }
        let base_px = d.optics.pixel_a;
        for t in &d.tomograms {
            if !Path::new(&t.path).exists() {
                continue;
            }
            let dom = domain_of_tomogram(t);
            let px_fb = base_px.map(|p| p * t.bin.max(1) as f64);
            // `tomo/auto.rs:637`: 3D-CTF WBP sets phase_flipped=true and method contains "wbp"
            // or explicit ctf_3d flag; be conservative unless method indicates 3D-CTF WBP!
            let is_ctf3d = t.phase_flipped && t.method.to_ascii_lowercase().contains("wbp") && d.ctf.is_some();
            if let Ok(cand) = load_level_candidate(
                &t.path,
                Some(t.bin),
                dom,
                px_fb,
                t.phase_flipped,
                is_ctf3d,
                t.look.clone(),
            ) {
                if dom == VolumeDomain::Raw {
                    if let Some(h) = &t.halves {
                        if Path::new(&h[0]).exists() && Path::new(&h[1]).exists() {
                            even_odd_halves = Some(h.clone());
                        }
                    }
                    raw_siblings.push(cand);
                } else {
                    enhanced_siblings.push(cand);
                }
            }
            // Also expose companion `t.look` if present on disk
            if let Some(look) = &t.look {
                if Path::new(&look.path).exists() {
                    let dom_l = infer_domain_from_filename(&look.path);
                    let px_l = px_fb.map(|p| p * look.scale);
                    if let Ok(cand) = load_level_candidate(
                        &look.path,
                        Some(((t.bin.max(1) as f64) * look.scale).round().max(1.0) as usize),
                        if dom_l == VolumeDomain::Raw { VolumeDomain::Denoised } else { dom_l },
                        px_l,
                        false,
                        false,
                        Some(look.clone()),
                    ) {
                        enhanced_siblings.push(cand);
                    }
                }
            }
        }
    }

    // Apply explicit CLI overrides (reusing `.tomo.json` metadata if already registered!)
    if let Some(fine_p) = &cfg.fine_raw_override {
        if !raw_siblings.iter().any(|c| &c.path == fine_p) {
            let cand = load_level_candidate(fine_p, Some(1), VolumeDomain::Raw, None, false, false, None)?;
            raw_siblings.insert(0, cand);
        }
    }
    if let Some(prop_p) = &cfg.proposal_override {
        if !enhanced_siblings.iter().any(|c| &c.path == prop_p) && !raw_siblings.iter().any(|c| &c.path == prop_p) {
            let dom = infer_domain_from_filename(prop_p);
            let cand = load_level_candidate(prop_p, Some(2), dom, None, false, false, None)?;
            enhanced_siblings.insert(0, cand);
        }
    }

    // Bare single MRC fallback when dataset is absent or had no matching entries
    if raw_siblings.is_empty() && enhanced_siblings.is_empty() {
        let dom = infer_domain_from_filename(&src.path);
        let cand = load_level_candidate(&src.path, Some(1), dom, None, false, false, src.look.clone())?;
        if dom == VolumeDomain::Raw {
            raw_siblings.push(cand);
        } else {
            enhanced_siblings.push(cand);
        }
        if let Some(look) = &src.look {
            if Path::new(&look.path).exists() {
                if let Ok(lc) = load_level_candidate(
                    &look.path,
                    Some((look.scale.round().max(1.0)) as usize),
                    VolumeDomain::Denoised,
                    None,
                    false,
                    false,
                    Some(look.clone()),
                ) {
                    enhanced_siblings.push(lc);
                }
            }
        }
    }

    // Pick coarsest qualified Raw evidence level for `band_hi_a` (or finest if small-target supplement requested)
    let effective_target_hi = match cfg.supplement {
        SupplementMode::RangeNm(lo, _) => cfg.band_hi_a.min((lo * 10.0) / 8.0 * 2.5),
        _ => cfg.band_hi_a,
    };
    let evidence_opt = if let Some(fine_p) = &cfg.fine_raw_override {
        raw_siblings.iter().find(|c| &c.path == fine_p).cloned()
    } else {
        pick_evidence_level(&raw_siblings, effective_target_hi).cloned()
    };

    // Pick proposal level
    let mut all_prop: Vec<LevelCandidate> = enhanced_siblings.clone();
    if all_prop.is_empty() {
        all_prop.extend(raw_siblings.clone());
    }
    let proposal = if let Some(prop_p) = &cfg.proposal_override {
        enhanced_siblings
            .iter()
            .chain(raw_siblings.iter())
            .find(|c| &c.path == prop_p)
            .cloned()
            .context("proposal override disappeared")?
    } else {
        pick_proposal_level(
            &all_prop,
            cfg.target_diam_nm,
            evidence_opt.as_ref().map(|e| e.geom.mean_apix_a()),
        )
        .cloned()
        .context("E_PYRAMID_EMPTY: no readable tomogram volume found")?
    };

    // Determine degradation kind
    let degrade = match (&evidence_opt, dataset.is_some(), cfg.mode) {
        (None, _, MultiscaleMode::Require) => {
            bail!("E_NO_RAW_EVIDENCE: --multiscale require needs a verified Raw companion volume, but only enhanced `{}` is available", proposal.path);
        }
        (None, _, _) => {
            warnings.push("W_NO_RAW_VERIFY: no raw companion found; running ProposalOnlyNoRaw (blocked from STA)".into());
            DegradeKind::ProposalOnlyNoRaw
        }
        (Some(_), false, MultiscaleMode::Off) => DegradeKind::LegacySingleScale,
        (Some(ev), _, _) if proposal.path == ev.path => DegradeKind::RawSelfPyramid,
        (Some(ev), _, _) => {
            let ratio = proposal.geom.mean_apix_a() / ev.geom.mean_apix_a();
            if (ratio - 1.0).abs() < 0.15 {
                DegradeKind::SameBinDualDomain
            } else if ev.bin <= 1 || ev.geom.mean_apix_a() <= 4.2 {
                DegradeKind::FullPyramid
            } else {
                DegradeKind::MidPyramid
            }
        }
    };

    // Cross-file 3D CC alignment guard whenever proposal and evidence are distinct files
    let mut proposal_aligned = proposal.clone();
    let mut cc_verify = None;
    if let Some(ev) = &evidence_opt {
        if proposal.path != ev.path {
            let scale = proposal.geom.mean_apix_a() / ev.geom.mean_apix_a();
            let look = proposal
                .look_to_parent
                .clone()
                .or_else(|| {
                    ev.look_to_parent.as_ref().and_then(|l| {
                        if (l.scale - scale).abs() < 0.05 {
                            Some(LookSource {
                                path: proposal.path.clone(),
                                scale: l.scale,
                                offset: l.offset,
                            })
                        } else {
                            None
                        }
                    })
                })
                .unwrap_or(LookSource {
                    path: proposal.path.clone(),
                    scale,
                    offset: [0.5 * (scale - 1.0); 3],
                });
            proposal_aligned.geom = LevelGeom::from_look_aligned_to_raw(proposal.geom.dims, &ev.geom, &look)?;
            let cc = verify_alignment_3d_cc(&ev.path, &proposal.path, &look)?;
            let shift_ok = cc.shift_coarse.iter().all(|&s| s.abs() <= 1);
            if cc.checked && (!shift_ok || cc.peak_z < 5.0) {
                bail!(
                    "E_PYRAMID_ALIGN_MISMATCH: `{}` vs `{}` failed 3D CC guard (shift={:?}, peak_z={:.2}, peak_r={:.3})",
                    proposal.path,
                    ev.path,
                    cc.shift_coarse,
                    cc.peak_z,
                    cc.peak_r
                );
            }
            cc_verify = Some(cc);
        }
    }

    // Band limits & explicit CTF-3D guard (`C-B4`, `B-B5`)
    let mut band_hi_a = cfg.band_hi_a;
    let mut band_limited_by_ctf = false;
    let mut ctf_first_zero = None;
    let ev_apix_a = evidence_opt
        .as_ref()
        .map(|e| e.geom.mean_apix_a())
        .unwrap_or_else(|| proposal_aligned.geom.mean_apix_a());
    band_hi_a = band_hi_a.max(2.5 * ev_apix_a);

    if let Some(ev) = &evidence_opt {
        let flipped = match cfg.ctf_flipped {
            CtfFlippedMode::True => true,
            CtfFlippedMode::False => false,
            CtfFlippedMode::Auto => ev.ctf_3d || ev.phase_flipped,
        };
        if !flipped {
            let z0 = first_ctf_zero_a(max_defocus_um, kv);
            ctf_first_zero = Some(z0);
            if z0 > band_hi_a {
                band_hi_a = z0;
                band_limited_by_ctf = true;
                warnings.push(format!(
                    "W_BAND_LIMITED_BY_CTF: raw evidence `{}` is not flagged as 3D-CTF phase-flipped; clamping d_hi to {:.1} Å (override with --ctf-flipped true if pre-flipped)",
                    ev.path, band_hi_a
                ));
            }
        }
    }

    let band_sel_a = cfg.band_sel_a.max(band_hi_a);
    let auto_band_lo = (1.5 * cfg.target_diam_nm * 10.0).max(120.0);
    let band_lo_a = (if cfg.band_lo_a > 0.0 { cfg.band_lo_a } else { auto_band_lo }).max(band_sel_a + 10.0);
    let prop_apix = proposal_aligned.geom.mean_apix_a();
    let proposal_work_apix_a = (cfg.target_diam_nm * 10.0 / 20.0).clamp(prop_apix, prop_apix.max(12.0));
    let (n_eff, apix_eff_a, search_r_nm) = compute_fft_box(cfg.target_diam_nm, ev_apix_a, band_hi_a);

    Ok(PickPyramid {
        source_idx,
        input_path: src.path.clone(),
        degrade,
        proposal: proposal_aligned,
        proposal_work_apix_a,
        evidence: evidence_opt.clone(),
        sta_eligible: evidence_opt.is_some() || src.series.is_some(),
        tilts_deg,
        tilt_axis_deg,
        has_tilt_metadata,
        band_lo_a,
        band_sel_a,
        band_hi_a,
        band_limited_by_ctf,
        ctf_first_zero_a: ctf_first_zero,
        n_eff,
        apix_eff_a,
        search_r_nm,
        bio_roi_path: cfg.bio_roi_path.clone(),
        even_odd_halves,
        cc_verify,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_cand(path: &str, bin: usize, apix_a: f64, dom: VolumeDomain) -> LevelCandidate {
        LevelCandidate {
            path: path.into(),
            bin,
            domain: dom,
            geom: LevelGeom::from_apix_a([128, 128, 64], [apix_a; 3], [0.0; 3], bin).unwrap(),
            phase_flipped: true,
            ctf_3d: true,
            look_to_parent: None,
        }
    }

    #[test]
    fn pick_evidence_level_selects_coarsest_qualified_raw_sibling() {
        // EMPIAR-10045: bin1=2.17 Å, bin2=4.34 Å, bin4=8.68 Å; for d_hi=14 Å (req <= 5.6 Å),
        // bin2_raw (4.34 Å) ALREADY qualifies -> avoids reading 50 GB bin1!
        let raws_10045 = vec![
            mk_cand("b1.mrc", 1, 2.17, VolumeDomain::Raw),
            mk_cand("b2.mrc", 2, 4.34, VolumeDomain::Raw),
            mk_cand("b4.mrc", 4, 8.68, VolumeDomain::Raw),
        ];
        assert_eq!(pick_evidence_level(&raws_10045, 14.0).unwrap().path, "b2.mrc");

        // EMPIAR-10988: bin1=3.37 Å, bin2=6.74 Å; for d_hi=14 Å (req <= 5.6 Å),
        // bin2 (6.74 > 5.6) does NOT qualify -> automatically routes to bin1_raw!
        let raws_10988 = vec![
            mk_cand("b1.mrc", 1, 3.37, VolumeDomain::Raw),
            mk_cand("b2.mrc", 2, 6.74, VolumeDomain::Raw),
        ];
        assert_eq!(pick_evidence_level(&raws_10988, 14.0).unwrap().path, "b1.mrc");
    }

    #[test]
    fn mem_budget_computes_dynamic_slab_depth_and_blocks_overflow() {
        let mut b = MemBudget::new(1.0, 4.0);
        // 4096×4096 f32 plane = 64 MiB; 45% of 1 GiB = 460 MiB -> 7 slices (NOT hardcoded 64 = 4 GiB!)
        let sz = b.max_slab_slices(4096, 4096, 4, 1);
        assert!(sz <= 8 && sz >= 4, "got slab depth {sz}");
        b.try_reserve_host(512 << 20, "stage1").unwrap();
        assert!(b.try_reserve_host(700 << 20, "overflow").is_err());
        b.release_host(512 << 20);
        assert_eq!(b.reserved_host_bytes, 0);
    }
}
