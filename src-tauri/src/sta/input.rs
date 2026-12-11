//! Provenance resolution, coordinate verification, and compile-time Raw-Only
//! STA firewall for particle picking (`tmv sta --marks`).
//!
//! Separates three physical roles:
//! 1. `RawVolRef` — verified raw 3D reconstruction for exclusion masking and
//!    subtomogram cutting (constructor strictly private to this module).
//! 2. `PickVolRef` — detection volume (raw, denoised, or missing-wedge restored)
//!    with affine mapping (`LookSource`: `raw = scale * pick + offset`) to the
//!    reference frame.
//! 3. `RawSeriesRef` — original tilt-series dataset for gold-standard STA.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

use super::auto;
use super::options::{PickOn, PickingOptions, WedgeMode};
use super::project::{pixel_of, LookSource, Source};
use crate::spa::fourier::{ft3, ift3};
use crate::tomo::dataset::{Dataset, Tomogram};
use crate::tomo::{output, pipeline};

/// Verified raw 3D tomogram path. Only constructible inside `sta::input` so
/// enhanced (`denoised`/`wedge`/`deconvolved`) volumes cannot silently enter
/// raw-only subtomogram cutting or masking paths.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawVolRef {
    path: String,
}

impl RawVolRef {
    fn new(path: String) -> Self {
        Self { path }
    }

    pub fn path(&self) -> &str {
        &self.path
    }
}

/// Verified raw tilt-series dataset (`*.tomo.json`) for gold-standard STA.
#[derive(Clone, Debug, PartialEq)]
pub struct RawSeriesRef {
    series_json: String,
    tilts: [f64; 2],
}

impl RawSeriesRef {
    fn new(series_json: String, tilts: [f64; 2]) -> Self {
        Self { series_json, tilts }
    }

    pub fn series_json(&self) -> &str {
        &self.series_json
    }

    pub fn tilts(&self) -> [f64; 2] {
        self.tilts
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VolumeDomain {
    #[default]
    Raw,
    Denoised,
    Restored,
    Deconvolved,
    Unknown,
}

impl VolumeDomain {
    pub fn from_kind(kind: &str) -> Self {
        match kind.trim().to_ascii_lowercase().as_str() {
            "full" | "even" | "odd" | "raw" => Self::Raw,
            "denoised" => Self::Denoised,
            "wedge" | "dewedged" | "restored" => Self::Restored,
            "deconvolved" => Self::Deconvolved,
            _ => Self::Unknown,
        }
    }

    pub fn is_raw(self) -> bool {
        self == Self::Raw
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::Denoised => "denoised",
            Self::Restored => "restored",
            Self::Deconvolved => "deconvolved",
            Self::Unknown => "unknown",
        }
    }
}

/// The volume searched during picking and how its unbinned voxels map to the
/// reference coordinate frame (`raw = scale * pick + offset`).
#[derive(Clone, Debug, PartialEq)]
pub struct PickVolRef {
    pub at: LookSource,
    pub domain: VolumeDomain,
    pub wedge: WedgeMode,
    /// Effective pixel size of `at.path` (Å), after `.tomo.json` fallback when
    /// an external denoiser writes header pixel size `0` or `1.0`.
    pub pixel_a: f64,
}

/// Compile-time / state-machine STA evidence gate.
#[derive(Clone, Debug)]
pub enum StaEvidence {
    /// Verified raw 3D reconstruction (and optional raw tilt series).
    FullRaw {
        raw: RawVolRef,
        series: Option<RawSeriesRef>,
    },
    /// Raw tilt series exists, but no raw 3D volume is on disk. Initial
    /// reference must NOT be cut from an enhanced `pick` volume (prevents
    /// cross-half reference bias), and STA must not fall back to tomogram-only.
    SeriesOnly {
        series: RawSeriesRef,
        dims: [usize; 3],
        voxel_a: f64,
    },
    /// Neither raw 3D reconstruction nor raw tilt series is available:
    /// coordinates/review may be exported (`--pick-only`), STA averaging is refused.
    PickOnly,
}

impl StaEvidence {
    pub fn raw(&self) -> Option<&RawVolRef> {
        match self {
            Self::FullRaw { raw, .. } => Some(raw),
            _ => None,
        }
    }

    pub fn series(&self) -> Option<&RawSeriesRef> {
        match self {
            Self::FullRaw { series, .. } => series.as_ref(),
            Self::SeriesOnly { series, .. } => Some(series),
            Self::PickOnly => None,
        }
    }

    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::FullRaw { .. } => "full_raw",
            Self::SeriesOnly { .. } => "series_only",
            Self::PickOnly => "pick_only",
        }
    }
}

/// Result of 8× coarse 3D normalized cross-correlation alignment check.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CcVerifyReport {
    pub checked: bool,
    pub coarse_bin_raw: usize,
    pub coarse_bin_pick: usize,
    pub shift_coarse: [isize; 3],
    pub peak_r: f64,
    pub peak_z: f64,
}

/// Fully resolved picking & STA provenance for one tomogram source.
#[derive(Clone, Debug)]
pub struct ResolvedInput {
    pub source_idx: usize,
    pub pick: PickVolRef,
    pub evidence: StaEvidence,
    /// Reference frame voxel size (Å) and dimensions (equals raw when `FullRaw`,
    /// otherwise the pick volume's own grid).
    pub ref_pixel_a: f64,
    pub ref_dims: [usize; 3],
    pub tilts: [f64; 2],
    pub warnings: Vec<String>,
    pub cc_check: Option<CcVerifyReport>,
}

impl ResolvedInput {
    /// Produces a `Source` whose `path` is strictly the verified raw volume when
    /// `FullRaw` (so `on_grids`/`cut_places` read raw), preserving `series` and `look`.
    pub fn sta_source(&self, base: &Source) -> Source {
        let path = match &self.evidence {
            StaEvidence::FullRaw { raw, .. } => raw.path().to_string(),
            _ => base.path.clone(),
        };
        let series = self.evidence.series().map(|s| s.series_json().to_string()).or_else(|| base.series.clone());
        Source { path, tilts: self.tilts, look: base.look.clone(), series }
    }

    /// Any extra file path (besides `s.path` and `s.look`) that marks may reference
    /// and its `LookSource` mapping into the reference frame.
    pub fn pick_alias(&self) -> Option<(&str, &LookSource)> {
        Some((self.pick.at.path.as_str(), &self.pick.at))
    }
}

fn same_file(a: &str, b: &str) -> bool {
    a == b || std::fs::canonicalize(a).ok().zip(std::fs::canonicalize(b).ok()).is_some_and(|(x, y)| x == y)
}

fn volume_dims_px(path: &str) -> Result<([usize; 3], f64, Option<f64>)> {
    let img = pipeline::open(path).with_context(|| format!("cannot open tomogram {path}"))?;
    let info = img.info();
    let dims = [info.width, info.height, info.size_z];
    let px = output::pixel_a(&img);
    let known = output::pixel_override(&info.path).or_else(|| output::pixel_known(&img));
    Ok((dims, px, known))
}

fn resolve_effective_pixel(
    path: &str,
    dataset: Option<&Dataset>,
    entry: Option<&Tomogram>,
    fallback_px: Option<f64>,
    warnings: &mut Vec<String>,
) -> Result<([usize; 3], f64)> {
    let (dims, px, known) = volume_dims_px(path)?;
    if let Some(k) = known {
        return Ok((dims, k));
    }
    if let (Some(d), Some(t)) = (dataset, entry) {
        if let Some(stack_px) = d.optics.pixel_a.filter(|v| v.is_finite() && *v > 0.0) {
            let inherited = stack_px * t.bin.max(1) as f64;
            warnings.push(format!("W_PIXEL_INHERITED: {path} header pixel ({px:.3} Å) looks unset; inherited {inherited:.3} Å from dataset bin {}", t.bin));
            return Ok((dims, inherited));
        }
    }
    if let Some(fb) = fallback_px.filter(|v| v.is_finite() && *v > 0.0 && (*v - 1.0).abs() > 1e-4) {
        warnings.push(format!("W_PIXEL_INHERITED: {path} header pixel ({px:.3} Å) looks unset; inherited {fb:.3} Å from paired raw volume"));
        return Ok((dims, fb));
    }
    Ok((dims, px))
}

fn is_look_target(t: &Tomogram, d: &Dataset) -> bool {
    let p = Path::new(&t.path);
    let name = p.file_name();
    looks_derived_name(p)
        || p.parent().and_then(Path::file_name).is_some_and(|n| n == crate::project_dirs::CLEAN)
        || d.tomograms.iter().any(|o| o.look.as_ref().is_some_and(|l| Path::new(&l.path).file_name() == name))
}

fn check_dataset_conflicts(d: &Dataset, dir: &Path) -> Result<()> {
    for a in &d.tomograms {
        let Some(look) = &a.look else { continue };
        let look_name = Path::new(&look.path).file_name();
        for b in &d.tomograms {
            if Path::new(&b.path).file_name() == look_name {
                if let Some(b_raw) = &b.raw {
                    let a_path = auto::beside(dir, &a.path).unwrap_or_else(|| a.path.clone());
                    let c_path = resolve_rel_path(dir, b_raw);
                    if !same_file(&a_path, &c_path) {
                        bail!(
                            "E_PROVENANCE_CONFLICT: dataset links {}.look -> {}, but {}.raw points to {} (!= {})",
                            a.path, look.path, b.path, c_path, a_path
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

fn resolve_rel_path(base_dir: &Path, recorded: &str) -> String {
    let p = Path::new(recorded);
    if p.is_absolute() && p.is_file() {
        return recorded.to_string();
    }
    let joined = base_dir.join(p);
    if joined.is_file() {
        return joined.to_string_lossy().into_owned();
    }
    auto::beside(base_dir, recorded).unwrap_or_else(|| joined.to_string_lossy().into_owned())
}

fn read_coarse_cube(path: &str, bin: usize, offset_vox: [f64; 3], out_dims: [usize; 3]) -> Result<Vec<f32>> {
    let img = pipeline::open(path)?;
    let info = img.info();
    let w = (info.width / bin).max(1);
    let h = (info.height / bin).max(1);
    let nz = (info.size_z / bin).max(1);
    let mut full = vec![0f32; w * h * nz];
    for bz in 0..nz {
        super::project::read_binned_plane(&img, w, h, bin, bz, &mut full[bz * w * h..(bz + 1) * w * h])?;
    }
    // Crop/shift into common `out_dims` grid.
    let ox = (offset_vox[0] / bin as f64).round() as isize;
    let oy = (offset_vox[1] / bin as f64).round() as isize;
    let oz = (offset_vox[2] / bin as f64).round() as isize;
    let [nx, ny, dz] = out_dims;
    let mut out = vec![0f32; nx * ny * dz];
    for z in 0..dz {
        let sz = z as isize + oz;
        if sz < 0 || sz >= nz as isize {
            continue;
        }
        for y in 0..ny {
            let sy = y as isize + oy;
            if sy < 0 || sy >= h as isize {
                continue;
            }
            for x in 0..nx {
                let sx = x as isize + ox;
                if sx >= 0 && sx < w as isize {
                    out[(z * ny + y) * nx + x] = full[((sz as usize) * h + sy as usize) * w + sx as usize];
                }
            }
        }
    }
    Ok(out)
}

/// Fast 8× (or ~64³) coarse 3D normalized cross-correlation check between a
/// candidate raw tomogram and a picking volume to detect Y-flips, rotx, or
/// mismatched crops before binding Tier 0 masks.
pub fn verify_alignment_3d_cc(raw_path: &str, pick_path: &str, look: &LookSource) -> Result<CcVerifyReport> {
    if same_file(raw_path, pick_path) && (look.scale - 1.0).abs() < 1e-6 && look.offset.iter().all(|v| v.abs() < 1e-6) {
        return Ok(CcVerifyReport { checked: false, coarse_bin_raw: 1, coarse_bin_pick: 1, shift_coarse: [0; 3], peak_r: 1.0, peak_z: f64::INFINITY });
    }
    let (raw_dims, _, _) = volume_dims_px(raw_path)?;
    let (pick_dims, _, _) = volume_dims_px(pick_path)?;
    let scale = look.scale.max(1e-6);
    // Choose coarse bins so raw_bin / pick_bin matches `scale` and side <= 64.
    let pick_max = *pick_dims.iter().max().unwrap_or(&64);
    let pick_bin = (pick_max.div_ceil(64)).max(1);
    let raw_bin = ((pick_bin as f64 * scale).round() as usize).max(1);
    let r_shape = [raw_dims[0] / raw_bin, raw_dims[1] / raw_bin, raw_dims[2] / raw_bin];
    let p_shape = [pick_dims[0] / pick_bin, pick_dims[1] / pick_bin, pick_dims[2] / pick_bin];
    let common = [r_shape[0].min(p_shape[0]), r_shape[1].min(p_shape[1]), r_shape[2].min(p_shape[2])];
    if common.iter().any(|&d| d < 4) {
        bail!("E_GRID_MISMATCH: coarse overlap {:?} too small between raw {} and pick {}", common, raw_path, pick_path);
    }

    let a = read_coarse_cube(raw_path, raw_bin, look.offset, common)?;
    let b = read_coarse_cube(pick_path, pick_bin, [0.0; 3], common)?;

    let n = (*common.iter().max().unwrap()).next_power_of_two().clamp(16, 64);
    let pad_norm = |src: &[f32]| -> (Vec<f32>, f64) {
        let len = src.len() as f64;
        let mean = src.iter().map(|&x| x as f64).sum::<f64>() / len.max(1.0);
        let var = src.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>();
        let norm = var.sqrt();
        let mut cube = vec![0f32; n * n * n];
        if norm > 1e-12 {
            let [cx, cy, cz] = common;
            for z in 0..cz.min(n) {
                for y in 0..cy.min(n) {
                    for x in 0..cx.min(n) {
                        cube[(z * n + y) * n + x] = ((src[(z * cy + y) * cx + x] as f64 - mean) / norm) as f32;
                    }
                }
            }
        }
        (cube, norm)
    };
    let (pa, na) = pad_norm(&a);
    let (pb, nb) = pad_norm(&b);
    if na <= 1e-12 || nb <= 1e-12 {
        bail!("E_GRID_MISMATCH: flat/empty volume while verifying alignment between {} and {}", raw_path, pick_path);
    }
    let (ar, ai) = ft3(n, &pa);
    let (br, bi) = ft3(n, &pb);
    let mut cr = vec![0f32; ar.len()];
    let mut ci = vec![0f32; ar.len()];
    for i in 0..ar.len() {
        cr[i] = ar[i] * br[i] + ai[i] * bi[i];
        ci[i] = ai[i] * br[i] - ar[i] * bi[i];
    }
    let cc = ift3(n, &cr, &ci);
    let mut best_idx = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    let mut sum = 0.0f64;
    let mut sq = 0.0f64;
    for (i, &val) in cc.iter().enumerate() {
        let v = val as f64;
        sum += v;
        sq += v * v;
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    let m = cc.len() as f64;
    let mean = sum / m;
    let sd = (sq / m - mean * mean).max(1e-24).sqrt();
    let peak_z = (best_val - mean) / sd;
    // `spa::fourier::ft3` / `ift3` apply `(-1)^(kx+ky+kz)` centering, so zero shift
    // of `ift3(A * conj(B))` lies at `(n/2, n/2, n/2)`.
    let half = (n / 2) as isize;
    let shift = [
        (best_idx % n) as isize - half,
        ((best_idx / n) % n) as isize - half,
        (best_idx / (n * n)) as isize - half,
    ];
    let report = CcVerifyReport {
        checked: true,
        coarse_bin_raw: raw_bin,
        coarse_bin_pick: pick_bin,
        shift_coarse: shift,
        peak_r: best_val,
        peak_z,
    };
    if shift.iter().any(|&s| s.abs() > 1) || peak_z < 5.0 || best_val < 0.15 {
        bail!(
            "E_GRID_MISMATCH: raw {} and pick {} failed 3D alignment check (shift={:?}, peak_r={:.3}, peak_z={:.1})",
            raw_path, pick_path, shift, best_val, peak_z
        );
    }
    Ok(report)
}

fn infer_look_for_pair(pick_path: &str, raw_path: &str, pick_t: Option<&Tomogram>, raw_t: Option<&Tomogram>) -> Result<LookSource> {
    let (p_dims, _, _) = volume_dims_px(pick_path)?;
    let (r_dims, _, _) = volume_dims_px(raw_path)?;
    if p_dims == r_dims {
        return Ok(LookSource { path: pick_path.to_string(), scale: 1.0, offset: [0.0; 3] });
    }
    if let (Some(pt), Some(rt)) = (pick_t, raw_t) {
        let max_bin = pt.bin.max(rt.bin).max(1);
        let ok = (0..3).all(|k| {
            let dp = p_dims[k] * pt.bin.max(1);
            let dr = r_dims[k] * rt.bin.max(1);
            dp.abs_diff(dr) < max_bin
        });
        if !ok {
            bail!(
                "E_GRID_MISMATCH: pick {} ({:?}, bin {}) and raw {} ({:?}, bin {}) do not cover the same physical grid",
                pick_path, p_dims, pt.bin, raw_path, r_dims, rt.bin
            );
        }
        let raw_grid = crate::tomo::auto::Grid {
            bin: rt.bin.max(1),
            n: r_dims,
            z_offset: rt.z_offset.unwrap_or(0.0),
        };
        let pick_grid = crate::tomo::auto::Grid {
            bin: pt.bin.max(1),
            n: p_dims,
            z_offset: pt.z_offset.unwrap_or(0.0),
        };
        let (scale, offset) = crate::tomo::auto::look_map(raw_grid, pick_grid);
        return Ok(LookSource { path: pick_path.to_string(), scale, offset });
    }
    // Check clean integer ratio even without Tomogram records (e.g. --raw-dir).
    let rx = r_dims[0] as f64 / p_dims[0].max(1) as f64;
    let scale = rx.round().max(1.0);
    let ok = (0..3).all(|k| {
        let expect = (p_dims[k] as f64 * scale).round() as usize;
        expect.abs_diff(r_dims[k]) < scale as usize
    });
    if !ok {
        bail!(
            "E_GRID_MISMATCH: pick {} ({:?}) and raw {} ({:?}) dimensions are incompatible without an explicit affine transform",
            pick_path, p_dims, raw_path, r_dims
        );
    }
    let half = (scale - 1.0) / 2.0;
    Ok(LookSource { path: pick_path.to_string(), scale, offset: [half; 3] })
}

fn collect_mrc_candidates(dir: &Path) -> Vec<PathBuf> {
    let mut files = vec![];
    let Ok(rd) = std::fs::read_dir(dir) else { return files };
    let mut dirs_to_scan = vec![dir.to_path_buf()];
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            dirs_to_scan.push(p);
        }
    }
    dirs_to_scan.sort();
    for d in dirs_to_scan {
        let Ok(sub) = std::fs::read_dir(&d) else { continue };
        for e in sub.flatten() {
            let p = e.path();
            if !p.is_file() {
                continue;
            }
            let ext = p.extension().and_then(|s| s.to_str()).map(|s| s.to_ascii_lowercase());
            if matches!(ext.as_deref(), Some("mrc" | "rec" | "map")) {
                files.push(p);
            }
        }
    }
    files.sort();
    files
}

fn looks_derived_name(path: &Path) -> bool {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
    for tok in stem.split('_') {
        if matches!(tok, "even" | "odd" | "half1" | "half2" | "n2n" | "deconv" | "icosym" | "octawedge" | "wedge" | "denoised" | "dewedged" | "trust") {
            return true;
        }
    }
    false
}

fn common_prefix_len(a: &str, b: &str) -> usize {
    a.bytes().zip(b.bytes()).take_while(|(x, y)| x.eq_ignore_ascii_case(y)).count()
}

/// Matches a picking volume to its raw sibling inside `--raw-dir`, verifying
/// geometric compatibility and 8× 3D cross-correlation alignment.
fn find_raw_in_dir(pick_path: &str, raw_dir: &Path, pick_dataset: Option<&Dataset>) -> Result<(String, LookSource, CcVerifyReport)> {
    let all = collect_mrc_candidates(raw_dir);
    if all.is_empty() {
        bail!("--raw-dir {}: no MRC tomograms found", raw_dir.display());
    }
    let pick_stem = Path::new(pick_path).file_stem().and_then(|s| s.to_str()).unwrap_or("");
    let stack_stem = pick_dataset
        .and_then(|d| Path::new(&d.stack).file_stem().and_then(|s| s.to_str()))
        .unwrap_or("");
    let pick_p = Path::new(pick_path);
    let pick_parent_name = pick_p.parent().and_then(Path::file_name).and_then(|s| s.to_str()).unwrap_or("");

    // Score candidates by dataset stack stem / prefix / folder match, excluding derived/half files.
    let mut ranked: Vec<(usize, usize, PathBuf)> = all
        .into_iter()
        .filter(|p| !same_file(&p.to_string_lossy(), pick_path) && !looks_derived_name(p))
        .filter_map(|p| {
            let stem = p.file_stem().and_then(|s| s.to_str())?;
            let exact_name = usize::from(p.file_name() == pick_p.file_name());
            let stack_hit = usize::from(!stack_stem.is_empty() && stem.starts_with(stack_stem));
            let parent_hit = usize::from(!pick_parent_name.is_empty() && p.parent().and_then(Path::file_name).and_then(|s| s.to_str()) == Some(pick_parent_name));
            let pref = common_prefix_len(pick_stem, stem);
            let tier = exact_name * 4 + stack_hit * 3 + parent_hit * 2;
            (tier > 0 || pref >= 5).then_some((tier, pref, p))
        })
        .collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)).then_with(|| a.2.cmp(&b.2)));

    let mut last_err = None;
    for (_, _, cand) in ranked.into_iter().take(6) {
        let cand_s = cand.to_string_lossy().into_owned();
        let look = match infer_look_for_pair(pick_path, &cand_s, None, None) {
            Ok(l) => l,
            Err(e) => {
                last_err = Some(e);
                continue;
            }
        };
        match verify_alignment_3d_cc(&cand_s, pick_path, &look) {
            Ok(cc) => return Ok((cand_s, look, cc)),
            Err(e) => last_err = Some(e),
        }
    }
    match last_err {
        Some(e) => Err(e).with_context(|| format!("--raw-dir {}: no aligned raw companion found for {pick_path}", raw_dir.display())),
        None => bail!("--raw-dir {}: no matching raw tomogram found for {pick_path}", raw_dir.display()),
    }
}

/// Resolves picking/STA provenance for every source, enforcing single-vs-multi
/// CLI guards, `.tomo.json` conflict checks, 8× 3D CC verification, and legacy
/// backward compatibility.
pub fn resolve_all(inputs: &[String], sources: &[Source], opts: &PickingOptions) -> Result<Vec<ResolvedInput>> {
    if opts.raw_path.is_some() && sources.len() > 1 {
        bail!("E_RAW_SINGLE_ONLY: --raw <file> can only be used with a single tomogram; use --raw-dir <dir> or .tomo.json provenance for multi-tomogram runs");
    }
    if opts.pick_path.is_some() && sources.len() > 1 {
        bail!("E_PICK_SINGLE_ONLY: --pick-on <path> can only be used with a single tomogram; use --pick-on look or pass picking volumes with --raw-dir");
    }
    let mut out = Vec::with_capacity(sources.len());
    for (i, s) in sources.iter().enumerate() {
        let orig_input = inputs.get(i).map(String::as_str).unwrap_or(s.path.as_str());
        out.push(resolve_one(i, orig_input, s, opts)?);
    }
    Ok(out)
}

fn find_dataset_entry<'a>(d: &'a Dataset, path: &str) -> Option<&'a Tomogram> {
    let name = Path::new(path).file_name()?;
    d.tomograms.iter().find(|t| Path::new(&t.path).file_name() == Some(name))
}

fn dataset_dir_of(path: &str) -> PathBuf {
    Path::new(path).parent().unwrap_or(Path::new(".")).to_path_buf()
}

fn resolve_one(idx: usize, orig_input: &str, s: &Source, opts: &PickingOptions) -> Result<ResolvedInput> {
    let mut warnings = Vec::new();
    let d_opt = auto::dataset_of(&s.path).or_else(|| auto::dataset_of(orig_input));
    let d_dir = dataset_dir_of(&s.path);
    if let Some(d) = d_opt.as_ref() {
        check_dataset_conflicts(d, &d_dir)?;
    }

    let make_series = |extra_raw: Option<&str>| -> Option<RawSeriesRef> {
        let ser = s.series.clone().or_else(|| {
            extra_raw.and_then(|r| auto::resolve_tomogram(r, &|_| {}).series)
        });
        ser.map(|path| RawSeriesRef::new(path, s.tilts))
    };

    // Case 1: Explicit `--raw <file>` (single source only).
    if let Some(raw_file) = &opts.raw_path {
        let pick_path = opts.pick_path.as_deref().unwrap_or(&s.path);
        let look = infer_look_for_pair(pick_path, raw_file, d_opt.as_ref().and_then(|d| find_dataset_entry(d, pick_path)), d_opt.as_ref().and_then(|d| find_dataset_entry(d, raw_file)))?;
        let cc = verify_alignment_3d_cc(raw_file, pick_path, &look)?;
        let (raw_dims, raw_px) = resolve_effective_pixel(raw_file, d_opt.as_ref(), d_opt.as_ref().and_then(|d| find_dataset_entry(d, raw_file)), None, &mut warnings)?;
        let (_, pick_px) = resolve_effective_pixel(pick_path, d_opt.as_ref(), d_opt.as_ref().and_then(|d| find_dataset_entry(d, pick_path)), Some(raw_px * look.scale), &mut warnings)?;
        let domain = if same_file(raw_file, pick_path) {
            VolumeDomain::Raw
        } else {
            d_opt
                .as_ref()
                .and_then(|d| find_dataset_entry(d, pick_path))
                .map(|t| VolumeDomain::from_kind(&t.kind))
                .filter(|dom| !dom.is_raw())
                .unwrap_or(VolumeDomain::Unknown)
        };
        return Ok(ResolvedInput {
            source_idx: idx,
            pick: PickVolRef { at: look, domain, wedge: opts.wedge, pixel_a: pick_px },
            evidence: StaEvidence::FullRaw { raw: RawVolRef::new(raw_file.clone()), series: make_series(Some(raw_file)) },
            ref_pixel_a: raw_px,
            ref_dims: raw_dims,
            tilts: s.tilts,
            warnings,
            cc_check: Some(cc),
        });
    }

    // Case 2: Explicit `--raw-dir <dir>` (multi-source raw pairing).
    if let Some(raw_dir) = &opts.raw_dir {
        let pick_path = opts.pick_path.as_deref().unwrap_or(&s.path);
        let (raw_file, look, cc) = find_raw_in_dir(pick_path, Path::new(raw_dir), d_opt.as_ref())?;
        let raw_d = auto::dataset_of(&raw_file);
        let (raw_dims, raw_px) = resolve_effective_pixel(&raw_file, raw_d.as_ref().or(d_opt.as_ref()), raw_d.as_ref().and_then(|d| find_dataset_entry(d, &raw_file)), None, &mut warnings)?;
        let (_, pick_px) = resolve_effective_pixel(pick_path, d_opt.as_ref(), d_opt.as_ref().and_then(|d| find_dataset_entry(d, pick_path)), Some(raw_px * look.scale), &mut warnings)?;
        let domain = d_opt
            .as_ref()
            .and_then(|d| find_dataset_entry(d, pick_path))
            .map(|t| VolumeDomain::from_kind(&t.kind))
            .filter(|dom| !dom.is_raw())
            .unwrap_or(VolumeDomain::Unknown);
        return Ok(ResolvedInput {
            source_idx: idx,
            pick: PickVolRef { at: look, domain, wedge: opts.wedge, pixel_a: pick_px },
            evidence: StaEvidence::FullRaw { raw: RawVolRef::new(raw_file.clone()), series: make_series(Some(&raw_file)) },
            ref_pixel_a: raw_px,
            ref_dims: raw_dims,
            tilts: s.tilts,
            warnings,
            cc_check: Some(cc),
        });
    }

    // Case 3: Explicit `--pick-on <path>` (single source, `s.path` is the raw tomogram).
    if let Some(pick_path) = &opts.pick_path {
        let raw_file = &s.path;
        let look = infer_look_for_pair(pick_path, raw_file, d_opt.as_ref().and_then(|d| find_dataset_entry(d, pick_path)), d_opt.as_ref().and_then(|d| find_dataset_entry(d, raw_file)))?;
        let cc = verify_alignment_3d_cc(raw_file, pick_path, &look)?;
        let (raw_dims, raw_px) = resolve_effective_pixel(raw_file, d_opt.as_ref(), d_opt.as_ref().and_then(|d| find_dataset_entry(d, raw_file)), None, &mut warnings)?;
        let (_, pick_px) = resolve_effective_pixel(pick_path, d_opt.as_ref(), d_opt.as_ref().and_then(|d| find_dataset_entry(d, pick_path)), Some(raw_px * look.scale), &mut warnings)?;
        let domain = if same_file(raw_file, pick_path) {
            VolumeDomain::Raw
        } else {
            d_opt
                .as_ref()
                .and_then(|d| find_dataset_entry(d, pick_path))
                .map(|t| VolumeDomain::from_kind(&t.kind))
                .filter(|dom| !dom.is_raw())
                .unwrap_or(VolumeDomain::Unknown)
        };
        return Ok(ResolvedInput {
            source_idx: idx,
            pick: PickVolRef { at: look, domain, wedge: opts.wedge, pixel_a: pick_px },
            evidence: StaEvidence::FullRaw { raw: RawVolRef::new(raw_file.clone()), series: make_series(Some(raw_file)) },
            ref_pixel_a: raw_px,
            ref_dims: raw_dims,
            tilts: s.tilts,
            warnings,
            cc_check: Some(cc),
        });
    }

    // Case 4: Explicit `--pick-on look` with a Source::look companion.
    if opts.pick_on == PickOn::Look {
        if let Some(look) = &s.look {
            let (raw_dims, raw_px) = resolve_effective_pixel(&s.path, d_opt.as_ref(), d_opt.as_ref().and_then(|d| find_dataset_entry(d, &s.path)), None, &mut warnings)?;
            let (_, pick_px) = resolve_effective_pixel(&look.path, d_opt.as_ref(), d_opt.as_ref().and_then(|d| find_dataset_entry(d, &look.path)), Some(raw_px * look.scale), &mut warnings)?;
            let domain = d_opt
                .as_ref()
                .and_then(|d| find_dataset_entry(d, &look.path))
                .map(|t| VolumeDomain::from_kind(&t.kind))
                .filter(|dom| !dom.is_raw())
                .unwrap_or(VolumeDomain::Denoised);
            return Ok(ResolvedInput {
                source_idx: idx,
                pick: PickVolRef { at: look.clone(), domain, wedge: opts.wedge, pixel_a: pick_px },
                evidence: StaEvidence::FullRaw { raw: RawVolRef::new(s.path.clone()), series: make_series(None) },
                ref_pixel_a: raw_px,
                ref_dims: raw_dims,
                tilts: s.tilts,
                warnings,
                cc_check: None,
            });
        }
        warnings.push(format!("W_LOOK_UNAVAILABLE: --pick-on look requested but {} has no look companion; falling back to {}", s.path, s.path));
    }

    // Case 5: Check `.tomo.json` entry for `s.path`: is it a derived volume (`denoised` / `wedge` / `deconvolved`)?
    let entry = d_opt.as_ref().and_then(|d| find_dataset_entry(d, &s.path));
    let entry_domain = entry.map(|t| VolumeDomain::from_kind(&t.kind)).unwrap_or(VolumeDomain::Raw);
    if !entry_domain.is_raw() && opts.pick_on != PickOn::Raw {
        // 5a: Explicit `t.raw` parent pointer.
        if let Some(raw_rec) = entry.and_then(|t| t.raw.as_deref()) {
            let raw_file = resolve_rel_path(&d_dir, raw_rec);
            if !Path::new(&raw_file).is_file() {
                bail!("E_RAW_MISSING: {} declares raw parent {} which does not exist on disk", s.path, raw_file);
            }
            let raw_entry = d_opt.as_ref().and_then(|d| find_dataset_entry(d, &raw_file));
            let look = infer_look_for_pair(&s.path, &raw_file, entry, raw_entry)?;
            let cc = verify_alignment_3d_cc(&raw_file, &s.path, &look)?;
            let (raw_dims, raw_px) = resolve_effective_pixel(&raw_file, d_opt.as_ref(), raw_entry, None, &mut warnings)?;
            let (_, pick_px) = resolve_effective_pixel(&s.path, d_opt.as_ref(), entry, Some(raw_px * look.scale), &mut warnings)?;
            return Ok(ResolvedInput {
                source_idx: idx,
                pick: PickVolRef { at: look, domain: entry_domain, wedge: opts.wedge, pixel_a: pick_px },
                evidence: StaEvidence::FullRaw { raw: RawVolRef::new(raw_file.clone()), series: make_series(Some(&raw_file)) },
                ref_pixel_a: raw_px,
                ref_dims: raw_dims,
                tilts: s.tilts,
                warnings,
                cc_check: Some(cc),
            });
        }

        // 5b: Same-`.tomo.json` non-look `kind == "full"` sibling discovery with 8× 3D CC verification.
        if let (Some(d), Some(pt)) = (d_opt.as_ref(), entry) {
            let z_eq = |a: Option<f64>, b: Option<f64>| match (a, b) {
                (Some(x), Some(y)) => (x - y).abs() < 1e-3,
                (None, None) => true,
                _ => false,
            };
            let mut tiers: [Vec<(String, &Tomogram)>; 3] = [vec![], vec![], vec![]];
            for r in &d.tomograms {
                if r.kind != "full" || is_look_target(r, d) {
                    continue;
                }
                let r_path = resolve_rel_path(&d_dir, &r.path);
                if !Path::new(&r_path).is_file() || same_file(&r_path, &s.path) {
                    continue;
                }
                let tier = if r.bin == pt.bin && r.thickness == pt.thickness && z_eq(r.z_offset, pt.z_offset) {
                    0
                } else if r.bin == pt.bin && r.thickness == pt.thickness {
                    1
                } else {
                    2
                };
                tiers[tier].push((r_path, r));
            }
            let mut verified: Vec<(String, &Tomogram, LookSource, CcVerifyReport)> = vec![];
            let mut mismatch_err: Option<anyhow::Error> = None;
            for group in tiers {
                if group.is_empty() {
                    continue;
                }
                for (r_path, rt) in group {
                    match infer_look_for_pair(&s.path, &r_path, Some(pt), Some(rt)) {
                        Ok(look) => match verify_alignment_3d_cc(&r_path, &s.path, &look) {
                            Ok(cc) => verified.push((r_path, rt, look, cc)),
                            Err(e) => mismatch_err = Some(e),
                        },
                        Err(e) => mismatch_err = Some(e),
                    }
                }
                if !verified.is_empty() {
                    break;
                }
            }
            if !verified.is_empty() {
                verified.sort_by(|a, b| b.3.peak_r.total_cmp(&a.3.peak_r));
                let tied = verified.len() > 1 && (verified[0].3.peak_r - verified[1].3.peak_r).abs() < 1e-3;
                if !tied {
                    let (raw_file, raw_entry, look, cc) = verified.remove(0);
                    let (raw_dims, raw_px) = resolve_effective_pixel(&raw_file, Some(d), Some(raw_entry), None, &mut warnings)?;
                    let (_, pick_px) = resolve_effective_pixel(&s.path, Some(d), Some(pt), Some(raw_px * look.scale), &mut warnings)?;
                    return Ok(ResolvedInput {
                        source_idx: idx,
                        pick: PickVolRef { at: look, domain: entry_domain, wedge: opts.wedge, pixel_a: pick_px },
                        evidence: StaEvidence::FullRaw { raw: RawVolRef::new(raw_file.clone()), series: make_series(Some(&raw_file)) },
                        ref_pixel_a: raw_px,
                        ref_dims: raw_dims,
                        tilts: s.tilts,
                        warnings,
                        cc_check: Some(cc),
                    });
                }
                warnings.push(format!("W_AMBIGUOUS_RAW: multiple equally aligned raw siblings found for {}; specify --raw/--raw-dir to enable Tier 0 masking", s.path));
            } else if let Some(err) = mismatch_err {
                // Only fail loud if a sibling existed in the same dataset and explicitly failed alignment (e.g., flipped volume).
                return Err(err);
            }
        }

        // 5c: Derived volume with NO raw volume on disk → SeriesOnly or PickOnly.
        let (pick_dims, pick_px) = resolve_effective_pixel(&s.path, d_opt.as_ref(), entry, None, &mut warnings)?;
        let evidence = match make_series(None) {
            Some(series) => {
                warnings.push(format!("W_SERIES_ONLY_NO_RAW: {} has no raw 3D volume; initial reference will not use enhanced density", s.path));
                StaEvidence::SeriesOnly { series, dims: pick_dims, voxel_a: pick_px }
            }
            None => StaEvidence::PickOnly,
        };
        return Ok(ResolvedInput {
            source_idx: idx,
            pick: PickVolRef {
                at: LookSource { path: s.path.clone(), scale: 1.0, offset: [0.0; 3] },
                domain: entry_domain,
                wedge: opts.wedge,
                pixel_a: pick_px,
            },
            evidence,
            ref_pixel_a: pick_px,
            ref_dims: pick_dims,
            tilts: s.tilts,
            warnings,
            cc_check: None,
        });
    }

    // Case 6: Legacy default — bare MRC or raw `full` tomogram (including legacy `look` resolved via `raw_inputs`).
    let (dims, px) = resolve_effective_pixel(&s.path, d_opt.as_ref(), entry, None, &mut warnings)
        .or_else(|_| Ok::<_, anyhow::Error>(([0; 3], pixel_of(&s.path)?)))?;
    Ok(ResolvedInput {
        source_idx: idx,
        pick: PickVolRef {
            at: LookSource { path: s.path.clone(), scale: 1.0, offset: [0.0; 3] },
            domain: VolumeDomain::Raw,
            wedge: opts.wedge,
            pixel_a: px,
        },
        evidence: StaEvidence::FullRaw { raw: RawVolRef::new(s.path.clone()), series: make_series(None) },
        ref_pixel_a: px,
        ref_dims: dims,
        tilts: s.tilts,
        warnings,
        cc_check: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spa::Rng;
    use crate::tomo::dataset::{Look, Optics, VERSION};
    use crate::tomo::output::write_mrc;

    fn synth_phantom(dims: [usize; 3], seed: u64, z_shift: isize) -> Vec<f32> {
        let [nx, ny, nz] = dims;
        let mut rng = Rng(seed);
        let mut v: Vec<f32> = (0..nx * ny * nz).map(|_| (0.2 * rng.gauss()) as f32).collect();
        // Strongly asymmetric 3D constellation so Y-flip or Z-shift breaks 3D CC decisively.
        let blobs: [([f64; 3], f64, f32); 5] = [
            ([0.22, 0.20, 0.30], 3.2, -3.5f32),
            ([0.72, 0.25, 0.65], 2.8, -3.0),
            ([0.30, 0.78, 0.45], 3.5, -4.0),
            ([0.65, 0.70, 0.25], 2.5, 3.2),
            ([0.45, 0.35, 0.75], 3.0, -3.8),
        ];
        for (frac, r, amp) in blobs {
            let cx = frac[0] * nx as f64;
            let cy = frac[1] * ny as f64;
            let cz = frac[2] * nz as f64 + z_shift as f64;
            for z in 0..nz {
                for y in 0..ny {
                    for x in 0..nx {
                        let d2 = (x as f64 - cx).powi(2) + (y as f64 - cy).powi(2) + (z as f64 - cz).powi(2);
                        if d2 < (3.0 * r).powi(2) {
                            v[(z * ny + y) * nx + x] += amp * (-(d2 / (2.0 * r * r)) as f32).exp();
                        }
                    }
                }
            }
        }
        v
    }

    fn bin2_vol(v: &[f32], dims: [usize; 3]) -> (Vec<f32>, [usize; 3]) {
        let d = [dims[0] / 2, dims[1] / 2, dims[2] / 2];
        let mut out = vec![0f32; d[0] * d[1] * d[2]];
        for z in 0..d[2] {
            for y in 0..d[1] {
                for x in 0..d[0] {
                    let mut s = 0.0f32;
                    for dz in 0..2 {
                        for dy in 0..2 {
                            for dx in 0..2 {
                                s += v[((2 * z + dz) * dims[1] + (2 * y + dy)) * dims[0] + (2 * x + dx)];
                            }
                        }
                    }
                    out[(z * d[1] + y) * d[0] + x] = s / 8.0;
                }
            }
        }
        (out, d)
    }

    fn write_ds(dir: &Path, tomograms: Vec<Tomogram>) {
        let ds = Dataset {
            version: VERSION,
            stack: dir.join("IS002_005.mrcs").to_string_lossy().into_owned(),
            even: None,
            odd: None,
            angles: vec![-60.0, 0.0, 60.0],
            pre_exposure: vec![],
            axis_hint: None,
            optics: Optics { pixel_a: Some(2.0), ..Default::default() },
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
        std::fs::write(dir.join("IS002_005.tomo.json"), serde_json::to_vec_pretty(&ds).unwrap()).unwrap();
    }

    #[test]
    fn sibling_resolution_handles_multi_full_and_rejects_flipped_volume() {
        let dir = tempfile::tempdir().unwrap();
        let d2 = [64usize, 64, 64];
        let v_b2 = synth_phantom(d2, 7, 0);
        let (v_b4_look, d4) = bin2_vol(&v_b2, d2);
        // Shifted Z slab mimicking entry 0 (`b4_flip`, zOffset=None) vs entry 4 (`b4_flip_look`, zOffset=4.0).
        let v_b4_other_z = synth_phantom(d4, 9, 8);
        // Denoised copy of b4_look with placeholder pixel header `1.0 Å`.
        let v_ico: Vec<f32> = v_b4_look.iter().map(|&x| x * 0.95).collect();

        let p_b2 = dir.path().join("IS002_005_sart3_b2_flip.mrc").to_string_lossy().into_owned();
        let p_b4_other = dir.path().join("IS002_005_sart3_b4_flip.mrc").to_string_lossy().into_owned();
        let p_b4_look = dir.path().join("IS002_005_sart3_b4_flip_look.mrc").to_string_lossy().into_owned();
        let p_deconv = dir.path().join("IS002_005_sart3_b4_flip_look_n2n_deconv.mrc").to_string_lossy().into_owned();
        let p_ico = dir.path().join("IS002_005_sart3_b4_flip_look_icosym.mrc").to_string_lossy().into_owned();
        write_mrc(&p_b2, &v_b2, d2, 4.0, false).unwrap();
        write_mrc(&p_b4_other, &v_b4_other_z, d4, 8.0, false).unwrap();
        write_mrc(&p_b4_look, &v_b4_look, d4, 8.0, false).unwrap();
        write_mrc(&p_deconv, &v_ico, d4, 8.0, false).unwrap();
        write_mrc(&p_ico, &v_ico, d4, 1.0, false).unwrap(); // Unset/placeholder 1.0 Å header

        let t_b2 = Tomogram {
            path: p_b2.clone(),
            kind: "full".into(),
            bin: 2,
            thickness: 64,
            method: "sart".into(),
            phase_flipped: false,
            halves: None,
            look: Some(Look { path: p_deconv.clone(), scale: 2.0, offset: [0.5; 3] }),
            z_offset: Some(8.0),
            sloped: None,
            trust: None,
            pyramid_manifest: None,
            raw: None,
        };
        let t_b4_other = Tomogram { path: p_b4_other.clone(), kind: "full".into(), bin: 4, thickness: 32, method: "sart".into(), phase_flipped: false, halves: None, look: None, z_offset: None, sloped: None, trust: None, pyramid_manifest: None, raw: None };
        let t_b4_look = Tomogram { path: p_b4_look.clone(), kind: "full".into(), bin: 4, thickness: 32, method: "sart".into(), phase_flipped: false, halves: None, look: None, z_offset: Some(4.0), sloped: None, trust: None, pyramid_manifest: None, raw: None };
        let t_deconv = Tomogram { path: p_deconv.clone(), kind: "deconvolved".into(), bin: 4, thickness: 32, method: "wiener".into(), phase_flipped: false, halves: None, look: None, z_offset: Some(4.0), sloped: None, trust: None, pyramid_manifest: None, raw: None };
        let t_ico = Tomogram { path: p_ico.clone(), kind: "denoised".into(), bin: 4, thickness: 32, method: "icosym".into(), phase_flipped: false, halves: None, look: None, z_offset: Some(4.0), sloped: None, trust: None, pyramid_manifest: None, raw: None };

        // 1) Multi-full dataset: resolves to exact same-(bin, thickness, z_offset) raw `b4_look` and inherits 8.0 Å pixel size.
        write_ds(dir.path(), vec![t_b4_other.clone(), t_b2.clone(), t_b4_look.clone(), t_deconv.clone(), t_ico.clone()]);
        let src = vec![Source { path: p_ico.clone(), tilts: [-60.0, 60.0], look: None, series: None }];
        let res = resolve_all(&[p_ico.clone()], &src, &PickingOptions::default()).unwrap();
        assert_eq!(res[0].evidence.raw().unwrap().path(), p_b4_look);
        assert!((res[0].pick.pixel_a - 8.0).abs() < 1e-6, "got {}", res[0].pick.pixel_a);
        assert!(res[0].warnings.iter().any(|w| w.contains("W_PIXEL_INHERITED")), "{:?}", res[0].warnings);
        let cc = res[0].cc_check.as_ref().unwrap();
        assert_eq!(cc.shift_coarse, [0, 0, 0]);
        assert!(cc.peak_r > 0.8 && cc.peak_z > 5.0, "{cc:?}");

        // 2) Cross-bin fallback: without `b4_look`, skips shifted `b4_other` (fails CC) and pairs with `b2` at scale=2.0.
        write_ds(dir.path(), vec![t_b4_other.clone(), t_b2.clone(), t_deconv.clone(), t_ico.clone()]);
        let res2 = resolve_all(&[p_ico.clone()], &src, &PickingOptions::default()).unwrap();
        assert_eq!(res2[0].evidence.raw().unwrap().path(), p_b2);
        assert!((res2[0].pick.at.scale - 2.0).abs() < 1e-6);

        // 3) Y-flipped volume of identical dimensions is caught by 8x 3D CC with `E_GRID_MISMATCH`.
        let mut v_flip = vec![0f32; v_b4_look.len()];
        for z in 0..d4[2] {
            for y in 0..d4[1] {
                for x in 0..d4[0] {
                    v_flip[(z * d4[1] + (d4[1] - 1 - y)) * d4[0] + x] = v_b4_look[(z * d4[1] + y) * d4[0] + x];
                }
            }
        }
        let p_flip = dir.path().join("IS002_005_flipped.mrc").to_string_lossy().into_owned();
        write_mrc(&p_flip, &v_flip, d4, 8.0, false).unwrap();
        let err = resolve_all(
            &[p_flip.clone()],
            &[Source { path: p_flip, tilts: [-60.0, 60.0], look: None, series: None }],
            &PickingOptions { raw_path: Some(p_b4_look.clone()), ..Default::default() },
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("E_GRID_MISMATCH"), "{err:#}");

        // 4) Single-source CLI guards reject `--raw` and `--pick-on <path>` on multi-tomogram runs.
        let two_src = vec![
            Source { path: p_ico.clone(), tilts: [-60.0, 60.0], look: None, series: None },
            Source { path: p_ico.clone(), tilts: [-60.0, 60.0], look: None, series: None },
        ];
        let e_raw = resolve_all(&[p_ico.clone(), p_ico.clone()], &two_src, &PickingOptions { raw_path: Some(p_b4_look.clone()), ..Default::default() }).unwrap_err();
        assert!(format!("{e_raw:#}").contains("E_RAW_SINGLE_ONLY"), "{e_raw:#}");
        let e_pick = resolve_all(&[p_ico.clone(), p_ico.clone()], &two_src, &PickingOptions { pick_path: Some(p_ico.clone()), ..Default::default() }).unwrap_err();
        assert!(format!("{e_pick:#}").contains("E_PICK_SINGLE_ONLY"), "{e_pick:#}");

        // 5) `--raw-dir` still triggers non-raw Tier 0 even if `.tomo.json` falsely marked derived entry `kind: "full"`.
        let t_ico_stale = Tomogram { kind: "full".into(), ..t_ico };
        write_ds(dir.path(), vec![t_b4_look, t_ico_stale]);
        let res_dir = resolve_all(
            &[p_ico.clone()],
            &src,
            &PickingOptions { raw_dir: Some(dir.path().to_string_lossy().into_owned()), ..Default::default() },
        )
        .unwrap();
        assert!(!res_dir[0].pick.domain.is_raw(), "raw-dir must treat paired pick volume as non-raw");
        assert_eq!(res_dir[0].evidence.raw().unwrap().path(), p_b4_look);
    }
}
