//! "Mark it yourself": the user marks on a tomogram what to average (single
//! particles, a filament, a membrane, a vesicle) and `run_marks` averages it.
//! A mark is a few clicks; `shape` completes the rest (a smooth curve, a
//! surface through the strokes, a sphere), `project::run_drawn` does the work.
//!
//! Coordinates. A click is a voxel (x, y, z) of the file the user had open:
//! the tomogram itself or its clear "look" companion. `run_drawn` wants
//! voxels of `Source::path`; clicks made on the look file are carried over
//! with `project::to_raw` (unbinned voxels on both sides).
//!
//! Particle size is never typed. A sphere takes it from the radius drawn
//! (a protein on a vesicle is a fraction of its radius, `SPHERE_SHARE`);
//! lines and surfaces carry no size, so the workspace offers three
//! (`Size`). Single points have no known direction, which `run_drawn`
//! needs: when the marks are points only they make one template card
//! instead (`project::card_from_points`) and the ordinary template run
//! follows (`auto::auto_points`). Points beside shapes are left out of the
//! run of the shapes (`route`): the two are averaged separately.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::auto::{auto_points, default_out, live_png, note_json, raw_inputs, result_value, resolve_tomogram, write_used, Device, Emit, Note, Outcome, DRAWN, MARKED};
use super::project::{self as sp, to_raw, Drawn, Source};
use crate::tomo::dataset::Look;
use super::brush;
use super::paint::{self, Stroke};
use super::shape;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Point,
    Line,
    Surface,
    Sphere,
    /// Painted over a membrane: `strokes`, not `points`; see `paint`.
    Membrane,
    /// A circle around one example of what to find, whatever it is: the
    /// centre and a point of the circle; see `circled`. Examples are only
    /// searched from (`review::find_circled`).
    Example,
    /// An example painted with a brush instead of circled: `strokes` (with
    /// their widths, Alt-strokes erase), see `brush`. Everywhere an example
    /// is used, a painted one is too (`example_like`).
    Paint,
}

/// One thing marked: the clicks, in voxels of the file `tomogram`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Mark {
    pub kind: Kind,
    pub tomogram: String,
    pub points: Vec<[f64; 3]>,
    /// Surfaces and spheres: which side faces out. Each seed starts along the
    /// surface normal, so the user says which side is which (as in Dynamo).
    /// False: a sphere's normals point outward and a surface's follow the
    /// first one (`shape::surface`); true: every axis is reversed.
    #[serde(default)]
    pub flip: bool,
    /// Membranes: the freehand strokes (and cuts), in voxels of `tomogram`.
    #[serde(default)]
    pub strokes: Vec<Stroke>,
    /// Painted examples: follow the thing up and down (the 3D selection of
    /// a later step). Saved for every new paint; nothing reads it yet.
    #[serde(default)]
    pub deep: bool,
}

/// How large the particles on a line or surface are.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Size {
    Small,
    Medium,
    Large,
    /// Explicit size in Å (clamped to 40..=2000 Å).
    Custom(u32),
}

impl Size {
    pub fn angstrom(self) -> f64 {
        match self {
            Size::Small => 130.0,
            Size::Medium => 220.0,
            Size::Large => 360.0,
            Size::Custom(a) => (a as f64).clamp(40.0, 2000.0),
        }
    }
    pub fn parse(s: Option<&str>) -> Size {
        let Some(raw) = s.map(str::trim).filter(|v| !v.is_empty()) else { return Size::Medium };
        match raw.to_ascii_lowercase().as_str() {
            "small" => Size::Small,
            "medium" => Size::Medium,
            "large" => Size::Large,
            other => {
                if let Some(nm) = other.strip_suffix("nm").and_then(|v| v.trim().parse::<f64>().ok()) {
                    if nm.is_finite() && nm > 0.0 {
                        return Size::Custom((nm * 10.0).round().clamp(40.0, 2000.0) as u32);
                    }
                }
                let stripped = other.trim_end_matches(['a', 'å', 'Å']);
                if let Ok(a) = stripped.trim().parse::<f64>() {
                    if a.is_finite() && a > 0.0 {
                        return Size::Custom(a.round().clamp(40.0, 2000.0) as u32);
                    }
                }
                Size::Medium
            }
        }
    }
}

/// What `marks.json` holds.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Saved {
    #[serde(default)]
    pub marks: Vec<Mark>,
    #[serde(default)]
    pub size: Option<String>,
}

/// A protein on a vesicle is about this share of the vesicle's radius.
pub const SPHERE_SHARE: f64 = 0.5;
/// Particle sizes `run_drawn` can serve, Å.
pub const SIZE_RANGE: (f64, f64) = (90.0, 490.0);
/// Seeds beyond this are thinned out evenly (memory: one cube each).
pub const MOST_SEEDS: usize = 3000;

fn marks_file(out: &Path) -> PathBuf {
    out.join("marks.json")
}

/// The marks saved in an output folder (empty when none).
pub fn load(out: &Path) -> Saved {
    std::fs::read(marks_file(out)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

pub fn save(out: &Path, saved: &Saved) -> Result<()> {
    std::fs::create_dir_all(out).with_context(|| format!("无法创建 {}", out.display()))?;
    std::fs::write(marks_file(out), serde_json::to_vec_pretty(saved)?).context("无法保存标注")
}

/// The source a mark was made on and the mark's points in voxels of that
/// source's own tomogram.
fn to_source(mark: &Mark, inputs: &[String], sources: &[Source]) -> Option<(usize, Vec<[f64; 3]>)> {
    let (i, look) = frame_of(mark, inputs, sources)?;
    Some((i, match look {
        Some(look) => mark.points.iter().map(|p| to_raw(*p, 1, 1, look)).collect(),
        None => mark.points.clone(),
    }))
}

/// The source a mark was made on, and the look/pick file's frame when the
/// mark's voxels are in that companion's coordinates (`to_raw` carries them over).
fn frame_of_with_picks<'a>(mark: &Mark, inputs: &[String], sources: &'a [Source], resolved: Option<&'a [super::input::ResolvedInput]>) -> Option<(usize, Option<&'a Look>)> {
    let same = |a: &str, b: &str| a == b || std::fs::canonicalize(a).ok().zip(std::fs::canonicalize(b).ok()).is_some_and(|(x, y)| x == y);
    if let Some(res) = resolved {
        for (i, r) in res.iter().enumerate() {
            if let Some(raw) = r.evidence.raw() {
                if same(&mark.tomogram, raw.path()) {
                    return Some((i, None));
                }
            }
        }
        for (i, r) in res.iter().enumerate() {
            if same(&mark.tomogram, &r.pick.at.path) {
                let is_identity = (r.pick.at.scale - 1.0).abs() < 1e-9 && r.pick.at.offset.iter().all(|v| v.abs() < 1e-9);
                return Some((i, (!is_identity).then_some(&r.pick.at)));
            }
        }
    }
    for (i, s) in sources.iter().enumerate() {
        if same(&mark.tomogram, &s.path) || inputs.get(i).is_some_and(|p| same(&mark.tomogram, p) && s.look.as_ref().is_none_or(|l| l.path != *p)) {
            return Some((i, None));
        }
    }
    for (i, s) in sources.iter().enumerate() {
        if let Some(look) = s.look.as_ref().filter(|l| same(&mark.tomogram, &l.path)) {
            return Some((i, Some(look)));
        }
    }
    None
}

/// The source a mark was made on, and the look file's frame when the mark's
/// voxels are the look file's (`to_raw` carries them over).
fn frame_of<'a>(mark: &Mark, inputs: &[String], sources: &'a [Source]) -> Option<(usize, Option<&'a Look>)> {
    frame_of_with_picks(mark, inputs, sources, None)
}

fn to_source_with_picks(mark: &Mark, inputs: &[String], sources: &[Source], resolved: Option<&[super::input::ResolvedInput]>) -> Option<(usize, Vec<[f64; 3]>)> {
    let (i, look) = frame_of_with_picks(mark, inputs, sources, resolved)?;
    Some((i, match look {
        Some(look) => mark.points.iter().map(|p| to_raw(*p, 1, 1, look)).collect(),
        None => mark.points.clone(),
    }))
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt()
}

/// A surface mark's clicks as strokes: runs of clicks on one section are a
/// stroke; clicks all on different sections are one stroke.
fn strokes(points: &[[f64; 3]]) -> Vec<Vec<[f64; 3]>> {
    let mut out: Vec<Vec<[f64; 3]>> = vec![];
    for p in points {
        match out.last_mut() {
            Some(s) if s[0][2].round() == p[2].round() => s.push(*p),
            _ => out.push(vec![*p]),
        }
    }
    if out.iter().all(|s| s.len() < 2) {
        return vec![points.to_vec()];
    }
    out
}

/// The viewer may have shown the look file, and the workspace lists it among
/// the tomograms: it is not averaged as one of its own beside the tomogram
/// it belongs to.
pub fn without_looks(inputs: &[String], sources: Vec<Source>) -> (Vec<String>, Vec<Source>) {
    let looks: Vec<String> = sources.iter().filter_map(|s| s.look.as_ref().map(|l| l.path.clone())).collect();
    inputs.iter().cloned().zip(sources).filter(|(_, s)| !looks.contains(&s.path)).unzip()
}

/// What a drawn average is made of, as `auto::used_of` reads it: how many
/// lines, surfaces and spheres were complete enough to be used, and the size (Å).
pub fn shapes_used(marks: &[Mark], size_a: f64) -> Value {
    let n = |k: Kind| marks.iter().filter(|m| m.kind == k && m.points.len() >= 2).count();
    let membranes = marks.iter().filter(|m| m.kind == Kind::Membrane && paint::has_stroke(m)).count();
    json!({ "kind": "shapes", "lines": n(Kind::Line), "surfaces": n(Kind::Surface), "spheres": n(Kind::Sphere), "membranes": membranes, "sizeA": size_a.round() })
}

/// What a set of marks is averaged by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// Only points: one template card from them, then the template run.
    Points,
    /// Lines, surfaces and spheres (or nothing marked yet): `run_drawn`.
    Shapes,
    /// Both: `run_drawn` on the shapes; the points are not averaged in it.
    Mixed,
}

pub fn route(marks: &[Mark]) -> Route {
    let points = marks.iter().filter(|m| m.kind == Kind::Point).count();
    match (points, marks.len() - points) {
        (0, _) => Route::Shapes,
        (_, 0) => Route::Points,
        _ => Route::Mixed,
    }
}

/// The clicks of the point marks as `project::card_from_points` takes them:
/// (source, voxels of that source's tomogram).
pub fn points_of(marks: &[Mark], inputs: &[String], sources: &[Source]) -> Result<Vec<(usize, [f64; 3])>> {
    let mut out = vec![];
    for m in marks.iter().filter(|m| m.kind == Kind::Point) {
        let Some((i, p)) = to_source(m, inputs, sources) else { bail!("有标注所在的断层图没有被勾选") };
        out.extend(p.into_iter().map(|p| (i, p)));
    }
    Ok(out)
}

/// Whether a mark is an example to find alike (circled or painted) that is
/// complete enough to be searched from.
pub fn example_like(m: &Mark) -> bool {
    match m.kind {
        Kind::Example => m.points.len() >= 2,
        Kind::Paint => brush::circle_of(&m.strokes).is_some(),
        _ => false,
    }
}

/// The examples circled or painted, in voxels of their source's tomogram. A
/// painted one stands in as the tight circle round what was painted (its
/// centre and its farthest painted voxel), which the circled search takes
/// as it is: the paint already hugs the thing, so the circle is not drawn
/// in further (`Example::painted`).
pub fn examples_of(marks: &[Mark], inputs: &[String], sources: &[Source]) -> Result<Vec<super::circled::Example>> {
    examples_in(marks, inputs, sources, None)
}

/// `examples_of`, where a painted example that was followed up and down
/// (三维选择, cached under `out`) is given by what was found: the centre of
/// the selection and the ball round it, not the painted section alone.
pub fn examples_in(marks: &[Mark], inputs: &[String], sources: &[Source], out_dir: Option<&Path>) -> Result<Vec<super::circled::Example>> {
    examples_in_resolved(marks, inputs, sources, None, out_dir)
}

/// As `examples_in`, also recognizing resolved picking-volume paths (`s.pick`)
/// so marks drawn on a denoised/dewedged tomogram map cleanly to its raw source.
pub fn examples_in_resolved(
    marks: &[Mark],
    inputs: &[String],
    sources: &[Source],
    resolved: Option<&[super::input::ResolvedInput]>,
    out_dir: Option<&Path>,
) -> Result<Vec<super::circled::Example>> {
    let mut out = vec![];
    for m in marks.iter().filter(|m| example_like(m)) {
        // The same carrying over from the look/pick file's voxels as a circle gets: the centre and a point of the circle.
        let painted = m.kind == Kind::Paint;
        let followed = out_dir.and_then(|d| super::deep::cached(d, m)).filter(|s| s.voxels > 0);
        let m = match followed.map(|s| (s.centre, s.radius.max(1.0))).or_else(|| brush::circle_of(&m.strokes).filter(|_| painted)) {
            Some((c, r)) => Mark { points: vec![c, [c[0] + r, c[1], c[2]]], ..m.clone() },
            None => m.clone(),
        };
        let Some((source, p)) = to_source_with_picks(&m, inputs, sources, resolved) else { bail!("有标注所在的断层图没有被勾选") };
        out.push(super::circled::Example { source, at: p[0], radius: dist(p[0], p[1]), painted });
    }
    Ok(out)
}

/// The seeds of one mark (its points `p` in the voxels of one frame, particles
/// `spacing` voxels apart) and whether it is a line, with the mark's `flip`
/// applied: a flipped surface or sphere gives exactly the reversed axes at
/// the same positions.
fn seeds_of(m: &Mark, p: &[[f64; 3]], spacing: f64) -> Result<(Vec<shape::Seed>, bool)> {
    let mut line = false;
    let mut seeds = match m.kind {
        Kind::Line => {
            line = true;
            shape::line(p, spacing)
        }
        Kind::Surface => shape::surface(&strokes(p), spacing, None),
        Kind::Sphere => {
            let r = dist(p[0], p[1]);
            if r < 1.0 {
                bail!("球的中心和球面上的点太近了");
            }
            shape::ellipsoid(p[0], [r; 3], spacing)
        }
        Kind::Point | Kind::Membrane | Kind::Example | Kind::Paint => vec![],
    };
    if m.flip && matches!(m.kind, Kind::Surface | Kind::Sphere) {
        for s in &mut seeds {
            s.axis = s.axis.map(|a| -a);
        }
    }
    Ok((seeds, line))
}

/// The seeds of a membrane mark in voxels of its source's tomogram (carried
/// from the look file's voxels when the strokes were drawn on that), with
/// the mark's `flip` applied, and how many voxels the strokes took. The
/// normals only turn: a uniform scale and an offset leave them alone.
fn membrane_seeds(m: &Mark, look: Option<&Look>, size_a: f64) -> Result<(usize, Vec<shape::Seed>)> {
    let (voxels, seeds) = paint::seeds_of(m, size_a)?;
    let sign = if m.flip { -1.0 } else { 1.0 };
    let seeds = seeds
        .iter()
        .map(|s| shape::Seed { pos: look.map_or(s.pos, |l| to_raw(s.pos, 1, 1, l)), axis: s.axis.map(|a| sign * a) })
        .collect();
    Ok((voxels, seeds))
}

/// What the marks give `run_drawn`: the seeds, whether the sense of the axes
/// is unknown, and the particle size (Å). `pixels` are the voxel sizes (Å)
/// of the sources' tomograms.
pub fn drawn_of(marks: &[Mark], inputs: &[String], sources: &[Source], pixels: &[f64], size: Size) -> Result<(Vec<Drawn>, bool, f64)> {
    let mut drawn: Vec<Drawn> = vec![];
    let mut both = false;
    let mut radii: Vec<f64> = vec![];
    let mut with_size = false;
    let mut points_only = 0;
    // Sphere radius decides the size, so sizes are known before seeds are cut.
    let placed: Vec<(&Mark, usize, Vec<[f64; 3]>)> = marks.iter().filter_map(|m| to_source(m, inputs, sources).map(|(i, p)| (m, i, p))).collect();
    if placed.len() < marks.len() {
        bail!("有标注所在的断层图没有被勾选");
    }
    for (m, i, p) in &placed {
        match m.kind {
            Kind::Sphere if p.len() >= 2 => radii.push(dist(p[0], p[1]) * pixels[*i]),
            Kind::Line | Kind::Surface | Kind::Membrane => with_size = true,
            Kind::Point => points_only += 1,
            _ => {}
        }
    }
    let usable = placed.iter().filter(|(m, _, p)| match m.kind {
        Kind::Point => false,
        Kind::Line => p.len() >= 2,
        Kind::Surface => p.len() >= 2,
        Kind::Sphere => p.len() >= 2,
        Kind::Membrane => paint::has_stroke(m),
        Kind::Example | Kind::Paint => false,
    });
    if usable.clone().next().is_none() {
        if points_only > 0 {
            bail!("只标了“点”还不能平均，请再标一条线、一片面或一个球");
        }
        bail!("还没有标够：线和面至少要点 2 个点，球要点中心和球面上的一点，膜要在膜上涂一笔");
    }
    let size_a = if with_size || radii.is_empty() {
        size.angstrom()
    } else {
        (SPHERE_SHARE * radii.iter().sum::<f64>() / radii.len() as f64).clamp(SIZE_RANGE.0, SIZE_RANGE.1)
    };
    for (m, i, p) in usable {
        let spacing = 0.5 * size_a / pixels[*i];
        let (seeds, line) = if m.kind == Kind::Membrane {
            let look = frame_of(m, inputs, sources).and_then(|f| f.1);
            let (_, seeds) = membrane_seeds(m, look, size_a)?;
            if seeds.is_empty() {
                return Err(paint::nothing_touched());
            }
            (seeds, false)
        } else {
            seeds_of(m, p, spacing)?
        };
        both |= line;
        drawn.extend(seeds.into_iter().map(|s| Drawn { source: *i, pos: s.pos, axis: s.axis }));
    }
    if drawn.len() > MOST_SEEDS {
        let n = drawn.len();
        drawn = (0..MOST_SEEDS).map(|k| drawn[k * n / MOST_SEEDS].clone()).collect();
    }
    Ok((drawn, both, size_a))
}

/// Most seeds shown per mark in the overlay.
pub const MOST_PREVIEW: usize = 60;

/// The sampled points of one mark for the overlay.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Preview {
    /// Index of the mark in the list given.
    pub mark: usize,
    pub kind: Kind,
    /// Membranes: how many voxels of the segmentation the strokes take (0:
    /// none, or no segmentation yet).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub voxels: Option<usize>,
    pub seeds: Vec<PreviewSeed>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PreviewSeed {
    pub pos: [f64; 3],
    pub axis: [f64; 3],
}

/// Where the seeds of each line, surface and sphere mark are and which way
/// they face (thinned evenly to `MOST_PREVIEW` per mark), in the voxels of the
/// file `open` (a source's tomogram or its look file). `pixel` gives a
/// tomogram's voxel size (Å). Marks that cannot be placed or are not
/// complete are left out.
pub fn preview_of(marks: &[Mark], open: &str, size: Size, inputs: &[String], sources: &[Source], pixel: &dyn Fn(&str) -> Option<f64>) -> Vec<Preview> {
    let mut out = vec![];
    for (k, m) in marks.iter().enumerate() {
        if m.kind == Kind::Membrane && !paint::has_stroke(m) {
            continue;
        }
        if m.kind == Kind::Point || (m.kind != Kind::Membrane && m.points.len() < 2) {
            continue;
        }
        let Some((i, p)) = to_source(m, inputs, sources) else { continue };
        let look = frame_of(m, inputs, sources).and_then(|f| f.1);
        let Some(px) = pixel(&sources[i].path).filter(|px| *px > 0.0) else { continue };
        let size_a = if m.kind == Kind::Sphere { (SPHERE_SHARE * dist(p[0], p[1]) * px).clamp(SIZE_RANGE.0, SIZE_RANGE.1) } else { size.angstrom() };
        let (voxels, seeds) = if m.kind == Kind::Membrane {
            let Ok((v, s)) = membrane_seeds(m, look, size_a) else { continue };
            (Some(v), s)
        } else {
            let Ok((seeds, _)) = seeds_of(m, &p, 0.5 * size_a / px) else { continue };
            (None, seeds)
        };
        // Raw voxels to the open file's: its own, or the look file's (raw = scale × look + offset).
        let to_open = |v: [f64; 3]| -> Option<[f64; 3]> {
            if sources[i].path == open || inputs.get(i).is_some_and(|x| x == open) {
                return Some(v);
            }
            let look = sources[i].look.as_ref().filter(|l| l.path == open)?;
            Some(std::array::from_fn(|c| (v[c] - look.offset[c]) / look.scale))
        };
        let n = seeds.len();
        let take = n.min(MOST_PREVIEW);
        let seeds: Vec<PreviewSeed> = (0..take).filter_map(|j| seeds.get(j * n / take)).filter_map(|s| Some(PreviewSeed { pos: to_open(s.pos)?, axis: s.axis })).collect();
        if !seeds.is_empty() || voxels.is_some() {
            out.push(Preview { mark: k, kind: m.kind, voxels, seeds });
        }
    }
    out
}

/// `preview_of` for the command: resolves the tomograms the marks and the
/// open file belong to.
pub fn preview_marks(marks: &[Mark], open: &str, size: Option<&str>) -> Result<Value> {
    let mut inputs: Vec<String> = vec![];
    for p in marks.iter().map(|m| m.tomogram.as_str()).chain(std::iter::once(open)) {
        for r in raw_inputs(&[p.to_string()])? {
            if !inputs.contains(&r) {
                inputs.push(r);
            }
        }
    }
    let sources: Vec<Source> = inputs.iter().map(|i| resolve_tomogram(i, &|_| {}).source()).collect();
    let (inputs, sources) = without_looks(&inputs, sources);
    let pixel = |path: &str| sp::pixel_of(path).ok();
    Ok(serde_json::to_value(preview_of(marks, open, Size::parse(size), &inputs, &sources, &pixel))?)
}

/// The workspace's run for marks: like `auto::run_inputs`, the same events
/// (`sta-progress`, `sta-live`, `sta-note`) and the same result value; the
/// average goes to `<out>/drawn` so an automatic result in `out` stays.
pub fn run_marks(inputs: &[String], marks: &[Mark], size: Option<&str>, only: bool, out: Option<&str>, device: Device, emit: Emit, b64: &(dyn Fn(&[u8]) -> String + Sync)) -> Result<Value> {
    use std::sync::Mutex;
    use std::time::{Duration, Instant};
    // Averages are of the tomograms: a look companion handed over is replaced
    // by its tomogram (marks made on the look file are carried over by `to_source`).
    let inputs = raw_inputs(inputs)?;
    let Some(first) = inputs.first() else { bail!("请先选择断层图") };
    let out = match out.filter(|o| !o.is_empty()) {
        Some(o) => PathBuf::from(o),
        None => default_out(first),
    };
    if marks.iter().any(|m| matches!(m.kind, Kind::Example | Kind::Paint)) {
        // Circled or painted examples: everything that looks like them is found
        // (`circled`). Here nobody looks at what is found first (the
        // command line; the workspace shows it for review, `sta_find`):
        // what the program would keep by itself is averaged. `only`: the
        // user circled every one, and just these are averaged.
        let found = if only { super::review::given_circled(&inputs, marks, &out.to_string_lossy(), emit, b64)? } else { super::review::find_circled(&inputs, marks, &out.to_string_lossy(), device, emit, b64)? };
        if super::options::load(&out).picking.pick_only {
            return Ok(json!({
                "pickOnly": true,
                "out": found["out"],
                "found": { "total": found["total"], "kept": found["kept"], "limit": found["limit"], "circled": found["circled"] },
                "reportPath": found["reportPath"],
            }));
        }
        let dir = PathBuf::from(found["out"].as_str().context("没有找出的结果")?);
        let mut v = super::review::average_found(&dir, device, emit, b64)?;
        v["found"] = json!({ "total": found["total"], "kept": found["kept"], "limit": found["limit"], "circled": found["circled"] });
        if !found["reportPath"].is_null() {
            v["reportPath"] = found["reportPath"].clone();
        }
        return Ok(v);
    }
    let note = |n: Note| emit("sta-note", note_json(&n));
    let sources: Vec<Source> = inputs.iter().map(|i| resolve_tomogram(i, &note).source()).collect();
    let (inputs, sources) = without_looks(&inputs, sources);
    let route = route(marks);
    let before = Instant::now().checked_sub(Duration::from_secs(1)).unwrap_or_else(Instant::now);
    let last = Mutex::new((before, before));
    let due = |slot: usize, gap: u64| {
        let mut l = last.lock().unwrap();
        let t = if slot == 0 { &mut l.0 } else { &mut l.1 };
        let ok = t.elapsed() >= Duration::from_millis(gap);
        if ok {
            *t = Instant::now();
        }
        ok
    };
    let progress = |label: &str, done: usize, total: usize| {
        if done >= total || due(0, 100) {
            emit("sta-progress", json!({ "label": label, "done": done, "total": total }));
        }
    };
    let live = |vol: &[f32]| {
        if due(1, 350) {
            if let Some(png) = live_png(vol, 120) {
                emit("sta-live", json!({ "png": b64(&png) }));
            }
        }
    };
    if route == Route::Points {
        let points = points_of(marks, &inputs, &sources)?;
        let outcome = auto_points(&sources, &points, &out, device, &progress, &live, &note)?;
        let Outcome::Done(d) = outcome else { bail!("没有得到平均") };
        let dir = out.join(MARKED);
        return Ok(json!({
            "needsChoice": false, "report": serde_json::to_value(&d.report)?, "result": result_value(&dir, b64)?,
            "cards": [], "chosen": Value::Null, "auto": false, "out": dir, "trials": [], "drawn": true, "points": points.len(),
            "sizeA": d.card.measured_a,
        }));
    }
    let pixels: Vec<f64> = sources.iter().map(|s| sp::pixel_of(&s.path)).collect::<Result<_>>()?;
    let (drawn, both, size_a) = drawn_of(marks, &inputs, &sources, &pixels, Size::parse(size))?;
    let dir = out.join(DRAWN);
    let report = sp::run_drawn(&sources, &drawn, both, size_a, &dir.to_string_lossy(), &progress, &live)?;
    write_used(&dir, &super::auto::with_tilt(shapes_used(marks, size_a), sources.iter().map(|s| s.path.as_str())));
    Ok(json!({
        "needsChoice": false, "report": serde_json::to_value(&report)?, "result": result_value(&dir, b64)?,
        "cards": [], "chosen": Value::Null, "auto": false, "out": dir, "trials": [], "drawn": true, "sizeA": size_a,
        "pointsLeftOut": route == Route::Mixed,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tomo::dataset::Look;

    fn source(path: &str, look: Option<Look>) -> Source {
        Source { path: path.into(), tilts: [-60.0, 60.0], look, series: None }
    }
    fn mark(kind: Kind, tomogram: &str, points: &[[f64; 3]]) -> Mark {
        Mark { kind, tomogram: tomogram.into(), points: points.to_vec(), flip: false, strokes: vec![], deep: false }
    }
    fn close(a: [f64; 3], b: [f64; 3]) -> bool {
        (0..3).all(|k| (a[k] - b[k]).abs() < 1e-9)
    }

    #[test]
    fn marks_on_the_tomogram_stay_as_they_are() {
        let sources = vec![source("/t/a.mrc", None)];
        let inputs = vec!["/t/a.mrc".to_string()];
        let m = mark(Kind::Line, "/t/a.mrc", &[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        let (i, p) = to_source(&m, &inputs, &sources).unwrap();
        assert_eq!(i, 0);
        assert!(close(p[1], [4.0, 5.0, 6.0]));
    }

    #[test]
    fn marks_on_the_look_file_are_carried_to_the_tomogram() {
        let look = Look { path: "/t/a_look.mrc".into(), scale: 2.0, offset: [0.5, 1.0, -3.0] };
        let sources = vec![source("/t/b.mrc", None), source("/t/a.mrc", Some(look.clone()))];
        let inputs = vec!["/t/b.mrc".to_string(), "/t/a.mrc".to_string()];
        let m = mark(Kind::Line, "/t/a_look.mrc", &[[10.0, 20.0, 30.0]]);
        let (i, p) = to_source(&m, &inputs, &sources).unwrap();
        assert_eq!(i, 1);
        assert!(close(p[0], [20.5, 41.0, 57.0]));
        assert!(close(p[0], to_raw([10.0, 20.0, 30.0], 1, 1, &look)));
        assert!(to_source(&mark(Kind::Line, "/t/other.mrc", &[]), &inputs, &sources).is_none());
    }

    #[test]
    fn a_sphere_gives_its_size_from_the_radius_in_either_frame() {
        // Look voxels twice as large as raw ones: radius 50 look voxels = 100 raw voxels of 5 Å = 500 Å.
        let look = Look { path: "/t/a_look.mrc".into(), scale: 2.0, offset: [0.0; 3] };
        let sources = vec![source("/t/a.mrc", Some(look))];
        let inputs = vec!["/t/a.mrc".to_string()];
        let on_look = mark(Kind::Sphere, "/t/a_look.mrc", &[[100.0, 100.0, 100.0], [150.0, 100.0, 100.0]]);
        let on_raw = mark(Kind::Sphere, "/t/a.mrc", &[[200.0, 200.0, 200.0], [300.0, 200.0, 200.0]]);
        let (d1, both, s1) = drawn_of(&[on_look], &inputs, &sources, &[5.0], Size::Medium).unwrap();
        let (d2, _, s2) = drawn_of(&[on_raw], &inputs, &sources, &[5.0], Size::Medium).unwrap();
        assert!(!both);
        assert!((s1 - 250.0).abs() < 1e-9 && (s1 - s2).abs() < 1e-9, "{s1} {s2}");
        assert_eq!(d1.len(), d2.len());
        for d in &d1 {
            // Every seed lies 100 raw voxels from the centre (200, 200, 200).
            assert!((dist(d.pos, [200.0; 3]) - 100.0).abs() < 1e-6);
        }
        assert!(d1.len() > 20, "{}", d1.len());
    }

    #[test]
    fn lines_and_surfaces_use_the_chosen_size_and_points_alone_say_why_not() {
        let sources = vec![source("/t/a.mrc", None)];
        let inputs = vec!["/t/a.mrc".to_string()];
        let line = mark(Kind::Line, "/t/a.mrc", &[[10.0, 10.0, 10.0], [110.0, 10.0, 10.0]]);
        let (d, both, size) = drawn_of(&[line], &inputs, &sources, &[10.0], Size::Large).unwrap();
        assert!(both);
        assert_eq!(size, 360.0);
        // Seeds every 18 voxels (half of 36) along 100 voxels, axis along x.
        assert!(d.len() >= 5 && d.iter().all(|s| (s.axis[0] - 1.0).abs() < 1e-9));
        let surf = mark(Kind::Surface, "/t/a.mrc", &[[0.0, 0.0, 5.0], [100.0, 0.0, 5.0], [0.0, 0.0, 9.0], [100.0, 0.0, 9.0]]);
        assert_eq!(strokes(&surf.points).len(), 2);
        let (d, _, _) = drawn_of(&[surf], &inputs, &sources, &[10.0], Size::Small).unwrap();
        assert!(!d.is_empty());
        let pt = mark(Kind::Point, "/t/a.mrc", &[[1.0, 1.0, 1.0]]);
        let e = drawn_of(&[pt], &inputs, &sources, &[10.0], Size::Medium).unwrap_err().to_string();
        assert!(e.contains("点"), "{e}");
        let away = mark(Kind::Line, "/t/zzz.mrc", &[[0.0; 3], [1.0; 3]]);
        assert!(drawn_of(&[away], &inputs, &sources, &[10.0], Size::Medium).is_err());
    }

    #[test]
    fn points_alone_go_to_the_template_path_shapes_to_the_drawn_one() {
        let pt = mark(Kind::Point, "/t/a.mrc", &[[1.0, 1.0, 1.0], [5.0, 5.0, 5.0]]);
        let line = mark(Kind::Line, "/t/a.mrc", &[[0.0; 3], [9.0; 3]]);
        let ball = mark(Kind::Sphere, "/t/a.mrc", &[[0.0; 3], [9.0; 3]]);
        assert_eq!(route(&[]), Route::Shapes);
        assert_eq!(route(&[pt.clone(), pt.clone()]), Route::Points);
        assert_eq!(route(&[line.clone(), ball.clone()]), Route::Shapes);
        assert_eq!(route(&[pt.clone(), line, ball]), Route::Mixed);
        // The clicks of every point mark, with the source they lie on; look-file clicks are carried over.
        let look = Look { path: "/t/a_look.mrc".into(), scale: 2.0, offset: [0.0; 3] };
        let sources = vec![source("/t/a.mrc", Some(look))];
        let inputs = vec!["/t/a.mrc".to_string()];
        let on_look = mark(Kind::Point, "/t/a_look.mrc", &[[10.0, 20.0, 30.0]]);
        let got = points_of(&[pt, on_look], &inputs, &sources).unwrap();
        assert_eq!(got.len(), 3);
        assert!(got.iter().all(|g| g.0 == 0) && close(got[2].1, [20.0, 40.0, 60.0]));
        assert!(points_of(&[mark(Kind::Point, "/t/other.mrc", &[[1.0; 3]])], &inputs, &sources).is_err());
    }

    #[test]
    fn a_look_file_in_the_list_is_not_a_tomogram_of_its_own() {
        let look = Look { path: "/t/a_look.mrc".into(), scale: 1.0, offset: [0.0; 3] };
        let sources = vec![source("/t/a_look.mrc", None), source("/t/a.mrc", Some(look))];
        let (inputs, sources) = without_looks(&["/t/a_look.mrc".to_string(), "/t/a.mrc".to_string()], sources);
        assert_eq!(inputs, vec!["/t/a.mrc".to_string()]);
        assert_eq!(sources.len(), 1);
    }

    #[test]
    fn a_marks_run_given_a_look_file_works_on_its_tomogram() {
        use std::sync::Mutex;
        let dir = std::env::temp_dir().join(format!("tmv-marks-look-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for f in ["a_raw.mrc", "a_look.mrc"] {
            std::fs::write(dir.join(f), b"x").unwrap();
        }
        let p = |n: &str| dir.join(n).to_string_lossy().into_owned();
        let d = json!({ "version": 1, "stack": dir.join("a.mrc"), "angles": [-60.0, 60.0], "tomograms": [
            { "path": dir.join("a_raw.mrc"), "kind": "full", "bin": 4, "thickness": 100, "method": "sart",
              "look": { "path": dir.join("a_look.mrc"), "scale": 2.0, "offset": [0.0, 0.0, 0.0] } } ] });
        std::fs::write(dir.join("a.tomo.json"), d.to_string()).unwrap();
        let seen = Mutex::new(vec![]);
        let emit = |name: &str, v: Value| {
            if name == "sta-note" && v["kind"] == "olderVersion" {
                seen.lock().unwrap().push(v["tomogram"].as_str().unwrap().to_string());
            }
        };
        let device: Device = &|| bail!("no device");
        let line = mark(Kind::Line, &p("a_look.mrc"), &[[1.0; 3], [5.0; 3]]);
        let _ = run_marks(&[p("a_look.mrc")], &[line], None, false, None, device, &emit, &|_| String::new());
        assert_eq!(*seen.lock().unwrap(), [p("a_raw.mrc")]);
        // A look mark is carried onto the tomogram that the input became.
        let sources = vec![source(&p("a_raw.mrc"), Some(Look { path: p("a_look.mrc"), scale: 2.0, offset: [0.0; 3] }))];
        let (i, pts) = to_source(&mark(Kind::Line, &p("a_look.mrc"), &[[3.0; 3]]), &[p("a_raw.mrc")], &sources).unwrap();
        assert!(i == 0 && close(pts[0], [6.0; 3]));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_drawn_average_counts_the_shapes_it_was_made_of() {
        let marks = [
            mark(Kind::Line, "/t/a.mrc", &[[0.0; 3], [9.0; 3]]),
            mark(Kind::Line, "/t/a.mrc", &[[0.0; 3]]),
            mark(Kind::Surface, "/t/a.mrc", &[[0.0; 3], [9.0; 3], [5.0; 3]]),
            mark(Kind::Sphere, "/t/a.mrc", &[[0.0; 3], [9.0; 3]]),
            mark(Kind::Point, "/t/a.mrc", &[[0.0; 3], [9.0; 3]]),
        ];
        let v = shapes_used(&marks, 219.6);
        assert_eq!((v["lines"].as_u64(), v["surfaces"].as_u64(), v["spheres"].as_u64(), v["sizeA"].as_f64()), (Some(1), Some(1), Some(1), Some(220.0)));
    }

    #[test]
    fn flip_gives_exactly_the_negated_axes_at_the_same_positions() {
        let sources = vec![source("/t/a.mrc", None)];
        let inputs = vec!["/t/a.mrc".to_string()];
        let surf = mark(Kind::Surface, "/t/a.mrc", &[[0.0, 0.0, 5.0], [100.0, 0.0, 5.0], [0.0, 0.0, 9.0], [100.0, 0.0, 9.0]]);
        let ball = mark(Kind::Sphere, "/t/a.mrc", &[[50.0, 50.0, 50.0], [70.0, 50.0, 50.0]]);
        for m in [surf, ball] {
            let flipped = Mark { flip: true, ..m.clone() };
            let (a, _, _) = drawn_of(&[m.clone()], &inputs, &sources, &[10.0], Size::Small).unwrap();
            let (b, _, _) = drawn_of(&[flipped], &inputs, &sources, &[10.0], Size::Small).unwrap();
            assert!(!a.is_empty() && a.len() == b.len());
            for (x, y) in a.iter().zip(&b) {
                assert_eq!(x.pos, y.pos);
                assert_eq!(x.axis.map(|v| -v), y.axis);
            }
            if m.kind == Kind::Sphere {
                // Unflipped: outward.
                assert!(a.iter().all(|s| (0..3).map(|k| (s.pos[k] - 50.0) * s.axis[k]).sum::<f64>() > 0.0));
            }
        }
    }

    #[test]
    fn an_old_marks_json_without_flip_loads_unflipped() {
        let old = r#"{"marks":[{"kind":"surface","tomogram":"/t/a.mrc","points":[[1.0,2.0,3.0],[4.0,5.0,6.0]]}],"size":"small"}"#;
        let saved: Saved = serde_json::from_str(old).unwrap();
        assert_eq!(saved.marks.len(), 1);
        assert!(!saved.marks[0].flip);
        let text = serde_json::to_string(&Mark { flip: true, ..saved.marks[0].clone() }).unwrap();
        assert!(text.contains("\"flip\":true"));
    }

    #[test]
    fn the_preview_is_thin_unit_and_near_the_mark() {
        let sources = vec![source("/t/a.mrc", None)];
        let inputs = vec!["/t/a.mrc".to_string()];
        let marks = vec![
            mark(Kind::Surface, "/t/a.mrc", &[[0.0, 0.0, 5.0], [300.0, 0.0, 5.0], [0.0, 0.0, 9.0], [300.0, 0.0, 9.0]]),
            mark(Kind::Sphere, "/t/a.mrc", &[[150.0, 150.0, 50.0], [190.0, 150.0, 50.0]]),
            mark(Kind::Line, "/t/a.mrc", &[[10.0, 10.0, 10.0], [400.0, 10.0, 10.0]]),
            mark(Kind::Point, "/t/a.mrc", &[[1.0, 1.0, 1.0]]),
            mark(Kind::Line, "/t/zzz.mrc", &[[0.0; 3], [1.0; 3]]),
        ];
        let px = |_: &str| Some(1.0);
        let pre = preview_of(&marks, "/t/a.mrc", Size::Small, &inputs, &sources, &px);
        assert_eq!(pre.iter().map(|p| p.mark).collect::<Vec<_>>(), vec![0, 1, 2]);
        for p in &pre {
            let m = &marks[p.mark];
            assert!(!p.seeds.is_empty() && p.seeds.len() <= MOST_PREVIEW);
            // Margin: a particle's size, or the sphere's radius.
            let margin = if m.kind == Kind::Sphere { 40.0 } else { Size::Small.angstrom() };
            for s in &p.seeds {
                for k in 0..3 {
                    let lo = m.points.iter().map(|q| q[k]).fold(f64::MAX, f64::min) - margin;
                    let hi = m.points.iter().map(|q| q[k]).fold(f64::MIN, f64::max) + margin;
                    assert!(s.pos[k] >= lo && s.pos[k] <= hi, "{:?} {k} {:?}", m.kind, s.pos);
                }
                let n = s.axis.iter().map(|v| v * v).sum::<f64>().sqrt();
                assert!((n - 1.0).abs() < 1e-6);
            }
        }
        // A flipped mark shows reversed arrows at the same places.
        let flipped = vec![Mark { flip: true, ..marks[1].clone() }];
        let b = preview_of(&flipped, "/t/a.mrc", Size::Small, &inputs, &sources, &px);
        assert!(b[0].seeds.iter().zip(&pre[1].seeds).all(|(x, y)| x.pos == y.pos && x.axis.map(|v| -v) == y.axis));
    }

    #[test]
    fn the_preview_is_carried_to_the_look_file() {
        let look = Look { path: "/t/a_look.mrc".into(), scale: 2.0, offset: [10.0, 20.0, 30.0] };
        let sources = vec![source("/t/a.mrc", Some(look))];
        let inputs = vec!["/t/a.mrc".to_string()];
        let m = mark(Kind::Line, "/t/a.mrc", &[[10.0, 20.0, 30.0], [210.0, 20.0, 30.0]]);
        let px = |_: &str| Some(1.0);
        let raw = preview_of(&[m.clone()], "/t/a.mrc", Size::Small, &inputs, &sources, &px);
        let lk = preview_of(&[m], "/t/a_look.mrc", Size::Small, &inputs, &sources, &px);
        assert!(close(lk[0].seeds[0].pos, [0.0, 0.0, 0.0]) && close(raw[0].seeds[0].pos, [10.0, 20.0, 30.0]));
        assert!(close(lk[0].seeds[0].axis, raw[0].seeds[0].axis));
    }

    #[test]
    fn marks_json_round_trips() {
        let dir = std::env::temp_dir().join(format!("tmv-marks-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(load(&dir), Saved::default());
        let saved = Saved {
            marks: vec![mark(Kind::Sphere, "/t/a.mrc", &[[1.0, 2.0, 3.0], [4.0, 5.0, 6.5]]), mark(Kind::Point, "/t/a.mrc", &[[7.0, 8.0, 9.0]])],
            size: Some("large".into()),
        };
        save(&dir, &saved).unwrap();
        assert_eq!(load(&dir), saved);
        let text = std::fs::read_to_string(dir.join("marks.json")).unwrap();
        assert!(text.contains("\"sphere\"") && text.contains("\"point\""));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A tomogram file (zeros) of `n` voxels of `px` Å with a label map beside
    /// it holding a spherical shell of membrane, radius `r` voxels, centred.
    fn shell_file(dir: &Path, name: &str, n: usize, px: f64, r: f64) -> String {
        let path = dir.join(name).to_string_lossy().into_owned();
        crate::tomo::output::write_mrc(&path, &vec![0.0; n * n * n], [n; 3], px, false).unwrap();
        let c = (n as f64 - 1.0) / 2.0;
        let mask: Vec<bool> = (0..n * n * n)
            .map(|i| {
                let (x, y, z) = ((i % n) as f64, (i / n % n) as f64, (i / (n * n)) as f64);
                (((x - c).powi(2) + (y - c).powi(2) + (z - c).powi(2)).sqrt() - r).abs() < 1.5
            })
            .collect();
        crate::membrane::write_labels(&path, [n; 3], &mask, None, px as f32).unwrap();
        path
    }
    fn stroke(points: &[[f64; 3]], cut: bool) -> Stroke {
        Stroke { points: points.to_vec(), cut, width: 0.0 }
    }
    fn membrane(tomogram: &str, strokes: Vec<Stroke>) -> Mark {
        Mark { strokes, ..mark(Kind::Membrane, tomogram, &[]) }
    }
    /// A scribble over the top of the shell (centre 19.5, radius 12).
    fn top() -> Stroke {
        stroke(&[[14.0, 19.0, 31.0], [19.0, 19.0, 31.5], [25.0, 19.0, 31.0]], false)
    }

    #[test]
    fn a_scribble_gives_seeds_on_the_shell_facing_outward_and_flip_reverses_them() {
        let dir = tempfile::tempdir().unwrap();
        let t = shell_file(dir.path(), "a.mrc", 40, 10.0, 12.0);
        let sources = vec![source(&t, None)];
        let inputs = vec![t.clone()];
        let m = membrane(&t, vec![top()]);
        let (d, both, size) = drawn_of(&[m.clone()], &inputs, &sources, &[10.0], Size::Small).unwrap();
        assert!(!both && size == 130.0);
        assert!(d.len() > 15, "{}", d.len());
        let c = [19.5; 3];
        for s in &d {
            assert!((dist(s.pos, c) - 12.0).abs() < 1.5, "{:?}", s.pos);
            let out: f64 = (0..3).map(|k| (s.pos[k] - c[k]) * s.axis[k]).sum::<f64>() / dist(s.pos, c);
            assert!(out > 0.9, "{out}");
        }
        let (f, _, _) = drawn_of(&[Mark { flip: true, ..m.clone() }], &inputs, &sources, &[10.0], Size::Small).unwrap();
        assert!(f.len() == d.len() && d.iter().zip(&f).all(|(a, b)| a.pos == b.pos && a.axis.map(|v| -v) == b.axis));
        assert!(shapes_used(&[m.clone()], 130.0)["membranes"] == 1);
        assert_eq!(route(&[m.clone()]), Route::Shapes);
        assert_eq!(route(&[m, mark(Kind::Point, &t, &[[1.0; 3]])]), Route::Mixed);
    }

    #[test]
    fn a_cut_stroke_ends_the_sheet_and_a_second_scribble_adds_a_membrane() {
        let dir = tempfile::tempdir().unwrap();
        let t = shell_file(dir.path(), "a.mrc", 40, 10.0, 12.0);
        let sources = vec![source(&t, None)];
        let inputs = vec![t.clone()];
        let whole = membrane(&t, vec![top()]);
        let ring: Vec<[f64; 3]> = (0..=48).map(|k| k as f64 / 48.0 * std::f64::consts::TAU).map(|a| [19.5 + 12.0 * a.cos(), 19.5 + 12.0 * a.sin(), 19.5]).collect();
        let cut = membrane(&t, vec![top(), stroke(&ring, true)]);
        let seeds = |m: &Mark| drawn_of(&[m.clone()], &inputs, &sources, &[10.0], Size::Small).unwrap().0;
        let (a, b) = (seeds(&whole), seeds(&cut));
        assert!(a.iter().any(|s| s.pos[2] < 17.0), "the whole shell is taken");
        assert!(!b.is_empty() && b.iter().all(|s| s.pos[2] > 19.0), "the cut keeps the top");
        // A cut alone takes nothing.
        let err = drawn_of(&[membrane(&t, vec![stroke(&ring, true)])], &inputs, &sources, &[10.0], Size::Small).unwrap_err().to_string();
        assert!(err.contains("还没有标够") && err.contains("膜"), "{err}");
    }

    #[test]
    fn a_scribble_beside_the_membrane_or_without_segmentation_says_so() {
        let dir = tempfile::tempdir().unwrap();
        let t = shell_file(dir.path(), "a.mrc", 40, 10.0, 12.0);
        let bare = dir.path().join("b.mrc").to_string_lossy().into_owned();
        crate::tomo::output::write_mrc(&bare, &vec![0.0; 64000], [40; 3], 10.0, false).unwrap();
        for (file, at) in [(&t, [19.5, 19.5, 19.5]), (&bare, [14.0, 19.0, 31.0])] {
            let sources = vec![source(file, None)];
            let inputs = vec![file.clone()];
            let m = membrane(file, vec![stroke(&[at, at], false)]);
            let e = drawn_of(&[m.clone()], &inputs, &sources, &[10.0], Size::Small).unwrap_err().to_string();
            assert!(e.contains("这一笔没有碰到分割出的膜"), "{e}");
            let px = |_: &str| Some(10.0);
            let p = preview_of(&[m], file, Size::Small, &inputs, &sources, &px);
            assert!(p.len() == 1 && p[0].seeds.is_empty() && p[0].voxels == Some(0));
        }
        assert_eq!(paint::status(&t).unwrap()["ready"], true);
        assert_eq!(paint::status(&bare).unwrap()["ready"], false);
        // No strokes yet: nothing to show.
        let px = |_: &str| Some(10.0);
        assert!(preview_of(&[membrane(&t, vec![])], &t, Size::Small, &[t.clone()], &[source(&t, None)], &px).is_empty());
    }

    #[test]
    fn the_preview_of_a_membrane_has_seeds_and_the_voxel_count() {
        let dir = tempfile::tempdir().unwrap();
        let t = shell_file(dir.path(), "a.mrc", 40, 10.0, 12.0);
        let m = membrane(&t, vec![top()]);
        let px = |_: &str| Some(10.0);
        let p = preview_of(&[m], &t, Size::Small, &[t.clone()], &[source(&t, None)], &px);
        assert!(p.len() == 1 && p[0].kind == Kind::Membrane && p[0].voxels.unwrap() > 1000 && (1..=MOST_PREVIEW).contains(&p[0].seeds.len()));
        let json = serde_json::to_value(&p).unwrap();
        assert!(json[0]["kind"] == "membrane" && json[0]["voxels"].as_u64().unwrap() > 1000);
    }

    #[test]
    fn strokes_on_the_look_file_are_carried_to_the_tomogram() {
        let dir = tempfile::tempdir().unwrap();
        // The look file has voxels twice as large; the raw file need not exist for a run's seeds.
        let look_file = shell_file(dir.path(), "a_look.mrc", 40, 20.0, 12.0);
        let raw = dir.path().join("a_raw.mrc").to_string_lossy().into_owned();
        let look = Look { path: look_file.clone(), scale: 2.0, offset: [0.0; 3] };
        let sources = vec![source(&raw, Some(look))];
        let inputs = vec![raw.clone()];
        let m = membrane(&look_file, vec![top()]);
        let (d, _, _) = drawn_of(&[m.clone()], &inputs, &sources, &[10.0], Size::Small).unwrap();
        // Spacing is half a particle (65 Å) in look voxels of 20 Å: more than the shell's 6.5-voxel grid at 10 Å would give 2x apart.
        assert!(d.len() > 15, "{}", d.len());
        for s in &d {
            assert!((dist(s.pos, [39.0; 3]) - 24.0).abs() < 3.0, "{:?}", s.pos);
            assert!((0..3).map(|k| (s.pos[k] - 39.0) * s.axis[k]).sum::<f64>() > 0.0);
        }
        // The preview on the look file stays in its voxels, on the raw file in raw voxels.
        let px = |_: &str| Some(10.0);
        let on_look = preview_of(&[m.clone()], &look_file, Size::Small, &inputs, &sources, &px);
        let on_raw = preview_of(&[m], &raw, Size::Small, &inputs, &sources, &px);
        assert!(dist(on_look[0].seeds[0].pos, [19.5; 3]) < 14.0 && dist(on_raw[0].seeds[0].pos, [39.0; 3]) > 20.0);
    }

    #[test]
    fn highlight_runs_cover_the_shell_on_a_section() {
        let dir = tempfile::tempdir().unwrap();
        let t = shell_file(dir.path(), "a.mrc", 40, 10.0, 12.0);
        let m = membrane(&t, vec![top()]);
        let runs = paint::section_runs(&m, &t, 20).unwrap();
        assert!(!runs.is_empty() && runs.iter().all(|r| r[1] < r[2] && r[0] < 40 && r[2] <= 40));
        // The equator ring: left and right edges of the shell are runs.
        let at_y = runs.iter().filter(|r| r[0] == 20).collect::<Vec<_>>();
        assert!(at_y.iter().any(|r| r[1] <= 8 && r[2] > 7) && at_y.iter().any(|r| r[1] <= 31 && r[2] > 31));
        assert!(paint::section_runs(&m, &t, 3).unwrap().is_empty() && paint::section_runs(&m, &t, 99).unwrap().is_empty());
        assert!(paint::section_runs(&m, "/other.mrc", 20).unwrap().is_empty());
        assert!(paint::section_runs(&Mark { kind: Kind::Surface, ..m }, &t, 20).unwrap().is_empty());
    }

    #[test]
    fn old_marks_load_and_membranes_round_trip() {
        let old = r#"{"marks":[{"kind":"surface","tomogram":"/t/a.mrc","points":[[1,2,3],[4,5,6]]}],"size":"small"}"#;
        let s: Saved = serde_json::from_str(old).unwrap();
        assert!(s.marks[0].strokes.is_empty() && !s.marks[0].flip);
        let m = Mark { flip: true, ..membrane("/t/a.mrc", vec![top(), stroke(&[[1.0, 2.0, 3.0]], true)]) };
        let dir = tempfile::tempdir().unwrap();
        save(dir.path(), &Saved { marks: vec![m.clone()], size: None }).unwrap();
        let back = load(dir.path());
        assert_eq!(back.marks, vec![m]);
        let text = std::fs::read_to_string(dir.path().join("marks.json")).unwrap();
        assert!(text.contains("\"membrane\"") && text.contains("\"cut\": true"));
        // A stroke without `cut` is an ordinary one.
        let m: Mark = serde_json::from_str(r#"{"kind":"membrane","tomogram":"/t","points":[],"strokes":[{"points":[[1,2,3]]}]}"#).unwrap();
        assert!(!m.strokes[0].cut);
    }

    #[test]
    fn painted_examples_stand_in_as_tight_circles_and_old_marks_load() {
        let ring: Vec<[f64; 3]> = (0..=40).map(|k| k as f64 / 40.0 * std::f64::consts::TAU).map(|a| [30.0 + 8.0 * a.cos(), 20.0 + 8.0 * a.sin(), 12.0]).collect();
        let painted = Mark { strokes: vec![Stroke { points: ring, cut: false, width: 3.0 }], deep: true, ..mark(Kind::Paint, "/t/a.mrc", &[]) };
        let circled = mark(Kind::Example, "/t/a.mrc", &[[5.0, 5.0, 5.0], [9.0, 5.0, 5.0]]);
        let unfinished = mark(Kind::Paint, "/t/a.mrc", &[]);
        assert!(example_like(&painted) && example_like(&circled) && !example_like(&unfinished));
        let sources = vec![source("/t/a.mrc", None)];
        let inputs = vec!["/t/a.mrc".to_string()];
        let e = examples_of(&[circled.clone(), painted.clone(), unfinished], &inputs, &sources).unwrap();
        assert_eq!(e.len(), 2);
        assert!(!e[0].painted && e[0].radius == 4.0, "a circle is as it was");
        assert!(e[1].painted && (e[1].at[0] - 30.0).abs() < 0.6 && (e[1].at[1] - 20.0).abs() < 0.6 && e[1].at[2] == 12.0);
        assert!((e[1].radius - 9.5).abs() < 1.2, "{}", e[1].radius);
        // On the look file the circle is carried over with the file's scale.
        let look = Look { path: "/t/a_look.mrc".into(), scale: 2.0, offset: [0.0; 3] };
        let on_look = Mark { tomogram: "/t/a_look.mrc".into(), ..painted.clone() };
        let e2 = examples_of(&[on_look], &["/t/a.mrc".to_string()], &[source("/t/a.mrc", Some(look))]).unwrap();
        assert!((e2[0].radius - 2.0 * e[1].radius).abs() < 1e-6);
        // Painted marks are examples, never a shape to run directly.
        assert!(drawn_of(&[painted.clone()], &inputs, &sources, &[10.0], Size::Small).is_err());
        // What was saved before the brush loads as it did; a painted mark round-trips with its widths.
        let old = r#"{"marks":[{"kind":"example","tomogram":"/t/a.mrc","points":[[1,2,3],[4,5,3]]},{"kind":"membrane","tomogram":"/t/a.mrc","points":[],"strokes":[{"points":[[1,2,3]],"cut":true}]}]}"#;
        let s: Saved = serde_json::from_str(old).unwrap();
        assert!(!s.marks[0].deep && s.marks[1].strokes[0].width == 0.0);
        let dir = tempfile::tempdir().unwrap();
        save(dir.path(), &Saved { marks: vec![painted.clone()], size: None }).unwrap();
        // (JSON keeps floats to about 1e-15, not bit for bit.)
        let back = load(dir.path()).marks;
        assert_eq!((back.len(), back[0].kind, back[0].deep, back[0].strokes.len(), back[0].strokes[0].width), (1, Kind::Paint, true, 1, 3.0));
        assert!(back[0].strokes[0].points.iter().zip(&painted.strokes[0].points).all(|(a, b)| (0..3).all(|i| (a[i] - b[i]).abs() < 1e-9)));
        let text = std::fs::read_to_string(dir.path().join("marks.json")).unwrap();
        assert!(text.contains("\"paint\"") && text.contains("\"width\": 3.0") && text.contains("\"deep\": true"));
        // The highlight of a painted mark on its section.
        let runs = paint::section_runs(&painted, "/t/a.mrc", 12).unwrap();
        assert!(runs.iter().any(|r| r[0] == 20 && r[1] <= 30 && r[2] > 30), "the loop is filled");
        assert!(paint::section_runs(&painted, "/t/a.mrc", 11).unwrap().is_empty() && paint::section_runs(&painted, "/other.mrc", 12).unwrap().is_empty());
    }

    #[test]
    fn marks_on_pick_volume_map_cleanly_to_raw_source() {
        use crate::sta::input::{resolve_all, VolumeDomain};
        use crate::sta::options::{PickOn, PickingOptions};
        use crate::tomo::output::write_mrc;

        let dir = tempfile::tempdir().unwrap();
        let d_raw = [64usize, 64, 48];
        let d_pick = [32usize, 32, 24];
        let mut raw = vec![0f32; d_raw[0] * d_raw[1] * d_raw[2]];
        let mut pick = vec![0f32; d_pick[0] * d_pick[1] * d_pick[2]];
        // Plant an asymmetric blob in both so `--pick-on look` and `--raw` work cleanly.
        for z in 16..28 {
            for y in 20..32 {
                for x in 12..24 {
                    raw[(z * d_raw[1] + y) * d_raw[0] + x] = -4.0;
                }
            }
        }
        for z in 8..14 {
            for y in 10..16 {
                for x in 6..12 {
                    pick[(z * d_pick[1] + y) * d_pick[0] + x] = -4.0;
                }
            }
        }
        let raw_p = dir.path().join("ts_b2.mrc").to_string_lossy().into_owned();
        let pick_p = dir.path().join("ts_b4_icosym.mrc").to_string_lossy().into_owned();
        write_mrc(&raw_p, &raw, d_raw, 4.0, false).unwrap();
        write_mrc(&pick_p, &pick, d_pick, 8.0, false).unwrap();

        let look = Look { path: pick_p.clone(), scale: 2.0, offset: [1.0, 1.0, 0.5] };
        let sources = vec![source(&raw_p, Some(look.clone()))];
        let inputs = vec![raw_p.clone()];

        // 1) `--pick-on look` resolves `pick` to `look` while preserving `FullRaw { raw }`.
        let opts_look = PickingOptions { pick_on: PickOn::Look, ..Default::default() };
        let resolved = resolve_all(&inputs, &sources, &opts_look).unwrap();
        assert_eq!(resolved[0].pick.at.path, pick_p);
        assert_eq!(resolved[0].evidence.raw().unwrap().path(), raw_p);
        assert_eq!(resolved[0].pick.domain, VolumeDomain::Denoised);

        // 2) Example marks drawn on `pick_p` map through `examples_in_resolved` to exact raw coords.
        let m = mark(Kind::Example, &pick_p, &[[10.0, 12.0, 8.0], [14.0, 12.0, 8.0]]);
        let ex = examples_in_resolved(&[m], &inputs, &sources, Some(&resolved), None).unwrap();
        assert_eq!(ex.len(), 1);
        assert_eq!(ex[0].source, 0);
        assert!(close(ex[0].at, [21.0, 25.0, 16.5]), "got {:?}", ex[0].at);
        assert!((ex[0].radius - 8.0).abs() < 1e-9, "got {}", ex[0].radius);

        // 3) Same-grid (scale=1.0) `--pick-on <path>` maps 1:1 even when Source::look is None.
        let pick_same_p = dir.path().join("ts_b2_icosym.mrc").to_string_lossy().into_owned();
        write_mrc(&pick_same_p, &raw, d_raw, 4.0, false).unwrap();
        let sources_nolook = vec![source(&raw_p, None)];
        let opts_same = PickingOptions { pick_path: Some(pick_same_p.clone()), ..Default::default() };
        let res_same = resolve_all(&inputs, &sources_nolook, &opts_same).unwrap();
        let m_same = mark(Kind::Example, &pick_same_p, &[[20.0, 22.0, 18.0], [25.0, 22.0, 18.0]]);
        let ex_same = examples_in_resolved(&[m_same], &inputs, &sources_nolook, Some(&res_same), None).unwrap();
        assert_eq!(ex_same[0].source, 0);
        assert!(close(ex_same[0].at, [20.0, 22.0, 18.0]));
        assert!((ex_same[0].radius - 5.0).abs() < 1e-9);
    }
}
