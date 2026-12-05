//! "Circle a few, find the rest": the user circles two or three examples
//! of whatever is to be averaged, and the program finds everything in the
//! tomograms that looks like them.
//!
//! The program knows nothing about what the thing is: not that it is a
//! particle, a pit of a membrane or a bud, not that it sits on anything.
//! All it has is the picture inside each circle, and each of those
//! pictures is searched for as it is (`search_gpu::search`, every
//! orientation). What follows from the examples and from nothing else:
//!
//! - Sizes. The circles say how large the thing is. When the user circled
//!   things of different sizes, every example is searched for at each of
//!   those sizes (a picture scaled up or down), so the sizes between and
//!   around are found by whichever example comes nearest.
//! - How alike is alike enough. Each example is also found by the pictures
//!   of the other examples, with some score. Things the user calls the same
//!   score that much with each other, so what scores at least as much with
//!   any example counts as one more of them (`Found::alike`). Where the
//!   scores of all places fall into two groups by themselves, the gap
//!   between the groups counts as well (`search::cutoff`), and neither goes
//!   below what chance scores (the control of `project::chance`).
//! - One frame. Every picture was searched for everywhere, so at each
//!   place found the orientation of the first example's picture is known
//!   as well, whichever example found the place: all places are averaged
//!   in the frame of that one picture.
//!
//! The search is made on the tomogram itself with its spectrum flattened
//! (`search::flattened`): as it is, a tomogram's power lies in its slow
//! variations and its membranes, a picture with a piece of membrane in it
//! fits every membrane, and chance scores almost what a true match does.
//! What is cut out and averaged afterwards comes from the tomogram as it is.

use anyhow::{bail, Context, Result};

use super::check_cancel;
use super::project::{binned, chance, cube, cube_fits, nearest_bin, pixel_of, rescale_cube, Found, FEWEST_CIRCLED, Place, Source, BOX, ELONGATION, MOST};
use super::search::{allowed_but, beyond_chance, cutoff, peaks, peaks_with_total, Peak};
use super::refine::Progress;
use crate::spa::geom::{distance, grid, transpose, Mat};

/// One thing the user circled.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Example {
    /// Which of the sources.
    pub source: usize,
    /// The circle's centre, voxels (x, y, z) of `Source::path`.
    pub at: [f64; 3],
    /// The circle's radius, in the same voxels.
    pub radius: f64,
    /// Painted, not circled: the circle is the tight one round the paint, so
    /// it is not drawn in any further (`tightened`).
    pub painted: bool,
}

/// Voxels across the circle in the search: what a search of every
/// orientation can afford, and enough to tell shapes apart (the template
/// search of the cards works at the same sampling).
const ACROSS: f64 = 9.0;
/// Side of the picture searched for.
const N: usize = 16;
/// Side of the picture kept of each example, at twice the sampling of the
/// search, so that it can be brought onto every search grid.
const KEPT: usize = 32;
/// Voxels across the circle in the cubes that are cut and averaged.
pub const SPAN: f64 = 18.0;
/// Circles this close in size (ratio) are one size.
const SAME_SIZE: f64 = 1.15;
/// A circle has to be at least this many voxels of its tomogram across.
const SMALLEST: f64 = 6.0;

/// What the search of the examples gave.
pub struct Circled {
    pub found: Found,
    /// The first example's cube (`BOX`³ at `found.voxel_a`, from the
    /// tomogram itself): what the places are aligned to first.
    pub template: Vec<f32>,
    /// The size the cubes are cut for: the largest circle's diameter, Å.
    pub diameter_a: f64,
    /// The examples' own places in `found.places`.
    pub mine: Vec<usize>,
    /// Which example is the first (`template`, the frame of the average).
    pub first: usize,
    /// Per example, the best score the other examples' pictures have on it
    /// (None: a single example, or the others could not be searched there).
    pub by_others: Vec<Option<f32>>,
    /// When the places were found with the template that tells the examples
    /// from what a first search found (`contrast`): per example, where it
    /// ranked among those when left out (told, plain; shares, 0 the top).
    pub told: Option<Vec<(f64, f64)>>,
    /// How many times as wide as circled the pictures searched for were (1,
    /// or one of `WIDER` when the examples are told by what is around them).
    pub wide: f64,
}

/// The sizes circled: diameters (Å) that differ by more than `SAME_SIZE`,
/// smallest first, and which of them each of `diameters` is.
pub fn sizes(diameters: &[f64]) -> (Vec<f64>, Vec<usize>) {
    let mut order: Vec<usize> = (0..diameters.len()).collect();
    order.sort_by(|a, b| diameters[*a].total_cmp(&diameters[*b]));
    // Groups: (first diameter, members).
    let mut groups: Vec<(f64, Vec<usize>)> = vec![];
    for i in order {
        match groups.last_mut() {
            Some((first, members)) if diameters[i] <= *first * SAME_SIZE => members.push(i),
            _ => groups.push((diameters[i], vec![i])),
        }
    }
    let mut of = vec![0; diameters.len()];
    let mut out = vec![];
    for (k, (_, members)) in groups.iter().enumerate() {
        // The size of a group is the mean of its circles on the scale sizes live on.
        out.push((members.iter().map(|i| diameters[*i].ln()).sum::<f64>() / members.len() as f64).exp());
        members.iter().for_each(|i| of[*i] = k);
    }
    (out, of)
}

/// An `n`³ cube of `v` about `centre` (voxels, a voxel's centre its
/// index), its samples `step` voxels apart, each the mean of 2³ trilinear
/// readings in its own cell. What lies outside the volume takes the mean of
/// what lies inside; None when less than half is inside or all is flat.
/// Zero mean, unit variance.
fn sampled(v: &[f32], dims: [usize; 3], centre: [f64; 3], n: usize, step: f64) -> Option<Vec<f32>> {
    let [nx, ny, _] = dims;
    let at = |x: usize, y: usize, z: usize| v[(z * ny + y) * nx + x] as f64;
    let read = |p: [f64; 3]| -> Option<f64> {
        if (0..3).any(|k| p[k] < 0.0 || p[k] > dims[k] as f64 - 1.0) {
            return None;
        }
        let f = p.map(|x| x.floor());
        let i = [0, 1, 2].map(|k| (f[k] as usize).min(dims[k].saturating_sub(2)));
        let w = [0, 1, 2].map(|k| p[k] - i[k] as f64);
        let mut s = 0.0;
        for c in 0..8 {
            let o = [c & 1, c >> 1 & 1, c >> 2 & 1];
            let q = [0, 1, 2].map(|k| (i[k] + o[k]).min(dims[k] - 1));
            let weight: f64 = (0..3).map(|k| if o[k] == 1 { w[k] } else { 1.0 - w[k] }).product();
            s += weight * at(q[0], q[1], q[2]);
        }
        Some(s)
    };
    let h = (n / 2) as f64;
    let mut out = vec![f32::NAN; n * n * n];
    let (mut sum, mut sq, mut count) = (0f64, 0f64, 0usize);
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let (mut s, mut got) = (0.0, 0);
                for c in 0..8 {
                    let sub = [c & 1, c >> 1 & 1, c >> 2 & 1].map(|b| b as f64 * 0.5 - 0.25);
                    let p: [f64; 3] = std::array::from_fn(|k| centre[k] + ([x, y, z][k] as f64 - h + sub[k]) * step);
                    if let Some(val) = read(p) {
                        s += val;
                        got += 1;
                    }
                }
                if got > 0 {
                    let val = s / got as f64;
                    out[(z * n + y) * n + x] = val as f32;
                    sum += val;
                    sq += val * val;
                    count += 1;
                }
            }
        }
    }
    if count * 2 < out.len() {
        return None;
    }
    let mean = sum / count as f64;
    let sd = (sq / count as f64 - mean * mean).max(0.0).sqrt();
    if sd <= 0.0 {
        return None;
    }
    out.iter_mut().for_each(|x| *x = if x.is_nan() { 0.0 } else { ((*x as f64 - mean) / sd) as f32 });
    Some(out)
}

/// A tomogram as one size is searched in it.
struct Grid {
    v: Vec<f32>,
    dims: [usize; 3],
    /// Voxel, Å.
    voxel_a: f64,
    /// Voxels of the file read per voxel here.
    bin: usize,
    /// Where a centre may lie.
    mask: Vec<bool>,
}

impl Grid {
    /// The image searched for things `size_a` across: the tomogram itself,
    /// binned so the size is about `ACROSS` voxels, its spectrum flattened.
    /// (The clear "look" image is made to be looked at: it has lost the
    /// detail that tells one thing from another once the slow variations
    /// are gone.)
    fn of(s: &Source, size_a: f64) -> Result<Grid> {
        let raw_px = pixel_of(&s.path)?;
        let bin = nearest_bin(raw_px, size_a / ACROSS);
        let (v, dims, voxel_a, bin) = binned(&s.path, bin as f64 * raw_px)?;
        // Gold is looked for where a bead stands out: in voxels much larger
        // than a bead it is averaged away, and this grid is the coarser the
        // wider the search looks.
        let gold: Vec<[usize; 3]> = gold_of(&s.path, raw_px, bin)?.iter().map(|p| p.map(|x| x / bin)).collect();
        let mask = allowed_but(&v, dims, 0.5 * size_a / voxel_a, &gold);
        Ok(Grid { v: super::search::flattened(&v, dims), dims, voxel_a, bin, mask })
    }

    /// A position of the source's tomogram (unbinned voxels) on this grid.
    fn from_raw(&self, p: [f64; 3]) -> [f64; 3] {
        let b = self.bin as f64;
        p.map(|x| (x - (b - 1.0) / 2.0) / b)
    }

    /// A voxel of this grid as a position of the source's tomogram.
    fn to_raw(&self, p: [f64; 3]) -> [f64; 3] {
        let b = self.bin as f64;
        p.map(|x| x * b + (b - 1.0) / 2.0)
    }
}

/// Voxel at which gold is looked for, Å (the search of `project` is at this
/// size, where the rule for gold was measured).
const GOLD_VOXEL: f64 = 16.0;

/// The gold voxels of a tomogram found at about `GOLD_VOXEL`, as positions
/// in voxels of the file; empty when a grid of `bin` is no coarser than
/// that (its own voxels show the gold). Kept per file as it now is: a
/// search opens the same tomogram at several sizes.
fn gold_of(path: &str, raw_px: f64, bin: usize) -> Result<std::sync::Arc<Vec<[usize; 3]>>> {
    type Key = (String, u64, Option<std::time::SystemTime>);
    static KEPT: std::sync::Mutex<Vec<(Key, std::sync::Arc<Vec<[usize; 3]>>)>> = std::sync::Mutex::new(Vec::new());
    let fine = nearest_bin(raw_px, GOLD_VOXEL);
    if fine >= bin {
        return Ok(Default::default());
    }
    let meta = std::fs::metadata(path).ok();
    let key: Key = (path.to_string(), meta.as_ref().map_or(0, |m| m.len()), meta.and_then(|m| m.modified().ok()));
    if let Some(found) = KEPT.lock().unwrap().iter().find(|k| k.0 == key) {
        return Ok(found.1.clone());
    }
    let (v, dims, _, fine) = binned(path, fine as f64 * raw_px)?;
    let gold: Vec<[usize; 3]> = super::search::gold(&v, dims).into_iter().map(|p| p.map(|x| x * fine + fine / 2)).collect();
    eprintln!("sta: {} voxels of gold at {:.1} Å voxels in {path}", gold.len(), fine as f64 * raw_px);
    let gold = std::sync::Arc::new(gold);
    let mut kept = KEPT.lock().unwrap();
    if kept.len() >= 8 {
        kept.remove(0);
    }
    kept.push((key, gold.clone()));
    Ok(gold)
}

/// Side of the picture of a place, pixels.
pub const TILE: usize = 96;
/// How many circle diameters a picture shows, when the circle alone was
/// searched for; as many times more as the pictures searched for were wider
/// (`Found::wide`): the user judges a place by what the program told it by.
pub const TILE_SPAN: f64 = 2.0;

/// Pictures of places for the user to look through: at each of `places`
/// (source, centre and radius in voxels of the source's tomogram) the
/// section the user drew on (X across, Y down, at the place's own height,
/// a few sections thick), from the look tomogram when there is one,
/// `TILE` pixels square and `span` circle diameters wide, grey, its own
/// contrast. None where the place is off the image.
pub fn tiles(sources: &[Source], places: &[(usize, [f64; 3], f64)], span: f64) -> Result<Vec<Option<Vec<u8>>>> {
    let mut out: Vec<Option<Vec<u8>>> = vec![None; places.len()];
    for (i, s) in sources.iter().enumerate() {
        let here: Vec<usize> = (0..places.len()).filter(|k| places[*k].0 == i).collect();
        if here.is_empty() {
            continue;
        }
        check_cancel()?;
        let (path, look) = match &s.look {
            Some(l) => (l.path.as_str(), Some(l)),
            None => (s.path.as_str(), None),
        };
        let px = pixel_of(path)?;
        let in_file = |p: [f64; 3]| -> [f64; 3] {
            match look {
                Some(l) => std::array::from_fn(|k| (p[k] - l.offset[k]) / l.scale),
                None => p,
            }
        };
        let scale = look.map_or(1.0, |l| l.scale);
        // Read no finer than the smallest picture's pixels.
        let smallest = here.iter().map(|k| places[*k].2 / scale).fold(f64::MAX, f64::min);
        let bin = ((2.0 * span * smallest / TILE as f64).floor() as usize).max(1);
        let (v, dims, _, bin) = binned(path, bin as f64 * px)?;
        let b = bin as f64;
        let at = |x: usize, y: usize, z: usize| v[(z * dims[1] + y) * dims[0] + x] as f64;
        for k in here {
            let (_, centre, radius) = places[k];
            let c = in_file(centre).map(|x| (x - (b - 1.0) / 2.0) / b);
            let r = radius / scale / b;
            let step = 2.0 * span * r / TILE as f64;
            let thick = ((0.15 * r).round() as isize).max(0);
            let z0 = c[2].round() as isize;
            let mut grey: Vec<Option<f64>> = Vec::with_capacity(TILE * TILE);
            for j in 0..TILE {
                for i in 0..TILE {
                    let (x, y) = (c[0] + (i as f64 - TILE as f64 / 2.0 + 0.5) * step, c[1] + (j as f64 - TILE as f64 / 2.0 + 0.5) * step);
                    if x < 0.0 || y < 0.0 || x > dims[0] as f64 - 1.0 || y > dims[1] as f64 - 1.0 {
                        grey.push(None);
                        continue;
                    }
                    let (x0, y0) = ((x.floor() as usize).min(dims[0] - 2), (y.floor() as usize).min(dims[1] - 2));
                    let (fx, fy) = (x - x0 as f64, y - y0 as f64);
                    let (mut sum, mut count) = (0.0, 0);
                    for dz in -thick..=thick {
                        let z = z0 + dz;
                        if z < 0 || z >= dims[2] as isize {
                            continue;
                        }
                        let z = z as usize;
                        sum += (1.0 - fx) * (1.0 - fy) * at(x0, y0, z) + fx * (1.0 - fy) * at(x0 + 1, y0, z) + (1.0 - fx) * fy * at(x0, y0 + 1, z) + fx * fy * at(x0 + 1, y0 + 1, z);
                        count += 1;
                    }
                    grey.push((count > 0).then(|| sum / count as f64));
                }
            }
            let mut known: Vec<f64> = grey.iter().flatten().copied().collect();
            if known.len() * 2 < grey.len() {
                continue;
            }
            known.sort_by(f64::total_cmp);
            let (lo, hi) = (known[known.len() / 100], known[known.len() - 1 - known.len() / 100]);
            let mid = known[known.len() / 2];
            let span = (hi - lo).max(1e-9);
            out[k] = Some(grey.iter().map(|x| (255.0 * (x.unwrap_or(mid) - lo) / span).clamp(0.0, 255.0) as u8).collect());
        }
    }
    Ok(out)
}

/// A place before it is put on the grid of the cubes.
#[derive(Clone, Copy, Debug)]
struct Seen {
    source: usize,
    /// Unbinned voxels of the source's tomogram.
    at: [f64; 3],
    /// The radius of the thing there, in the same voxels.
    radius: f64,
    score: f32,
    turn: usize,
    like: usize,
    size: usize,
    /// Which row of the turns every example's picture has here (find_at).
    key: usize,
}

/// Of `all`, best first, those not within touching distance of a better
/// one (or of one of `first`, which all stay).
fn apart(first: Vec<Seen>, mut all: Vec<Seen>) -> Vec<Seen> {
    all.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut out = first;
    // Looked up by cells of the largest radius.
    let cell = out.iter().chain(&all).map(|s| s.radius).fold(1.0, f64::max) * 2.0;
    let key = |s: &Seen| (s.source, s.at.map(|x| (x / cell).floor() as i64));
    let mut held: std::collections::HashMap<(usize, [i64; 3]), Vec<usize>> = Default::default();
    for (i, s) in out.iter().enumerate() {
        held.entry(key(s)).or_default().push(i);
    }
    for s in all {
        let (src, k) = key(&s);
        let mut free = true;
        'cells: for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    for j in held.get(&(src, [k[0] + dx, k[1] + dy, k[2] + dz])).into_iter().flatten() {
                        let o = &out[*j];
                        let d = (0..3).map(|a| (o.at[a] - s.at[a]).powi(2)).sum::<f64>().sqrt();
                        if d < 0.9 * (o.radius + s.radius) {
                            free = false;
                            break 'cells;
                        }
                    }
                }
            }
        }
        if free {
            held.entry((src, k)).or_default().push(out.len());
            out.push(s);
        }
    }
    out
}

/// The score that parts what is like the examples from the rest. `gap`:
/// where the scores fall into two groups; `alike`: what the examples score
/// with each other; `noise`: the best chance scored; `chance`: where the
/// scores pass what chance scores, when they do.
pub fn limit(gap: Option<f32>, alike: Option<f32>, noise: Option<f32>, chance: Option<f32>) -> Option<f32> {
    // Examples that are no more alike than chance say nothing.
    let alike = alike.filter(|a| noise.is_none_or(|n| *a > n));
    match (gap, alike) {
        (Some(g), Some(a)) => Some(g.min(a)),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => chance,
    }
}

/// The circles are also searched for this many times as wide.
const WIDER: [f64; 2] = [2.0, 3.0];
/// A wider circle is used when the worst example, left out, ranks within
/// this share of all places found with it,
const SURE: f64 = 0.1;
/// and this many times better than with the circle as drawn.
const CLEARLY: f64 = 3.0;
/// The wider circles are tried only when, as drawn, the worst example left
/// out ranks beyond this share: the examples do not find each other by what
/// is in their circles. Where they do, a wider circle that ranks them still
/// better finds far fewer of the rest (measured: three ribosomes rank 0.126
/// as circled and 0.026 at three times the circle, which then keeps 34
/// places where the circles as drawn keep 540, 88% of them ribosomes; three
/// crowns on a membrane rank 0.392 as circled and 0.037 at twice).
const LOST: f64 = 0.25;

/// What a search with the examples' pictures gave.
struct Pass {
    /// The examples' pictures (`KEPT`³) and their circles' diameters, Å.
    pictures: Vec<Vec<f32>>,
    diameters: Vec<f64>,
    sizes_a: Vec<f64>,
    /// (score, turn, size) of picture a at example b.
    cross: Vec<Vec<Option<(f32, usize, usize)>>>,
    first: usize,
    by_others: Vec<Option<f32>>,
    alike: Option<f32>,
    by_chance: Vec<(f32, f64)>,
    /// The voxels searched at, Å.
    searched: Vec<f64>,
    /// The examples as places, and everything found, the examples first.
    own: Vec<Seen>,
    all: Vec<Seen>,
    truncations: Vec<super::project::Truncation>,
}

impl Pass {
    /// Where the worst example ranks among all the places found, by what
    /// the other examples' pictures score at it (a share, 0 the top; 1 with
    /// a single example or one the others have no score at).
    fn worst(&self) -> f64 {
        let k = self.own.len();
        let rest = &self.all[k..];
        if k < 2 || rest.is_empty() {
            return 1.0;
        }
        self.by_others.iter().map(|s| s.map_or(1.0, |s| rest.iter().filter(|p| p.score >= s).count() as f64 / rest.len() as f64)).fold(0.0, f64::max)
    }
}

/// The search of every source with every example's picture (`probes`: those
/// made already).
#[allow(clippy::too_many_arguments)]
fn first_pass(dev: &burn::tensor::Device, sources: &[Source], examples: &[Example], raw_px: &[f64], turns: &[Mat], by: f64, mut probes: Vec<Probe>, progress: Progress) -> Result<Pass> {
    let k = examples.len();
    let diameters: Vec<f64> = examples.iter().map(|e| 2.0 * e.radius * raw_px[e.source]).collect();
    let (sizes_a, size_of) = sizes(&diameters);

    // The examples' pictures, one tomogram in memory at a time.
    progress("extracting examples", 0, k);
    let mut pictures: Vec<Vec<f32>> = vec![];
    // Each from the flattened tomogram it is searched in: `KEPT`³ with the
    // circle `SPAN` voxels across.
    let mut home: Option<((usize, usize), Grid)> = None;
    for (i, e) in examples.iter().enumerate() {
        check_cancel()?;
        let key = (e.source, size_of[i]);
        if home.as_ref().is_none_or(|h| h.0 != key) {
            home = Some((key, Grid::of(&sources[e.source], sizes_a[key.1])?));
        }
        let g = &home.as_ref().unwrap().1;
        let p = sampled(&g.v, g.dims, g.from_raw(e.at), KEPT, diameters[i] / SPAN / g.voxel_a);
        pictures.push(p.with_context(|| format!("circle {} is mostly outside the tomogram: draw it inside the tomogram", i + 1))?);
        progress("extracting examples", i + 1, k);
    }
    drop(home);
    // The picture of example `e` on a grid of `voxel` Å for things `size` Å
    // across: scaled so that its own circle is that size.
    let scaled = |e: usize, size: f64, voxel: f64| rescale_cube(&pictures[e], KEPT, diameters[e] / SPAN, N, voxel * diameters[e] / size);

    let total = sources.len() * sizes_a.len() * (k + 1);
    let mut done = 0;
    let mut seen: Vec<Seen> = vec![];
    let mut by_chance: Vec<(f32, f64)> = vec![];
    // (score, turn, size) of picture a at example b.
    let mut cross: Vec<Vec<Option<(f32, usize, usize)>>> = vec![vec![None; k]; k];
    let mut searched: Vec<f64> = vec![];
    // Per place seen, the turn at which each example's picture fits there.
    let mut fits: Vec<Vec<u32>> = vec![];
    let mut truncations: Vec<super::project::Truncation> = vec![];
    for (i, s) in sources.iter().enumerate() {
        for (z, size) in sizes_a.iter().enumerate() {
            check_cancel()?;
            let g = Grid::of(s, *size)?;
            let mut founds = vec![];
            searched.push(g.voxel_a);
            let radius = (0.5 * size / g.voxel_a).min(N as f64 / 2.0 - 2.0);
            let to_raw = (g.to_raw([1.0, 0.0, 0.0])[0] - g.to_raw([0.0; 3])[0]).abs();
            for e in 0..k {
                check_cancel()?;
                let stage = format!("finding things like the examples {}/{}", done + 1, total);
                let picture = scaled(e, *size, g.voxel_a);
                // Searched for already when the size was measured (`tightened`)?
                let found = match probes.iter().position(|p| (p.source, p.size, p.example) == (i, z, e) && p.found.dims == g.dims) {
                    Some(at) => probes.swap_remove(at).found,
                    None => super::search_gpu::search(dev, &g.v, g.dims, &picture, N, radius, s.tilts, turns, Some(&g.mask), &|a, b| progress(&stage, a, b))?,
                };
                done += 1;
                // What this picture scores at each example of this tomogram:
                // the best within half a radius of the circle's centre.
                for (b, x) in examples.iter().enumerate().filter(|(_, x)| x.source == i) {
                    let c = g.from_raw(x.at);
                    let reach = (0.5 * radius).ceil() as isize;
                    let mut best: Option<(f32, usize)> = None;
                    for dz in -reach..=reach {
                        for dy in -reach..=reach {
                            for dx in -reach..=reach {
                                let q = [c[0].round() as isize + dx, c[1].round() as isize + dy, c[2].round() as isize + dz];
                                if (0..3).any(|a| q[a] < 0 || q[a] >= g.dims[a] as isize) {
                                    continue;
                                }
                                let at = (q[2] as usize * g.dims[1] + q[1] as usize) * g.dims[0] + q[0] as usize;
                                let score = found.score[at];
                                if score != f32::MIN && best.is_none_or(|b| score > b.0) {
                                    best = Some((score, found.turn[at] as usize));
                                }
                            }
                        }
                    }
                    if let Some((score, turn)) = best {
                        if cross[e][b].is_none_or(|c| score > c.0) {
                            cross[e][b] = Some((score, turn, z));
                        }
                    }
                }
                founds.push(found);
            }
            // The places each picture found, and how every picture stands
            // there: its turn where it fits best within a quarter radius.
            let reach = (0.25 * radius).ceil() as isize;
            let stands = |f: &super::search::Found, c: [usize; 3]| -> u32 {
                let mut best = (f32::MIN, 0);
                for dz in -reach..=reach {
                    for dy in -reach..=reach {
                        for dx in -reach..=reach {
                            let q = [c[0] as isize + dx, c[1] as isize + dy, c[2] as isize + dz];
                            if (0..3).any(|a| q[a] < 0 || q[a] >= g.dims[a] as isize) {
                                continue;
                            }
                            let at = (q[2] as usize * g.dims[1] + q[1] as usize) * g.dims[0] + q[0] as usize;
                            if f.score[at] > best.0 {
                                best = (f.score[at], f.turn[at]);
                            }
                        }
                    }
                }
                best.1
            };
            for (e, found) in founds.iter().enumerate() {
                // Things stand as close to each other as their circles allow,
                // however wide the picture searched for is.
                let (got_peaks, total_peaks) = peaks_with_total(found, 1.8 * radius / by, MOST);
                super::project::record_truncation(&mut truncations, total_peaks, got_peaks.len(), format!("circled:source_{i}:example_{e}:MOST"));
                for p in got_peaks {
                    seen.push(Seen { source: i, at: g.to_raw(p.pos.map(|x| x as f64)), radius: radius * to_raw / by, score: p.score, turn: p.turn, like: e, size: z, key: fits.len() });
                    fits.push(founds.iter().map(|f| stands(f, p.pos)).collect());
                }
            }
            drop(founds);
            // What chance scores on this grid, with a picture of this size.
            let stage = format!("finding things like the examples {}/{} (control)", done + 1, total);
            let e = size_of.iter().position(|x| *x == z).unwrap_or(0);
            let control = chance(dev, &g.v, g.dims, &g.mask, &scaled(e, *size, g.voxel_a), N, radius, s.tilts, turns, &|a, b| progress(&stage, a, b))?;
            done += 1;
            // Every picture had its chances here.
            by_chance.extend(control.into_iter().map(|(score, each)| (score, each * k as f64)));
        }
    }

    // How alike the examples are to each other.
    let by_others: Vec<Option<f32>> = (0..k).map(|b| (0..k).filter(|a| *a != b).filter_map(|a| cross[a][b].map(|c| c.0)).reduce(f32::max)).collect();
    let alike = by_others.iter().copied().collect::<Option<Vec<f32>>>().and_then(|v| v.into_iter().reduce(f32::min));
    // The first example: the one whose picture finds the others best. Every
    // place is given the turn at which that picture fits it, so all stand
    // in one frame whichever example found them.
    let first = (0..k)
        .max_by(|a, b| {
            let sum = |e: usize| (0..k).filter(|x| *x != e).map(|x| cross[e][x].map_or(0.0, |c| c.0)).sum::<f32>();
            sum(*a).total_cmp(&sum(*b))
        })
        .unwrap_or(0);
    let nearest = |r: &Mat| (0..turns.len()).min_by(|a, b| distance(&turns[*a], r).total_cmp(&distance(&turns[*b], r))).unwrap_or(0);
    let upright = nearest(&super::IDENTITY);
    seen.iter_mut().for_each(|s| s.turn = fits[s.key][first] as usize);

    // The examples themselves stay whatever they score; the rest best first.
    let own: Vec<Seen> = examples
        .iter()
        .enumerate()
        .map(|(e, x)| Seen { source: x.source, at: x.at, radius: x.radius / by, score: f32::MAX, turn: cross[first][e].map_or(upright, |c| c.1), like: e, size: size_of[e], key: usize::MAX })
        .collect();
    let all = apart(own.clone(), seen);
    Ok(Pass { pictures, diameters, sizes_a, cross, first, by_others, alike, by_chance, searched, own, all, truncations })
}

/// Everything in `sources` that looks like one of `examples`.
pub fn find(dev: &burn::tensor::Device, sources: &[Source], examples: &[Example], progress: Progress) -> Result<Circled> {
    find_at(dev, sources, examples, &grid(30.0), progress)
}

/// `find` with the orientations searched given (`find`: `grid(30.0)`, which
/// `Place::turn` indexes everywhere else).
fn find_at(dev: &burn::tensor::Device, sources: &[Source], examples: &[Example], turns: &[Mat], progress: Progress) -> Result<Circled> {
    if sources.is_empty() {
        bail!("no tomogram");
    }
    if examples.is_empty() {
        bail!("first paint (or circle) 2 to 3 of the things to find as examples");
    }
    if let Some(e) = examples.iter().find(|e| e.source >= sources.len()) {
        bail!("the tomogram of the circle (number {}) is not among the tomograms to search", e.source + 1);
    }
    if examples.iter().any(|e| 2.0 * e.radius < SMALLEST) {
        bail!("one example is too small: paint (or circle) the whole of the thing to find");
    }
    let k = examples.len();
    let raw_px: Vec<f64> = sources.iter().map(|s| pixel_of(&s.path)).collect::<Result<_>>()?;
    // A circle drawn wide around a compact thing is drawn in to the thing.
    let as_drawn = sizes(&examples.iter().map(|e| 2.0 * e.radius * raw_px[e.source]).collect::<Vec<_>>()).0;
    let (examples, probes) = tightened(dev, sources, examples, &raw_px, turns, progress)?;
    let examples = &examples[..];
    let diameters: Vec<f64> = examples.iter().map(|e| 2.0 * e.radius * raw_px[e.source]).collect();
    let (sizes_a, _) = sizes(&diameters);
    // What the user circled, where a circle was drawn in (said beside the size found).
    let drawn_a = if as_drawn.len() == sizes_a.len() && as_drawn != sizes_a { as_drawn } else { vec![] };
    let diameter_a = *sizes_a.last().unwrap();

    // With what is around it, when that is what tells it: a thing is often
    // known by where it sits (the mouth of a pocket in a membrane) more than
    // by itself. The circles made `WIDER` are searched for as well (a small
    // share of the work: the voxels are as much larger), and a width at
    // which the examples find each other clearly better is the one used.
    let mut pass = first_pass(dev, sources, examples, &raw_px, turns, 1.0, probes, progress)?;
    let mut wide = 1.0;
    let plain = pass.worst();
    if k >= 2 && plain <= LOST {
        eprintln!("sta: left out, the worst example ranks {plain:.3} as circled: found by what is in the circles");
    }
    if k >= 2 && plain > LOST {
        for by in WIDER {
            check_cancel()?;
            let wider: Vec<Example> = examples.iter().map(|e| Example { radius: e.radius * by, ..*e }).collect();
            // Said first, so the count that follows reads as the count of this second search.
            let label = |s: &str, a: usize, b: usize| progress(&format!("not recognised from the circles alone, searching again with {by}x the surroundings: {s}"), a, b);
            match first_pass(dev, sources, &wider, &raw_px, turns, by, vec![], &label) {
                Ok(p) => {
                    eprintln!("sta: left out, the worst example ranks {:.3} as circled and {:.3} with {by} times the circle", plain, p.worst());
                    if p.worst() <= SURE && p.worst() * CLEARLY <= plain && p.worst() < pass.worst() {
                        pass = p;
                        wide = by;
                    }
                }
                Err(e) => {
                    check_cancel()?;
                    eprintln!("sta: not searched with {by} times the circle ({e:#})");
                }
            }
        }
    }
    let Pass { pictures, diameters, sizes_a: sizes_searched, cross, first, by_others, alike, mut by_chance, searched, own, mut all, truncations } = pass;
    let frames: Vec<Mat> = vec![super::IDENTITY; k];
    // What the examples have that the best of the rest have not, when they
    // have it (`contrast`): searched for once more, in place of the above.
    let again = told(dev, sources, k, &pictures, &diameters, &sizes_searched, &cross, first, &all[k..], turns, progress)?;
    let (alike, told) = match again {
        Some((seen, control, ranks)) => {
            all = apart(own, seen);
            by_chance = control;
            (None, Some(ranks))
        }
        None => (alike, None),
    };
    let rest: Vec<Peak> = all[k..].iter().map(|s| Peak { pos: [0; 3], score: s.score, turn: s.turn }).collect();
    let noise = by_chance.iter().map(|c| c.0).reduce(f32::max);
    let limit = limit(cutoff(&rest), alike, noise, beyond_chance(&rest, &by_chance));
    // An example scores what the others' pictures give it; a single one
    // (or one the others cannot reach, or after `told`) leads the list.
    let top = rest.first().map_or(1.0, |p| p.score);
    for e in 0..k {
        all[e].score = by_others[e].filter(|_| told.is_none()).unwrap_or(top).min(1.0);
    }

    let (places, mine, voxel_a, template) = on_grids(sources, examples, &raw_px, &all, first, diameter_a)?;
    let found = Found {
        places,
        limit,
        noise,
        voxel_a,
        searched: "raw".to_string(),
        search_voxel_a: searched.first().copied(),
        frames,
        sizes_a,
        alike,
        wide,
        drawn_a,
        truncations,
    };
    Ok(Circled { found, template, diameter_a, mine, first, by_others, told, wide })
}

/// The places `all` (the first ones the examples themselves) on the grids
/// the cubes are cut on (as `project::cut_places` bins), best first: the
/// places, which of them are the examples, the voxel of the cubes (Å) and
/// the first example's cube.
fn on_grids(sources: &[Source], examples: &[Example], raw_px: &[f64], all: &[Seen], first: usize, diameter_a: f64) -> Result<(Vec<Place>, Vec<usize>, f64, Vec<f32>)> {
    let k = examples.len();
    let px = raw_px[examples[first].source];
    let voxel_a = px * ((diameter_a / SPAN / px).round()).max(1.0);
    let mut places: Vec<(Place, bool)> = vec![];
    let mut template = None;
    for (i, s) in sources.iter().enumerate() {
        check_cancel()?;
        let img = crate::tomo::pipeline::open(&s.path)?;
        let info = img.info();
        let bin = ((voxel_a / raw_px[i]).round() as usize).max(1);
        let dims = [info.width / bin, info.height / bin, info.size_z / bin];
        let on_grid = |at: [f64; 3]| at.map(|x| ((x - (bin as f64 - 1.0) / 2.0) / bin as f64).round().max(0.0) as usize);
        for (n, p) in all.iter().enumerate().filter(|(_, p)| p.source == i) {
            let c = on_grid(p.at);
            if cube_fits(dims, c, BOX) {
                places.push((Place { source: i, c, bin, turn: p.turn, score: p.score, like: p.like as u8, size: p.size as u8 }, n < k));
            }
        }
        if examples[first].source == i {
            let (v, dims, _, _) = binned(&s.path, voxel_a)?;
            template = cube(&v, dims, on_grid(examples[first].at));
        }
    }
    let template = template.context("a circled example is too close to the edge of the tomogram: circle one farther from the edge")?;
    places.sort_by(|a, b| b.0.score.total_cmp(&a.0.score));
    let mine: Vec<usize> = (0..places.len()).filter(|i| places[*i].1).collect();
    Ok((places.into_iter().map(|p| p.0).collect(), mine, voxel_a, template))
}

/// What was circled and nothing else, as places to average: for the user
/// who has gone through the tomograms and circled every one (a few dozen
/// things seen by eye are sooner circled than found). Nothing is searched
/// for; every place stands upright, and the average finds the orientations
/// (`project::run_places`). The circles are taken as drawn.
pub fn given(sources: &[Source], examples: &[Example]) -> Result<Circled> {
    if sources.is_empty() {
        bail!("no tomogram");
    }
    if let Some(e) = examples.iter().find(|e| e.source >= sources.len()) {
        bail!("the tomogram of the circle (number {}) is not among the tomograms to search", e.source + 1);
    }
    if examples.iter().any(|e| 2.0 * e.radius < SMALLEST) {
        bail!("one example is too small: paint (or circle) the whole of the thing to find");
    }
    if examples.len() < FEWEST_CIRCLED {
        bail!("only {} examples marked, too few: averaging just the painted (circled) ones needs at least {FEWEST_CIRCLED}", examples.len());
    }
    let k = examples.len();
    let raw_px: Vec<f64> = sources.iter().map(|s| pixel_of(&s.path)).collect::<Result<_>>()?;
    let diameters: Vec<f64> = examples.iter().map(|e| 2.0 * e.radius * raw_px[e.source]).collect();
    let (sizes_a, size_of) = sizes(&diameters);
    let diameter_a = *sizes_a.last().unwrap();
    let turns = grid(30.0);
    let upright = (0..turns.len()).min_by(|a, b| distance(&turns[*a], &super::IDENTITY).total_cmp(&distance(&turns[*b], &super::IDENTITY))).unwrap_or(0);
    // All of one kind, each its own example.
    let all: Vec<Seen> = examples.iter().enumerate().map(|(e, x)| Seen { source: x.source, at: x.at, radius: x.radius, score: 1.0, turn: upright, like: 0, size: size_of[e], key: usize::MAX }).collect();
    let (places, mine, voxel_a, template) = on_grids(sources, examples, &raw_px, &all, 0, diameter_a)?;
    if places.len() < FEWEST_CIRCLED {
        bail!("only {} of the circled things are far enough from the edge of the tomogram, too few (at least {FEWEST_CIRCLED} needed)", places.len());
    }
    let found = Found { places, limit: Some(1.0), noise: None, voxel_a, searched: "raw".to_string(), search_voxel_a: None, frames: vec![super::IDENTITY], sizes_a, alike: None, wide: 1.0, drawn_a: vec![], truncations: vec![] };
    Ok(Circled { found, template, diameter_a, mine, first: 0, by_others: vec![None; k], told: None, wide: 1.0 })
}

/// Places the probe of `tightened` averages.
const PROBE: usize = 60;

/// A search `tightened` made that `first_pass` would make again: the
/// picture of example `example` in tomogram `source` at size `size`.
struct Probe {
    source: usize,
    size: usize,
    example: usize,
    found: super::search::Found,
}

/// The examples with their circles drawn in to the thing itself, where the
/// thing is a compact body smaller than its circle. A circle is as wide as
/// the hand drew it, and everything follows from its size: the sampling of
/// the search, how much of the surroundings the picture holds, the masks of
/// the average (measured: three ribosomes circled at 347 Å give 372 places
/// and 29.5 Å, at 260 Å 549 places and 26.8 Å). Per size circled, the first
/// example's picture is searched for in its own tomogram, the best `PROBE`
/// places are aligned and averaged, and the dark body in that average is
/// measured (`project::probed`). What is no single compact body (a layer, a
/// line, several pieces) keeps its circle. With the examples come the
/// searches made, when no circle changed: `first_pass` need not repeat them.
fn tightened(dev: &burn::tensor::Device, sources: &[Source], examples: &[Example], raw_px: &[f64], turns: &[Mat], progress: Progress) -> Result<(Vec<Example>, Vec<Probe>)> {
    let diameters: Vec<f64> = examples.iter().map(|e| 2.0 * e.radius * raw_px[e.source]).collect();
    let (sizes_a, size_of) = sizes(&diameters);
    let mut out = examples.to_vec();
    let mut probes: Vec<Probe> = vec![];
    let mut drawn_in = false;
    for (z, size) in sizes_a.iter().enumerate() {
        check_cancel()?;
        let Some(e) = (0..examples.len()).find(|i| size_of[*i] == z && !examples[*i].painted) else { continue };
        let x = examples[e];
        let s = &sources[x.source];
        let stage = format!("measuring size {}/{}", z + 1, sizes_a.len());
        // The best places of the first example's picture in its own tomogram,
        // on the grid the cubes are cut on.
        let px = raw_px[x.source];
        let voxel_a = px * (size / SPAN / px).round().max(1.0);
        let bin = ((voxel_a / px).round() as usize).max(1);
        let places: Vec<Place> = {
            let g = Grid::of(s, *size)?;
            let Some(picture) = sampled(&g.v, g.dims, g.from_raw(x.at), KEPT, diameters[e] / SPAN / g.voxel_a) else { continue };
            let picture = rescale_cube(&picture, KEPT, diameters[e] / SPAN, N, g.voxel_a * diameters[e] / size);
            let radius = (0.5 * size / g.voxel_a).min(N as f64 / 2.0 - 2.0);
            let found = super::search_gpu::search(dev, &g.v, g.dims, &picture, N, radius, s.tilts, turns, Some(&g.mask), &|a, b| progress(&stage, a, b))?;
            let img = crate::tomo::pipeline::open(&s.path)?;
            let info = img.info();
            let dims = [info.width / bin, info.height / bin, info.size_z / bin];
            let places = peaks(&found, 1.8 * radius, PROBE)
                .iter()
                .filter_map(|p| {
                    let c = g.to_raw(p.pos.map(|x| x as f64)).map(|x| ((x - (bin as f64 - 1.0) / 2.0) / bin as f64).round().max(0.0) as usize);
                    cube_fits(dims, c, BOX).then_some(Place { source: x.source, c, bin, turn: p.turn, score: p.score, like: 0, size: 0 })
                })
                .collect();
            probes.push(Probe { source: x.source, size: z, example: e, found });
            places
        };
        // Measured in their average once they are aligned: as they lie, the
        // average is as wide as the thing at its widest, and blurred.
        let count = places.len();
        let probe = Found { places, limit: None, noise: None, voxel_a, searched: "raw".to_string(), search_voxel_a: None, frames: vec![super::IDENTITY], sizes_a: vec![*size], alike: None, wide: 1.0, drawn_a: vec![], truncations: vec![] };
        let Some((across, blobs, elongation)) = super::project::probed(dev, sources, &probe, *size, &|_, a, b| progress(&stage, a, b))? else { continue };
        let measured = across * voxel_a;
        eprintln!("sta: circled at {size:.0} Å; the body in the aligned average of the best {count} is {measured:.0} Å across (pieces {blobs}, elongation {elongation:.2})");
        if blobs == 1 && elongation < ELONGATION && measured * SAME_SIZE < *size {
            let by = (measured / size).max(0.5);
            for i in (0..examples.len()).filter(|i| size_of[*i] == z && !examples[*i].painted) {
                out[i].radius = (examples[i].radius * by).max(SMALLEST / 2.0);
            }
            drawn_in = true;
        }
    }
    // With a circle drawn in the sizes are other ones: nothing searched here is searched for again.
    if drawn_in {
        probes.clear();
    }
    Ok((out, probes))
}

/// The most places of a first search taken as look-alikes.
const ALIKE_MOST: usize = 3000;

/// The search made again with the template that tells the examples from
/// `rest`, the places a first search found (best first, each with the turn
/// at which the first example's picture fits it): the places it finds, what
/// chance scores with it, and how the examples ranked when left out. None
/// when there is nothing to tell (`contrast::tell`).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn told(
    dev: &burn::tensor::Device,
    sources: &[Source],
    k: usize,
    pictures: &[Vec<f32>],
    diameters: &[f64],
    sizes_a: &[f64],
    cross: &[Vec<Option<(f32, usize, usize)>>],
    first: usize,
    rest: &[Seen],
    turns: &[Mat],
    progress: Progress,
) -> Result<Option<(Vec<Seen>, Vec<(f32, f64)>, Vec<(f64, f64)>)>> {
    use super::cc::rotate;
    if rest.len() > ALIKE_MOST {
        eprintln!("sta: warning: truncated look-alike candidates from {} to {} at circled:told:ALIKE_MOST", rest.len(), ALIKE_MOST);
    }
    let rest = &rest[..rest.len().min(ALIKE_MOST)];
    if k < 2 || rest.len() < super::contrast::FEWEST {
        return Ok(None);
    }
    // All pictures in the first example's frame, the circle `ACROSS` voxels
    // across. Picture a fits at example b turned by `cross[a][b]`.
    let ours: Vec<Vec<f32>> = (0..k)
        .filter_map(|e| {
            let turn = if e == first { super::IDENTITY } else { turns[cross[first][e]?.1] };
            let picture = rescale_cube(&pictures[e], KEPT, diameters[e] / SPAN, N, diameters[e] / ACROSS);
            Some(rotate(&picture, N, &transpose(&turn)))
        })
        .collect();
    let mut others: Vec<(usize, Vec<f32>)> = vec![];
    for (i, s) in sources.iter().enumerate() {
        for (z, size) in sizes_a.iter().enumerate() {
            let here: Vec<usize> = (0..rest.len()).filter(|j| rest[*j].source == i && rest[*j].size == z).collect();
            if here.is_empty() {
                continue;
            }
            check_cancel()?;
            progress("checking how the found ones differ from the examples", i, sources.len());
            let g = Grid::of(s, *size)?;
            let step = size / ACROSS / g.voxel_a;
            for j in here {
                if let Some(p) = sampled(&g.v, g.dims, g.from_raw(rest[j].at), N, step) {
                    others.push((j, rotate(&p, N, &transpose(&turns[rest[j].turn]))));
                }
            }
        }
    }
    others.sort_by_key(|o| o.0);
    let others: Vec<Vec<f32>> = others.into_iter().map(|o| o.1).collect();
    let Some(t) = super::contrast::tell(&ours, &others, N, ACROSS / 2.0) else { return Ok(None) };
    eprintln!("sta: left out, the examples rank {:?} among {} places found (with what tells them, with the plain mean); holds: {}", t.ranks, others.len(), t.holds);
    if !t.holds {
        return Ok(None);
    }
    let mut seen: Vec<Seen> = vec![];
    let mut by_chance: Vec<(f32, f64)> = vec![];
    let total = sources.len() * sizes_a.len() * 2;
    let mut done = 0;
    for (i, s) in sources.iter().enumerate() {
        for (z, size) in sizes_a.iter().enumerate() {
            check_cancel()?;
            let g = Grid::of(s, *size)?;
            let radius = (0.5 * size / g.voxel_a).min(N as f64 / 2.0 - 2.0);
            let to_raw = (g.to_raw([1.0, 0.0, 0.0])[0] - g.to_raw([0.0; 3])[0]).abs();
            let template = rescale_cube(&t.template, N, size / ACROSS, N, g.voxel_a);
            let stage = format!("searching again by what is unique to the examples {}/{}", done + 1, total);
            let found = super::search_gpu::search(dev, &g.v, g.dims, &template, N, radius, s.tilts, turns, Some(&g.mask), &|a, b| progress(&stage, a, b))?;
            done += 1;
            let (got_peaks, total_peaks) = peaks_with_total(&found, 1.8 * radius, MOST);
            if total_peaks > got_peaks.len() {
                eprintln!("sta: warning: truncated particles from {total_peaks} to {} at circled:told:source_{i}:MOST", got_peaks.len());
            }
            for p in got_peaks {
                seen.push(Seen { source: i, at: g.to_raw(p.pos.map(|x| x as f64)), radius: radius * to_raw, score: p.score, turn: p.turn, like: first, size: z, key: usize::MAX });
            }
            drop(found);
            let stage = format!("searching again by what is unique to the examples {}/{} (control)", done + 1, total);
            by_chance.extend(chance(dev, &g.v, g.dims, &g.mask, &template, N, radius, s.tilts, turns, &|a, b| progress(&stage, a, b))?);
            done += 1;
        }
    }
    Ok(Some((seen, by_chance, t.ranks)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spa::geom::{apply, mul, symmetry, transpose};
    use crate::spa::Rng;

    #[test]
    fn circles_of_about_one_size_are_one_size() {
        let (sizes, of) = sizes(&[300.0, 620.0, 310.0, 580.0, 1000.0]);
        assert_eq!(of, vec![0, 1, 0, 1, 2]);
        assert_eq!(sizes.len(), 3);
        assert!((sizes[0] - (300.0f64 * 310.0).sqrt()).abs() < 1e-6 && (sizes[2] - 1000.0).abs() < 1e-6, "{sizes:?}");
        let (one, of) = super::sizes(&[200.0]);
        assert!((one[0] - 200.0).abs() < 1e-6 && of == vec![0]);
    }

    /// What is alike enough: as alike as the examples are to each other or
    /// in the group the scores form by themselves, whichever asks less;
    /// examples no more alike than chance do not say; with neither, what
    /// passes chance.
    #[test]
    fn the_examples_say_how_alike_is_enough() {
        assert_eq!(limit(Some(0.5), Some(0.4), Some(0.2), None), Some(0.4));
        assert_eq!(limit(Some(0.3), Some(0.4), Some(0.2), None), Some(0.3));
        assert_eq!(limit(None, Some(0.4), Some(0.2), Some(0.25)), Some(0.4));
        assert_eq!(limit(None, Some(0.15), Some(0.2), Some(0.25)), Some(0.25));
        assert_eq!(limit(Some(0.5), Some(0.15), Some(0.2), None), Some(0.5));
        assert_eq!(limit(None, None, Some(0.2), None), None);
        assert_eq!(limit(None, Some(0.4), None, None), Some(0.4));
    }

    #[test]
    fn a_place_within_touch_of_a_better_one_goes() {
        let seen = |x: f64, radius: f64, score: f32| Seen { source: 0, at: [x, 50.0, 50.0], radius, score, turn: 0, like: 0, size: 0, key: 0 };
        // The example stays though it scores less than what overlaps it.
        let own = vec![seen(100.0, 10.0, 0.1)];
        let all = vec![seen(105.0, 10.0, 0.9), seen(130.0, 10.0, 0.5), seen(140.0, 10.0, 0.6), seen(170.0, 20.0, 0.4), seen(100.0, 10.0, 0.3)];
        let kept = apart(own, all);
        let xs: Vec<f64> = kept.iter().map(|s| s.at[0]).collect();
        // 105 touches the example; 130 touches the better 140; 170 (radius 20) is 30 from 140: clear of 0.9 × 30.
        assert_eq!(xs, vec![100.0, 140.0, 170.0]);
        // Another tomogram is another place.
        let other = Seen { source: 1, ..seen(100.0, 10.0, 0.2) };
        assert_eq!(apart(vec![seen(100.0, 10.0, 0.1)], vec![other]).len(), 2);
    }

    #[test]
    fn a_picture_is_read_between_the_voxels() {
        // A ramp along x: a sample is the ramp at its own place.
        let dims = [40usize, 30, 20];
        let v: Vec<f32> = (0..dims[0] * dims[1] * dims[2]).map(|i| (i % dims[0]) as f32).collect();
        let cube = sampled(&v, dims, [20.25, 15.0, 10.0], 8, 1.5).unwrap();
        // Normalised: the difference of neighbours along x is the same everywhere, none along y and z.
        let step = cube[1] - cube[0];
        assert!(step > 0.0);
        for z in 0..8 {
            for y in 0..8 {
                for x in 0..7 {
                    assert!((cube[(z * 8 + y) * 8 + x + 1] - cube[(z * 8 + y) * 8 + x] - step).abs() < 1e-4);
                }
                assert!((cube[(z * 8 + y) * 8] - cube[0]).abs() < 1e-4);
            }
        }
        // Mostly outside: nothing.
        assert!(sampled(&v, dims, [-10.0, 15.0, 10.0], 8, 1.5).is_none());
    }

    /// What was circled, and nothing else, becomes the places to average.
    #[test]
    fn what_was_circled_is_given_as_places_without_a_search() {
        // A tomogram of 10 Å voxels with nothing but grain in it: circles of radius 9 (180 Å), so cubes of 10 Å voxels.
        let dims = [96usize, 96, 64];
        let dir = std::env::temp_dir().join(format!("tmv-sta-given-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tomo.mrc").to_string_lossy().into_owned();
        let grain: Vec<f32> = (0..dims[0] * dims[1] * dims[2]).map(|i| ((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as f32 / (1u64 << 24) as f32).collect();
        crate::tomo::output::write_mrc(&path, &grain, dims, 10.0, false).unwrap();
        let sources = vec![Source { path, tilts: [-60.0, 60.0], look: None, series: None }];
        let at = |x: f64, y: f64| Example { source: 0, at: [x, y, 32.0], radius: 9.0, painted: false };
        // Five circled, one of them too near the edge for its cube.
        let examples = [at(30.0, 30.0), at(60.0, 30.0), at(30.0, 60.0), at(60.0, 60.0), at(4.0, 48.0)];
        let c = given(&sources, &examples).unwrap();
        assert_eq!((c.found.places.len(), c.mine.clone(), c.found.sure()), (4, vec![0, 1, 2, 3], 4));
        assert_eq!((c.found.voxel_a, c.found.frames.len(), c.found.wide, c.diameter_a), (10.0, 1, 1.0, 180.0));
        let mut got: Vec<[usize; 3]> = c.found.places.iter().map(|p| p.c).collect();
        got.sort();
        assert_eq!(got, vec![[30, 30, 32], [30, 60, 32], [60, 30, 32], [60, 60, 32]]);
        // Every place stands as it was circled: no orientation is made up.
        let turns = grid(30.0);
        assert!(c.found.places.iter().all(|p| c.found.turn_of(p, &turns).is_some_and(|r| turns.iter().all(|t| distance(t, &crate::sta::IDENTITY) >= distance(&r, &crate::sta::IDENTITY)))));
        // Too few to average.
        let err = given(&sources, &examples[..3]).err().unwrap().to_string();
        assert!(err.contains("at least 4"), "{err}");
        assert!(given(&sources, &[at(30.0, 30.0), at(60.0, 30.0), at(30.0, 60.0), at(4.0, 48.0)]).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_picture_of_a_place_shows_what_is_there() {
        // A bright ball of radius 6 at (30, 24, 10) in an empty tomogram of 10 Å voxels.
        let dims = [64usize, 48, 20];
        let mut v = vec![0f32; dims[0] * dims[1] * dims[2]];
        for i in 0..v.len() {
            let p = [(i % dims[0]) as f64 - 30.0, (i / dims[0] % dims[1]) as f64 - 24.0, (i / dims[0] / dims[1]) as f64 - 10.0];
            if p[0] * p[0] + p[1] * p[1] + p[2] * p[2] <= 36.0 {
                v[i] = 1.0;
            }
        }
        let dir = std::env::temp_dir().join(format!("tmv-sta-tiles-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tomo.mrc").to_string_lossy().into_owned();
        crate::tomo::output::write_mrc(&path, &v, dims, 10.0, false).unwrap();
        let sources = vec![Source { path, tilts: [-60.0, 60.0], look: None, series: None }];
        // Circled a little wider than the ball; one place far off the image.
        let got = tiles(&sources, &[(0, [30.0, 24.0, 10.0], 8.0), (0, [-80.0, 24.0, 10.0], 8.0)], 1.5).unwrap();
        assert!(got[1].is_none());
        let t = got[0].as_ref().unwrap();
        assert_eq!(t.len(), TILE * TILE);
        // The picture is 24 voxels across: the ball fills its middle half and is bright, the corners are dark.
        assert!(t[(TILE / 2) * TILE + TILE / 2] > 200 && t[0] < 50 && t[TILE * TILE - 1] < 50, "{} {}", t[(TILE / 2) * TILE + TILE / 2], t[0]);
        let bright = t.iter().filter(|x| **x > 128).count() as f64 / t.len() as f64;
        // A disc of radius 6 in a square of 24: π·36 / 576 = 0.196.
        assert!((bright - 0.196).abs() < 0.04, "{bright}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The thing looked for, of radius 1 about the origin: a bowl (the
    /// lower part of a shell) with a knob beside its rim. Nothing a blob
    /// finder or a membrane tracer would call by a name.
    fn wanted(p: [f64; 3]) -> f64 {
        let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        let shell = (-((r - 0.62) / 0.11).powi(2)).exp() / (1.0 + ((p[2] - 0.1) / 0.08).exp());
        let knob = (-((p[0] - 0.5).powi(2) + p[1] * p[1] + (p[2] - 0.5).powi(2)) / (2.0 * 0.17 * 0.17)).exp();
        shell + 1.2 * knob
    }

    /// Something else of the same size: a rod with a ball beside it.
    fn other(p: [f64; 3]) -> f64 {
        let along = p[0].abs() - 0.6;
        let off = (p[1] * p[1] + p[2] * p[2] + if along > 0.0 { along * along } else { 0.0 }).sqrt();
        let rod = (-(off / 0.16).powi(2)).exp();
        let ball = (-(p[0] * p[0] + (p[1] - 0.55).powi(2) + p[2] * p[2]) / (2.0 * 0.2 * 0.2)).exp();
        rod + ball
    }

    fn plant(v: &mut [f32], dims: [usize; 3], at: [usize; 3], radius: f64, r: &Mat, body: fn([f64; 3]) -> f64) {
        let back = transpose(r);
        let h = (1.2 * radius).ceil() as isize;
        for dz in -h..=h {
            for dy in -h..=h {
                for dx in -h..=h {
                    let q = [at[0] as isize + dx, at[1] as isize + dy, at[2] as isize + dz];
                    if (0..3).any(|k| q[k] < 0 || q[k] >= dims[k] as isize) {
                        continue;
                    }
                    let p = apply(&back, [dx as f64 / radius, dy as f64 / radius, dz as f64 / radius]);
                    v[(q[2] as usize * dims[1] + q[1] as usize) * dims[0] + q[0] as usize] += body(p) as f32;
                }
            }
        }
    }

    /// Heavy (a minute and a half optimised):
    /// `CARGO_PROFILE_TEST_OPT_LEVEL=2 cargo test --no-default-features --features cli --lib sta::circled -- --ignored --nocapture`.
    ///
    /// A made-up tomogram holds the thing at two sizes and every which way
    /// up, among as many other things of the same sizes. Two of the small
    /// ones and one of the large are circled, a voxel or two off; nothing
    /// says what they are. The rest of both sizes come back above the
    /// limit, hardly any of the other things do, each is of the size it
    /// was found at, and its orientation is the true one in the frame of
    /// the first example.
    #[test]
    #[ignore]
    fn the_rest_of_what_was_circled_comes_back_at_both_sizes() {
        let dims = [400usize, 240, 96];
        let mut v = vec![0f32; dims[0] * dims[1] * dims[2]];
        let mut rng = Rng(0xc1c1);
        // The 24 turns of a cube: any two of them differ by another.
        let turns = symmetry("O").unwrap();
        assert_eq!(turns.len(), 24);
        // (centre, radius, turn, wanted)
        let mut things: Vec<([usize; 3], f64, usize, bool)> = vec![];
        // Small ones (radius 18) on the left, large ones (radius 27) on the right.
        for (k, z) in [26usize, 70].into_iter().enumerate() {
            for j in 0..4 {
                for i in 0..4 {
                    let n = (k * 4 + j) * 4 + i;
                    things.push(([52 + 44 * i, 52 + 44 * j, z], 18.0 * (0.96 + 0.08 * rng.unit()), rng.below(24), n % 2 == (j + k) % 2));
                }
            }
        }
        for j in 0..3 {
            for i in 0..2 {
                things.push(([262 + 64 * i, 56 + 62 * j, 48], 27.0 * (0.96 + 0.08 * rng.unit()), rng.below(24), (i + j) % 3 != 0));
            }
        }
        for (at, radius, turn, yes) in &things {
            plant(&mut v, dims, *at, *radius, &turns[*turn], if *yes { wanted } else { other });
        }
        v.iter_mut().for_each(|x| *x += (1.5 * rng.gauss()) as f32);
        let dir = std::env::temp_dir().join(format!("tmv-sta-circled-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tomo.mrc").to_string_lossy().into_owned();
        crate::tomo::output::write_mrc(&path, &v, dims, 10.0, false).unwrap();
        let sources = vec![Source { path, tilts: [-90.0, 90.0], look: None, series: None }];

        let small: Vec<usize> = (0..32).filter(|i| things[*i].3).collect();
        let large: Vec<usize> = (32..things.len()).filter(|i| things[*i].3).collect();
        let circled = [small[1], small[6], large[1]];
        let examples: Vec<Example> = circled
            .iter()
            .map(|i| {
                let (at, radius, _, _) = things[*i];
                Example { source: 0, at: std::array::from_fn(|k| at[k] as f64 + 3.0 * rng.unit() - 1.5), radius: 1.05 * radius, painted: false }
            })
            .collect();
        let started = std::time::Instant::now();
        let c = find_at(&burn::tensor::Device::flex(), &sources, &examples, &turns, &|_, _, _| {}).unwrap();
        let f = &c.found;
        eprintln!("{:?}: {} places, limit {:?}, alike {:?}, noise {:?}, by others {:?}, sizes {:?}, first {}", started.elapsed(), f.places.len(), f.limit, f.alike, f.noise, c.by_others, f.sizes_a, c.first);
        assert_eq!(f.sizes_a.len(), 2);
        assert!((f.sizes_a[0] / 378.0 - 1.0).abs() < 0.08 && (f.sizes_a[1] / 567.0 - 1.0).abs() < 0.08, "{:?}", f.sizes_a);
        assert_eq!(c.mine.len(), 3);
        let limit = f.limit.expect("a limit");
        // Which thing a place is (within a third of its radius).
        let thing_at = |p: &Place| {
            let at = p.at();
            things.iter().position(|t| (0..3).map(|k| (t.0[k] as f64 - at[k]).powi(2)).sum::<f64>().sqrt() < t.1 / 3.0)
        };
        let kept: Vec<&Place> = f.places.iter().filter(|p| p.score >= limit).collect();
        let hit: Vec<Option<usize>> = kept.iter().map(|p| thing_at(p)).collect();
        let got = |i: &usize| hit.contains(&Some(*i));
        let wrong = hit.iter().filter(|h| h.is_none_or(|i| !things[i].3)).count();
        let (found_small, found_large) = (small.iter().filter(|i| got(i)).count(), large.iter().filter(|i| got(i)).count());
        eprintln!("kept {}: {found_small} of {} small, {found_large} of {} large, {wrong} wrong", kept.len(), small.len(), large.len());
        for (rank, p) in f.places.iter().take(40).enumerate() {
            eprintln!("  {rank:2} {:.3} like {} size {} {:?}", p.score, p.like, p.size, thing_at(p).map(|i| (i, things[i].3)));
        }
        assert!(found_small + 1 >= small.len() && found_large + 1 >= large.len(), "{found_small} {found_large}");
        assert!(wrong * 5 <= kept.len(), "{wrong} of {}", kept.len());
        // The size a thing was found at is its own, and it stands as it was planted.
        let first = &things[circled[c.first]];
        let mut turned = 0;
        for (p, h) in kept.iter().zip(&hit) {
            let Some(i) = h.filter(|i| things[*i].3) else { continue };
            assert_eq!(p.size as usize, usize::from(i >= 32), "thing {i}");
            let want = mul(&turns[things[i].2], &transpose(&turns[first.2]));
            if distance(&f.turn_of(p, &turns).unwrap(), &want) < 1.0 {
                turned += 1;
            }
        }
        let right = hit.iter().filter(|h| h.is_some_and(|i| things[i].3)).count();
        eprintln!("{turned} of {right} stand as planted");
        assert!(turned * 10 >= right * 9, "{turned} of {right}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
