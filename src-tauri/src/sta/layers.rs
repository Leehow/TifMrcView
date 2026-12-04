//! What to average comes from the label layers the user made with the one
//! label brush of the viewer (`labels`, `structure`), not from tools of this
//! workspace: on a tomogram (usually its clear "look" companion) the user
//! paints a layer per thing, gives it a structure type (小颗粒, 球, 空心球,
//! 单层膜, 双层膜, 纤维, 不规则), refines it, finds the alike with 找同类 and
//! carries it along Z. The workspace lists the layers of every tomogram, the
//! user ticks some (only the membranes of ten tomograms, say), and `marks_of`
//! turns each ticked layer into the marks of this workspace (`marks::Mark`),
//! which are averaged on the raw tomogram as marks always are (`marks::to_source`
//! carries voxels of the look file over).
//!
//! Each structure type becomes the mark that means the same:
//! - 小颗粒 / 球 / 不规则 / rough paint: each object (a painted region,
//!   joined across neighbouring sections where it overlaps) is an example,
//!   the tight circle round it, as a painted example of this workspace was:
//!   the alike are found in every ticked tomogram and shown before averaging,
//!   or, when the user marked them all already, just these are averaged.
//! - 空心球: a sphere (its centre and a point at its radius): particles on
//!   the vesicle's surface, normals outward.
//! - 单层膜 / 双层膜: the refined membrane lines (`labels::Mark`, one per
//!   section) as hand-drawn surfaces, one per line. The side the user named
//!   as inside makes the normals point outward (`flip`); a line without a
//!   side keeps the surface's own first normal.
//! - 纤维: the refined lines as filaments.

use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::Serialize;

use super::marks::{Kind, Mark};
use crate::labels::{components_where, labels_path, Material, MATERIALS_KEY};

/// One layer of a tomogram's label file, for the list to tick.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Layer {
    /// The image the labels belong to (the look file or the tomogram).
    pub image: String,
    pub label: u16,
    pub name: String,
    pub structure: String,
    pub color: Option<[u8; 3]>,
    /// Painted objects (regions joined across sections).
    pub objects: usize,
    /// Sections with paint of this layer.
    pub sections: usize,
    /// Refined lines (membranes, fibres).
    pub lines: usize,
}

/// One painted object of a layer: pixels joined on a section and across
/// neighbouring sections where they overlap.
#[derive(Clone, Debug, Default)]
struct Object {
    label: u16,
    voxels: f64,
    sum: [f64; 3],
    /// Largest half-extent on any one section (pixels).
    half: f64,
    z: [usize; 2],
}

impl Object {
    fn centre(&self) -> [f64; 3] {
        self.sum.map(|s| s / self.voxels.max(1.0))
    }
}

/// The label file of `image`, when there is one.
pub fn file_of(image: &str) -> Option<String> {
    let p = labels_path(image, 0);
    Path::new(&p).is_file().then_some(p)
}

/// Reads a label file section by section (never the whole stack at once): its
/// materials, and every section that has paint handed to `each` (z, values, w, h).
fn scan(path: &str, mut each: impl FnMut(usize, &[u16], usize, usize)) -> Result<Vec<Material>> {
    use tiff::decoder::{Decoder, DecodingResult};
    let file = std::io::BufReader::new(std::fs::File::open(path).with_context(|| format!("cannot open {path}"))?);
    let mut dec = Decoder::new(file).context("the label file is not a TIFF")?;
    let materials: Vec<Material> = dec
        .get_tag_ascii_string(tiff::tags::Tag::ImageDescription)
        .ok()
        .and_then(|d| d.lines().find_map(|l| l.strip_prefix(MATERIALS_KEY)).and_then(|j| serde_json::from_str(j).ok()))
        .unwrap_or_default();
    let mut z = 0;
    loop {
        let (w, h) = dec.dimensions()?;
        let s: Vec<u16> = match dec.read_image()? {
            DecodingResult::U16(v) => v,
            DecodingResult::U8(v) => v.into_iter().map(u16::from).collect(),
            _ => bail!("the label file must hold 8-bit or 16-bit integers"),
        };
        if s.iter().any(|&v| v != 0) {
            each(z, &s, w as usize, h as usize);
        }
        if !dec.more_images() {
            break;
        }
        dec.next_image()?;
        z += 1;
    }
    Ok(materials)
}

/// The objects of every label of a label file (`want`: only these labels).
fn objects(path: &str, want: Option<&[u16]>) -> Result<(Vec<Material>, Vec<Object>, Vec<(u16, usize)>)> {
    // Parts of the previous section: (label, pixel indices, object id).
    let mut prev: Vec<(u16, Vec<usize>, usize)> = vec![];
    let mut prev_z = usize::MAX;
    let mut parent: Vec<usize> = vec![];
    let mut objs: Vec<Object> = vec![];
    // Sections per label.
    let mut sections: Vec<(u16, usize)> = vec![];
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let materials = scan(path, |z, s, w, h| {
        let mut labels: Vec<u16> = s.iter().copied().filter(|&v| v != 0 && want.is_none_or(|l| l.contains(&v))).collect();
        labels.sort_unstable();
        labels.dedup();
        let mut here: Vec<(u16, Vec<usize>, usize)> = vec![];
        // Which part of the previous section covers each pixel.
        let mut below: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
        if prev_z.wrapping_add(1) == z {
            for (k, (_, pix, _)) in prev.iter().enumerate() {
                for &i in pix {
                    below.insert(i, k);
                }
            }
        }
        for &l in &labels {
            match sections.iter_mut().find(|x| x.0 == l) {
                Some(x) => x.1 += 1,
                None => sections.push((l, 1)),
            }
            for pix in components_where(w, h, |i| s[i] == l) {
                if pix.len() < 4 {
                    continue;
                }
                let id = objs.len();
                parent.push(id);
                let (mut sx, mut sy) = (0f64, 0f64);
                let (mut x0, mut x1, mut y0, mut y1) = (usize::MAX, 0, usize::MAX, 0);
                for &i in &pix {
                    let (x, y) = (i % w, i / w);
                    sx += x as f64;
                    sy += y as f64;
                    x0 = x0.min(x);
                    x1 = x1.max(x);
                    y0 = y0.min(y);
                    y1 = y1.max(y);
                }
                let n = pix.len() as f64;
                objs.push(Object { label: l, voxels: n, sum: [sx, sy, z as f64 * n], half: ((x1 - x0).max(y1 - y0) + 1) as f64 / 2.0, z: [z, z] });
                // Joined to the parts of the same label it overlaps on the section below.
                let mut joined: Vec<usize> = pix.iter().filter_map(|i| below.get(i)).filter(|&&k| prev[k].0 == l).map(|&k| prev[k].2).collect();
                joined.sort_unstable();
                joined.dedup();
                for o in joined {
                    let (a, b) = (root(&mut parent, o), root(&mut parent, id));
                    if a != b {
                        parent[b] = a;
                    }
                }
                here.push((l, pix, id));
            }
        }
        prev = here;
        prev_z = z;
    })?;
    // Merge each object into its root.
    let mut merged: Vec<Option<Object>> = vec![None; objs.len()];
    for i in 0..objs.len() {
        let r = root(&mut parent, i);
        let o = &objs[i];
        match &mut merged[r] {
            Some(m) => {
                m.voxels += o.voxels;
                for k in 0..3 {
                    m.sum[k] += o.sum[k];
                }
                m.half = m.half.max(o.half);
                m.z = [m.z[0].min(o.z[0]), m.z[1].max(o.z[1])];
            }
            slot => *slot = Some(o.clone()),
        }
    }
    let mut objs: Vec<Object> = merged.into_iter().flatten().collect();
    // Specks (a few stray voxels of an automatic segmentation, the crumbs of
    // an eraser) are no things to average: a layer keeps the objects of at
    // least `min_voxels` and of at least a fiftieth of its largest one.
    // Small single-slice particles painted on a binned tomogram (e.g. 10–15 Å/vx,
    // radius 2–3 vx → ~12–28 vx) use a lower floor than automatic masks.
    let mut largest: Vec<(u16, f64)> = vec![];
    for o in &objs {
        match largest.iter_mut().find(|x| x.0 == o.label) {
            Some(x) => x.1 = x.1.max(o.voxels),
            None => largest.push((o.label, o.voxels)),
        }
    }
    let min_voxels = |label: u16| -> f64 {
        match materials.iter().find(|m| m.label == label).map(|m| m.structure.as_str()).unwrap_or("") {
            "particle" | "ball" | "free" | "" => PARTICLE_SPECK,
            _ => SPECK,
        }
    };
    objs.retain(|o| o.voxels >= min_voxels(o.label) && o.voxels >= largest.iter().find(|x| x.0 == o.label).map_or(0.0, |x| x.1) / 50.0);
    Ok((materials, objs, sections))
}

/// Fewest voxels of an object for segmented / extended structures.
const SPECK: f64 = 30.0;
/// Fewest voxels of a small painted particle (allows ~3×3 px on one section).
const PARTICLE_SPECK: f64 = 9.0;

/// One painted object of a label file, for other workspaces (single
/// particles take the objects of micrographs as examples): its label, its
/// centre (x, y, section) and its largest half-extent on a section (pixels).
#[derive(Clone, Copy, Debug)]
pub struct Painted {
    pub label: u16,
    pub centre: [f64; 3],
    pub half: f64,
}

/// The painted objects of the labels `want` of `image`'s label file.
pub fn painted(image: &str, want: &[u16]) -> Result<Vec<Painted>> {
    let path = file_of(image).with_context(|| format!("{} has no label layers", name(image)))?;
    let (_, objs, _) = objects(&path, Some(want))?;
    Ok(objs.iter().map(|o| Painted { label: o.label, centre: o.centre(), half: o.half }).collect())
}

/// The layers of the label file of each of `images` (images without one are
/// left out), with how much each holds.
pub fn layers_of(images: &[String]) -> Vec<Layer> {
    let mut out = vec![];
    for image in images {
        let Some(path) = file_of(image) else { continue };
        let Ok((materials, objs, sections)) = objects(&path, None) else { continue };
        let mut labels: Vec<u16> = sections.iter().map(|s| s.0).collect();
        // Layers with refined lines but no paint left still count.
        labels.extend(materials.iter().filter(|m| !m.marks.is_empty()).map(|m| m.label));
        labels.sort_unstable();
        labels.dedup();
        for l in labels {
            let m = materials.iter().find(|m| m.label == l);
            out.push(Layer {
                image: image.clone(),
                label: l,
                name: m.map(|m| m.name.clone()).filter(|n| !n.is_empty()).unwrap_or_else(|| format!("标签 {l}")),
                structure: m.map(|m| m.structure.clone()).unwrap_or_default(),
                color: m.and_then(|m| m.color),
                objects: objs.iter().filter(|o| o.label == l).count(),
                sections: sections.iter().find(|s| s.0 == l).map_or(0, |s| s.1),
                lines: m.map_or(0, |m| m.marks.iter().filter(|k| k.path.len() >= 2).count()),
            });
        }
    }
    out
}

/// Points of a refined line, about `step` pixels apart (the last kept).
fn thinned(path: &[[f32; 2]], step: f64) -> Vec<[f64; 2]> {
    let mut out: Vec<[f64; 2]> = vec![];
    for p in path {
        let p = [p[0] as f64, p[1] as f64];
        if out.last().is_none_or(|q| ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt() >= step) {
            out.push(p);
        }
    }
    if let (Some(l), Some(p)) = (out.last().copied(), path.last()) {
        let p = [p[0] as f64, p[1] as f64];
        if l != p {
            out.push(p);
        }
    }
    out
}

/// The marks of the ticked layers: (image, label) pairs. Errors name a layer
/// that gives nothing to average (a membrane never refined, say).
pub fn marks_of(ticked: &[(String, u16)]) -> Result<Vec<Mark>> {
    let mut out = vec![];
    let mut images: Vec<&str> = ticked.iter().map(|t| t.0.as_str()).collect();
    images.dedup();
    for image in images {
        let want: Vec<u16> = ticked.iter().filter(|t| t.0 == image).map(|t| t.1).collect();
        let path = file_of(image).with_context(|| format!("{} has no label layers", name(image)))?;
        let (materials, objs, _) = objects(&path, Some(&want))?;
        for &l in &want {
            let m = materials.iter().find(|m| m.label == l).cloned().unwrap_or_default();
            let layer = if m.name.is_empty() { format!("标签 {l}") } else { m.name.clone() };
            let mine: Vec<&Object> = objs.iter().filter(|o| o.label == l).collect();
            let before = out.len();
            let mark = |kind: Kind, points: Vec<[f64; 3]>, flip: bool| Mark { kind, tomogram: image.to_string(), points, flip, strokes: vec![], deep: false };
            match m.structure.as_str() {
                "shell" => {
                    // The refined rings (several stretches a vesicle, on one or more sections) give the
                    // spheres; paint that was never refined falls back to its objects.
                    let spheres = vesicles(&m.marks);
                    if spheres.is_empty() {
                        out.extend(mine.iter().map(|o| {
                            let c = o.centre();
                            mark(Kind::Sphere, vec![c, [c[0] + o.half, c[1], c[2]]], false)
                        }));
                    } else {
                        out.extend(spheres.into_iter().map(|(c, r)| mark(Kind::Sphere, vec![c, [c[0] + r, c[1], c[2]]], false)));
                    }
                }
                "membrane" | "membrane2" => {
                    // Group refined membrane lines belonging to the same 3D sheet across
                    // consecutive/nearby sections into a single multi-section Surface so
                    // `shape::surface` computes true 3D normals (non-zero Z component)
                    // instead of forcing every tilted membrane vertical along Z.
                    for (pts, flip) in membranes(&m.marks) {
                        out.push(mark(Kind::Surface, pts, flip));
                    }
                }
                "fibre" => {
                    for k in m.marks.iter().filter(|k| k.path.len() >= 2) {
                        let pts: Vec<[f64; 3]> = thinned(&k.path, 4.0).into_iter().map(|p| [p[0], p[1], k.z as f64]).collect();
                        if pts.len() >= 2 {
                            out.push(mark(Kind::Line, pts, k.inside < 0));
                        }
                    }
                }
                _ => out.extend(mine.iter().map(|o| {
                    let c = o.centre();
                    mark(Kind::Example, vec![c, [c[0] + o.half.max(2.0), c[1], c[2]]], false)
                })),
            }
            if out.len() == before {
                match m.structure.as_str() {
                    "membrane" | "membrane2" | "fibre" => bail!("layer '{layer}' has not been refined into a line yet: select this layer in the label brush and click its structure type"),
                    _ => bail!("nothing is painted on layer '{layer}'"),
                }
            }
        }
    }
    Ok(out)
}

/// The circle through the points of a line (least squares, Kåsa): centre and radius.
fn circle(pts: &[[f32; 2]]) -> Option<([f64; 2], f64)> {
    if pts.len() < 3 {
        return None;
    }
    let n = pts.len() as f64;
    let (mx, my) = (pts.iter().map(|p| p[0] as f64).sum::<f64>() / n, pts.iter().map(|p| p[1] as f64).sum::<f64>() / n);
    let (mut suu, mut svv, mut suv, mut suuu, mut svvv, mut suvv, mut svuu) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for p in pts {
        let (u, v) = (p[0] as f64 - mx, p[1] as f64 - my);
        suu += u * u;
        svv += v * v;
        suv += u * v;
        suuu += u * u * u;
        svvv += v * v * v;
        suvv += u * v * v;
        svuu += v * u * u;
    }
    let det = suu * svv - suv * suv;
    if det.abs() < 1e-9 {
        return None;
    }
    let (b1, b2) = (0.5 * (suuu + suvv), 0.5 * (svvv + svuu));
    let uc = (b1 * svv - b2 * suv) / det;
    let vc = (suu * b2 - suv * b1) / det;
    let r = (uc * uc + vc * vc + (suu + svv) / n).sqrt();
    r.is_finite().then_some(([uc + mx, vc + my], r))
}

/// The vesicles of a layer of 空心球: the refined ring stretches fitted with
/// circles, the ones about the same centre (a vesicle's stretches, and its
/// rings on neighbouring sections) taken as one sphere: (centre, radius).
fn vesicles(marks: &[crate::labels::Mark]) -> Vec<([f64; 3], f64)> {
    let mut rings: Vec<([f64; 3], f64, f64)> = vec![];
    for k in marks.iter().filter(|k| k.path.len() >= 5) {
        let Some((c, r)) = circle(&k.path) else { continue };
        // A nearly straight stretch fits a huge circle: not a vesicle's.
        let span = k.path.iter().map(|p| ((p[0] as f64 - c[0]).powi(2) + (p[1] as f64 - c[1]).powi(2)).sqrt()).fold(0.0, f64::max);
        if r < 2.0 || span > 1.5 * r {
            continue;
        }
        rings.push(([c[0], c[1], k.z as f64], r, k.path.len() as f64));
    }
    // Greedy: each ring joins the first sphere whose centre is within half a radius in the plane and a radius in Z.
    let mut out: Vec<([f64; 3], f64, f64)> = vec![];
    for (c, r, w) in rings {
        match out.iter_mut().find(|(s, sr, _)| ((s[0] - c[0]).powi(2) + (s[1] - c[1]).powi(2)).sqrt() < 0.5 * sr.max(r) && (s[2] - c[2]).abs() <= sr.max(r)) {
            Some((s, sr, sw)) => {
                let t = *sw + w;
                for d in 0..3 {
                    s[d] = (s[d] * *sw + c[d] * w) / t;
                }
                *sr = sr.max(r);
                *sw = t;
            }
            None => out.push((c, r, w)),
        }
    }
    out.into_iter().map(|(c, r, _)| (c, r)).collect()
}

/// Maximum Z gap (sections) between consecutive strokes of one 3D membrane sheet.
const MEMBRANE_Z_GAP: usize = 4;

/// Mean nearest XY distance from points of `a` to points of `b`, symmetric (max of both directions' medians).
fn polyline_gap(a: &[[f64; 2]], b: &[[f64; 2]]) -> f64 {
    let one_way = |src: &[[f64; 2]], dst: &[[f64; 2]]| -> f64 {
        let mut ds: Vec<f64> = src
            .iter()
            .map(|p| {
                dst.iter()
                    .map(|q| ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt())
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();
        ds.sort_by(f64::total_cmp);
        ds[ds.len() / 2]
    };
    one_way(a, b).min(one_way(b, a))
}

/// Groups refined membrane strokes (`labels::Mark`) across Z sections into 3D
/// sheets: each sheet is a flattened point list ordered by ascending Z (one
/// stroke per Z section, compatible with `marks::strokes` and `shape::surface`)
/// and a `flip` flag voting the user's `inside` direction along the first stroke.
fn membranes(marks: &[crate::labels::Mark]) -> Vec<(Vec<[f64; 3]>, bool)> {
    struct Stroke2d {
        z: usize,
        pts: Vec<[f64; 2]>,
        inside: i8,
        thickness: f64,
    }
    let mut strokes: Vec<Stroke2d> = marks
        .iter()
        .filter(|k| k.path.len() >= 2)
        .filter_map(|k| {
            let pts = thinned(&k.path, 4.0);
            (pts.len() >= 2).then_some(Stroke2d { z: k.z, pts, inside: k.inside, thickness: (k.thickness as f64).max(3.0) })
        })
        .collect();
    strokes.sort_by_key(|s| s.z);

    struct Sheet {
        last_z: usize,
        last_pts: Vec<[f64; 2]>,
        points: Vec<[f64; 3]>,
        inside_vote: i32,
    }
    let mut sheets: Vec<Sheet> = vec![];
    for mut s in strokes {
        // Pick the closest active sheet from an earlier (strictly lower) section within MEMBRANE_Z_GAP.
        let mut best: Option<(usize, f64)> = None;
        for (idx, sh) in sheets.iter().enumerate() {
            if s.z <= sh.last_z || s.z - sh.last_z > MEMBRANE_Z_GAP {
                continue;
            }
            let dz = (s.z - sh.last_z) as f64;
            // Allow sloped membranes up to ~75° (~3.7 px/section) plus thickness margin.
            let limit = 6.0 + 4.0 * dz + s.thickness;
            let gap = polyline_gap(&s.pts, &sh.last_pts);
            if gap <= limit && best.is_none_or(|b| gap < b.1) {
                best = Some((idx, gap));
            }
        }
        if let Some((idx, _)) = best {
            let sh = &mut sheets[idx];
            // Align stroke direction to the previous stroke of the sheet so `inside` signs combine consistently.
            let dist2 = |a: [f64; 2], b: [f64; 2]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
            let same = dist2(s.pts[0], sh.last_pts[0]) + dist2(*s.pts.last().unwrap(), *sh.last_pts.last().unwrap());
            let flipped = dist2(*s.pts.last().unwrap(), sh.last_pts[0]) + dist2(s.pts[0], *sh.last_pts.last().unwrap());
            if flipped < same {
                s.pts.reverse();
                s.inside = -s.inside;
            }
            sh.inside_vote += s.inside as i32;
            sh.points.extend(s.pts.iter().map(|p| [p[0], p[1], s.z as f64]));
            sh.last_z = s.z;
            sh.last_pts = s.pts;
        } else {
            let points = s.pts.iter().map(|p| [p[0], p[1], s.z as f64]).collect();
            sheets.push(Sheet { last_z: s.z, last_pts: s.pts, points, inside_vote: s.inside as i32 });
        }
    }
    sheets.into_iter().map(|sh| (sh.points, sh.inside_vote < 0)).collect()
}

fn name(p: &str) -> &str {
    p.rsplit(['/', '\\']).next().unwrap_or(p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::labels::Labels;

    fn write(dir: &Path, materials: Vec<Material>, paint: impl Fn(usize, usize, usize) -> u16) -> String {
        let image = dir.join("t.mrc").to_string_lossy().to_string();
        let (w, h, d) = (40, 30, 6);
        let mut l = Labels::new(w, h, d);
        for z in 0..d {
            for label in 1..=2u16 {
                let mask: Vec<bool> = (0..w * h).map(|i| paint(i % w, i / w, z) == label).collect();
                if mask.iter().any(|&b| b) {
                    l.apply_mask(z, &mask, label, 0, false);
                }
            }
        }
        l.set_materials(materials);
        l.save(Path::new(&labels_path(&image, 0))).unwrap();
        image
    }

    #[test]
    fn objects_join_across_sections_and_become_marks() {
        let dir = tempfile::tempdir().unwrap();
        let particle = Material { label: 1, name: "核糖体".into(), structure: "particle".into(), ..Default::default() };
        let membrane = Material {
            label: 2,
            name: "膜".into(),
            structure: "membrane".into(),
            marks: vec![crate::labels::Mark { z: 3, path: vec![[0.0, 20.0], [10.0, 20.0], [20.0, 20.0]], thickness: 3.0, inside: -1, closed: false }],
            ..Default::default()
        };
        // Two blobs of label 1: one on sections 1–3 (joined), one on section 4 only.
        let image = write(dir.path(), vec![particle, membrane], |x, y, z| {
            if (5..9).contains(&x) && (5..9).contains(&y) && (1..4).contains(&z) {
                1
            } else if (25..31).contains(&x) && (5..11).contains(&y) && z == 4 {
                1
            } else if y == 20 && z == 3 {
                2
            } else {
                0
            }
        });
        let layers = layers_of(&[image.clone()]);
        assert_eq!(layers.len(), 2);
        assert_eq!((layers[0].objects, layers[0].sections), (2, 4));
        assert_eq!(layers[1].lines, 1);

        let marks = marks_of(&[(image.clone(), 1)]).unwrap();
        assert_eq!(marks.len(), 2);
        assert!(marks.iter().all(|m| m.kind == Kind::Example && m.tomogram == image));
        let m = marks.iter().find(|m| m.points[0][0] < 10.0).unwrap();
        let c = m.points[0];
        assert!((c[0] - 6.5).abs() < 1e-9 && (c[2] - 2.0).abs() < 1e-9, "{c:?}");
        assert!((m.points[1][0] - c[0] - 2.0).abs() < 1e-9, "radius: half of the 4-pixel side");

        let marks = marks_of(&[(image.clone(), 2)]).unwrap();
        assert_eq!(marks.len(), 1);
        assert_eq!(marks[0].kind, Kind::Surface);
        assert!(marks[0].flip);
        assert!(marks[0].points.iter().all(|p| p[2] == 3.0));
    }

    #[test]
    fn the_stretches_of_a_vesicle_are_one_sphere() {
        let arc = |cx: f32, cy: f32, r: f32, a0: f32, a1: f32, z: usize| crate::labels::Mark {
            z,
            path: (0..20).map(|i| { let a = a0 + (a1 - a0) * i as f32 / 19.0; [cx + r * a.cos(), cy + r * a.sin()] }).collect(),
            thickness: 2.0,
            inside: 1,
            closed: true,
        };
        // Vesicle 1: three stretches on section 5 and one on section 7; vesicle 2: one ring.
        let marks = vec![arc(50.0, 50.0, 20.0, 0.0, 2.0, 5), arc(50.0, 50.0, 20.0, 2.2, 4.0, 5), arc(50.0, 50.0, 20.0, 4.2, 6.0, 5), arc(51.0, 50.0, 19.0, 0.0, 6.0, 7), arc(150.0, 60.0, 30.0, 0.0, 6.2, 5)];
        let v = vesicles(&marks);
        assert_eq!(v.len(), 2, "{v:?}");
        assert!((v[0].0[0] - 50.0).abs() < 1.5 && (v[0].1 - 20.0).abs() < 1.5, "{v:?}");
        assert!((v[1].1 - 30.0).abs() < 1.0);
    }

    /// `TMV_IMAGE` (an image with a label file): its layers and the marks of each.
    #[test]
    #[ignore]
    fn real_layers() {
        let image = std::env::var("TMV_IMAGE").unwrap();
        for l in layers_of(&[image.clone()]) {
            let marks = marks_of(&[(image.clone(), l.label)]);
            eprintln!("{} {} objects {} lines {} → {:?}", l.name, l.structure, l.objects, l.lines, marks.map(|m| m.iter().map(|k| (format!("{:?}", k.kind), k.points.first().map(|p| p.map(|v| v.round())), k.points.get(1).map(|q| (q[0] - k.points[0][0]).round()))).collect::<Vec<_>>()));
        }
    }

    #[test]
    fn an_unrefined_membrane_says_so() {
        let dir = tempfile::tempdir().unwrap();
        let membrane = Material { label: 1, name: "外膜".into(), structure: "membrane".into(), ..Default::default() };
        let image = write(dir.path(), vec![membrane], |_, y, z| u16::from(y == 3 && z == 0));
        let e = marks_of(&[(image, 1)]).unwrap_err().to_string();
        assert!(e.contains("外膜") && e.contains("refined"), "{e}");
    }

    #[test]
    fn tilted_membrane_across_sections_joins_into_3d_surface_with_nonzero_nz() {
        // A membrane tilted at 45° in Y-Z (y = 10 + z) across z = 1..5, plus a second separate membrane at y = 60.
        let mut marks = vec![];
        for z in 1..=5usize {
            let y = 10.0 + z as f32;
            // Alternate stroke direction + inside sign on z=3 to test orientation consistency voting.
            let (path, inside) = if z == 3 {
                (vec![[30.0, y], [15.0, y], [0.0, y]], -1)
            } else {
                (vec![[0.0, y], [15.0, y], [30.0, y]], 1)
            };
            marks.push(crate::labels::Mark { z, path, thickness: 3.0, inside, closed: false });
            marks.push(crate::labels::Mark { z, path: vec![[0.0, 60.0], [15.0, 60.0], [30.0, 60.0]], thickness: 3.0, inside: -1, closed: false });
        }
        let sheets = membranes(&marks);
        assert_eq!(sheets.len(), 2, "two distinct sheets across 5 sections");
        let (tilted_pts, tilted_flip) = &sheets[0];
        assert!(!tilted_flip, "consistent inside=+1 across all 5 strokes");
        // Verify shape::surface reconstructs a true 3D normal with |nz| ~ 1/sqrt(2), NOT nz == 0!
        let mut strokes: Vec<Vec<[f64; 3]>> = vec![];
        for p in tilted_pts {
            match strokes.last_mut() {
                Some(s) if s[0][2].round() == p[2].round() => s.push(*p),
                _ => strokes.push(vec![*p]),
            }
        }
        assert_eq!(strokes.len(), 5);
        let seeds = super::super::shape::surface(&strokes, 4.0, None);
        assert!(!seeds.is_empty());
        let mean_nz = seeds.iter().map(|s| s.axis[2].abs()).sum::<f64>() / seeds.len() as f64;
        assert!((mean_nz - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.08, "expected 45° normal |nz| ≈ 0.707, got {mean_nz}");
        assert!(sheets[1].1, "second membrane with inside=-1 should have flip=true");
    }

    #[test]
    fn small_single_slice_particle_is_not_dropped_as_speck() {
        let dir = tempfile::tempdir().unwrap();
        let particle = Material { label: 1, name: "小蛋白".into(), structure: "particle".into(), ..Default::default() };
        // A 4x4 (16-voxel) painted particle on a single section: previously dropped by SPECK=30.
        let image = write(dir.path(), vec![particle], |x, y, z| u16::from((10..14).contains(&x) && (10..14).contains(&y) && z == 2));
        let layers = layers_of(&[image.clone()]);
        assert_eq!(layers.len(), 1);
        assert_eq!(layers[0].objects, 1);
        let marks = marks_of(&[(image, 1)]).unwrap();
        assert_eq!(marks.len(), 1);
    }
}
