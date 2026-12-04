//! A picture of one slice for an agent to read coordinates from: the region
//! asked for, contrast-stretched (1st–99th percentile), enlarged or reduced
//! to about `size` pixels, the label layers drawn as coloured outlines, and a (blue)
//! grid with image-pixel numbers on the margins. An agent that segments by
//! looking (it may see better than our tools) reads x and y off the grid
//! and gives marks back (label_marks.rs). Used by `tmv look` and by the
//! window's `look` action, so both show the same picture.

use std::sync::Arc;

use anyhow::{bail, Result};
use serde_json::{json, Value};

use crate::image::OpenImage;
use crate::labels::{Labels, Values};

const MARGIN_L: usize = 34;
const MARGIN_T: usize = 16;

// 3×5 digits, one row per 3 bits (top first).
const DIGITS: [[u8; 5]; 10] = [
    [7, 5, 5, 5, 7], [2, 6, 2, 2, 7], [7, 1, 7, 4, 7], [7, 1, 7, 1, 7], [5, 5, 7, 1, 1],
    [7, 4, 7, 1, 7], [7, 4, 7, 5, 7], [7, 1, 1, 1, 1], [7, 5, 7, 5, 7], [7, 5, 7, 1, 7],
];

struct Canvas {
    w: usize,
    h: usize,
    px: Vec<[u8; 3]>,
}

impl Canvas {
    fn set(&mut self, x: usize, y: usize, c: [u8; 3]) {
        if x < self.w && y < self.h {
            self.px[y * self.w + x] = c;
        }
    }
    fn blend(&mut self, x: usize, y: usize, c: [u8; 3], a: f32) {
        if x < self.w && y < self.h {
            let p = &mut self.px[y * self.w + x];
            for i in 0..3 {
                p[i] = (p[i] as f32 * (1.0 - a) + c[i] as f32 * a) as u8;
            }
        }
    }
    /// A number in the 3×5 font at scale 2, its top left at (x, y).
    fn number(&mut self, x: usize, y: usize, n: usize, c: [u8; 3]) {
        for (i, ch) in n.to_string().bytes().enumerate() {
            let g = DIGITS[(ch - b'0') as usize];
            for (row, bits) in g.iter().enumerate() {
                for col in 0..3 {
                    if bits >> (2 - col) & 1 == 1 {
                        for dy in 0..2 {
                            for dx in 0..2 {
                                self.set(x + i * 8 + col * 2 + dx, y + row * 2 + dy, c);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// A round grid step giving about 6–12 lines across `span` pixels.
fn grid_step(span: f64) -> usize {
    let raw = span / 8.0;
    let p = 10f64.powf(raw.log10().floor());
    let step = [1.0, 2.0, 5.0, 10.0].iter().map(|m| m * p).find(|s| *s >= raw).unwrap_or(10.0 * p);
    (step.round() as usize).max(1)
}

fn color_of(l: &Labels, k: u16) -> [u8; 3] {
    l.materials.iter().find(|m| m.label == k).and_then(|m| m.color).unwrap_or(crate::label_marks::palette(k))
}

/// Which plane of a volume a picture shows: XY (a section, `z` fixed),
/// XZ (`y` fixed: a side view along the depth) or YZ (`x` fixed).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Axis {
    Xy,
    Xz,
    Yz,
}

impl Axis {
    pub fn parse(s: &str) -> Result<Axis> {
        match s.to_ascii_lowercase().as_str() {
            "xy" | "z" => Ok(Axis::Xy),
            "xz" | "y" => Ok(Axis::Xz),
            "yz" | "x" => Ok(Axis::Yz),
            _ => bail!("--axis {s}: use xy (a section, the default), xz or yz (side views)"),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Axis::Xy => "xy",
            Axis::Xz => "xz",
            Axis::Yz => "yz",
        }
    }
    /// The image axes along the picture's right and down directions, and the fixed one.
    fn axes(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Axis::Xy => ("x", "y", "z"),
            Axis::Xz => ("x", "z", "y"),
            Axis::Yz => ("y", "z", "x"),
        }
    }
    /// How many positions there are along the fixed axis of an image.
    pub fn count(self, w: usize, h: usize, d: usize) -> usize {
        match self {
            Axis::Xy => d,
            Axis::Xz => h,
            Axis::Yz => w,
        }
    }
}

/// One plane cut out of the volume: values (and labels) with their size.
struct Plane {
    vals: Vec<f32>,
    labels: Option<Vec<u16>>,
    w: usize,
    h: usize,
}

fn plane(img: &Arc<OpenImage>, labels: Option<&Labels>, axis: Axis, at: usize) -> Result<Plane> {
    let info = img.info();
    let (w, h, d) = (info.width, info.height, info.size_z);
    if at >= axis.count(w, h, d) {
        bail!("{}={at} is out of range (0-{})", axis.axes().2, axis.count(w, h, d).saturating_sub(1));
    }
    let values = crate::labels::ChannelValues { img: img.clone(), c: 0, t: 0 };
    if axis == Axis::Xy {
        return Ok(Plane { vals: values.slice(at)?, labels: labels.and_then(|l| l.slice(at)).map(|s| s.to_vec()), w, h });
    }
    let (pw, ph) = if axis == Axis::Xz { (w, d) } else { (h, d) };
    let mut vals = Vec::with_capacity(pw * ph);
    let mut lab = labels.map(|_| Vec::with_capacity(pw * ph));
    for z in 0..d {
        let s = values.slice(z)?;
        if axis == Axis::Xz {
            vals.extend_from_slice(&s[at * w..(at + 1) * w]);
        } else {
            vals.extend((0..h).map(|y| s[y * w + at]));
        }
        if let (Some(l), Some(out)) = (labels, lab.as_mut()) {
            match l.slice(z) {
                Some(ls) if axis == Axis::Xz => out.extend_from_slice(&ls[at * w..(at + 1) * w]),
                Some(ls) => out.extend((0..h).map(|y| ls[y * w + at])),
                None => out.extend(std::iter::repeat_n(0, pw)),
            }
        }
    }
    Ok(Plane { vals, labels: lab, w: pw, h: ph })
}

struct Drawn {
    canvas: Canvas,
    region: [usize; 4],
    scale: f64,
    step: usize,
}

/// Draws `p` (the region asked for, contrast stretched, labels, grid).
fn draw(p: &Plane, labels: Option<&Labels>, region: Option<[usize; 4]>, size: usize) -> Drawn {
    let (w, h) = (p.w, p.h);
    let [rx, ry, rw, rh] = region.unwrap_or([0, 0, w, h]);
    let (rx, ry) = (rx.min(w - 1), ry.min(h - 1));
    let (rw, rh) = (rw.clamp(1, w - rx), rh.clamp(1, h - ry));
    let vals = &p.vals;
    let mut s: Vec<f32> = (ry..ry + rh).flat_map(|y| vals[y * w + rx..y * w + rx + rw].iter().copied()).filter(|v| v.is_finite()).collect();
    s.sort_by(f32::total_cmp);
    let (lo, hi) = if s.is_empty() { (0.0, 1.0) } else { (s[s.len() / 100], s[(s.len() - 1) * 99 / 100]) };
    let span = if hi > lo { hi - lo } else { 1.0 };
    let scale = (size.clamp(64, 4096) as f64 / rw.max(rh) as f64).min(32.0);
    let (ow, oh) = (((rw as f64 * scale).round() as usize).max(1), ((rh as f64 * scale).round() as usize).max(1));
    let mut c = Canvas { w: ow + MARGIN_L, h: oh + MARGIN_T, px: vec![[24, 24, 24]; (ow + MARGIN_L) * (oh + MARGIN_T)] };
    let at = |ox: usize, oy: usize| -> (usize, usize) {
        (rx + ((ox as f64 + 0.5) / scale) as usize, ry + ((oy as f64 + 0.5) / scale) as usize)
    };
    for oy in 0..oh {
        for ox in 0..ow {
            let (x, y) = at(ox, oy);
            let v = (((vals[y.min(h - 1) * w + x.min(w - 1)] - lo) / span).clamp(0.0, 1.0) * 255.0) as u8;
            c.set(MARGIN_L + ox, MARGIN_T + oy, [v, v, v]);
        }
    }
    // Label layers: a light fill and a solid outline.
    if let (Some(slice), Some(l)) = (p.labels.as_ref(), labels) {
        let k = |ox: usize, oy: usize| {
            let (x, y) = at(ox, oy);
            slice[y.min(h - 1) * w + x.min(w - 1)]
        };
        for oy in 0..oh {
            for ox in 0..ow {
                let v = k(ox, oy);
                if v == 0 {
                    continue;
                }
                let edge = ox == 0 || oy == 0 || ox + 1 == ow || oy + 1 == oh || k(ox - 1, oy) != v || k(ox + 1, oy) != v || k(ox, oy - 1) != v || k(ox, oy + 1) != v;
                c.blend(MARGIN_L + ox, MARGIN_T + oy, color_of(l, v), if edge { 0.95 } else { 0.25 });
            }
        }
    }
    // Grid and numbers.
    let step = grid_step(rw.max(rh) as f64);
    let first = |a: usize| a.div_ceil(step) * step;
    let mut gx = first(rx);
    while gx < rx + rw {
        let ox = ((gx - rx) as f64 * scale) as usize;
        for oy in 0..oh {
            c.blend(MARGIN_L + ox, MARGIN_T + oy, [90, 200, 255], 0.35);
        }
        c.number(MARGIN_L + ox + 1, 2, gx, [90, 200, 255]);
        gx += step;
    }
    let mut gy = first(ry);
    while gy < ry + rh {
        let oy = ((gy - ry) as f64 * scale) as usize;
        for ox in 0..ow {
            c.blend(MARGIN_L + ox, MARGIN_T + oy, [90, 200, 255], 0.35);
        }
        c.number(1, MARGIN_T + oy + 1, gy, [90, 200, 255]);
        gy += step;
    }
    Drawn { canvas: c, region: [rx, ry, rw, rh], scale, step }
}

fn encode(c: &Canvas) -> Result<Vec<u8>> {
    let mut png = Vec::new();
    use image::ImageEncoder;
    let raw: Vec<u8> = c.px.iter().flatten().copied().collect();
    image::codecs::png::PngEncoder::new(&mut png).write_image(&raw, c.w as u32, c.h as u32, image::ExtendedColorType::Rgb8)?;
    Ok(png)
}

/// The numbers that turn a point of one picture (or one tile of a montage)
/// into image voxel coordinates: `x = origin + (px - offset) / scale` along
/// each of the picture's two directions; `fixed` is the third coordinate.
fn read_meta(axis: Axis, at: usize, d: &Drawn, tile: [usize; 2]) -> Value {
    let (h, v, f) = axis.axes();
    json!({
        "axis": axis.name(), "index": at, "fixed": {f: at},
        "region": d.region, "scale": (d.scale * 1000.0).round() / 1000.0, "gridStep": d.step,
        "right": h, "down": v,
        "toVoxel": {
            h: {"origin": d.region[0], "pictureOffset": tile[0] + MARGIN_L, "scale": d.scale},
            v: {"origin": d.region[1], "pictureOffset": tile[1] + MARGIN_T, "scale": d.scale},
        },
        "howToRead": format!("blue numbers are image voxels ({h} along the top, {v} down the left); a point at picture pixel (px, py) is {h} = origin + (px - pictureOffset) / scale with the numbers in toVoxel"),
    })
}

/// The PNG and what it shows: `region` [x, y, w, h] in image pixels, the
/// scale (screen pixels per image pixel) and the grid step. `axis`/`at`:
/// which plane (section `z` for XY, row `y` for XZ, column `x` for YZ).
pub fn look_axis(img: &Arc<OpenImage>, labels: Option<&Labels>, axis: Axis, at: usize, region: Option<[usize; 4]>, size: usize) -> Result<(Vec<u8>, Value)> {
    let info = img.info();
    let p = plane(img, labels, axis, at)?;
    let d = draw(&p, labels, region, size);
    let mut meta = read_meta(axis, at, &d, [0, 0]);
    meta["z"] = json!(if axis == Axis::Xy { json!(at) } else { Value::Null });
    meta["imageSize"] = json!([info.width, info.height, info.size_z]);
    Ok((encode(&d.canvas)?, meta))
}

/// Section `z` (as before).
pub fn look(img: &Arc<OpenImage>, labels: Option<&Labels>, z: usize, region: Option<[usize; 4]>, size: usize) -> Result<(Vec<u8>, Value)> {
    look_axis(img, labels, Axis::Xy, z, region, size)
}

/// Several planes in one picture, in rows of tiles: `at` lists the planes;
/// `size` is the width of the whole picture. Each tile has its own grid and
/// numbers; `tiles` in the answer gives where each one is and how to read it.
pub fn montage(img: &Arc<OpenImage>, labels: Option<&Labels>, axis: Axis, at: &[usize], region: Option<[usize; 4]>, size: usize) -> Result<(Vec<u8>, Value)> {
    let info = img.info();
    if at.is_empty() {
        bail!("a montage needs at least one plane");
    }
    let cols = (at.len() as f64).sqrt().ceil() as usize;
    let rows = at.len().div_ceil(cols);
    let tile_size = (size.clamp(256, 4096) / cols).max(96);
    let mut drawn = vec![];
    for &a in at {
        let p = plane(img, labels, axis, a)?;
        drawn.push((a, draw(&p, labels, region, tile_size)));
    }
    let (tw, th) = drawn.iter().fold((0, 0), |m, (_, d)| (m.0.max(d.canvas.w), m.1.max(d.canvas.h)));
    let mut c = Canvas { w: tw * cols, h: th * rows, px: vec![[0, 0, 0]; tw * cols * th * rows] };
    let mut tiles = vec![];
    for (i, (a, d)) in drawn.iter().enumerate() {
        let (ox, oy) = ((i % cols) * tw, (i / cols) * th);
        for y in 0..d.canvas.h {
            let dst = (oy + y) * c.w + ox;
            c.px[dst..dst + d.canvas.w].copy_from_slice(&d.canvas.px[y * d.canvas.w..(y + 1) * d.canvas.w]);
        }
        // The plane's number in yellow at the lower left of its tile.
        c.number(ox + MARGIN_L + 4, oy + d.canvas.h.saturating_sub(14), *a, [255, 220, 60]);
        let mut t = read_meta(axis, *a, d, [ox, oy]);
        t["tileOrigin"] = json!([ox, oy]);
        tiles.push(t);
    }
    let meta = json!({"axis": axis.name(), "montage": true, "columns": cols, "tiles": tiles, "imageSize": [info.width, info.height, info.size_z],
        "howToRead": "each tile is one plane (its number in yellow, lower left); read a point with that tile's toVoxel"});
    Ok((encode(&c)?, meta))
}

/// `n` planes spread evenly over `count` (the middle of each of n equal parts).
pub fn spread(count: usize, n: usize) -> Vec<usize> {
    let n = n.clamp(1, count.max(1));
    let mut v: Vec<usize> = (0..n).map(|i| ((i as f64 + 0.5) * count as f64 / n as f64) as usize).map(|x| x.min(count.saturating_sub(1))).collect();
    v.dedup();
    v
}

/// Where a point of a picture of the volume `path` lies in the other
/// volumes of its tilt series: the tilt series' stack (pixels), the raw
/// tomogram, the tomograms of other binnings and the look tomogram, all in
/// voxel indices. `size` is the volume's [x, y, z] size. Uses `auto::look_map`
/// (the one mapping between reconstruction grids). Null when the volume is
/// not a tomogram of a tilt series made here.
pub fn coordinates(path: &str, size: [usize; 3]) -> Value {
    use crate::tomo::auto::{look_map, Grid};
    let Some(d) = crate::sta::auto::dataset_of(path) else { return Value::Null };
    let name = std::path::Path::new(path).file_name();
    let Some(me) = d.tomograms.iter().find(|t| std::path::Path::new(&t.path).file_name() == name) else { return Value::Null };
    let grid_of = |t: &crate::tomo::dataset::Tomogram, n: [usize; 3]| Grid { bin: t.bin, n, z_offset: t.z_offset.unwrap_or(0.0) };
    let mine = grid_of(me, size);
    let mut targets = vec![];
    let stack = crate::tomo::pipeline::open(&d.stack).ok().map(|i| (i.info().width, i.info().height, i.info().size_z));
    if let Some((sw, sh, _)) = stack {
        let b = me.bin as f64;
        // From the doc of `look_map`: voxel x lies bin·(x − (n−1)/2) stack pixels from the image centre; the same along Y.
        targets.push(json!({"name": "stack", "path": d.stack, "unit": "stack pixels (x, y of the tilt images); depth is z_from_axis",
            "scale": [b, b, b], "offset": [(sw as f64 - 1.0) / 2.0 - b * (size[0] as f64 - 1.0) / 2.0, (sh as f64 - 1.0) / 2.0 - b * (size[1] as f64 - 1.0) / 2.0, -b * ((size[2] as f64 - 1.0) / 2.0 - mine.z_offset)],
            "note": "stack = scale * voxel + offset; for z the result is the depth in stack pixels from the tilt axis, not an image coordinate"}));
    }
    let mut add = |name: &str, t: &crate::tomo::dataset::Tomogram, n: [usize; 3]| {
        let (k, off) = look_map(grid_of(t, n), mine);
        targets.push(json!({"name": name, "path": t.path, "bin": t.bin, "size": n, "scale": [k, k, k], "offset": off, "note": "voxel in that volume = scale * voxel here + offset"}));
    };
    let dims = |t: &crate::tomo::dataset::Tomogram| -> Option<[usize; 3]> {
        let i = crate::tomo::pipeline::open(&t.path).ok()?;
        Some([i.info().width, i.info().height, i.info().size_z])
    };
    for t in d.tomograms.iter().filter(|t| t.kind == "full" && t.path != me.path) {
        if let Some(n) = dims(t) {
            add(if t.look.is_some() { "raw (made for averaging)" } else { "tomogram" }, t, n);
        }
    }
    if let Some(l) = &me.look {
        // `Look` maps look voxels onto this one: this = scale * look + offset; the inverse is what is wanted here.
        let inv: Vec<f64> = (0..3).map(|a| -l.offset[a] / l.scale).collect();
        targets.push(json!({"name": "look", "path": l.path, "scale": [1.0 / l.scale, 1.0 / l.scale, 1.0 / l.scale], "offset": inv, "note": "voxel in the look tomogram = scale * voxel here + offset"}));
    }
    json!({"this": {"path": path, "bin": me.bin, "size": size, "zOffset": mine.z_offset}, "to": targets})
}

/// Where a picture for an agent goes: a temporary folder the tools read from.
pub fn out_path(stem: &str, z: usize) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join("tifmrcview-agent");
    let _ = std::fs::create_dir_all(&dir);
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_millis();
    dir.join(format!("look-{stem}-z{z}-{stamp}.png"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_steps_are_round() {
        assert_eq!(grid_step(160.0), 20);
        assert_eq!(grid_step(4096.0), 1000);
        assert_eq!(grid_step(8.0), 1);
        assert_eq!(grid_step(900.0), 200);
    }
}
