//! Lightweight PDB / mmCIF backbone parser and smooth 3D tube mesher for
//! overlaying docked atomic structures directly inside TifMrcView Pro's 3D view.
//!
//! Coordinates are transformed from Angstroms into the exact pixel-unit frame
//! used by `crate::surfaces::Surfaces` (`[0..w, 0..h, 0..d]`, voxel centres at
//! `+0.5`), matching UCSF ChimeraX / MRC2014 `(origin_a, apix_a)` conventions.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

use anyhow::{bail, Context, Result};
use flate2::read::GzDecoder;
use serde::Serialize;

#[derive(Debug, Clone)]
pub struct TracePoint {
    pub xyz_a: [f32; 3],
    pub bfactor: f32,
}

#[derive(Debug, Clone)]
pub struct ChainTrace {
    pub chain_id: String,
    pub model: u32,
    pub is_nucleic: bool,
    pub points: Vec<TracePoint>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ChainMeta {
    pub id: String,
    pub model: u32,
    pub residues: u32,
    pub b_mean: f32,
    pub first_tri: u32,
    pub tris: u32,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct MeshHeaderMeta {
    name: String,
    n_residues: u32,
    in_bounds: u32,
    chains: Vec<ChainMeta>,
}

pub struct PdbMesh {
    pub dims: [usize; 3],
    pub name: String,
    pub n_residues: u32,
    pub in_bounds: u32,
    pub chains: Vec<ChainMeta>,
    pub pos: Vec<[f32; 3]>,
    pub nrm: Vec<[i8; 4]>,
    pub tri: Vec<[u32; 3]>,
}

fn open_text(path: &Path) -> Result<Box<dyn BufRead>> {
    let f = File::open(path).with_context(|| format!("无法打开分子结构文件：{}", path.display()))?;
    let is_gz = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gz"));
    if is_gz {
        Ok(Box::new(BufReader::new(GzDecoder::new(f))))
    } else {
        Ok(Box::new(BufReader::new(f)))
    }
}

fn is_cif_path(path: &Path) -> bool {
    let s = path.to_string_lossy().to_ascii_lowercase();
    s.ends_with(".cif") || s.ends_with(".mmcif") || s.ends_with(".cif.gz") || s.ends_with(".mmcif.gz")
}

/// Parses protein (`CA`) and nucleic-acid (`P`) backbone traces from a `.pdb`,
/// `.ent`, `.cif`, `.mmcif`, or `.gz`-compressed variant.
pub fn parse_chains(path: &Path) -> Result<Vec<ChainTrace>> {
    let mut reader = open_text(path)?;
    let mut text = String::new();
    reader.read_to_string(&mut text)?;
    if is_cif_path(path) || text.lines().take(20).any(|l| l.trim_start().starts_with("data_")) {
        parse_mmcif_str(&text)
    } else {
        parse_pdb_str(&text)
    }
}

fn parse_pdb_str(text: &str) -> Result<Vec<ChainTrace>> {
    // Group by (model, chain_id, segment_idx) so TER records split cleanly,
    // while keeping chain ordering deterministic.
    let mut chains: Vec<ChainTrace> = Vec::new();
    let mut active: BTreeMap<(u32, String), usize> = BTreeMap::new();
    let mut model: u32 = 1;
    let mut ter_seq: u32 = 0;

    for line in text.lines() {
        if line.starts_with("MODEL ") {
            if let Some(m) = line[6..].trim().parse::<u32>().ok() {
                model = m;
            }
            active.clear();
            continue;
        }
        if line.starts_with("ENDMDL") {
            active.clear();
            continue;
        }
        if line.starts_with("TER") {
            ter_seq += 1;
            let ch = line.as_bytes().get(21).map(|&b| (b as char).to_string()).unwrap_or_default();
            if !ch.trim().is_empty() {
                active.remove(&(model, ch));
            } else {
                active.clear();
            }
            let _ = ter_seq;
            continue;
        }
        if !line.starts_with("ATOM  ") || line.len() < 54 {
            continue;
        }
        let aname = line[12..16].trim();
        let is_nucleic = match aname {
            "CA" => false,
            "P" => true,
            _ => continue,
        };
        let alt = line.as_bytes()[16] as char;
        if alt != ' ' && alt != 'A' && alt != '1' {
            continue;
        }
        let ch_char = line.as_bytes()[21] as char;
        let chain_id = if ch_char == ' ' { "A".to_string() } else { ch_char.to_string() };
        let Ok(x) = line[30..38].trim().parse::<f32>() else { continue };
        let Ok(y) = line[38..46].trim().parse::<f32>() else { continue };
        let Ok(z) = line[46..54].trim().parse::<f32>() else { continue };
        let bfactor = if line.len() >= 66 {
            line[60..66].trim().parse::<f32>().unwrap_or(0.0)
        } else {
            0.0
        };
        let key = (model, chain_id.clone());
        let idx = if let Some(&i) = active.get(&key) {
            i
        } else {
            let i = chains.len();
            chains.push(ChainTrace { chain_id, model, is_nucleic, points: Vec::new() });
            active.insert(key, i);
            i
        };
        chains[idx].points.push(TracePoint { xyz_a: [x, y, z], bfactor });
    }

    chains.retain(|c| c.points.len() >= 2);
    if chains.is_empty() {
        bail!("未在 PDB 文件中检测到有效的蛋白 (CA) 或核酸 (P) 骨架原子");
    }
    Ok(chains)
}

fn tokenize_cif_line(line: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    while i < n {
        while i < n && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= n || bytes[i] == b'#' {
            break;
        }
        if bytes[i] == b'\'' || bytes[i] == b'"' {
            let q = bytes[i];
            i += 1;
            let start = i;
            while i < n && !(bytes[i] == q && (i + 1 == n || bytes[i + 1].is_ascii_whitespace())) {
                i += 1;
            }
            out.push(&line[start..i]);
            if i < n {
                i += 1;
            }
        } else {
            let start = i;
            while i < n && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            out.push(&line[start..i]);
        }
    }
    out
}

fn parse_mmcif_str(text: &str) -> Result<Vec<ChainTrace>> {
    let mut cols: Vec<String> = Vec::new();
    let mut in_atom_loop = false;
    let mut reading_rows = false;
    let mut chains: Vec<ChainTrace> = Vec::new();
    let mut active: BTreeMap<(u32, String), usize> = BTreeMap::new();

    let mut i_group = None;
    let mut i_atom = None;
    let mut i_chain = None;
    let mut i_alt = None;
    let mut i_x = None;
    let mut i_y = None;
    let mut i_z = None;
    let mut i_b = None;
    let mut i_model = None;

    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line == "loop_" {
            in_atom_loop = true;
            reading_rows = false;
            cols.clear();
            continue;
        }
        if in_atom_loop && line.starts_with('_') {
            if reading_rows {
                in_atom_loop = false;
                reading_rows = false;
                continue;
            }
            cols.push(line.split_whitespace().next().unwrap_or("").to_string());
            continue;
        }
        if in_atom_loop && !reading_rows {
            if !cols.iter().any(|c| c.starts_with("_atom_site.")) {
                in_atom_loop = false;
                continue;
            }
            let find = |names: &[&str]| {
                names.iter().find_map(|&n| cols.iter().position(|c| c == n))
            };
            i_group = find(&["_atom_site.group_PDB"]);
            i_atom = find(&["_atom_site.auth_atom_id", "_atom_site.label_atom_id"]);
            i_chain = find(&["_atom_site.auth_asym_id", "_atom_site.label_asym_id"]);
            i_alt = find(&["_atom_site.label_alt_id"]);
            i_x = find(&["_atom_site.Cartn_x"]);
            i_y = find(&["_atom_site.Cartn_y"]);
            i_z = find(&["_atom_site.Cartn_z"]);
            i_b = find(&["_atom_site.B_iso_or_equiv"]);
            i_model = find(&["_atom_site.pdbx_PDB_model_num"]);
            reading_rows = true;
        }
        if reading_rows {
            if line.starts_with("data_") || line.starts_with("save_") || line.starts_with(';') {
                reading_rows = false;
                in_atom_loop = false;
                continue;
            }
            let toks = tokenize_cif_line(line);
            if toks.len() < cols.len() {
                continue;
            }
            if let Some(ig) = i_group {
                if toks[ig] != "ATOM" {
                    continue;
                }
            }
            let Some(ia) = i_atom else { continue };
            let is_nucleic = match toks[ia] {
                "CA" => false,
                "P" => true,
                _ => continue,
            };
            if let Some(ialt) = i_alt {
                let a = toks[ialt];
                if a != "." && a != "?" && a != "A" && a != "1" {
                    continue;
                }
            }
            let (Some(ix), Some(iy), Some(iz)) = (i_x, i_y, i_z) else { continue };
            let (Ok(x), Ok(y), Ok(z)) = (
                toks[ix].parse::<f32>(),
                toks[iy].parse::<f32>(),
                toks[iz].parse::<f32>(),
            ) else {
                continue;
            };
            let bfactor = i_b.and_then(|ib| toks[ib].parse::<f32>().ok()).unwrap_or(0.0);
            let model = i_model.and_then(|im| toks[im].parse::<u32>().ok()).unwrap_or(1);
            let chain_id = i_chain
                .map(|ic| toks[ic].to_string())
                .filter(|s| s != "." && s != "?")
                .unwrap_or_else(|| "A".to_string());
            let key = (model, chain_id.clone());
            let idx = if let Some(&i) = active.get(&key) {
                i
            } else {
                let i = chains.len();
                chains.push(ChainTrace { chain_id, model, is_nucleic, points: Vec::new() });
                active.insert(key, i);
                i
            };
            chains[idx].points.push(TracePoint { xyz_a: [x, y, z], bfactor });
        }
    }

    chains.retain(|c| c.points.len() >= 2);
    if chains.is_empty() {
        bail!("未在 mmCIF 文件中检测到有效的蛋白 (CA) 或核酸 (P) 骨架原子");
    }
    Ok(chains)
}

#[inline]
fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}

#[inline]
fn normalize(a: [f32; 3]) -> [f32; 3] {
    let l = norm(a);
    if l > 1e-8 { scale(a, 1.0 / l) } else { [0.0, 0.0, 1.0] }
}

#[inline]
fn pack_normal(n: [f32; 3]) -> [i8; 4] {
    let u = normalize(n);
    [
        (u[0] * 127.0).round().clamp(-127.0, 127.0) as i8,
        (u[1] * 127.0).round().clamp(-127.0, 127.0) as i8,
        (u[2] * 127.0).round().clamp(-127.0, 127.0) as i8,
        0,
    ]
}

/// Light 1-pass Laplacian + Catmull-Rom midpoint subdivision for smooth ChimeraX-like
/// backbone curves while staying tight to actual CA positions.
fn smooth_segment(pts: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let n = pts.len();
    if n <= 2 {
        return pts.to_vec();
    }
    // Mild smoothing (alpha = 0.35) preserves alpha-helices & beta-strands while removing zig-zag
    let mut s = pts.to_vec();
    for i in 1..n - 1 {
        let mid = scale(add(pts[i - 1], pts[i + 1]), 0.5);
        s[i] = add(scale(pts[i], 0.65), scale(mid, 0.35));
    }
    // Subdivide once with Catmull-Rom midpoints (only when chain is reasonably compact)
    let mut out = Vec::with_capacity(n * 2 - 1);
    for i in 0..n - 1 {
        out.push(s[i]);
        let p0 = s[i.saturating_sub(1)];
        let p1 = s[i];
        let p2 = s[i + 1];
        let p3 = s[(i + 2).min(n - 1)];
        let mut m = [0.0f32; 3];
        for k in 0..3 {
            m[k] = 0.5625 * (p1[k] + p2[k]) - 0.0625 * (p0[k] + p3[k]);
        }
        out.push(m);
    }
    out.push(s[n - 1]);
    out
}

/// Appends a parallel-transport (Bishop-frame) capped cylinder tube along `pts_a` (in Angstroms),
/// emitting vertices in MRC pixel units `(p - origin_a) / apix_a + 0.5`.
fn append_tube(
    pts_a: &[[f32; 3]],
    radius_a: f32,
    sides: usize,
    apix_a: [f32; 3],
    origin_a: [f32; 3],
    pos: &mut Vec<[f32; 3]>,
    nrm: &mut Vec<[i8; 4]>,
    tri: &mut Vec<[u32; 3]>,
) {
    let curve = smooth_segment(pts_a);
    let m = curve.len();
    if m < 2 {
        return;
    }

    let mut tangents = Vec::with_capacity(m);
    for i in 0..m {
        let t = if i == 0 {
            sub(curve[1], curve[0])
        } else if i == m - 1 {
            sub(curve[m - 1], curve[m - 2])
        } else {
            sub(curve[i + 1], curve[i - 1])
        };
        tangents.push(normalize(t));
    }

    // Initial Bishop normal perpendicular to tangents[0]
    let t0 = tangents[0];
    let ref_v = if t0[0].abs() < 0.85 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let mut b_n = normalize(cross(t0, ref_v));
    let mut b_b = normalize(cross(t0, b_n));

    let to_px = |p: [f32; 3]| -> [f32; 3] {
        [
            (p[0] - origin_a[0]) / apix_a[0] + 0.5,
            (p[1] - origin_a[1]) / apix_a[1] + 0.5,
            (p[2] - origin_a[2]) / apix_a[2] + 0.5,
        ]
    };

    let base_ring = pos.len() as u32;
    let cos_sin: Vec<(f32, f32)> = (0..sides)
        .map(|k| {
            let ang = 2.0 * std::f32::consts::PI * (k as f32) / (sides as f32);
            (ang.cos(), ang.sin())
        })
        .collect();

    for i in 0..m {
        if i > 0 {
            // Parallel transport b_n onto plane perpendicular to tangents[i]
            let ti = tangents[i];
            let proj = sub(b_n, scale(ti, dot(b_n, ti)));
            if norm(proj) > 1e-6 {
                b_n = normalize(proj);
            } else {
                let rv = if ti[0].abs() < 0.85 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
                b_n = normalize(cross(ti, rv));
            }
            b_b = normalize(cross(ti, b_n));
        }
        let c = curve[i];
        for &(ca, sa) in &cos_sin {
            let dir_a = add(scale(b_n, ca), scale(b_b, sa));
            let p_a = add(c, scale(dir_a, radius_a));
            pos.push(to_px(p_a));
            // Normal in pixel space scales by apix_a (since MESH_VERT divides by 2*extent/dims)
            let dir_px = [dir_a[0] * apix_a[0], dir_a[1] * apix_a[1], dir_a[2] * apix_a[2]];
            nrm.push(pack_normal(dir_px));
        }
    }

    let s = sides as u32;
    for i in 0..(m as u32 - 1) {
        let r0 = base_ring + i * s;
        let r1 = r0 + s;
        for k in 0..s {
            let kn = (k + 1) % s;
            tri.push([r0 + k, r1 + k, r1 + kn]);
            tri.push([r0 + k, r1 + kn, r0 + kn]);
        }
    }

    // Start cap (pointing -tangents[0])
    let start_tip_idx = pos.len() as u32;
    pos.push(to_px(sub(curve[0], scale(tangents[0], radius_a * 0.45))));
    nrm.push(pack_normal(scale(tangents[0], -1.0)));
    for k in 0..s {
        let kn = (k + 1) % s;
        tri.push([start_tip_idx, base_ring + kn, base_ring + k]);
    }

    // End cap (pointing +tangents[m-1])
    let end_ring = base_ring + (m as u32 - 1) * s;
    let end_tip_idx = pos.len() as u32;
    pos.push(to_px(add(curve[m - 1], scale(tangents[m - 1], radius_a * 0.45))));
    nrm.push(pack_normal(tangents[m - 1]));
    for k in 0..s {
        let kn = (k + 1) % s;
        tri.push([end_tip_idx, end_ring + k, end_ring + kn]);
    }
}

/// Loads a PDB/mmCIF structure and meshes every chain as a smooth Cα/P backbone
/// tube in the exact pixel coordinate space of an open MRC/TIFF volume.
pub fn load_and_mesh(
    path: &Path,
    dims: [usize; 3],
    apix_a: [f32; 3],
    origin_a: [f32; 3],
    radius_a: f32,
) -> Result<PdbMesh> {
    let chains_raw = parse_chains(path)?;
    let apix = [
        if apix_a[0] > 0.0 { apix_a[0] } else { 1.0 },
        if apix_a[1] > 0.0 { apix_a[1] } else { 1.0 },
        if apix_a[2] > 0.0 { apix_a[2] } else { 1.0 },
    ];
    let rad = radius_a.clamp(0.8, 25.0);
    // Keep triangle count snappy even for huge ribosomes / multi-dimer arrays
    let total_pts: usize = chains_raw.iter().map(|c| c.points.len()).sum();
    let sides = if total_pts > 15_000 { 8 } else { 10 };

    let mut pos = Vec::new();
    let mut nrm = Vec::new();
    let mut tri = Vec::new();
    let mut meta_chains = Vec::with_capacity(chains_raw.len());
    let mut total_res: u32 = 0;
    let mut in_bounds: u32 = 0;

    for ch in &chains_raw {
        let first_tri = tri.len() as u32;
        let max_jump = if ch.is_nucleic { 12.0 } else { 7.5 };

        let mut b_sum = 0.0f64;
        for pt in &ch.points {
            b_sum += pt.bfactor as f64;
            let px = (pt.xyz_a[0] - origin_a[0]) / apix[0] + 0.5;
            let py = (pt.xyz_a[1] - origin_a[1]) / apix[1] + 0.5;
            let pz = (pt.xyz_a[2] - origin_a[2]) / apix[2] + 0.5;
            if px >= 0.0 && px <= dims[0] as f32 && py >= 0.0 && py <= dims[1] as f32 && pz >= 0.0 && pz <= dims[2] as f32 {
                in_bounds += 1;
            }
        }
        total_res += ch.points.len() as u32;

        // Split chain at breaks > max_jump so missing loops never draw cross-box lines
        let mut seg: Vec<[f32; 3]> = Vec::new();
        for pt in &ch.points {
            if let Some(&prev) = seg.last() {
                if norm(sub(pt.xyz_a, prev)) > max_jump {
                    if seg.len() >= 2 {
                        append_tube(&seg, rad, sides, apix, origin_a, &mut pos, &mut nrm, &mut tri);
                    }
                    seg.clear();
                }
            }
            seg.push(pt.xyz_a);
        }
        if seg.len() >= 2 {
            append_tube(&seg, rad, sides, apix, origin_a, &mut pos, &mut nrm, &mut tri);
        }

        let tris = tri.len() as u32 - first_tri;
        if tris > 0 {
            meta_chains.push(ChainMeta {
                id: ch.chain_id.clone(),
                model: ch.model,
                residues: ch.points.len() as u32,
                b_mean: (b_sum / ch.points.len().max(1) as f64) as f32,
                first_tri,
                tris,
            });
        }
    }

    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "molecule.pdb".to_string());

    Ok(PdbMesh {
        dims,
        name,
        n_residues: total_res,
        in_bounds,
        chains: meta_chains,
        pos,
        nrm,
        tri,
    })
}

impl PdbMesh {
    /// Binary payload for `ui/pro/surfaces.js`:
    /// `[w, h, d, nChains, nVert, nTri, metaJsonLen]` (7 u32 LE),
    /// `metaJson` (UTF-8, zero-padded to 4-byte alignment),
    /// `pos` (`f32 * 3 * nVert`), `nrm` (`i8 * 4 * nVert`), `tri` (`u32 * 3 * nTri`).
    pub fn encode(&self) -> Result<Vec<u8>> {
        let meta = MeshHeaderMeta {
            name: self.name.clone(),
            n_residues: self.n_residues,
            in_bounds: self.in_bounds,
            chains: self.chains.clone(),
        };
        let meta_bytes = serde_json::to_vec(&meta)?;
        let meta_padded = (meta_bytes.len() + 3) & !3;
        let mut out = Vec::with_capacity(
            28 + meta_padded + self.pos.len() * 16 + self.tri.len() * 12,
        );
        let mut put = |v: u32| out.extend_from_slice(&v.to_le_bytes());
        for v in [
            self.dims[0],
            self.dims[1],
            self.dims[2],
            self.chains.len(),
            self.pos.len(),
            self.tri.len(),
            meta_bytes.len(),
        ] {
            put(v as u32);
        }
        out.extend_from_slice(&meta_bytes);
        out.resize(28 + meta_padded, 0);
        for p in &self.pos {
            for v in p {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        for n in &self.nrm {
            out.extend(n.iter().map(|&b| b as u8));
        }
        for t in &self.tri {
            for v in t {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_PDB: &str = "\
ATOM      1  N   ALA A   1      10.000  20.000  30.000  1.00 54.70           N
ATOM      2  CA  ALA A   1      10.000  20.000  30.000  1.00 54.70           C
ATOM      3  CA  GLY A   2      13.800  20.000  30.000  1.00 54.70           C
ATOM      4  CA  VAL A   3      17.600  21.500  30.000  1.00 54.70           C
ATOM      5  CA  LEU A   4      35.000  21.500  30.000  1.00 54.70           C
ATOM      6  CA  ILE A   5      38.800  21.500  30.000  1.00 54.70           C
TER
ATOM      7  CA  ALA B   1      10.000  40.000  30.000  1.00 48.20           C
ATOM      8  CA  GLY B   2      13.800  40.000  30.000  1.00 48.20           C
ATOM      9  CA  VAL B   3      17.600  42.000  30.000  1.00 48.20           C
END
";

    const SAMPLE_CIF: &str = "\
data_test
loop_
_atom_site.group_PDB
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.auth_asym_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
ATOM CA . A 10.0 20.0 30.0 54.7
ATOM CA B A 99.0 99.0 99.0 54.7
ATOM CA . A 13.8 20.0 30.0 54.7
ATOM CA . A 17.6 21.5 30.0 54.7
ATOM CA . B 10.0 40.0 30.0 48.2
ATOM CA . B 13.8 40.0 30.0 48.2
";

    #[test]
    fn parses_pdb_chains_and_splits_breaks() {
        let chains = parse_pdb_str(SAMPLE_PDB).unwrap();
        assert_eq!(chains.len(), 2);
        assert_eq!(chains[0].chain_id, "A");
        assert_eq!(chains[0].points.len(), 5);
        assert_eq!(chains[1].chain_id, "B");
        assert_eq!(chains[1].points.len(), 3);
    }

    #[test]
    fn parses_mmcif_and_filters_altloc() {
        let chains = parse_mmcif_str(SAMPLE_CIF).unwrap();
        assert_eq!(chains.len(), 2);
        assert_eq!(chains[0].points.len(), 3); // altLoc B skipped
        assert_eq!(chains[1].points.len(), 2);
    }

    #[test]
    fn mesh_coordinates_match_mrc_voxel_centres() {
        let dir = std::env::temp_dir();
        let path = dir.join("tmv_test_pdb_mesh.pdb");
        std::fs::write(&path, SAMPLE_PDB).unwrap();
        let m = load_and_mesh(&path, [100, 100, 50], [2.0, 2.0, 2.0], [0.0, 0.0, 0.0], 3.0).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(m.chains.len(), 2);
        assert_eq!(m.n_residues, 8);
        assert_eq!(m.in_bounds, 8);
        assert!(!m.pos.is_empty());
        assert_eq!(m.pos.len(), m.nrm.len());
        // All triangle indices must be valid and coordinates finite & near expected pixel range
        for t in &m.tri {
            for &v in t {
                assert!((v as usize) < m.pos.len());
                let p = m.pos[v as usize];
                assert!(p[0].is_finite() && p[1].is_finite() && p[2].is_finite());
                assert!(p[0] > 2.0 && p[0] < 25.0);
                assert!(p[1] > 7.0 && p[1] < 25.0);
                assert!(p[2] > 12.0 && p[2] < 19.0);
            }
        }
        let enc = m.encode().unwrap();
        assert!(enc.len() > 28);
    }
}
