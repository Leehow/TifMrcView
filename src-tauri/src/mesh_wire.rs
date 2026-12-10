//! Self-describing binary wire format `TMVM` v2 for publication 3D geometry
//! (raw-density isosurfaces, molecules, recolor deltas, and instanced spheres).
//!
//! Layout (all little-endian, every section starts on a 4-byte boundary):
//! - 64-byte header:
//!   - `0..4`   : magic `b"TMVM"`
//!   - `4..6`   : `version: u16 = 2`
//!   - `6..8`   : `kind: u16` (1 = density isosurface, 2 = molecule, 3 = recolor delta)
//!   - `8..12`  : `flags: u32`
//!   - `12..24` : `dims: [u32; 3]` (full reference image width, height, depth)
//!   - `24..28` : `n_vert: u32`
//!   - `28..32` : `n_tri: u32`
//!   - `32..36` : `n_comp: u32`
//!   - `36..40` : `n_sphere: u32`
//!   - `40..44` : `meta_len: u32` (JSON byte length before 4-byte padding)
//!   - `44..48` : `mesh_id: u32` (cache generation echoed by recolor/export)
//!   - `48..52` : `n_sections: u32` (entries in the directory table right after header)
//!   - `52..64` : `reserved: [u32; 3] = [0, 0, 0]`
//! - Section directory: `n_sections × 12` bytes: `(tag: [u8; 4], offset: u32, byte_len: u32)`
//! - `META` JSON (UTF-8, zero-padded to 4-byte alignment)
//! - Binary sections referenced by exact `(offset, byte_len)` in the directory:
//!   - `POS ` : `f32 × 3 × n_vert` (image pixels for kind 1; Angstroms for kind 2)
//!   - `NRM ` : `i16 × 4 × n_vert` (rounded SNORM normals; `w` carries cap/material flag)
//!   - `COL ` : `u8 × 4 × n_vert`  (sRGB RGB + linear alpha)
//!   - `ZONE` : `u16 × n_vert`     (0 = unzoned/other, 1.. = label/chain/zone id; padded to 4B)
//!   - `COMP` : `u32 × n_vert`     (connected component rank; 0 = largest)
//!   - `SCAL` : `f32 × n_vert`     (raw scalar values for quantitative colormap/legend)
//!   - `TRI ` : `u32 × 3 × n_tri`  (outward CCW indices)
//!   - `CTAB` : `48 B × n_comp`    (component metrics & triangle/vertex ranges)
//!   - `RNG ` : `16 B × n_range`   (draw ranges: `first_tri, tris, key, material`)
//!   - `SPH ` : `24 B × n_sphere`  (instanced sphere records: `xyz[3], radius_a, rgba[4], zone_u16, elem_u16`)

use anyhow::{bail, Result};
use serde::Serialize;

pub const TMVM_MAGIC: [u8; 4] = *b"TMVM";
pub const TMVM_VERSION: u16 = 2;

pub const KIND_DENSITY_ISO: u16 = 1;
pub const KIND_MOLECULE: u16 = 2;
pub const KIND_RECOLOR_DELTA: u16 = 3;

pub const FLAG_COL: u32 = 1 << 0;
pub const FLAG_ZONE: u32 = 1 << 1;
pub const FLAG_COMP: u32 = 1 << 2;
pub const FLAG_SCAL: u32 = 1 << 3;
pub const FLAG_SPH: u32 = 1 << 4;
pub const FLAG_CAPPED: u32 = 1 << 5;
pub const FLAG_PREVIEW: u32 = 1 << 6;
pub const FLAG_NRM_I16: u32 = 1 << 7; // Always set in v2 (unified i16×4 SNORM normals)

pub const TAG_META: [u8; 4] = *b"META";
pub const TAG_POS: [u8; 4] = *b"POS ";
pub const TAG_NRM: [u8; 4] = *b"NRM ";
pub const TAG_COL: [u8; 4] = *b"COL ";
pub const TAG_ZONE: [u8; 4] = *b"ZONE";
pub const TAG_COMP: [u8; 4] = *b"COMP";
pub const TAG_SCAL: [u8; 4] = *b"SCAL";
pub const TAG_TRI: [u8; 4] = *b"TRI ";
pub const TAG_CTAB: [u8; 4] = *b"CTAB";
pub const TAG_RNG: [u8; 4] = *b"RNG ";
pub const TAG_SPH: [u8; 4] = *b"SPH ";

/// 48-byte component table entry (`CTAB`).
#[derive(Debug, Clone, Copy, Default)]
pub struct ComponentEntry {
    pub first_tri: u32,
    pub tris: u32,
    pub first_vert: u32,
    pub verts: u32,
    /// Largest physical bounding-box extent (Å).
    pub size: f32,
    /// Physical surface area (Å²).
    pub area: f32,
    /// Signed physical volume (Å³); negative for cavities, 0/truncated when `touches_border`.
    pub volume: f32,
    /// Bit 0 = touches_border (open/truncated by ROI/clip), Bit 1 = cavity (negative signed vol).
    pub flags: u32,
    pub centroid: [f32; 3],
    pub zone_major: u16,
    pub pad: u16,
}

pub const COMP_FLAG_TOUCHES_BORDER: u32 = 1 << 0;
pub const COMP_FLAG_CAVITY: u32 = 1 << 1;

/// 16-byte draw range entry (`RNG`).
#[derive(Debug, Clone, Copy, Default)]
pub struct DrawRange {
    pub first_tri: u32,
    pub tris: u32,
    pub key: u32,
    pub material: u32,
}

/// 24-byte instanced sphere record (`SPH`).
#[derive(Debug, Clone, Copy, Default)]
pub struct SphereRecord {
    pub xyz: [f32; 3],
    pub radius_a: f32,
    pub rgba: [u8; 4],
    pub zone: u16,
    pub atomic_num: u16,
}

pub struct TmvmPayload<'a, M: Serialize> {
    pub kind: u16,
    pub flags: u32,
    pub dims: [u32; 3],
    pub mesh_id: u32,
    pub meta: &'a M,
    pub pos: Option<&'a [[f32; 3]]>,
    pub nrm: Option<&'a [[i16; 4]]>,
    pub col: Option<&'a [[u8; 4]]>,
    pub zone: Option<&'a [u16]>,
    pub comp: Option<&'a [u32]>,
    pub scal: Option<&'a [f32]>,
    pub tri: Option<&'a [[u32; 3]]>,
    pub ctab: Option<&'a [ComponentEntry]>,
    pub rng: Option<&'a [DrawRange]>,
    pub sph: Option<&'a [SphereRecord]>,
}

#[inline]
fn pad4(n: usize) -> usize {
    (n + 3) & !3
}

/// Encodes a `TMVM` v2 binary message with an explicit bounds-checked section directory.
pub fn encode_tmvm<M: Serialize>(p: &TmvmPayload<'_, M>) -> Result<Vec<u8>> {
    let meta_bytes = serde_json::to_vec(p.meta)?;
    let n_vert = p
        .pos
        .map(|s| s.len())
        .or_else(|| p.col.map(|s| s.len()))
        .or_else(|| p.zone.map(|s| s.len()))
        .or_else(|| p.scal.map(|s| s.len()))
        .unwrap_or(0);
    let n_tri = p.tri.map_or(0, |s| s.len());
    let n_comp = p.ctab.map_or(0, |s| s.len());
    let n_sphere = p.sph.map_or(0, |s| s.len());

    let mut flags = p.flags | FLAG_NRM_I16;
    if p.col.is_some() { flags |= FLAG_COL; }
    if p.zone.is_some() { flags |= FLAG_ZONE; }
    if p.comp.is_some() { flags |= FLAG_COMP; }
    if p.scal.is_some() { flags |= FLAG_SCAL; }
    if p.sph.is_some() { flags |= FLAG_SPH; }

    // Gather section descriptors (tag, unpadded byte length)
    let mut sections: Vec<([u8; 4], usize)> = Vec::with_capacity(12);
    sections.push((TAG_META, meta_bytes.len()));
    if let Some(s) = p.pos { sections.push((TAG_POS, s.len() * 12)); }
    if let Some(s) = p.nrm { sections.push((TAG_NRM, s.len() * 8)); }
    if let Some(s) = p.col { sections.push((TAG_COL, s.len() * 4)); }
    if let Some(s) = p.zone { sections.push((TAG_ZONE, s.len() * 2)); }
    if let Some(s) = p.comp { sections.push((TAG_COMP, s.len() * 4)); }
    if let Some(s) = p.scal { sections.push((TAG_SCAL, s.len() * 4)); }
    if let Some(s) = p.tri { sections.push((TAG_TRI, s.len() * 12)); }
    if let Some(s) = p.ctab { sections.push((TAG_CTAB, s.len() * 48)); }
    if let Some(s) = p.rng { sections.push((TAG_RNG, s.len() * 16)); }
    if let Some(s) = p.sph { sections.push((TAG_SPH, s.len() * 24)); }

    let header_and_dir = 64 + sections.len() * 12;
    let mut cursor = header_and_dir;
    let mut dir: Vec<([u8; 4], u32, u32)> = Vec::with_capacity(sections.len());
    for &(tag, len) in &sections {
        if cursor > u32::MAX as usize || len > u32::MAX as usize {
            bail!("TMVM payload exceeds 4 GiB limit");
        }
        dir.push((tag, cursor as u32, len as u32));
        cursor += pad4(len);
    }

    let mut out = Vec::with_capacity(cursor);
    // 64-byte header
    out.extend_from_slice(&TMVM_MAGIC);
    out.extend_from_slice(&TMVM_VERSION.to_le_bytes());
    out.extend_from_slice(&p.kind.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    for d in p.dims {
        out.extend_from_slice(&d.to_le_bytes());
    }
    for v in [
        n_vert as u32,
        n_tri as u32,
        n_comp as u32,
        n_sphere as u32,
        meta_bytes.len() as u32,
        p.mesh_id,
        dir.len() as u32,
        0u32,
        0u32,
        0u32,
    ] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    debug_assert_eq!(out.len(), 64);

    // Section directory
    for &(tag, off, len) in &dir {
        out.extend_from_slice(&tag);
        out.extend_from_slice(&off.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
    }
    debug_assert_eq!(out.len(), header_and_dir);

    let push_pad = |buf: &mut Vec<u8>| {
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
    };

    // META
    out.extend_from_slice(&meta_bytes);
    push_pad(&mut out);

    if let Some(pos) = p.pos {
        for v in pos {
            for c in v { out.extend_from_slice(&c.to_le_bytes()); }
        }
    }
    if let Some(nrm) = p.nrm {
        for v in nrm {
            for c in v { out.extend_from_slice(&c.to_le_bytes()); }
        }
    }
    if let Some(col) = p.col {
        for v in col {
            out.extend_from_slice(v);
        }
    }
    if let Some(zone) = p.zone {
        for &z in zone {
            out.extend_from_slice(&z.to_le_bytes());
        }
        push_pad(&mut out);
    }
    if let Some(comp) = p.comp {
        for &c in comp {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    if let Some(scal) = p.scal {
        for &s in scal {
            out.extend_from_slice(&s.to_le_bytes());
        }
    }
    if let Some(tri) = p.tri {
        for t in tri {
            for i in t { out.extend_from_slice(&i.to_le_bytes()); }
        }
    }
    if let Some(ctab) = p.ctab {
        for c in ctab {
            out.extend_from_slice(&c.first_tri.to_le_bytes());
            out.extend_from_slice(&c.tris.to_le_bytes());
            out.extend_from_slice(&c.first_vert.to_le_bytes());
            out.extend_from_slice(&c.verts.to_le_bytes());
            out.extend_from_slice(&c.size.to_le_bytes());
            out.extend_from_slice(&c.area.to_le_bytes());
            out.extend_from_slice(&c.volume.to_le_bytes());
            out.extend_from_slice(&c.flags.to_le_bytes());
            for cc in c.centroid { out.extend_from_slice(&cc.to_le_bytes()); }
            out.extend_from_slice(&c.zone_major.to_le_bytes());
            out.extend_from_slice(&c.pad.to_le_bytes());
        }
    }
    if let Some(rng) = p.rng {
        for r in rng {
            out.extend_from_slice(&r.first_tri.to_le_bytes());
            out.extend_from_slice(&r.tris.to_le_bytes());
            out.extend_from_slice(&r.key.to_le_bytes());
            out.extend_from_slice(&r.material.to_le_bytes());
        }
    }
    if let Some(sph) = p.sph {
        for s in sph {
            for cc in s.xyz { out.extend_from_slice(&cc.to_le_bytes()); }
            out.extend_from_slice(&s.radius_a.to_le_bytes());
            out.extend_from_slice(&s.rgba);
            out.extend_from_slice(&s.zone.to_le_bytes());
            out.extend_from_slice(&s.atomic_num.to_le_bytes());
        }
    }
    debug_assert_eq!(out.len(), cursor);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tmvm_v2_header_and_directory_alignment() {
        let meta = serde_json::json!({"ok": true, "level": 1.5});
        let pos = vec![[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
        let nrm = vec![[0i16, 0, 32767, 0]; 3];
        let col = vec![[255u8, 128, 64, 255]; 3];
        let zone = vec![1u16, 2, 1]; // 6 bytes -> padded to 8
        let comp = vec![0u32; 3];
        let tri = vec![[0u32, 1, 2]];
        let ctab = vec![ComponentEntry {
            first_tri: 0,
            tris: 1,
            first_vert: 0,
            verts: 3,
            size: 10.0,
            area: 12.5,
            volume: 0.0,
            flags: 0,
            centroid: [4.0, 5.0, 6.0],
            zone_major: 1,
            pad: 0,
        }];
        let bytes = encode_tmvm(&TmvmPayload {
            kind: KIND_DENSITY_ISO,
            flags: 0,
            dims: [128, 128, 64],
            mesh_id: 42,
            meta: &meta,
            pos: Some(&pos),
            nrm: Some(&nrm),
            col: Some(&col),
            zone: Some(&zone),
            comp: Some(&comp),
            scal: None,
            tri: Some(&tri),
            ctab: Some(&ctab),
            rng: None,
            sph: None,
        })
        .unwrap();

        assert_eq!(&bytes[0..4], b"TMVM");
        assert_eq!(u16::from_le_bytes(bytes[4..6].try_into().unwrap()), 2);
        assert_eq!(u16::from_le_bytes(bytes[6..8].try_into().unwrap()), KIND_DENSITY_ISO);
        let n_sec = u32::from_le_bytes(bytes[48..52].try_into().unwrap()) as usize;
        assert_eq!(n_sec, 8); // META, POS, NRM, COL, ZONE, COMP, TRI, CTAB
        for i in 0..n_sec {
            let base = 64 + i * 12;
            let off = u32::from_le_bytes(bytes[base + 4..base + 8].try_into().unwrap()) as usize;
            let len = u32::from_le_bytes(bytes[base + 8..base + 12].try_into().unwrap()) as usize;
            assert_eq!(off % 4, 0, "section {i} not 4-byte aligned");
            assert!(off + len <= bytes.len());
        }
    }
}
