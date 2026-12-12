//! Molecular structure parser (PDB & mmCIF) and publication 3D mesher
//! (Cartoon Ribbons with helices/strands/arrows/nucleic-rungs, smooth Cα/P
//! backbone tubes, and Goodsell/vdW instanced sphere clouds) for TifMrcView Pro.
//!
//! - Preserves legacy v1 `load_and_mesh` / `PdbMesh::encode` (pixel-space tubes)
//!   with Astra's Round-2 outward side-wall winding & cap-normal `apix` fixes.
//! - Adds v2 `Structure` + `build_molecule_tmvm` storing vertex positions in
//!   native Ångströms (`POS`) with `i16×4` SNORM normals, `ZONE` (chain+1),
//!   `COL` (chain / secondary-structure / B-factor / Goodsell element tint),
//!   and `SPH` instanced sphere records so `fitmap` updates only a 4×4 matrix!

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

use anyhow::{bail, Context, Result};
use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};

use crate::color_zone::GOODSELL_PALETTE;
use crate::geom3::{
    add3, angle_rad, cross3, dihedral_rad, dot3, eval_natural_cubic_spline, norm3, normalize3,
    pack_normal_i16, scale3, sub3,
};
use crate::mesh_wire::{encode_tmvm, DrawRange, SphereRecord, TmvmPayload, KIND_MOLECULE};

// ---------------------------------------------------------------------------
// Legacy v1 Cα/P trace types (kept 100% backward-compatible for pdb_overlay_mesh)
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// Full v2 Structure model (all heavy atoms, residues, secondary structure)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ResidueKind {
    Protein,
    Nucleic,
    Ligand,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SecondaryStructure {
    Coil,
    Helix,
    Strand,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SsSource {
    Header,
    Estimated,
    None,
}

#[derive(Debug, Clone)]
pub struct AtomRec {
    pub xyz: [f32; 3],
    pub bfactor: f32,
    pub atomic_num: u8,
    pub name: [u8; 4],
    pub residue_idx: u32,
    pub het: bool,
}

#[derive(Debug, Clone)]
pub struct ResidueRec {
    pub name: [u8; 3],
    pub seq: i32,
    pub icode: u8,
    pub chain_idx: u32,
    pub kind: ResidueKind,
    pub ss: SecondaryStructure,
    pub first_atom: u32,
    pub atom_count: u32,
    pub ca_atom: Option<u32>,
    pub o_atom: Option<u32>,
    pub p_atom: Option<u32>,
    pub c1p_atom: Option<u32>,
    pub base_tip_atom: Option<u32>, // N1 for purine (has N9), else N3 (Watson-Crick edge!)
}

#[derive(Debug, Clone)]
pub struct ChainRec {
    pub id: String,
    pub model: u32,
    pub first_res: u32,
    pub res_count: u32,
}

#[derive(Debug, Clone)]
struct SsRange {
    chain: String,
    start_seq: i32,
    start_icode: u8,
    end_seq: i32,
    end_icode: u8,
    ss: SecondaryStructure,
}

#[derive(Debug, Clone)]
pub struct Structure {
    pub name: String,
    pub atoms: Vec<AtomRec>,
    pub residues: Vec<ResidueRec>,
    pub chains: Vec<ChainRec>,
    pub ss_source: SsSource,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum MolRepresentation {
    Cartoon {
        #[serde(default = "default_cartoon_scale")]
        scale: f32,
        #[serde(default = "default_true")]
        nucleic_rungs: bool,
    },
    Tube {
        #[serde(default = "default_tube_radius")]
        radius_a: f32,
    },
    Spheres {
        #[serde(default)]
        goodsell_radii: bool,
        #[serde(default)]
        residue_lod: bool,
    },
    Surface {
        #[serde(default = "default_surface_res")]
        resolution_a: f32,
    },
}

fn default_cartoon_scale() -> f32 { 1.0 }
fn default_tube_radius() -> f32 { 2.5 }
fn default_surface_res() -> f32 { 6.0 }
fn default_true() -> bool { true }

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum MolColorMode {
    Chain,
    Pair,
    SecondaryStructure,
    BFactor,
    Goodsell,
    Element,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MolTmvmMeta {
    pub name: String,
    pub n_atoms: u32,
    pub n_residues: u32,
    pub n_chains: u32,
    pub ss_source: SsSource,
    pub representation: String,
    pub color_mode: MolColorMode,
    pub coords_unit: &'static str,
    pub apix_a: [f32; 3],
    pub mrc_origin_a: [f32; 3],
    pub mol_to_pixel: [f32; 16],
    pub mol_normal_mat: [f32; 9],
    pub chains: Vec<ChainMeta>,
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

fn atomic_number_from(elem: &str, atom_name: &str) -> u8 {
    let e = elem.trim().to_ascii_uppercase();
    let sym = if !e.is_empty() {
        e.as_str()
    } else {
        let a = atom_name.trim_start_matches(|c: char| c.is_ascii_digit());
        if a.starts_with("FE") { "FE" }
        else if a.starts_with("ZN") { "ZN" }
        else if a.starts_with("MG") { "MG" }
        else if a.starts_with("CA") && atom_name.trim() != "CA" { "CA" }
        else if let Some(ch) = a.chars().next() {
            match ch {
                'H' | 'D' => "H",
                'C' => "C",
                'N' => "N",
                'O' => "O",
                'P' => "P",
                'S' => "S",
                _ => "C",
            }
        } else {
            "C"
        }
    };
    match sym {
        "H" | "D" => 1,
        "C" => 6,
        "N" => 7,
        "O" => 8,
        "F" => 9,
        "NA" => 11,
        "MG" => 12,
        "P" => 15,
        "S" => 16,
        "CL" => 17,
        "K" => 19,
        "CA" => 20,
        "MN" => 25,
        "FE" => 26,
        "ZN" => 30,
        "SE" => 34,
        _ => 6,
    }
}

fn pack4(s: &str) -> [u8; 4] {
    let mut b = [b' '; 4];
    for (dst, &src) in b.iter_mut().zip(s.trim().as_bytes()) {
        *dst = src;
    }
    b
}

fn pack3(s: &str) -> [u8; 3] {
    let mut b = [b' '; 3];
    for (dst, &src) in b.iter_mut().zip(s.trim().as_bytes()) {
        *dst = src;
    }
    b
}

fn is_water(res: &str) -> bool {
    matches!(res.trim(), "HOH" | "WAT" | "DOD" | "SOL" | "TIP3")
}

/// Parses a complete molecular `Structure` (all heavy atoms, residues, chains, deposited
/// `HELIX`/`SHEET`/`_struct_conf`/`_struct_sheet_range` + P-SEA Cα geometric SS fallback).
pub fn parse_structure(path: &Path) -> Result<Structure> {
    let mut reader = open_text(path)?;
    let mut text = String::new();
    reader.read_to_string(&mut text)?;
    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "molecule.pdb".to_string());
    if is_cif_path(path) || text.lines().take(30).any(|l| l.trim_start().starts_with("data_")) {
        parse_structure_mmcif(&text, name)
    } else {
        parse_structure_pdb(&text, name)
    }
}

struct RawAtom {
    model: u32,
    chain: String,
    res_seq: i32,
    icode: u8,
    res_name: String,
    atom_name: String,
    element: String,
    xyz: [f32; 3],
    bfactor: f32,
    het: bool,
}

fn parse_structure_pdb(text: &str, name: String) -> Result<Structure> {
    let mut raw_atoms = Vec::new();
    let mut ss_ranges = Vec::new();
    let mut model = 1u32;

    for line in text.lines() {
        if line.starts_with("MODEL ") {
            if let Some(m) = line[6..].trim().parse::<u32>().ok() {
                model = m;
            }
            continue;
        }
        // wwPDB v3.3 HELIX: initChainID=col 20 (idx 19), initSeq=22..25 (21..25), initICode=26 (25),
        // endChainID=col 32 (idx 31), endSeq=34..37 (33..37), endICode=38 (37)
        if line.starts_with("HELIX ") && line.len() >= 38 {
            let ch = line.as_bytes()[19] as char;
            let chain = if ch == ' ' { "A".to_string() } else { ch.to_string() };
            if let (Ok(s0), Ok(s1)) = (line[21..25].trim().parse::<i32>(), line[33..37].trim().parse::<i32>()) {
                ss_ranges.push(SsRange {
                    chain,
                    start_seq: s0,
                    start_icode: line.as_bytes()[25],
                    end_seq: s1,
                    end_icode: line.as_bytes()[37],
                    ss: SecondaryStructure::Helix,
                });
            }
            continue;
        }
        // wwPDB v3.3 SHEET: initChainID=col 22 (idx 21), initSeq=23..26 (22..26), initICode=27 (26),
        // endChainID=col 33 (idx 32), endSeq=34..37 (33..37), endICode=38 (37)
        if line.starts_with("SHEET ") && line.len() >= 38 {
            let ch = line.as_bytes()[21] as char;
            let chain = if ch == ' ' { "A".to_string() } else { ch.to_string() };
            if let (Ok(s0), Ok(s1)) = (line[22..26].trim().parse::<i32>(), line[33..37].trim().parse::<i32>()) {
                ss_ranges.push(SsRange {
                    chain,
                    start_seq: s0,
                    start_icode: line.as_bytes()[26],
                    end_seq: s1,
                    end_icode: line.as_bytes()[37],
                    ss: SecondaryStructure::Strand,
                });
            }
            continue;
        }
        let het = if line.starts_with("ATOM  ") {
            false
        } else if line.starts_with("HETATM") {
            true
        } else {
            continue;
        };
        if line.len() < 54 {
            continue;
        }
        let alt = line.as_bytes()[16] as char;
        if alt != ' ' && alt != 'A' && alt != '1' {
            continue;
        }
        let res_name = line[17..20].trim();
        if is_water(res_name) {
            continue;
        }
        let atom_name = line[12..16].trim();
        let elem = if line.len() >= 78 { line[76..78].trim() } else { "" };
        if atomic_number_from(elem, atom_name) == 1 {
            continue; // drop hydrogens by default (Goodsell Illustrate standard)
        }
        let ch = line.as_bytes()[21] as char;
        let chain = if ch == ' ' { "A".to_string() } else { ch.to_string() };
        let res_seq = line[22..26].trim().parse::<i32>().unwrap_or(0);
        let icode = line.as_bytes()[26];
        let Ok(x) = line[30..38].trim().parse::<f32>() else { continue };
        let Ok(y) = line[38..46].trim().parse::<f32>() else { continue };
        let Ok(z) = line[46..54].trim().parse::<f32>() else { continue };
        let bfactor = if line.len() >= 66 {
            line[60..66].trim().parse::<f32>().unwrap_or(0.0)
        } else {
            0.0
        };
        raw_atoms.push(RawAtom {
            model,
            chain,
            res_seq,
            icode,
            res_name: res_name.to_string(),
            atom_name: atom_name.to_string(),
            element: elem.to_string(),
            xyz: [x, y, z],
            bfactor,
            het,
        });
    }
    build_structure(name, raw_atoms, ss_ranges)
}

/// Real mmCIF tokenizer supporting `loop_`, single `_key value` pairs, quoted strings,
/// and `;`-delimited multiline text blocks.
fn tokenize_mmcif_all(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let lines: Vec<&str> = text.lines().collect();
    let mut li = 0usize;
    while li < lines.len() {
        let line = lines[li];
        if line.starts_with(';') {
            let mut blk = String::from(&line[1..]);
            li += 1;
            while li < lines.len() && !lines[li].starts_with(';') {
                blk.push('\n');
                blk.push_str(lines[li]);
                li += 1;
            }
            tokens.push(blk);
            li += 1;
            continue;
        }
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
                let s = i;
                while i < n && !(bytes[i] == q && (i + 1 == n || bytes[i + 1].is_ascii_whitespace())) {
                    i += 1;
                }
                tokens.push(line[s..i].to_string());
                if i < n {
                    i += 1;
                }
            } else {
                let s = i;
                while i < n && !bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                tokens.push(line[s..i].to_string());
            }
        }
        li += 1;
    }
    tokens
}

fn parse_structure_mmcif(text: &str, name: String) -> Result<Structure> {
    let toks = tokenize_mmcif_all(text);
    let mut raw_atoms = Vec::new();
    let mut ss_ranges = Vec::new();
    let mut kv: HashMap<String, String> = HashMap::new();

    let mut i = 0usize;
    while i < toks.len() {
        if toks[i] == "loop_" {
            i += 1;
            let mut cols = Vec::new();
            while i < toks.len() && toks[i].starts_with('_') {
                cols.push(toks[i].clone());
                i += 1;
            }
            let ncols = cols.len();
            if ncols == 0 {
                continue;
            }
            let start_rows = i;
            while i < toks.len()
                && toks[i] != "loop_"
                && !toks[i].starts_with('_')
                && !toks[i].starts_with("data_")
                && !toks[i].starts_with("save_")
            {
                i += 1;
            }
            let row_slice = &toks[start_rows..i];
            let find = |names: &[&str]| names.iter().find_map(|&nm| cols.iter().position(|c| c == nm));

            if cols[0].starts_with("_atom_site.") {
                let ig = find(&["_atom_site.group_PDB"]);
                let ia = find(&["_atom_site.auth_atom_id", "_atom_site.label_atom_id"]);
                let ie = find(&["_atom_site.type_symbol"]);
                let ir = find(&["_atom_site.auth_comp_id", "_atom_site.label_comp_id"]);
                let ic = find(&["_atom_site.auth_asym_id", "_atom_site.label_asym_id"]);
                let iseq = find(&["_atom_site.auth_seq_id", "_atom_site.label_seq_id"]);
                let iic = find(&["_atom_site.pdbx_PDB_ins_code"]);
                let ialt = find(&["_atom_site.label_alt_id"]);
                let ix = find(&["_atom_site.Cartn_x"]);
                let iy = find(&["_atom_site.Cartn_y"]);
                let iz = find(&["_atom_site.Cartn_z"]);
                let ib = find(&["_atom_site.B_iso_or_equiv"]);
                let im = find(&["_atom_site.pdbx_PDB_model_num"]);
                if let (Some(ia), Some(ix), Some(iy), Some(iz)) = (ia, ix, iy, iz) {
                    for row in row_slice.chunks_exact(ncols) {
                        let het = ig.map(|k| row[k] == "HETATM").unwrap_or(false);
                        if let Some(k) = ig {
                            if row[k] != "ATOM" && row[k] != "HETATM" {
                                continue;
                            }
                        }
                        if let Some(k) = ialt {
                            let a = row[k].as_str();
                            if a != "." && a != "?" && a != "A" && a != "1" {
                                continue;
                            }
                        }
                        let res_name = ir.map(|k| row[k].as_str()).unwrap_or("UNK");
                        if is_water(res_name) {
                            continue;
                        }
                        let elem = ie.map(|k| row[k].as_str()).unwrap_or("");
                        if atomic_number_from(elem, &row[ia]) == 1 {
                            continue;
                        }
                        let (Ok(x), Ok(y), Ok(z)) = (row[ix].parse::<f32>(), row[iy].parse::<f32>(), row[iz].parse::<f32>()) else {
                            continue;
                        };
                        let chain = ic
                            .map(|k| row[k].as_str())
                            .filter(|s| *s != "." && *s != "?")
                            .unwrap_or("A")
                            .to_string();
                        let res_seq = iseq.and_then(|k| row[k].parse::<i32>().ok()).unwrap_or(0);
                        let icode = iic
                            .and_then(|k| row[k].as_bytes().first().copied())
                            .filter(|&b| b != b'.' && b != b'?')
                            .unwrap_or(b' ');
                        let bfactor = ib.and_then(|k| row[k].parse::<f32>().ok()).unwrap_or(0.0);
                        let model = im.and_then(|k| row[k].parse::<u32>().ok()).unwrap_or(1);
                        raw_atoms.push(RawAtom {
                            model,
                            chain,
                            res_seq,
                            icode,
                            res_name: res_name.to_string(),
                            atom_name: row[ia].clone(),
                            element: elem.to_string(),
                            xyz: [x, y, z],
                            bfactor,
                            het,
                        });
                    }
                }
            } else if cols[0].starts_with("_struct_conf.") {
                let itype = find(&["_struct_conf.conf_type_id"]);
                let ich = find(&["_struct_conf.beg_auth_asym_id", "_struct_conf.beg_label_asym_id"]);
                let is0 = find(&["_struct_conf.beg_auth_seq_id", "_struct_conf.beg_label_seq_id"]);
                let is1 = find(&["_struct_conf.end_auth_seq_id", "_struct_conf.end_label_seq_id"]);
                if let (Some(ich), Some(is0), Some(is1)) = (ich, is0, is1) {
                    for row in row_slice.chunks_exact(ncols) {
                        let ok = itype.map(|k| row[k].to_ascii_uppercase().starts_with("HELX")).unwrap_or(true);
                        if !ok {
                            continue;
                        }
                        if let (Ok(s0), Ok(s1)) = (row[is0].parse::<i32>(), row[is1].parse::<i32>()) {
                            ss_ranges.push(SsRange {
                                chain: row[ich].clone(),
                                start_seq: s0,
                                start_icode: b' ',
                                end_seq: s1,
                                end_icode: b' ',
                                ss: SecondaryStructure::Helix,
                            });
                        }
                    }
                }
            } else if cols[0].starts_with("_struct_sheet_range.") {
                let ich = find(&["_struct_sheet_range.beg_auth_asym_id", "_struct_sheet_range.beg_label_asym_id"]);
                let is0 = find(&["_struct_sheet_range.beg_auth_seq_id", "_struct_sheet_range.beg_label_seq_id"]);
                let is1 = find(&["_struct_sheet_range.end_auth_seq_id", "_struct_sheet_range.end_label_seq_id"]);
                if let (Some(ich), Some(is0), Some(is1)) = (ich, is0, is1) {
                    for row in row_slice.chunks_exact(ncols) {
                        if let (Ok(s0), Ok(s1)) = (row[is0].parse::<i32>(), row[is1].parse::<i32>()) {
                            ss_ranges.push(SsRange {
                                chain: row[ich].clone(),
                                start_seq: s0,
                                start_icode: b' ',
                                end_seq: s1,
                                end_icode: b' ',
                                ss: SecondaryStructure::Strand,
                            });
                        }
                    }
                }
            }
        } else if toks[i].starts_with('_') && i + 1 < toks.len() {
            kv.insert(toks[i].clone(), toks[i + 1].clone());
            i += 2;
        } else {
            i += 1;
        }
    }

    // Also inspect single-record key-value `_struct_conf.*` / `_struct_sheet_range.*`!
    if let (Some(ch), Some(s0), Some(s1)) = (
        kv.get("_struct_conf.beg_auth_asym_id").or_else(|| kv.get("_struct_conf.beg_label_asym_id")),
        kv.get("_struct_conf.beg_auth_seq_id").or_else(|| kv.get("_struct_conf.beg_label_seq_id")),
        kv.get("_struct_conf.end_auth_seq_id").or_else(|| kv.get("_struct_conf.end_label_seq_id")),
    ) {
        let ok = kv
            .get("_struct_conf.conf_type_id")
            .map(|t| t.to_ascii_uppercase().starts_with("HELX"))
            .unwrap_or(true);
        if ok {
            if let (Ok(a), Ok(b)) = (s0.parse::<i32>(), s1.parse::<i32>()) {
                ss_ranges.push(SsRange {
                    chain: ch.clone(),
                    start_seq: a,
                    start_icode: b' ',
                    end_seq: b,
                    end_icode: b' ',
                    ss: SecondaryStructure::Helix,
                });
            }
        }
    }
    if let (Some(ch), Some(s0), Some(s1)) = (
        kv.get("_struct_sheet_range.beg_auth_asym_id").or_else(|| kv.get("_struct_sheet_range.beg_label_asym_id")),
        kv.get("_struct_sheet_range.beg_auth_seq_id").or_else(|| kv.get("_struct_sheet_range.beg_label_seq_id")),
        kv.get("_struct_sheet_range.end_auth_seq_id").or_else(|| kv.get("_struct_sheet_range.end_label_seq_id")),
    ) {
        if let (Ok(a), Ok(b)) = (s0.parse::<i32>(), s1.parse::<i32>()) {
            ss_ranges.push(SsRange {
                chain: ch.clone(),
                start_seq: a,
                start_icode: b' ',
                end_seq: b,
                end_icode: b' ',
                ss: SecondaryStructure::Strand,
            });
        }
    }

    build_structure(name, raw_atoms, ss_ranges)
}

fn build_structure(name: String, raw_atoms: Vec<RawAtom>, ss_ranges: Vec<SsRange>) -> Result<Structure> {
    if raw_atoms.is_empty() {
        bail!("未在分子文件中检测到有效原子");
    }
    let mut atoms = Vec::with_capacity(raw_atoms.len());
    let mut residues: Vec<ResidueRec> = Vec::new();
    let mut chains: Vec<ChainRec> = Vec::new();
    let mut chain_map: BTreeMap<(u32, String), u32> = BTreeMap::new();

    // Group atoms by chain, preserving residue sequence order within each chain
    let mut by_chain: BTreeMap<(u32, String), Vec<RawAtom>> = BTreeMap::new();
    for a in raw_atoms {
        by_chain.entry((a.model, a.chain.clone())).or_default().push(a);
    }

    for ((model, cid), catoms) in by_chain {
        let ch_idx = chains.len() as u32;
        chain_map.insert((model, cid.clone()), ch_idx);
        let first_res = residues.len() as u32;

        let mut i = 0usize;
        while i < catoms.len() {
            let seq = catoms[i].res_seq;
            let icode = catoms[i].icode;
            let rname = catoms[i].res_name.clone();
            let first_atom = atoms.len() as u32;
            let res_idx = residues.len() as u32;

            let mut ca_atom = None;
            let mut o_atom = None;
            let mut p_atom = None;
            let mut c4p_atom = None;
            let mut c1p_atom = None;
            let mut n1_atom = None;
            let mut n3_atom = None;
            let mut has_n9 = false;
            let mut has_n_or_c = false;

            while i < catoms.len() && catoms[i].res_seq == seq && catoms[i].icode == icode {
                let a = &catoms[i];
                let a_idx = atoms.len() as u32;
                let an = a.atom_name.as_str();
                match an {
                    "CA" => ca_atom = Some(a_idx),
                    "O" => o_atom = Some(a_idx),
                    "N" | "C" => has_n_or_c = true,
                    "P" => p_atom = Some(a_idx),
                    "C4'" | "C4*" => c4p_atom = Some(a_idx),
                    "C1'" | "C1*" => c1p_atom = Some(a_idx),
                    "N1" => n1_atom = Some(a_idx),
                    "N3" => n3_atom = Some(a_idx),
                    "N9" => has_n9 = true,
                    _ => {}
                }
                atoms.push(AtomRec {
                    xyz: a.xyz,
                    bfactor: a.bfactor,
                    atomic_num: atomic_number_from(&a.element, &a.atom_name),
                    name: pack4(&a.atom_name),
                    residue_idx: res_idx,
                    het: a.het,
                });
                i += 1;
            }
            let atom_count = atoms.len() as u32 - first_atom;
            let kind = if ca_atom.is_some() && (has_n_or_c || atom_count == 1) {
                ResidueKind::Protein
            } else if p_atom.is_some() || c4p_atom.is_some() {
                ResidueKind::Nucleic
            } else {
                ResidueKind::Ligand
            };
            let base_tip_atom = if has_n9 { n1_atom } else { n3_atom };
            residues.push(ResidueRec {
                name: pack3(&rname),
                seq,
                icode,
                chain_idx: ch_idx,
                kind,
                ss: SecondaryStructure::Coil,
                first_atom,
                atom_count,
                ca_atom,
                o_atom,
                p_atom: p_atom.or(c4p_atom),
                c1p_atom,
                base_tip_atom,
            });
        }
        let res_count = residues.len() as u32 - first_res;
        chains.push(ChainRec { id: cid, model, first_res, res_count });
    }

    // Assign Secondary Structure: Tier 1 (deposited headers) -> Tier 2 (P-SEA geometric on Cα)
    let mut header_hits = 0usize;
    if !ss_ranges.is_empty() {
        for r in &mut residues {
            if r.kind != ResidueKind::Protein {
                continue;
            }
            let ch_id = &chains[r.chain_idx as usize].id;
            for sr in &ss_ranges {
                if sr.chain == *ch_id
                    && (r.seq, r.icode) >= (sr.start_seq, sr.start_icode)
                    && (r.seq, r.icode) <= (sr.end_seq, sr.end_icode)
                {
                    r.ss = sr.ss;
                    header_hits += 1;
                    break;
                }
            }
        }
    }

    let ss_source = if header_hits > 0 {
        SsSource::Header
    } else {
        let est_hits = assign_psea_secondary_structure(&atoms, &mut residues, &chains);
        if est_hits > 0 {
            SsSource::Estimated
        } else {
            SsSource::None
        }
    };

    Ok(Structure { name, atoms, residues, chains, ss_source })
}

/// Tier-2 Cα-only geometric secondary structure assignment (Labesse et al. 1997 P-SEA)
/// with an inter-strand spatial neighbor check (`< 6.0 Å`, `|i - j| >= 3`) to prevent
/// extended coils from being misclassified as β-strands.
fn assign_psea_secondary_structure(
    atoms: &[AtomRec],
    residues: &mut [ResidueRec],
    chains: &[ChainRec],
) -> usize {
    let mut ca_coords: Vec<(usize, [f32; 3])> = Vec::new();
    let mut strand_cand = vec![false; residues.len()];
    let mut assigned = 0usize;

    for ch in chains {
        let r0 = ch.first_res as usize;
        let r1 = r0 + ch.res_count as usize;
        // Collect contiguous Cα segments (break at > 4.5 Å)
        let mut seg: Vec<(usize, [f32; 3])> = Vec::new();
        let flush = |seg: &[(usize, [f32; 3])],
                     residues: &mut [ResidueRec],
                     strand_cand: &mut [bool],
                     ca_coords: &mut Vec<(usize, [f32; 3])>| {
            let m = seg.len();
            for &(ri, p) in seg {
                ca_coords.push((ri, p));
            }
            if m < 4 {
                return;
            }
            let mut is_h = vec![false; m];
            let mut is_e = vec![false; m];
            for i in 0..m {
                let d2 = if i + 2 < m { norm3(sub3(seg[i + 2].1, seg[i].1)) } else { 0.0 };
                let d3 = if i + 3 < m { norm3(sub3(seg[i + 3].1, seg[i].1)) } else { 0.0 };
                let d4 = if i + 4 < m { norm3(sub3(seg[i + 4].1, seg[i].1)) } else { 0.0 };
                let tau = if i >= 1 && i + 1 < m {
                    angle_rad(seg[i - 1].1, seg[i].1, seg[i + 1].1).to_degrees()
                } else {
                    0.0
                };
                let alpha = if i >= 1 && i + 2 < m {
                    dihedral_rad(seg[i - 1].1, seg[i].1, seg[i + 1].1, seg[i + 2].1).to_degrees()
                } else {
                    0.0
                };
                // Helix criteria (P-SEA): d2 ≈ 5.5±0.5, d3 ≈ 5.3±0.5, d4 ≈ 6.4±0.6; τ ≈ 89±12°, α ≈ 50±20°
                let h_dist = d2 > 4.9 && d2 < 6.1 && d3 > 4.7 && d3 < 5.9 && (d4 == 0.0 || (d4 > 5.7 && d4 < 7.1));
                let h_ang = (tau - 89.0).abs() <= 13.0 && (alpha - 50.0).abs() <= 22.0;
                if h_dist || h_ang {
                    is_h[i] = true;
                }
                // Strand criteria: d2 ≈ 6.7±0.6, d3 ≈ 9.9±0.9; τ ≈ 124±14°, α ≈ -170±45° (wraps ±180°)
                let a_wrap = if alpha > 0.0 { alpha - 360.0 } else { alpha };
                let e_dist = d2 > 6.0 && d2 < 7.4 && d3 > 8.8 && d3 < 11.0;
                let e_ang = (tau - 124.0).abs() <= 15.0 && (a_wrap + 170.0).abs() <= 48.0;
                if !is_h[i] && (e_dist || e_ang) {
                    is_e[i] = true;
                }
            }
            // Enforce minimum run lengths: helix >= 5, strand >= 3
            let mut i = 0;
            while i < m {
                if is_h[i] {
                    let s = i;
                    while i < m && is_h[i] { i += 1; }
                    if i - s >= 5 {
                        for k in s..i {
                            residues[seg[k].0].ss = SecondaryStructure::Helix;
                        }
                    }
                } else {
                    i += 1;
                }
            }
            let mut i = 0;
            while i < m {
                if is_e[i] {
                    let s = i;
                    while i < m && is_e[i] { i += 1; }
                    if i - s >= 3 {
                        for k in s..i {
                            strand_cand[seg[k].0] = true;
                        }
                    }
                } else {
                    i += 1;
                }
            }
        };

        for ri in r0..r1 {
            if residues[ri].kind != ResidueKind::Protein {
                continue;
            }
            let Some(ca) = residues[ri].ca_atom else { continue };
            let p = atoms[ca as usize].xyz;
            if let Some(&(_, prev)) = seg.last() {
                if norm3(sub3(p, prev)) > 4.5 {
                    flush(&seg, residues, &mut strand_cand, &mut ca_coords);
                    seg.clear();
                }
            }
            seg.push((ri, p));
        }
        flush(&seg, residues, &mut strand_cand, &mut ca_coords);
    }

    // Confirm strand candidates via spatial sheet pairing (< 6.0 Å with |i - j| >= 3)
    // using a simple 6.0 Å cell hash map.
    let cell = 6.0f32;
    let mut grid: HashMap<(i32, i32, i32), Vec<(usize, [f32; 3])>> = HashMap::new();
    for &(ri, p) in &ca_coords {
        if strand_cand[ri] {
            let key = ((p[0] / cell).floor() as i32, (p[1] / cell).floor() as i32, (p[2] / cell).floor() as i32);
            grid.entry(key).or_default().push((ri, p));
        }
    }
    let mut strand_ok = vec![false; residues.len()];
    for &(ri, p) in &ca_coords {
        if !strand_cand[ri] {
            continue;
        }
        let cx = (p[0] / cell).floor() as i32;
        let cy = (p[1] / cell).floor() as i32;
        let cz = (p[2] / cell).floor() as i32;
        'search: for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if let Some(list) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &(rj, q) in list {
                            let same_ch = residues[ri].chain_idx == residues[rj].chain_idx;
                            if same_ch && (residues[ri].seq - residues[rj].seq).abs() < 3 {
                                continue;
                            }
                            if norm3(sub3(p, q)) <= 6.0 {
                                strand_ok[ri] = true;
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
    }
    for (ri, r) in residues.iter_mut().enumerate() {
        if strand_ok[ri] && r.ss == SecondaryStructure::Coil {
            r.ss = SecondaryStructure::Strand;
        }
        if r.ss != SecondaryStructure::Coil {
            assigned += 1;
        }
    }
    assigned
}

fn goodsell_chain_tint(base: [u8; 3], atomic_num: u8) -> [u8; 4] {
    if atomic_num == 6 {
        // Carbon 20% brighter toward white (Goodsell Illustrate convention)
        [
            (base[0] as f32 * 0.8 + 255.0 * 0.2).round() as u8,
            (base[1] as f32 * 0.8 + 255.0 * 0.2).round() as u8,
            (base[2] as f32 * 0.8 + 255.0 * 0.2).round() as u8,
            255,
        ]
    } else {
        [base[0], base[1], base[2], 255]
    }
}

fn cpk_color(z: u8) -> [u8; 3] {
    match z {
        6 => [156, 162, 168],
        7 => [72, 128, 224],
        8 => [224, 72, 72],
        15 => [240, 152, 48],
        16 => [232, 206, 68],
        12 | 20 => [96, 196, 108],
        26 | 30 => [206, 124, 68],
        _ => [186, 168, 208],
    }
}

fn bfactor_color(b: f32, lo: f32, hi: f32) -> [u8; 3] {
    let t = if hi > lo + 1e-3 { ((b - lo) / (hi - lo)).clamp(0.0, 1.0) } else { 0.7 };
    let r = (0.35 + 0.85 * t).min(1.0);
    let g = (1.25 * t - 0.15).clamp(0.0, 1.0);
    let bl = (0.72 - 0.58 * t).clamp(0.12, 1.0);
    [(r * 255.0) as u8, (g * 255.0) as u8, (bl * 255.0) as u8]
}

fn residue_color(
    mode: MolColorMode,
    chain_idx: usize,
    ss: SecondaryStructure,
    kind: ResidueKind,
    b: f32,
    b_lo: f32,
    b_hi: f32,
) -> [u8; 4] {
    let rgb = match mode {
        MolColorMode::Pair => {
            if chain_idx % 2 == 0 { [248, 204, 96] } else { [54, 214, 198] }
        }
        MolColorMode::SecondaryStructure => match kind {
            ResidueKind::Nucleic => [236, 162, 74],
            _ => match ss {
                SecondaryStructure::Helix => [230, 98, 122],
                SecondaryStructure::Strand => [84, 168, 232],
                SecondaryStructure::Coil => [198, 204, 212],
            },
        },
        MolColorMode::BFactor => bfactor_color(b, b_lo, b_hi),
        MolColorMode::Chain | MolColorMode::Goodsell | MolColorMode::Element => {
            GOODSELL_PALETTE[chain_idx % GOODSELL_PALETTE.len()]
        }
    };
    [rgb[0], rgb[1], rgb[2], 255]
}

/// Builds a `TMVM` v2 binary payload for `structure` in native Ångström coordinates
/// (allowing zero-remesh `fitmap` transforms on the GPU via `molToPixel`!).
pub fn encode_structure_tmvm(
    s: &Structure,
    dims: [u32; 3],
    mesh_id: u32,
    repr: &MolRepresentation,
    color_mode: MolColorMode,
) -> Result<Vec<u8>> {
    encode_structure_tmvm_in_frame(
        s,
        dims,
        [1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0],
        &crate::geom3::MAT4_IDENTITY,
        mesh_id,
        repr,
        color_mode,
    )
}

/// Builds a `TMVM` v2 binary payload for `structure` with explicit reference-volume
/// voxel spacing, MRC origin, and current rigid transform embedded in JSON metadata.
#[allow(clippy::too_many_arguments)]
pub fn encode_structure_tmvm_in_frame(
    s: &Structure,
    dims: [u32; 3],
    apix_a: [f32; 3],
    mrc_origin_a: [f32; 3],
    transform: &crate::geom3::Mat4d,
    mesh_id: u32,
    repr: &MolRepresentation,
    color_mode: MolColorMode,
) -> Result<Vec<u8>> {
    let (mut b_lo, mut b_hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for a in &s.atoms {
        b_lo = b_lo.min(a.bfactor);
        b_hi = b_hi.max(a.bfactor);
    }
    if !b_lo.is_finite() {
        (b_lo, b_hi) = (0.0, 100.0);
    }

    let mut pos: Vec<[f32; 3]> = Vec::new();
    let mut nrm: Vec<[i16; 4]> = Vec::new();
    let mut col: Vec<[u8; 4]> = Vec::new();
    let mut zone: Vec<u16> = Vec::new();
    let mut tri: Vec<[u32; 3]> = Vec::new();
    let mut rng: Vec<DrawRange> = Vec::new();
    let mut sph: Vec<SphereRecord> = Vec::new();
    let mut chain_meta: Vec<ChainMeta> = Vec::new();

    match *repr {
        MolRepresentation::Spheres { goodsell_radii, residue_lod } => {
            let auto_res = residue_lod || s.atoms.len() > 250_000;
            for (ci, ch) in s.chains.iter().enumerate() {
                let r0 = ch.first_res as usize;
                let r1 = r0 + ch.res_count as usize;
                let base_rgb = GOODSELL_PALETTE[ci % GOODSELL_PALETTE.len()];
                let z_id = (ci + 1).min(u16::MAX as usize) as u16;
                let mut b_sum = 0.0f64;
                let mut b_cnt = 0usize;
                for ri in r0..r1 {
                    let res = &s.residues[ri];
                    let a0 = res.first_atom as usize;
                    let a1 = a0 + res.atom_count as usize;
                    if auto_res {
                        let mut c = [0.0f32; 3];
                        let mut rb = 0.0f32;
                        for a in &s.atoms[a0..a1] {
                            c = add3(c, a.xyz);
                            rb += a.bfactor;
                            b_sum += a.bfactor as f64;
                            b_cnt += 1;
                        }
                        let inv = 1.0 / (res.atom_count.max(1) as f32);
                        c = scale3(c, inv);
                        let mut r2 = 0.0f32;
                        for a in &s.atoms[a0..a1] {
                            let d = sub3(a.xyz, c);
                            r2 += dot3(d, d);
                        }
                        let rad = (r2 * inv).sqrt() + 1.5;
                        let rgba = residue_color(color_mode, ci, res.ss, res.kind, rb * inv, b_lo, b_hi);
                        sph.push(SphereRecord { xyz: c, radius_a: rad, rgba, zone: z_id, atomic_num: 6 });
                    } else {
                        for a in &s.atoms[a0..a1] {
                            b_sum += a.bfactor as f64;
                            b_cnt += 1;
                            let rad = if goodsell_radii {
                                match a.atomic_num { 6 => 1.6, 15 | 16 => 1.8, _ => 1.5 }
                            } else {
                                match a.atomic_num { 6 => 1.70, 7 => 1.55, 8 => 1.52, 15 | 16 => 1.80, _ => 1.75 }
                            };
                            let rgba = match color_mode {
                                MolColorMode::Element => {
                                    let c = cpk_color(a.atomic_num);
                                    [c[0], c[1], c[2], 255]
                                }
                                MolColorMode::Goodsell => goodsell_chain_tint(base_rgb, a.atomic_num),
                                _ => residue_color(color_mode, ci, res.ss, res.kind, a.bfactor, b_lo, b_hi),
                            };
                            sph.push(SphereRecord { xyz: a.xyz, radius_a: rad, rgba, zone: z_id, atomic_num: a.atomic_num as u16 });
                        }
                    }
                }
                chain_meta.push(ChainMeta {
                    id: ch.id.clone(),
                    model: ch.model,
                    residues: ch.res_count,
                    b_mean: (b_sum / b_cnt.max(1) as f64) as f32,
                    first_tri: 0,
                    tris: 0,
                });
            }
        }
        MolRepresentation::Tube { radius_a } => {
            let rad = radius_a.clamp(0.5, 25.0);
            let sides = if s.residues.len() > 15_000 { 8 } else { 10 };
            for (ci, ch) in s.chains.iter().enumerate() {
                let first_tri = tri.len() as u32;
                let z_id = (ci + 1).min(u16::MAX as usize) as u16;
                let r0 = ch.first_res as usize;
                let r1 = r0 + ch.res_count as usize;
                let mut seg_pts: Vec<[f32; 3]> = Vec::new();
                let mut seg_col: Vec<[u8; 4]> = Vec::new();
                let mut is_nuc = false;
                let mut b_sum = 0.0f64;
                let mut b_cnt = 0usize;

                for ri in r0..r1 {
                    let res = &s.residues[ri];
                    let Some(ai) = (if res.kind == ResidueKind::Nucleic { res.p_atom } else { res.ca_atom }) else {
                        continue;
                    };
                    let a = &s.atoms[ai as usize];
                    let max_j = if res.kind == ResidueKind::Nucleic { 12.0 } else { 7.5 };
                    b_sum += a.bfactor as f64;
                    b_cnt += 1;
                    if let Some(&prev) = seg_pts.last() {
                        if norm3(sub3(a.xyz, prev)) > max_j || (res.kind == ResidueKind::Nucleic) != is_nuc {
                            if seg_pts.len() >= 2 {
                                append_tube_angstrom(&seg_pts, &seg_col, rad, sides, z_id, &mut pos, &mut nrm, &mut col, &mut zone, &mut tri);
                            }
                            seg_pts.clear();
                            seg_col.clear();
                        }
                    }
                    is_nuc = res.kind == ResidueKind::Nucleic;
                    seg_pts.push(a.xyz);
                    seg_col.push(residue_color(color_mode, ci, res.ss, res.kind, a.bfactor, b_lo, b_hi));
                }
                if seg_pts.len() >= 2 {
                    append_tube_angstrom(&seg_pts, &seg_col, rad, sides, z_id, &mut pos, &mut nrm, &mut col, &mut zone, &mut tri);
                }
                let tris = tri.len() as u32 - first_tri;
                if tris > 0 {
                    rng.push(DrawRange { first_tri, tris, key: ci as u32, material: 0 });
                    chain_meta.push(ChainMeta {
                        id: ch.id.clone(),
                        model: ch.model,
                        residues: ch.res_count,
                        b_mean: (b_sum / b_cnt.max(1) as f64) as f32,
                        first_tri,
                        tris,
                    });
                }
            }
        }
        MolRepresentation::Cartoon { scale, nucleic_rungs } => {
            let cscale = scale.clamp(0.4, 10.0);
            let div = if s.residues.len() < 4_000 { 6 } else if s.residues.len() < 20_000 { 4 } else { 2 };
            for (ci, ch) in s.chains.iter().enumerate() {
                let first_tri = tri.len() as u32;
                let z_id = (ci + 1).min(u16::MAX as usize) as u16;
                let r0 = ch.first_res as usize;
                let r1 = r0 + ch.res_count as usize;
                let mut seg: Vec<usize> = Vec::new();
                let mut is_nuc = false;
                let mut b_sum = 0.0f64;
                let mut b_cnt = 0usize;

                let flush = |seg: &[usize],
                             is_nuc: bool,
                             pos: &mut Vec<[f32; 3]>,
                             nrm: &mut Vec<[i16; 4]>,
                             col: &mut Vec<[u8; 4]>,
                             zone: &mut Vec<u16>,
                             tri: &mut Vec<[u32; 3]>| {
                    if seg.len() < 2 {
                        return;
                    }
                    emit_cartoon_segment(
                        s, seg, is_nuc, ci, z_id, cscale, div, nucleic_rungs,
                        color_mode, b_lo, b_hi, pos, nrm, col, zone, tri,
                    );
                };

                for ri in r0..r1 {
                    let res = &s.residues[ri];
                    let Some(ai) = (if res.kind == ResidueKind::Nucleic { res.p_atom } else { res.ca_atom }) else {
                        continue;
                    };
                    let p = s.atoms[ai as usize].xyz;
                    b_sum += s.atoms[ai as usize].bfactor as f64;
                    b_cnt += 1;
                    let max_j = if res.kind == ResidueKind::Nucleic { 10.0 } else { 5.2 };
                    if let Some(&prev_ri) = seg.last() {
                        let prev_ai = if is_nuc { s.residues[prev_ri].p_atom } else { s.residues[prev_ri].ca_atom }.unwrap();
                        if norm3(sub3(p, s.atoms[prev_ai as usize].xyz)) > max_j || (res.kind == ResidueKind::Nucleic) != is_nuc {
                            flush(&seg, is_nuc, &mut pos, &mut nrm, &mut col, &mut zone, &mut tri);
                            seg.clear();
                        }
                    }
                    is_nuc = res.kind == ResidueKind::Nucleic;
                    seg.push(ri);
                }
                flush(&seg, is_nuc, &mut pos, &mut nrm, &mut col, &mut zone, &mut tri);

                let tris = tri.len() as u32 - first_tri;
                if tris > 0 {
                    rng.push(DrawRange { first_tri, tris, key: ci as u32, material: 0 });
                    chain_meta.push(ChainMeta {
                        id: ch.id.clone(),
                        model: ch.model,
                        residues: ch.res_count,
                        b_mean: (b_sum / b_cnt.max(1) as f64) as f32,
                        first_tri,
                        tris,
                    });
                }
            }
            // Automatically emit non-water HETATM ligands (ATP, heme, drugs, ions) as crisp sticks + spheres!
            emit_ligand_sticks_and_spheres(s, &mut pos, &mut nrm, &mut col, &mut zone, &mut tri, &mut sph);
        }
        MolRepresentation::Surface { resolution_a } => {
            emit_molecular_surface(
                s,
                resolution_a.clamp(3.0, 24.0),
                color_mode,
                b_lo,
                b_hi,
                &mut pos,
                &mut nrm,
                &mut col,
                &mut zone,
                &mut tri,
                &mut rng,
                &mut chain_meta,
            )?;
        }
    }

    let repr_name = match repr {
        MolRepresentation::Cartoon { .. } => "cartoon",
        MolRepresentation::Tube { .. } => "tube",
        MolRepresentation::Spheres { .. } => "spheres",
        MolRepresentation::Surface { .. } => "surface",
    };
    let meta = MolTmvmMeta {
        name: s.name.clone(),
        n_atoms: s.atoms.len() as u32,
        n_residues: s.residues.len() as u32,
        n_chains: s.chains.len() as u32,
        ss_source: s.ss_source,
        representation: repr_name.to_string(),
        color_mode,
        coords_unit: "angstrom",
        apix_a,
        mrc_origin_a,
        mol_to_pixel: crate::iso_pipeline::mol_to_pixel_mat4(apix_a, mrc_origin_a, transform),
        mol_normal_mat: crate::iso_pipeline::mol_normal_mat3(apix_a, transform),
        chains: chain_meta,
    };

    encode_tmvm(&TmvmPayload {
        kind: KIND_MOLECULE,
        flags: 0,
        dims,
        mesh_id,
        meta: &meta,
        pos: if pos.is_empty() { None } else { Some(&pos) },
        nrm: if nrm.is_empty() { None } else { Some(&nrm) },
        col: if col.is_empty() { None } else { Some(&col) },
        zone: if zone.is_empty() { None } else { Some(&zone) },
        comp: None,
        scal: None,
        tri: if tri.is_empty() { None } else { Some(&tri) },
        ctab: None,
        rng: if rng.is_empty() { None } else { Some(&rng) },
        sph: if sph.is_empty() { None } else { Some(&sph) },
    })
}

/// Emits a ChimeraX-grade Cartoon Ribbon for one contiguous protein or nucleic segment:
/// - Silky cylindrical α-helices (width tangent to helix wall along helix axis, thin radially,
///   with subtle two-tone inner-face shading for crisp coil depth)
/// - Pleat-smoothed flat beveled β-strands with crisp C-terminal arrowheads
/// - Smooth continuous coil ↔ helix ↔ strand cross-section transitions
/// - Tall nucleic phosphate ribbon + Watson-Crick `N1`/`N3` base rungs for rRNA/tRNA!
#[allow(clippy::too_many_arguments)]
fn emit_cartoon_segment(
    s: &Structure,
    seg: &[usize],
    is_nuc: bool,
    chain_idx: usize,
    zone_id: u16,
    cscale: f32,
    div: usize,
    nucleic_rungs: bool,
    color_mode: MolColorMode,
    b_lo: f32,
    b_hi: f32,
    pos: &mut Vec<[f32; 3]>,
    nrm: &mut Vec<[i16; 4]>,
    col: &mut Vec<[u8; 4]>,
    zone: &mut Vec<u16>,
    tri: &mut Vec<[u32; 3]>,
) {
    let m = seg.len();
    let mut ctrl: Vec<[f32; 3]> = seg
        .iter()
        .map(|&ri| {
            let ai = if is_nuc { s.residues[ri].p_atom } else { s.residues[ri].ca_atom }.unwrap();
            s.atoms[ai as usize].xyz
        })
        .collect();

    // Two passes of 1-2-1 smoothing on interior β-strand residues eliminates Cα pleating zig-zags
    if !is_nuc && m >= 3 {
        for _ in 0..2 {
            let orig = ctrl.clone();
            for i in 1..m - 1 {
                if s.residues[seg[i]].ss == SecondaryStructure::Strand {
                    ctrl[i] = scale3(add3(add3(orig[i - 1], scale3(orig[i], 2.0)), orig[i + 1]), 0.25);
                }
            }
        }
    }

    let div = div.max(6);
    let (sp_pos, sp_tan, sp_acc) = eval_natural_cubic_spline(&ctrl, div);
    let ns = sp_pos.len();
    if ns < 2 {
        return;
    }

    // Unified orthonormal ribbon triad `(t, u_wide, u_thick)` with `u_thick = t × u_wide`:
    //   - `u_wide`  = ribbon WIDTH direction (half-width `w`)
    //   - `u_thick` = ribbon FACE-NORMAL / thickness direction (half-thickness `th`)
    // For α-helices, `-sp_acc` points strictly radially OUTWARD from the helix cylinder, so
    // `u_thick = normalize(-proj_perp(sp_acc, t))` and `u_wide = u_thick × t` lies strictly
    // parallel to the helix axis — wrapping like a smooth silk tape with ZERO twists!
    let mut wide_res = vec![[0.0f32; 3]; m];
    for i in 0..m {
        let res = &s.residues[seg[i]];
        let t = sp_tan[i * div];
        let raw_wide = if is_nuc {
            let thick = if let (Some(p_ai), Some(c1_ai)) = (res.p_atom, res.c1p_atom) {
                sub3(s.atoms[c1_ai as usize].xyz, s.atoms[p_ai as usize].xyz)
            } else {
                scale3(sp_acc[i * div], -1.0)
            };
            cross3(thick, t)
        } else if res.ss == SecondaryStructure::Helix {
            // Radial outward vector = -sp_acc; width lies tangent to cylinder (parallel to helix axis!)
            let radial_out = scale3(sp_acc[i * div], -1.0);
            let r_perp = sub3(radial_out, scale3(t, dot3(radial_out, t)));
            if norm3(r_perp) > 1e-4 {
                cross3(normalize3(r_perp), t)
            } else if let (Some(ca), Some(o)) = (res.ca_atom, res.o_atom) {
                sub3(s.atoms[o as usize].xyz, s.atoms[ca as usize].xyz)
            } else {
                [0.0, 0.0, 1.0]
            }
        } else if res.ss == SecondaryStructure::Strand {
            // Peptide C=O lies in the flat β-sheet plane -> width along CA->O, flat normal perp to sheet!
            if let (Some(ca), Some(o)) = (res.ca_atom, res.o_atom) {
                sub3(s.atoms[o as usize].xyz, s.atoms[ca as usize].xyz)
            } else {
                sp_acc[i * div]
            }
        } else {
            // Coil: parallel-transport previous wide vector for smooth transitions
            if i > 0 {
                wide_res[i - 1]
            } else {
                let rv = if t[0].abs() < 0.85 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
                cross3(t, rv)
            }
        };

        let proj = sub3(raw_wide, scale3(t, dot3(raw_wide, t)));
        let mut u = if norm3(proj) > 1e-4 {
            normalize3(proj)
        } else if i > 0 {
            let p = sub3(wide_res[i - 1], scale3(t, dot3(wide_res[i - 1], t)));
            if norm3(p) > 1e-4 { normalize3(p) } else { normalize3(cross3(t, [0.0, 0.0, 1.0])) }
        } else {
            let rv = if t[0].abs() < 0.85 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            normalize3(cross3(t, rv))
        };
        // Keep strand / coil frames untwisted; helix frames are already globally consistent by chirality
        // (only align the very first residue of a helix if entering from a coil or strand)
        if i > 0 && res.ss != SecondaryStructure::Helix && dot3(u, wide_res[i - 1]) < 0.0 {
            u = scale3(u, -1.0);
        } else if i > 0
            && res.ss == SecondaryStructure::Helix
            && s.residues[seg[i - 1]].ss == SecondaryStructure::Helix
            && dot3(u, wide_res[i - 1]) < 0.0
        {
            u = scale3(u, -1.0);
        }
        wide_res[i] = u;
    }

    // Lightly smooth `wide_res` within helices to remove any 1-residue Cα jitter
    if !is_nuc && m >= 3 {
        let orig = wide_res.clone();
        for i in 1..m - 1 {
            if s.residues[seg[i]].ss == SecondaryStructure::Helix
                && s.residues[seg[i - 1]].ss == SecondaryStructure::Helix
                && s.residues[seg[i + 1]].ss == SecondaryStructure::Helix
            {
                let avg = add3(add3(orig[i - 1], scale3(orig[i], 2.0)), orig[i + 1]);
                let t = sp_tan[i * div];
                let p = sub3(avg, scale3(t, dot3(avg, t)));
                if norm3(p) > 1e-4 {
                    wide_res[i] = normalize3(p);
                }
            }
        }
    }

    let sides = 16usize;
    let angles: Vec<(f32, f32)> = (0..sides)
        .map(|k| {
            let ang = 2.0 * std::f32::consts::PI * (k as f32) / (sides as f32);
            (ang.cos(), ang.sin())
        })
        .collect();

    let ss_dims = |ri: usize| -> (f32, f32, f32) {
        if is_nuc {
            (1.05 * cscale, 0.30 * cscale, 0.65)
        } else {
            match s.residues[seg[ri]].ss {
                SecondaryStructure::Helix => (1.18 * cscale, 0.25 * cscale, 0.72),
                SecondaryStructure::Strand => (1.12 * cscale, 0.23 * cscale, 0.45),
                SecondaryStructure::Coil => (0.30 * cscale, 0.30 * cscale, 1.0),
            }
        }
    };

    let base_ring = pos.len() as u32;
    let mut ring_t0 = [0.0f32; 3];
    let mut ring_t1 = [0.0f32; 3];
    let mut ring_c0 = [0.0f32; 3];
    let mut ring_c1 = [0.0f32; 3];
    let mut ring_col0 = [200u8; 4];
    let mut ring_col1 = [200u8; 4];

    for si in 0..ns {
        let f_res = si as f32 / div as f32;
        let i0 = (f_res.floor() as usize).min(m - 1);
        let i1 = (i0 + 1).min(m - 1);
        let u_seg = (f_res - i0 as f32).clamp(0.0, 1.0);
        let sm = u_seg * u_seg * (3.0 - 2.0 * u_seg);

        let r_idx = (f_res.round() as usize).min(m - 1);
        let res = &s.residues[seg[r_idx]];
        let ai = if is_nuc { res.p_atom } else { res.ca_atom }.unwrap();
        let bval = s.atoms[ai as usize].bfactor;
        let rgba = residue_color(color_mode, chain_idx, res.ss, res.kind, bval, b_lo, b_hi);

        let t = sp_tan[si];
        // For helices, compute continuous radial-outward frame directly from smooth `sp_acc[si]`
        // blended smoothly at helix endpoints so coils wrap like liquid silk!
        let n_interp = {
            let mut v = add3(scale3(wide_res[i0], 1.0 - sm), scale3(wide_res[i1], sm));
            v = sub3(v, scale3(t, dot3(v, t)));
            if norm3(v) > 1e-5 { normalize3(v) } else { normalize3(cross3(t, [0.0, 1.0, 0.0])) }
        };
        let u_wide = if !is_nuc
            && s.residues[seg[i0]].ss == SecondaryStructure::Helix
            && s.residues[seg[i1]].ss == SecondaryStructure::Helix
        {
            let r_out = scale3(sp_acc[si], -1.0);
            let r_perp = sub3(r_out, scale3(t, dot3(r_out, t)));
            if norm3(r_perp) > 1e-4 {
                let mut w_dir = normalize3(cross3(normalize3(r_perp), t));
                if dot3(w_dir, n_interp) < 0.0 {
                    w_dir = scale3(w_dir, -1.0);
                }
                w_dir
            } else {
                n_interp
            }
        } else {
            n_interp
        };
        let u_thick = normalize3(cross3(t, u_wide));

        // Continuous ribbon width/thickness/bevel interpolation (with crisp β-strand arrowhead collar!)
        let (w0, th0, exp0) = ss_dims(i0);
        let (w1, th1, exp1) = ss_dims(i1);
        let (mut w, mut th, mut sq_exp) = (
            w0 * (1.0 - sm) + w1 * sm,
            th0 * (1.0 - sm) + th1 * sm,
            exp0 * (1.0 - sm) + exp1 * sm,
        );
        if !is_nuc && res.ss == SecondaryStructure::Strand {
            let is_tip = r_idx + 1 == m || s.residues[seg[r_idx + 1]].ss != SecondaryStructure::Strand;
            if is_tip {
                let frac = (f_res - (r_idx as f32 - 0.5)).clamp(0.0, 1.0);
                w = (1.92 * (1.0 - frac) + 0.18 * frac) * cscale;
                th = (0.25 * (1.0 - frac) + 0.16 * frac) * cscale;
                sq_exp = 0.45;
            }
        }

        let in_helix = !is_nuc && res.ss == SecondaryStructure::Helix;
        let inner_rgba = [
            ((rgba[0] as f32) * 0.76).round() as u8,
            ((rgba[1] as f32) * 0.76).round() as u8,
            ((rgba[2] as f32) * 0.78).round() as u8,
            rgba[3],
        ];

        let c = sp_pos[si];
        if si == 0 {
            ring_t0 = t;
            ring_c0 = c;
            ring_col0 = rgba;
        }
        if si + 1 == ns {
            ring_t1 = t;
            ring_c1 = c;
            ring_col1 = rgba;
        }

        for &(ca, sa) in &angles {
            let sx = ca.signum() * ca.abs().powf(sq_exp);
            let sy = sa.signum() * sa.abs().powf(sq_exp);
            let nx = ca.signum() * ca.abs().powf(2.0 - sq_exp) / w.max(1e-4);
            let ny = sa.signum() * sa.abs().powf(2.0 - sq_exp) / th.max(1e-4);
            let p_off = add3(scale3(u_wide, w * sx), scale3(u_thick, th * sy));
            let n_dir = normalize3(add3(scale3(u_wide, nx), scale3(u_thick, ny)));
            pos.push(add3(c, p_off));
            nrm.push(pack_normal_i16(n_dir, 0));
            // Subtle two-tone inner-face shading on α-helices (facing helix axis where sy < 0)
            col.push(if in_helix && sy < -0.2 { inner_rgba } else { rgba });
            zone.push(zone_id);
        }
    }

    // Outward CCW side triangles!
    let s_u = sides as u32;
    for i in 0..(ns as u32 - 1) {
        let r0 = base_ring + i * s_u;
        let r1 = r0 + s_u;
        for k in 0..s_u {
            let kn = (k + 1) % s_u;
            tri.push([r0 + k, r1 + kn, r1 + k]);
            tri.push([r0 + k, r0 + kn, r1 + kn]);
        }
    }
    // Start cap (outward = -ring_t0)
    let st_idx = pos.len() as u32;
    pos.push(ring_c0);
    nrm.push(pack_normal_i16(scale3(ring_t0, -1.0), 0));
    col.push(ring_col0);
    zone.push(zone_id);
    for k in 0..s_u {
        let kn = (k + 1) % s_u;
        tri.push([st_idx, base_ring + kn, base_ring + k]);
    }
    // End cap (outward = +ring_t1)
    let end_ring = base_ring + (ns as u32 - 1) * s_u;
    let en_idx = pos.len() as u32;
    pos.push(ring_c1);
    nrm.push(pack_normal_i16(ring_t1, 0));
    col.push(ring_col1);
    zone.push(zone_id);
    for k in 0..s_u {
        let kn = (k + 1) % s_u;
        tri.push([en_idx, end_ring + k, end_ring + kn]);
    }

    // Nucleic-acid Watson-Crick base rungs (`P -> N1` purine / `N3` pyrimidine)
    if is_nuc && nucleic_rungs {
        let rung_r = 0.42 * cscale;
        for (idx, &ri) in seg.iter().enumerate() {
            let res = &s.residues[ri];
            let Some(tip_ai) = res.base_tip_atom else { continue };
            let p0 = sp_pos[idx * div];
            let p1 = s.atoms[tip_ai as usize].xyz;
            if norm3(sub3(p1, p0)) < 1.0 || norm3(sub3(p1, p0)) > 14.0 {
                continue;
            }
            let bval = s.atoms[tip_ai as usize].bfactor;
            let rgba = residue_color(color_mode, chain_idx, res.ss, res.kind, bval, b_lo, b_hi);
            append_tube_angstrom(&[p0, p1], &[rgba, rgba], rung_r, 6, zone_id, pos, nrm, col, zone, tri);
        }
    }
}

/// Automatically renders non-water `HETATM` ligands & ions (ATP, GTP, heme, drugs, Ca²⁺/Mg²⁺)
/// as crisp CPK ball-and-stick alongside Cartoon ribbons!
fn emit_ligand_sticks_and_spheres(
    s: &Structure,
    pos: &mut Vec<[f32; 3]>,
    nrm: &mut Vec<[i16; 4]>,
    col: &mut Vec<[u8; 4]>,
    zone: &mut Vec<u16>,
    tri: &mut Vec<[u32; 3]>,
    sph: &mut Vec<SphereRecord>,
) {
    for res in &s.residues {
        if res.kind != ResidueKind::Ligand {
            continue;
        }
        let rname = std::str::from_utf8(&res.name).unwrap_or("").trim();
        if matches!(rname, "HOH" | "WAT" | "DOD" | "SOL" | "TIP") {
            continue;
        }
        let a0 = res.first_atom as usize;
        let a1 = (a0 + res.atom_count as usize).min(s.atoms.len());
        let zid = (res.chain_idx as usize + 1).min(u16::MAX as usize) as u16;
        for ai in a0..a1 {
            let a = &s.atoms[ai];
            if a.atomic_num <= 1 {
                continue;
            }
            let rgb = cpk_color(a.atomic_num);
            let vdw = match a.atomic_num { 6 => 1.70, 7 => 1.55, 8 => 1.52, 15 | 16 => 1.80, _ => 1.75 };
            let r = if res.atom_count == 1 { vdw * 0.72 } else { 0.36 };
            sph.push(SphereRecord {
                xyz: a.xyz,
                radius_a: r,
                rgba: [rgb[0], rgb[1], rgb[2], 255],
                zone: zid,
                atomic_num: a.atomic_num as u16,
            });
            // Covalent bonds within the same ligand residue (< 1.92 Å)
            for aj in (ai + 1)..a1 {
                let b = &s.atoms[aj];
                if b.atomic_num <= 1 {
                    continue;
                }
                let d = norm3(sub3(a.xyz, b.xyz));
                if d > 0.6 && d < 1.92 {
                    let mid = scale3(add3(a.xyz, b.xyz), 0.5);
                    let rgb_b = cpk_color(b.atomic_num);
                    let ca = [rgb[0], rgb[1], rgb[2], 255];
                    let cb = [rgb_b[0], rgb_b[1], rgb_b[2], 255];
                    append_tube_angstrom(&[a.xyz, mid], &[ca, ca], 0.18, 6, zid, pos, nrm, col, zone, tri);
                    append_tube_angstrom(&[mid, b.xyz], &[cb, cb], 0.18, 6, zid, pos, nrm, col, zone, tri);
                }
            }
        }
    }
}

/// Fast Gaussian Molecular Surface (`MolRepresentation::Surface`, ChimeraX `molmap` / `surface` equivalent!)
/// extracted via our parallel Flying Edges engine and colored per-atom via CSR nearest-atom lookup.
#[allow(clippy::too_many_arguments)]
fn emit_molecular_surface(
    s: &Structure,
    resolution_a: f32,
    color_mode: MolColorMode,
    b_lo: f32,
    b_hi: f32,
    pos: &mut Vec<[f32; 3]>,
    nrm: &mut Vec<[i16; 4]>,
    col: &mut Vec<[u8; 4]>,
    zone: &mut Vec<u16>,
    tri: &mut Vec<[u32; 3]>,
    rng: &mut Vec<DrawRange>,
    chain_meta: &mut Vec<ChainMeta>,
) -> Result<()> {
    let mut atom_xyz = Vec::with_capacity(s.atoms.len());
    let mut atom_col = Vec::with_capacity(s.atoms.len());
    let mut atom_zone = Vec::with_capacity(s.atoms.len());
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for a in &s.atoms {
        if a.atomic_num <= 1 || a.het {
            continue;
        }
        let res = &s.residues[a.residue_idx as usize];
        let ci = res.chain_idx as usize;
        let zid = (ci + 1).min(u16::MAX as usize) as u16;
        let rgba = match color_mode {
            MolColorMode::Element => {
                let rgb = cpk_color(a.atomic_num);
                [rgb[0], rgb[1], rgb[2], 255]
            }
            _ => residue_color(color_mode, ci, res.ss, res.kind, a.bfactor, b_lo, b_hi),
        };
        atom_xyz.push(a.xyz);
        atom_col.push(rgba);
        atom_zone.push(zid);
        for k in 0..3 {
            lo[k] = lo[k].min(a.xyz[k]);
            hi[k] = hi[k].max(a.xyz[k]);
        }
    }
    if atom_xyz.is_empty() {
        return Ok(());
    }

    let sigma = (resolution_a / (std::f32::consts::PI * std::f32::consts::SQRT_2)).max(1.0);
    let pad = (sigma * 3.5).max(4.5);
    for k in 0..3 {
        lo[k] -= pad;
        hi[k] += pad;
    }
    let base_h = (resolution_a / 3.2).clamp(0.8, 3.0);
    let span = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    let max_span = span[0].max(span[1]).max(span[2]).max(1.0);
    let h = base_h.max(max_span / 158.0);
    let n = [
        ((span[0] / h).ceil() as usize + 1).clamp(4, 160),
        ((span[1] / h).ceil() as usize + 1).clamp(4, 160),
        ((span[2] / h).ceil() as usize + 1).clamp(4, 160),
    ];
    let mut field = vec![0.0f32; n[0] * n[1] * n[2]];
    let cut = sigma * 3.0;
    let r_vox = (cut / h).ceil() as isize;
    let inv2s2 = -0.5 / (sigma * sigma);
    for &p in &atom_xyz {
        let gx = (p[0] - lo[0]) / h;
        let gy = (p[1] - lo[1]) / h;
        let gz = (p[2] - lo[2]) / h;
        let ix0 = (gx.floor() as isize - r_vox).max(0) as usize;
        let ix1 = (gx.ceil() as isize + r_vox).min(n[0] as isize - 1) as usize;
        let iy0 = (gy.floor() as isize - r_vox).max(0) as usize;
        let iy1 = (gy.ceil() as isize + r_vox).min(n[1] as isize - 1) as usize;
        let iz0 = (gz.floor() as isize - r_vox).max(0) as usize;
        let iz1 = (gz.ceil() as isize + r_vox).min(n[2] as isize - 1) as usize;
        for z in iz0..=iz1 {
            let dz = (lo[2] + z as f32 * h) - p[2];
            let dz2 = dz * dz;
            for y in iy0..=iy1 {
                let dy = (lo[1] + y as f32 * h) - p[1];
                let dy2 = dy * dy + dz2;
                let row = (z * n[1] + y) * n[0];
                for x in ix0..=ix1 {
                    let dx = (lo[0] + x as f32 * h) - p[0];
                    let d2 = dx * dx + dy2;
                    if d2 <= cut * cut {
                        field[row + x] += (d2 * inv2s2).exp();
                    }
                }
            }
        }
    }

    let grid = crate::density_grid::DensityGrid::from_raw_f32(n, [h, h, h], lo, field, 0.0)?;
    let cancel = std::sync::atomic::AtomicBool::new(false);
    // Standard ChimeraX molmap level (~0.42 for unit-amplitude atom Gaussians)
    let iso = crate::isosurface::extract(
        &grid,
        &crate::isosurface::IsoOpts {
            level: 0.42,
            sign: 1.0,
            stride: 1,
            cap: false,
            max_tris: crate::isosurface::MAX_ISO_TRIS_DEFAULT,
        },
        &cancel,
    )?;

    // Convert extracted voxel positions back to native Angstrom coordinates
    let first_tri = tri.len() as u32;
    let base_v = pos.len() as u32;
    let mut v_ang = Vec::with_capacity(iso.pos.len());
    for &p in &iso.pos {
        v_ang.push([
            lo[0] + (p[0] - 0.5) * h,
            lo[1] + (p[1] - 0.5) * h,
            lo[2] + (p[2] - 0.5) * h,
        ]);
    }
    // Assign each surface vertex the color & chain zone of its nearest heavy atom via uniform hash grid
    let cell = (sigma * 2.5).max(3.5);
    let gx_n = (((hi[0] - lo[0]) / cell).ceil() as usize).clamp(1, 96);
    let gy_n = (((hi[1] - lo[1]) / cell).ceil() as usize).clamp(1, 96);
    let gz_n = (((hi[2] - lo[2]) / cell).ceil() as usize).clamp(1, 96);
    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); gx_n * gy_n * gz_n];
    let cell_idx = |p: [f32; 3]| -> (usize, usize, usize) {
        let cx = (((p[0] - lo[0]) / cell).floor() as isize).clamp(0, gx_n as isize - 1) as usize;
        let cy = (((p[1] - lo[1]) / cell).floor() as isize).clamp(0, gy_n as isize - 1) as usize;
        let cz = (((p[2] - lo[2]) / cell).floor() as isize).clamp(0, gz_n as isize - 1) as usize;
        (cx, cy, cz)
    };
    for (ai, &p) in atom_xyz.iter().enumerate() {
        let (cx, cy, cz) = cell_idx(p);
        buckets[(cz * gy_n + cy) * gx_n + cx].push(ai);
    }

    for (vi, &p) in v_ang.iter().enumerate() {
        let (cx, cy, cz) = cell_idx(p);
        let mut best_d2 = f32::INFINITY;
        let mut best_ai = 0usize;
        for dz in -1isize..=1 {
            let nz = cz as isize + dz;
            if nz < 0 || nz >= gz_n as isize { continue; }
            for dy in -1isize..=1 {
                let ny = cy as isize + dy;
                if ny < 0 || ny >= gy_n as isize { continue; }
                for dx in -1isize..=1 {
                    let nx = cx as isize + dx;
                    if nx < 0 || nx >= gx_n as isize { continue; }
                    for &ai in &buckets[((nz as usize) * gy_n + ny as usize) * gx_n + nx as usize] {
                        let a = atom_xyz[ai];
                        let d2 = (p[0] - a[0]).powi(2) + (p[1] - a[1]).powi(2) + (p[2] - a[2]).powi(2);
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best_ai = ai;
                        }
                    }
                }
            }
        }
        pos.push(p);
        nrm.push(iso.nrm[vi]);
        col.push(atom_col[best_ai]);
        zone.push(atom_zone[best_ai]);
    }
    for &t in &iso.tri {
        tri.push([base_v + t[0], base_v + t[1], base_v + t[2]]);
    }
    let tris = tri.len() as u32 - first_tri;
    if tris > 0 {
        rng.push(DrawRange { first_tri, tris, key: 0, material: 0 });
        chain_meta.push(ChainMeta {
            id: "Surface".to_string(),
            model: 0,
            residues: s.residues.len() as u32,
            b_mean: 0.5 * (b_lo + b_hi),
            first_tri,
            tris,
        });
    }
    Ok(())
}

/// Outward-wound Ångström-space tube helper for `Tube` representation & nucleic base rungs.
#[allow(clippy::too_many_arguments)]
fn append_tube_angstrom(
    pts: &[[f32; 3]],
    pt_cols: &[[u8; 4]],
    radius_a: f32,
    sides: usize,
    zone_id: u16,
    pos: &mut Vec<[f32; 3]>,
    nrm: &mut Vec<[i16; 4]>,
    col: &mut Vec<[u8; 4]>,
    zone: &mut Vec<u16>,
    tri: &mut Vec<[u32; 3]>,
) {
    let m = pts.len();
    if m < 2 {
        return;
    }
    let mut tangents = Vec::with_capacity(m);
    for i in 0..m {
        let t = if i == 0 {
            sub3(pts[1], pts[0])
        } else if i + 1 == m {
            sub3(pts[m - 1], pts[m - 2])
        } else {
            sub3(pts[i + 1], pts[i - 1])
        };
        tangents.push(normalize3(t));
    }
    let t0 = tangents[0];
    let rv = if t0[0].abs() < 0.85 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let mut bn = normalize3(cross3(t0, rv));
    let mut bb = normalize3(cross3(t0, bn));

    let base_ring = pos.len() as u32;
    let cos_sin: Vec<(f32, f32)> = (0..sides)
        .map(|k| {
            let a = 2.0 * std::f32::consts::PI * (k as f32) / (sides as f32);
            (a.cos(), a.sin())
        })
        .collect();

    for i in 0..m {
        if i > 0 {
            let ti = tangents[i];
            let proj = sub3(bn, scale3(ti, dot3(bn, ti)));
            bn = if norm3(proj) > 1e-6 {
                normalize3(proj)
            } else {
                let r2 = if ti[0].abs() < 0.85 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
                normalize3(cross3(ti, r2))
            };
            bb = normalize3(cross3(ti, bn));
        }
        let c = pts[i];
        let rgba = pt_cols[i.min(pt_cols.len() - 1)];
        for &(ca, sa) in &cos_sin {
            let dir = add3(scale3(bn, ca), scale3(bb, sa));
            pos.push(add3(c, scale3(dir, radius_a)));
            nrm.push(pack_normal_i16(dir, 0));
            col.push(rgba);
            zone.push(zone_id);
        }
    }
    let s = sides as u32;
    for i in 0..(m as u32 - 1) {
        let r0 = base_ring + i * s;
        let r1 = r0 + s;
        for k in 0..s {
            let kn = (k + 1) % s;
            // Outward CCW winding!
            tri.push([r0 + k, r1 + kn, r1 + k]);
            tri.push([r0 + k, r0 + kn, r1 + kn]);
        }
    }
    let st = pos.len() as u32;
    pos.push(sub3(pts[0], scale3(tangents[0], radius_a * 0.45)));
    nrm.push(pack_normal_i16(scale3(tangents[0], -1.0), 0));
    col.push(pt_cols[0]);
    zone.push(zone_id);
    for k in 0..s {
        let kn = (k + 1) % s;
        tri.push([st, base_ring + kn, base_ring + k]);
    }
    let end_ring = base_ring + (m as u32 - 1) * s;
    let en = pos.len() as u32;
    pos.push(add3(pts[m - 1], scale3(tangents[m - 1], radius_a * 0.45)));
    nrm.push(pack_normal_i16(tangents[m - 1], 0));
    col.push(*pt_cols.last().unwrap());
    zone.push(zone_id);
    for k in 0..s {
        let kn = (k + 1) % s;
        tri.push([en, end_ring + k, end_ring + kn]);
    }
}

// ---------------------------------------------------------------------------
// Legacy v1 functions (preserved with Astra's Round-2 outward winding + apix cap fix!)
// ---------------------------------------------------------------------------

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
    let mut chains: Vec<ChainTrace> = Vec::new();
    let mut active: BTreeMap<(u32, String), usize> = BTreeMap::new();
    let mut model: u32 = 1;

    for line in text.lines() {
        if line.starts_with("MODEL ") {
            if let Some(m) = line[6..].trim().parse::<u32>().ok() { model = m; }
            active.clear();
            continue;
        }
        if line.starts_with("ENDMDL") { active.clear(); continue; }
        if line.starts_with("TER") {
            let ch = line.as_bytes().get(21).map(|&b| (b as char).to_string()).unwrap_or_default();
            if !ch.trim().is_empty() { active.remove(&(model, ch)); } else { active.clear(); }
            continue;
        }
        if !line.starts_with("ATOM  ") || line.len() < 54 { continue; }
        let is_nucleic = match line[12..16].trim() {
            "CA" => false,
            "P" => true,
            _ => continue,
        };
        let alt = line.as_bytes()[16] as char;
        if alt != ' ' && alt != 'A' && alt != '1' { continue; }
        let ch_char = line.as_bytes()[21] as char;
        let chain_id = if ch_char == ' ' { "A".to_string() } else { ch_char.to_string() };
        let Ok(x) = line[30..38].trim().parse::<f32>() else { continue };
        let Ok(y) = line[38..46].trim().parse::<f32>() else { continue };
        let Ok(z) = line[46..54].trim().parse::<f32>() else { continue };
        let bfactor = if line.len() >= 66 { line[60..66].trim().parse::<f32>().unwrap_or(0.0) } else { 0.0 };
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
        while i < n && bytes[i].is_ascii_whitespace() { i += 1; }
        if i >= n || bytes[i] == b'#' { break; }
        if bytes[i] == b'\'' || bytes[i] == b'"' {
            let q = bytes[i];
            i += 1;
            let start = i;
            while i < n && !(bytes[i] == q && (i + 1 == n || bytes[i + 1].is_ascii_whitespace())) { i += 1; }
            out.push(&line[start..i]);
            if i < n { i += 1; }
        } else {
            let start = i;
            while i < n && !bytes[i].is_ascii_whitespace() { i += 1; }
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
    let (mut i_group, mut i_atom, mut i_chain, mut i_alt, mut i_x, mut i_y, mut i_z, mut i_b, mut i_model) =
        (None, None, None, None, None, None, None, None, None);

    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') { continue; }
        if line == "loop_" { in_atom_loop = true; reading_rows = false; cols.clear(); continue; }
        if in_atom_loop && line.starts_with('_') {
            if reading_rows { in_atom_loop = false; reading_rows = false; continue; }
            cols.push(line.split_whitespace().next().unwrap_or("").to_string());
            continue;
        }
        if in_atom_loop && !reading_rows {
            if !cols.iter().any(|c| c.starts_with("_atom_site.")) { in_atom_loop = false; continue; }
            let find = |names: &[&str]| names.iter().find_map(|&n| cols.iter().position(|c| c == n));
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
            if toks.len() < cols.len() { continue; }
            if let Some(ig) = i_group { if toks[ig] != "ATOM" { continue; } }
            let Some(ia) = i_atom else { continue };
            let is_nucleic = match toks[ia] { "CA" => false, "P" => true, _ => continue };
            if let Some(ialt) = i_alt {
                let a = toks[ialt];
                if a != "." && a != "?" && a != "A" && a != "1" { continue; }
            }
            let (Some(ix), Some(iy), Some(iz)) = (i_x, i_y, i_z) else { continue };
            let (Ok(x), Ok(y), Ok(z)) = (toks[ix].parse::<f32>(), toks[iy].parse::<f32>(), toks[iz].parse::<f32>()) else { continue };
            let bfactor = i_b.and_then(|ib| toks[ib].parse::<f32>().ok()).unwrap_or(0.0);
            let model = i_model.and_then(|im| toks[im].parse::<u32>().ok()).unwrap_or(1);
            let chain_id = i_chain.map(|ic| toks[ic].to_string()).filter(|s| s != "." && s != "?").unwrap_or_else(|| "A".to_string());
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
fn pack_normal(n: [f32; 3]) -> [i8; 4] {
    let u = normalize3(n);
    [
        (u[0] * 127.0).round().clamp(-127.0, 127.0) as i8,
        (u[1] * 127.0).round().clamp(-127.0, 127.0) as i8,
        (u[2] * 127.0).round().clamp(-127.0, 127.0) as i8,
        0,
    ]
}

fn smooth_segment(pts: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let n = pts.len();
    if n <= 2 { return pts.to_vec(); }
    let mut s = pts.to_vec();
    for i in 1..n - 1 {
        let mid = scale3(add3(pts[i - 1], pts[i + 1]), 0.5);
        s[i] = add3(scale3(pts[i], 0.65), scale3(mid, 0.35));
    }
    let mut out = Vec::with_capacity(n * 2 - 1);
    for i in 0..n - 1 {
        out.push(s[i]);
        let p0 = s[i.saturating_sub(1)];
        let p1 = s[i];
        let p2 = s[i + 1];
        let p3 = s[(i + 2).min(n - 1)];
        let mut m = [0.0f32; 3];
        for k in 0..3 { m[k] = 0.5625 * (p1[k] + p2[k]) - 0.0625 * (p0[k] + p3[k]); }
        out.push(m);
    }
    out.push(s[n - 1]);
    out
}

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
    if m < 2 { return; }
    let mut tangents = Vec::with_capacity(m);
    for i in 0..m {
        let t = if i == 0 { sub3(curve[1], curve[0]) } else if i == m - 1 { sub3(curve[m - 1], curve[m - 2]) } else { sub3(curve[i + 1], curve[i - 1]) };
        tangents.push(normalize3(t));
    }
    let t0 = tangents[0];
    let ref_v = if t0[0].abs() < 0.85 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let mut b_n = normalize3(cross3(t0, ref_v));
    let mut b_b = normalize3(cross3(t0, b_n));

    let to_px = |p: [f32; 3]| -> [f32; 3] {
        [(p[0] - origin_a[0]) / apix_a[0] + 0.5, (p[1] - origin_a[1]) / apix_a[1] + 0.5, (p[2] - origin_a[2]) / apix_a[2] + 0.5]
    };
    let covec = |d: [f32; 3]| -> [i8; 4] {
        pack_normal([d[0] * apix_a[0], d[1] * apix_a[1], d[2] * apix_a[2]])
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
            let ti = tangents[i];
            let proj = sub3(b_n, scale3(ti, dot3(b_n, ti)));
            b_n = if norm3(proj) > 1e-6 {
                normalize3(proj)
            } else {
                let rv = if ti[0].abs() < 0.85 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
                normalize3(cross3(ti, rv))
            };
            b_b = normalize3(cross3(ti, b_n));
        }
        let c = curve[i];
        for &(ca, sa) in &cos_sin {
            let dir_a = add3(scale3(b_n, ca), scale3(b_b, sa));
            pos.push(to_px(add3(c, scale3(dir_a, radius_a))));
            nrm.push(covec(dir_a));
        }
    }

    let s = sides as u32;
    for i in 0..(m as u32 - 1) {
        let r0 = base_ring + i * s;
        let r1 = r0 + s;
        for k in 0..s {
            let kn = (k + 1) % s;
            // Fixed outward CCW winding (Astra Round-2 catch: swapped indices 1 & 2 on both side tris!)
            tri.push([r0 + k, r1 + kn, r1 + k]);
            tri.push([r0 + k, r0 + kn, r1 + kn]);
        }
    }

    // Start cap (pointing -tangents[0], with proper anisotropic apix covector scaling!)
    let start_tip_idx = pos.len() as u32;
    pos.push(to_px(sub3(curve[0], scale3(tangents[0], radius_a * 0.45))));
    nrm.push(covec(scale3(tangents[0], -1.0)));
    for k in 0..s {
        let kn = (k + 1) % s;
        tri.push([start_tip_idx, base_ring + kn, base_ring + k]);
    }

    // End cap (pointing +tangents[m-1], with proper anisotropic apix covector scaling!)
    let end_ring = base_ring + (m as u32 - 1) * s;
    let end_tip_idx = pos.len() as u32;
    pos.push(to_px(add3(curve[m - 1], scale3(tangents[m - 1], radius_a * 0.45))));
    nrm.push(covec(tangents[m - 1]));
    for k in 0..s {
        let kn = (k + 1) % s;
        tri.push([end_tip_idx, end_ring + k, end_ring + kn]);
    }
}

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

        let mut seg: Vec<[f32; 3]> = Vec::new();
        for pt in &ch.points {
            if let Some(&prev) = seg.last() {
                if norm3(sub3(pt.xyz_a, prev)) > max_jump {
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

    let name = path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "molecule.pdb".to_string());
    Ok(PdbMesh { dims, name, n_residues: total_res, in_bounds, chains: meta_chains, pos, nrm, tri })
}

impl PdbMesh {
    pub fn encode(&self) -> Result<Vec<u8>> {
        let meta = MeshHeaderMeta {
            name: self.name.clone(),
            n_residues: self.n_residues,
            in_bounds: self.in_bounds,
            chains: self.chains.clone(),
        };
        let meta_bytes = serde_json::to_vec(&meta)?;
        let meta_padded = (meta_bytes.len() + 3) & !3;
        let mut out = Vec::with_capacity(28 + meta_padded + self.pos.len() * 16 + self.tri.len() * 12);
        let mut put = |v: u32| out.extend_from_slice(&v.to_le_bytes());
        for v in [self.dims[0], self.dims[1], self.dims[2], self.chains.len(), self.pos.len(), self.tri.len(), meta_bytes.len()] {
            put(v as u32);
        }
        out.extend_from_slice(&meta_bytes);
        out.resize(28 + meta_padded, 0);
        for p in &self.pos { for v in p { out.extend_from_slice(&v.to_le_bytes()); } }
        for n in &self.nrm { out.extend(n.iter().map(|&b| b as u8)); }
        for t in &self.tri { for v in t { out.extend_from_slice(&v.to_le_bytes()); } }
        Ok(out)
    }
}

/// Applies rigid physical 4×4 transform `t` (in Ångströms) ONCE to a PDB file's ATOM/HETATM
/// records and writes the result to `dst`. Rejects mmCIF or out-of-range coordinates (`|c| >= 9999`)
/// cleanly and embeds a `REMARK TMV_FITMAP` provenance header with source SHA-256 to prevent
/// accidental double transformation.
pub fn write_transformed_pdb(
    src: &Path,
    dst: &Path,
    t: &crate::geom3::Mat4d,
    note: Option<&str>,
) -> Result<String> {
    use sha2::{Digest, Sha256};
    let text = std::fs::read_to_string(src)
        .with_context(|| format!("failed to read source PDB `{}`", src.display()))?;
    if text.lines().any(|l| l.starts_with("data_") || l.starts_with("_atom_site.")) {
        bail!("--out-pdb currently supports PDB format inputs (mmCIF export not yet supported)");
    }
    let src_hash = format!("{:x}", Sha256::digest(text.as_bytes()));
    let mut out = String::with_capacity(text.len() + 256);
    out.push_str(&format!("REMARK TMV_FITMAP SRC_SHA256={}\n", &src_hash[..16]));
    if let Some(n) = note {
        out.push_str(&format!("REMARK TMV_FITMAP {n}\n"));
    }
    let mut n_atoms = 0usize;
    for line in text.lines() {
        if (line.starts_with("ATOM  ") || line.starts_with("HETATM")) && line.len() >= 54 {
            let x: f64 = line[30..38].trim().parse().context("invalid PDB X coordinate")?;
            let y: f64 = line[38..46].trim().parse().context("invalid PDB Y coordinate")?;
            let z: f64 = line[46..54].trim().parse().context("invalid PDB Z coordinate")?;
            let p = crate::geom3::mat4_transform_point(t, [x, y, z]);
            if p.iter().any(|c| !c.is_finite() || c.abs() >= 9999.0) {
                bail!("transformed PDB coordinate out of fixed-column range (-999.999..9999.999): {p:?}");
            }
            out.push_str(&line[..30]);
            out.push_str(&format!("{:8.3}{:8.3}{:8.3}", p[0], p[1], p[2]));
            out.push_str(&line[54..]);
            out.push('\n');
            n_atoms += 1;
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    if n_atoms == 0 {
        bail!("source PDB `{}` contained zero ATOM/HETATM records", src.display());
    }
    if let Some(parent) = dst.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let out_hash = format!("{:x}", Sha256::digest(out.as_bytes()));
    std::fs::write(dst, out.as_bytes())?;
    Ok(out_hash)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_PDB: &str = "\
HELIX    1   1 ALA A    1  VAL A    3  1                                   3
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
        assert_eq!(chains[0].points.len(), 3);
        assert_eq!(chains[1].points.len(), 2);
    }

    #[test]
    fn mesh_coordinates_and_outward_winding_match_mrc_voxel_centres() {
        let dir = std::env::temp_dir();
        let path = dir.join("tmv_test_pdb_mesh.pdb");
        std::fs::write(&path, SAMPLE_PDB).unwrap();
        let m = load_and_mesh(&path, [100, 100, 50], [2.0, 2.0, 2.0], [0.0, 0.0, 0.0], 3.0).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(m.chains.len(), 2);
        assert_eq!(m.n_residues, 8);
        assert_eq!(m.in_bounds, 8);
        // Verify positive signed enclosed volume on the tube (outward CCW winding fixed!)
        let mut vol = 0.0f64;
        for &[ia, ib, ic] in &m.tri {
            let a = m.pos[ia as usize].map(|v| v as f64);
            let b = m.pos[ib as usize].map(|v| v as f64);
            let c = m.pos[ic as usize].map(|v| v as f64);
            vol += (a[0] * (b[1] * c[2] - b[2] * c[1])
                - a[1] * (b[0] * c[2] - b[2] * c[0])
                + a[2] * (b[0] * c[1] - b[1] * c[0]))
                / 6.0;
        }
        assert!(vol > 0.0, "tube signed volume must be positive (outward), got {vol}");
        assert!(m.encode().unwrap().len() > 28);
    }

    #[test]
    fn structure_parses_helix_psea_and_encodes_cartoon_and_spheres_tmvm() {
        // Synthetic 10-residue ideal right-handed alpha-helix (no HELIX record -> P-SEA detects Helix!)
        let mut pdb = String::new();
        for i in 0..10 {
            let th = (i as f32) * 100.0f32.to_radians();
            let (x, y, z) = (2.3 * th.cos(), 2.3 * th.sin(), 1.5 * i as f32);
            pdb.push_str(&format!(
                "ATOM  {:5}  CA  ALA A{:4}    {:8.3}{:8.3}{:8.3}  1.00 20.00           C\n",
                i + 1, i + 1, x, y, z
            ));
        }
        let s = parse_structure_pdb(&pdb, "helix.pdb".into()).unwrap();
        assert_eq!(s.ss_source, SsSource::Estimated);
        let n_helix = s.residues.iter().filter(|r| r.ss == SecondaryStructure::Helix).count();
        assert!(n_helix >= 6, "P-SEA should detect ideal alpha helix, got {n_helix}/10");

        let bytes = encode_structure_tmvm(
            &s,
            [128, 128, 128],
            1,
            &MolRepresentation::Cartoon { scale: 1.0, nucleic_rungs: true },
            MolColorMode::SecondaryStructure,
        )
        .unwrap();
        assert_eq!(&bytes[0..4], b"TMVM");

        let sph_bytes = encode_structure_tmvm(
            &s,
            [128, 128, 128],
            2,
            &MolRepresentation::Spheres { goodsell_radii: true, residue_lod: false },
            MolColorMode::Goodsell,
        )
        .unwrap();
        assert_eq!(&sph_bytes[0..4], b"TMVM");
        let n_sph = u32::from_le_bytes(sph_bytes[36..40].try_into().unwrap());
        assert_eq!(n_sph, 10);
    }
}
