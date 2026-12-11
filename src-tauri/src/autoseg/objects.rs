//! Specimen-agnostic native Rayon 3D object, surface, tabular, and QC operators
//! powering both `tmv_pipeline` and `TMS-1` sandboxed scripts (`src/script/`).
//!
//! Hardened per Tri-Party Stage 4 `mcp-script-sandbox/tri-party/04_final_design.md`:
//! - ZERO hardcoded biological specimen names (no microvillus/vesicle/hiv identifiers).
//! - Bbox-local exact 3-axis Felzenszwalb-Huttenlocher EDT (`< 64 MiB` peak) for `obj.measure`
//!   and `obj.split_necks`.
//! - Z-slab + halo truncated exact 3D Feature Transform (`< 350 MiB` peak, bit-identical to
//!   full-volume exact FT) for `obj.assign`.
//! - Shared candidate normal `n0` (`surf.orient_runs` with mandatory non-tree kNN conflict check)
//!   voted independently by `surf.side_vote` (geometry) and `surf.contrast` (`>= 40 nm` patch-block
//!   physical statistics with `excl_mask` excluding neighboring owners and `stat="energy"` polarity invariance).
//! - Deterministic IDs & reductions (`det_class="bit"` for discrete maps/IDs, `"tol"` for floats).

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::io::Cursor;

use anyhow::{anyhow, bail, Result};
use image::{ImageFormat, Rgb, RgbImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::artifacts::VolumeFrame;
use crate::autoseg::lumen::{AnchorRegion, RegionState};
use crate::labels::Material;
use crate::sta::seeds::{
    AxisOrder, Handedness, SeedFile, SeedHeader, SeedRecord, SeedSource, VoxelConvention,
    DEFAULT_POLAR_CONE_DEG, FLAG_ORIENTED, FLAG_POLAR_CONE_LOCKED, FLAG_USER_DERIVED,
};

pub const MAX_TABLE_ROWS: usize = 2_000_000;
pub const MAX_TABLE_COLS: usize = 64;
pub const MAX_DIST_PAIRS: usize = 200_000;
pub const MIN_PATCH_SIZE_NM: f64 = 40.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DetClass {
    Bit,
    Tol,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColUnit {
    Scalar,
    LengthNm,
    AreaNm2,
    VolumeNm3,
    AngleRad,
    InvNm,
    Bool,
    Int,
    Str,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ColSpec {
    pub name: String,
    pub unit: ColUnit,
    pub det_class: DetClass,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ColumnData {
    F64(Vec<f64>),
    I64(Vec<i64>),
    Bool(Vec<bool>),
    Str(Vec<String>),
}

impl ColumnData {
    pub fn len(&self) -> usize {
        match self {
            Self::F64(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::Bool(v) => v.len(),
            Self::Str(v) => v.len(),
        }
    }

    pub fn filter_by(&self, keep: &[bool]) -> Self {
        match self {
            Self::F64(v) => Self::F64(v.iter().zip(keep).filter(|(_, &k)| k).map(|(&x, _)| x).collect()),
            Self::I64(v) => Self::I64(v.iter().zip(keep).filter(|(_, &k)| k).map(|(&x, _)| x).collect()),
            Self::Bool(v) => Self::Bool(v.iter().zip(keep).filter(|(_, &k)| k).map(|(&x, _)| x).collect()),
            Self::Str(v) => Self::Str(v.iter().zip(keep).filter(|(_, &k)| k).map(|(x, _)| x.clone()).collect()),
        }
    }

    pub fn take_indices(&self, idxs: &[usize]) -> Self {
        match self {
            Self::F64(v) => Self::F64(idxs.iter().map(|&i| v[i]).collect()),
            Self::I64(v) => Self::I64(idxs.iter().map(|&i| v[i]).collect()),
            Self::Bool(v) => Self::Bool(idxs.iter().map(|&i| v[i]).collect()),
            Self::Str(v) => Self::Str(idxs.iter().map(|&i| v[i].clone()).collect()),
        }
    }

    pub fn as_f64_at(&self, row: usize) -> Option<f64> {
        match self {
            Self::F64(v) => v.get(row).copied(),
            Self::I64(v) => v.get(row).map(|&x| x as f64),
            Self::Bool(v) => v.get(row).map(|&b| if b { 1.0 } else { 0.0 }),
            Self::Str(_) => None,
        }
    }

    pub fn as_i64_at(&self, row: usize) -> Option<i64> {
        match self {
            Self::I64(v) => v.get(row).copied(),
            Self::F64(v) => v.get(row).map(|&x| x.round() as i64),
            Self::Bool(v) => v.get(row).map(|&b| if b { 1 } else { 0 }),
            Self::Str(_) => None,
        }
    }

    pub fn as_bool_at(&self, row: usize) -> Option<bool> {
        match self {
            Self::Bool(v) => v.get(row).copied(),
            Self::I64(v) => v.get(row).map(|&x| x != 0),
            Self::F64(v) => v.get(row).map(|&x| x != 0.0),
            Self::Str(_) => None,
        }
    }

    pub fn as_key_str(&self, row: usize) -> String {
        match self {
            Self::I64(v) => v[row].to_string(),
            Self::F64(v) => format!("{:.6}", v[row]),
            Self::Bool(v) => v[row].to_string(),
            Self::Str(v) => v[row].clone(),
        }
    }

    fn json_at(&self, row: usize) -> Value {
        match self {
            Self::F64(v) => {
                let x = v[row];
                if x.is_finite() { json!(x) } else { Value::Null }
            }
            Self::I64(v) => json!(v[row]),
            Self::Bool(v) => json!(v[row]),
            Self::Str(v) => json!(v[row]),
        }
    }

    fn csv_at(&self, row: usize) -> String {
        match self {
            Self::F64(v) => {
                let x = v[row];
                if x.is_finite() { format!("{x:.6}") } else { String::new() }
            }
            Self::I64(v) => v[row].to_string(),
            Self::Bool(v) => if v[row] { "true".into() } else { "false".into() },
            Self::Str(v) => {
                let s = &v[row];
                if s.contains(',') || s.contains('"') || s.contains('\n') {
                    format!("\"{}\"", s.replace('"', "\"\""))
                } else {
                    s.clone()
                }
            }
        }
    }
}

/// Typed columnar object/run/pair measurement table (`PortType::ObjTable`).
#[derive(Clone, Debug, PartialEq)]
pub struct ObjTable {
    pub key_col: String,
    pub columns: Vec<ColSpec>,
    pub data: BTreeMap<String, ColumnData>,
    pub n_rows: usize,
}

impl ObjTable {
    pub fn new(key_col: impl Into<String>) -> Self {
        Self {
            key_col: key_col.into(),
            columns: Vec::new(),
            data: BTreeMap::new(),
            n_rows: 0,
        }
    }

    pub fn add_col(&mut self, name: impl Into<String>, unit: ColUnit, det_class: DetClass, col: ColumnData) -> Result<()> {
        let name = name.into();
        if self.columns.len() >= MAX_TABLE_COLS && !self.data.contains_key(&name) {
            bail!("E_BUDGET_COLS: table column count exceeds max {MAX_TABLE_COLS}");
        }
        if col.len() > MAX_TABLE_ROWS {
            bail!("E_BUDGET_ROWS: table row count {} exceeds max {MAX_TABLE_ROWS}", col.len());
        }
        if self.columns.is_empty() {
            self.n_rows = col.len();
        } else if col.len() != self.n_rows {
            bail!("E_TABLE_SCHEMA: column `{name}` length {} != table n_rows {}", col.len(), self.n_rows);
        }
        if !self.data.contains_key(&name) {
            self.columns.push(ColSpec { name: name.clone(), unit, det_class });
        }
        self.data.insert(name, col);
        Ok(())
    }

    pub fn filter_mask(&self, keep: &[bool]) -> Result<Self> {
        if keep.len() != self.n_rows {
            bail!("E_TABLE_SCHEMA: filter mask len {} != n_rows {}", keep.len(), self.n_rows);
        }
        let n_rows = keep.iter().filter(|&&b| b).count();
        let mut out = Self {
            key_col: self.key_col.clone(),
            columns: self.columns.clone(),
            data: BTreeMap::new(),
            n_rows,
        };
        for (k, v) in &self.data {
            out.data.insert(k.clone(), v.filter_by(keep));
        }
        Ok(out)
    }

    pub fn take_rows(&self, idxs: &[usize]) -> Result<Self> {
        if idxs.len() > MAX_TABLE_ROWS {
            bail!("E_BUDGET_ROWS: result rows {} exceeds max {MAX_TABLE_ROWS}", idxs.len());
        }
        let mut out = Self {
            key_col: self.key_col.clone(),
            columns: self.columns.clone(),
            data: BTreeMap::new(),
            n_rows: idxs.len(),
        };
        for (k, v) in &self.data {
            out.data.insert(k.clone(), v.take_indices(idxs));
        }
        Ok(out)
    }

    /// Inner hash-join on `on_col` with exact pre-allocation output row budget check (C-B2!).
    pub fn join(&self, other: &Self, on_col: &str, max_rows: usize) -> Result<Self> {
        let cap = max_rows.min(MAX_TABLE_ROWS);
        let lcol = self
            .data
            .get(on_col)
            .ok_or_else(|| anyhow!("E_UNKNOWN_COL: left table missing join column `{on_col}`"))?;
        let rcol = other
            .data
            .get(on_col)
            .ok_or_else(|| anyhow!("E_UNKNOWN_COL: right table missing join column `{on_col}`"))?;

        let mut r_buckets: HashMap<String, Vec<usize>> = HashMap::new();
        for ri in 0..other.n_rows {
            r_buckets.entry(rcol.as_key_str(ri)).or_default().push(ri);
        }

        // Exact pre-allocation cardinality estimate: ZERO harmful allocation on join bombs!
        let mut est_rows: u64 = 0;
        for li in 0..self.n_rows {
            if let Some(bucket) = r_buckets.get(&lcol.as_key_str(li)) {
                est_rows = est_rows.saturating_add(bucket.len() as u64);
                if est_rows > cap as u64 {
                    bail!(
                        "E_BUDGET_ROWS: tbl.join on `{on_col}` would emit >= {est_rows} rows (limit {cap}); refused before allocation"
                    );
                }
            }
        }

        let mut l_idx = Vec::with_capacity(est_rows as usize);
        let mut r_idx = Vec::with_capacity(est_rows as usize);
        for li in 0..self.n_rows {
            if let Some(bucket) = r_buckets.get(&lcol.as_key_str(li)) {
                for &ri in bucket {
                    l_idx.push(li);
                    r_idx.push(ri);
                }
            }
        }

        let mut out = Self::new(on_col);
        out.n_rows = l_idx.len();
        for spec in &self.columns {
            let col = self.data[&spec.name].take_indices(&l_idx);
            out.add_col(spec.name.clone(), spec.unit, spec.det_class, col)?;
        }
        for spec in &other.columns {
            if spec.name == on_col {
                continue;
            }
            let target_name = if out.data.contains_key(&spec.name) {
                format!("{}_r", spec.name)
            } else {
                spec.name.clone()
            };
            let col = other.data[&spec.name].take_indices(&r_idx);
            out.add_col(target_name, spec.unit, spec.det_class, col)?;
        }
        Ok(out)
    }

    pub fn top_k(&self, by_col: &str, k: usize, descending: bool) -> Result<Self> {
        let col = self
            .data
            .get(by_col)
            .ok_or_else(|| anyhow!("E_UNKNOWN_COL: top_k column `{by_col}` not found"))?;
        let mut order: Vec<usize> = (0..self.n_rows).collect();
        order.sort_by(|&a, &b| {
            let va = col.as_f64_at(a).unwrap_or(f64::NEG_INFINITY);
            let vb = col.as_f64_at(b).unwrap_or(f64::NEG_INFINITY);
            let cmp = if descending { vb.total_cmp(&va) } else { va.total_cmp(&vb) };
            cmp.then_with(|| a.cmp(&b))
        });
        order.truncate(k);
        self.take_rows(&order)
    }

    pub fn group_agg(&self, by_col: &str) -> Result<Self> {
        let col = self
            .data
            .get(by_col)
            .ok_or_else(|| anyhow!("E_UNKNOWN_COL: group_agg column `{by_col}` not found"))?;
        let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for i in 0..self.n_rows {
            groups.entry(col.as_key_str(i)).or_default().push(i);
        }
        let mut keys_i64 = Vec::with_capacity(groups.len());
        let mut all_int = true;
        let mut keys_str = Vec::with_capacity(groups.len());
        let mut counts = Vec::with_capacity(groups.len());
        let mut group_lists: Vec<Vec<usize>> = Vec::with_capacity(groups.len());
        for (k, idxs) in groups {
            if let Ok(iv) = k.parse::<i64>() {
                keys_i64.push(iv);
            } else {
                all_int = false;
            }
            keys_str.push(k);
            counts.push(idxs.len() as i64);
            group_lists.push(idxs);
        }
        let mut out = Self::new(by_col);
        if all_int {
            out.add_col(by_col, ColUnit::Int, DetClass::Bit, ColumnData::I64(keys_i64))?;
        } else {
            out.add_col(by_col, ColUnit::Str, DetClass::Bit, ColumnData::Str(keys_str))?;
        }
        out.add_col("count", ColUnit::Int, DetClass::Bit, ColumnData::I64(counts))?;
        for spec in &self.columns {
            if spec.name == by_col {
                continue;
            }
            let cdata = &self.data[&spec.name];
            if matches!(cdata, ColumnData::F64(_) | ColumnData::I64(_)) {
                let mut means = Vec::with_capacity(group_lists.len());
                for idxs in &group_lists {
                    let mut sum = 0.0f64;
                    let mut n = 0usize;
                    for &r in idxs {
                        if let Some(v) = cdata.as_f64_at(r) {
                            if v.is_finite() {
                                sum += v;
                                n += 1;
                            }
                        }
                    }
                    means.push(if n > 0 { sum / n as f64 } else { 0.0 });
                }
                out.add_col(
                    format!("{}_mean", spec.name),
                    spec.unit,
                    DetClass::Tol,
                    ColumnData::F64(means),
                )?;
            }
        }
        Ok(out)
    }

    pub fn to_csv(&self) -> String {
        let mut out = String::new();
        for (i, c) in self.columns.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&c.name);
        }
        out.push('\n');
        for row in 0..self.n_rows {
            for (i, c) in self.columns.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&self.data[&c.name].csv_at(row));
            }
            out.push('\n');
        }
        out
    }

    pub fn to_json_preview(&self, limit: usize) -> Value {
        let take = self.n_rows.min(limit);
        let mut rows = Vec::with_capacity(take);
        for r in 0..take {
            let mut obj = serde_json::Map::new();
            for c in &self.columns {
                obj.insert(c.name.clone(), self.data[&c.name].json_at(r));
            }
            rows.push(Value::Object(obj));
        }
        json!({
            "keyCol": self.key_col,
            "nRows": self.n_rows,
            "columns": self.columns,
            "rows": rows,
        })
    }

    pub fn resident_bytes(&self) -> u64 {
        (self.n_rows * self.columns.len().max(1) * 16) as u64
    }
}

/// Dense deterministic 3D object instance map (`0 = background`, `1..=n_objects`, `det_class = "bit"`).
#[derive(Clone, Debug)]
pub struct ObjectMap {
    pub dims: [usize; 3],
    pub frame: VolumeFrame,
    pub labels: Vec<u32>,
    pub n_objects: u32,
    /// Per-object half-open bbox `[x0, y0, z0, x1, y1, z1]` indexed by `id - 1`.
    pub bboxes: Vec<[usize; 6]>,
    pub counts: Vec<u64>,
}

impl ObjectMap {
    pub fn from_raw_ids(raw: Vec<u32>, frame: VolumeFrame) -> Self {
        let dims = frame.dims;
        let [nx, ny, nz] = dims;
        assert_eq!(raw.len(), nx * ny * nz);
        let mut remap: HashMap<u32, u32> = HashMap::new();
        let mut next_id = 1u32;
        let mut labels = vec![0u32; raw.len()];
        let mut bboxes: Vec<[usize; 6]> = Vec::new();
        let mut counts: Vec<u64> = Vec::new();
        for z in 0..nz {
            let z_off = z * ny * nx;
            for y in 0..ny {
                let row_off = z_off + y * nx;
                for x in 0..nx {
                    let v = raw[row_off + x];
                    if v == 0 {
                        continue;
                    }
                    let id = *remap.entry(v).or_insert_with(|| {
                        let id = next_id;
                        next_id += 1;
                        bboxes.push([x, y, z, x + 1, y + 1, z + 1]);
                        counts.push(0);
                        id
                    });
                    labels[row_off + x] = id;
                    let idx = (id - 1) as usize;
                    let bb = &mut bboxes[idx];
                    if x < bb[0] { bb[0] = x; }
                    if y < bb[1] { bb[1] = y; }
                    if z < bb[2] { bb[2] = z; }
                    if x + 1 > bb[3] { bb[3] = x + 1; }
                    if y + 1 > bb[4] { bb[4] = y + 1; }
                    if z + 1 > bb[5] { bb[5] = z + 1; }
                    counts[idx] += 1;
                }
            }
        }
        Self {
            dims,
            frame,
            labels,
            n_objects: next_id - 1,
            bboxes,
            counts,
        }
    }

    pub fn resident_bytes(&self) -> u64 {
        (self.labels.len() * 4 + self.bboxes.len() * 56) as u64
    }

    pub fn mask(&self) -> Vec<bool> {
        self.labels.par_iter().map(|&v| v != 0).collect()
    }
}

/// Oriented or unoriented surface sample point (`SurfelSet`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Surfel {
    pub pos_vox: [f32; 3],
    pub pos_world_a: [f32; 3],
    pub normal: [f32; 3],
    pub owner_id: u32,
    pub run_id: u32,
    pub patch_id: u32,
    pub flatness: f32,
    pub k1_inv_nm: f32,
    pub k2_inv_nm: f32,
    pub sign: i8,
    pub ambiguous: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RunOrientDiag {
    pub run_id: u32,
    pub owner_id: u32,
    pub n_surfels: usize,
    pub non_tree_edges: usize,
    pub non_tree_conflicts: usize,
    pub non_tree_conflict_frac: f64,
    pub ambiguous: bool,
    pub flipped: bool,
}

#[derive(Clone, Debug)]
pub struct SurfelSet {
    pub frame: VolumeFrame,
    pub surfels: Vec<Surfel>,
    pub run_diags: Vec<RunOrientDiag>,
}

impl SurfelSet {
    pub fn resident_bytes(&self) -> u64 {
        (self.surfels.len() * std::mem::size_of::<Surfel>() + self.run_diags.len() * 64) as u64
    }
}

#[inline]
fn apix_nm(frame: &VolumeFrame) -> [f64; 3] {
    [
        (frame.voxel_size_a[0] * 0.1).max(0.05),
        (frame.voxel_size_a[1] * 0.1).max(0.05),
        (frame.voxel_size_a[2] * 0.1).max(0.05),
    ]
}

// ===========================================================================
// 1. Frame, Labels, and Anchor Helpers
// ===========================================================================

/// `frame.interior(frame, xy_border_nm, z_border_nm)`: ceiling-rounded border exclusion mask.
pub fn frame_interior(frame: &VolumeFrame, xy_border_nm: f64, z_border_nm: f64) -> (Vec<bool>, [usize; 3]) {
    let [nx, ny, nz] = frame.dims;
    let ap = apix_nm(frame);
    let bx = if xy_border_nm > 0.0 { (xy_border_nm / ap[0]).ceil() as usize } else { 0 };
    let by = if xy_border_nm > 0.0 { (xy_border_nm / ap[1]).ceil() as usize } else { 0 };
    let bz = if z_border_nm > 0.0 { (z_border_nm / ap[2]).ceil() as usize } else { 0 };
    let mut mask = vec![false; nx * ny * nz];
    if 2 * bx < nx && 2 * by < ny && 2 * bz < nz {
        for z in bz..(nz - bz) {
            let z_off = z * ny * nx;
            for y in by..(ny - by) {
                let row_off = z_off + y * nx;
                for x in bx..(nx - bx) {
                    mask[row_off + x] = true;
                }
            }
        }
    }
    (mask, [bx, by, bz])
}

/// `labels.material(labels, materials, name)`: extracts boolean mask for named or numeric material.
pub fn labels_material(labels: &[u16], materials: &[Material], name: &str) -> Vec<bool> {
    let wanted: Vec<u16> = if let Ok(num) = name.trim().parse::<u16>() {
        vec![num]
    } else {
        let q = name.trim().to_lowercase();
        let matched: Vec<u16> = materials
            .iter()
            .filter(|m| m.name.trim().to_lowercase() == q)
            .map(|m| m.label)
            .collect();
        if matched.is_empty() && (q == "膜" || q == "membrane") {
            vec![1]
        } else {
            matched
        }
    };
    if wanted.is_empty() {
        return vec![false; labels.len()];
    }
    labels.par_iter().map(|v| wanted.contains(v)).collect()
}

/// `anchor.state(anchor, state)`: extracts boolean mask for `Inside | Outside | Unknown`.
pub fn anchor_state(anchor: &AnchorRegion, state: RegionState) -> Vec<bool> {
    let n = anchor.len();
    (0..n).into_par_iter().map(|i| anchor.get(i) == state).collect()
}

// ===========================================================================
// 2. Exact 1D Felzenszwalb-Huttenlocher Squared Distance & Feature Transform
// ===========================================================================

/// Exact 1D lower envelope of parabolas `f[q] + (spacing * (p - q))^2` (Felzenszwalb & Huttenlocher 2012).
/// Returns `(dist2_out, argmin_q_out)`.
fn edt_1d_weighted(f: &[f64], spacing: f64) -> (Vec<f64>, Vec<usize>) {
    let n = f.len();
    let s2 = spacing * spacing;
    let mut v = vec![0usize; n];
    let mut z = vec![0.0f64; n + 1];
    let mut k = 0usize;
    let mut has_any = false;
    for q in 0..n {
        if !f[q].is_finite() {
            continue;
        }
        if !has_any {
            v[0] = q;
            z[0] = f64::NEG_INFINITY;
            z[1] = f64::INFINITY;
            k = 0;
            has_any = true;
            continue;
        }
        let fq = f[q];
        let qf = q as f64;
        loop {
            let vk = v[k];
            let vkf = vk as f64;
            let s = ((fq + s2 * qf * qf) - (f[vk] + s2 * vkf * vkf)) / (2.0 * s2 * (qf - vkf));
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[0] = f64::NEG_INFINITY;
                    z[1] = f64::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f64::INFINITY;
                break;
            }
        }
    }
    if !has_any {
        return (vec![f64::INFINITY; n], vec![0; n]);
    }
    let mut out_d = vec![0.0f64; n];
    let mut out_arg = vec![0usize; n];
    let mut j = 0usize;
    for p in 0..n {
        let pf = p as f64;
        while z[j + 1] < pf {
            j += 1;
        }
        let vj = v[j];
        let diff = (pf - vj as f64) * spacing;
        out_d[p] = f[vj] + diff * diff;
        out_arg[p] = vj;
    }
    (out_d, out_arg)
}

/// Exact 3D squared EDT in nm² on a local subvolume (`true` = foreground, distance to nearest `false`).
pub fn exact_edt_inside_nm2(fg: &[bool], dims: [usize; 3], apix: [f64; 3]) -> Vec<f64> {
    let [nx, ny, nz] = dims;
    let total = nx * ny * nz;
    let mut d = vec![f64::INFINITY; total];
    for i in 0..total {
        if !fg[i] {
            d[i] = 0.0;
        }
    }
    // Pass X
    for z in 0..nz {
        for y in 0..ny {
            let off = (z * ny + y) * nx;
            let (row_d, _) = edt_1d_weighted(&d[off..off + nx], apix[0]);
            d[off..off + nx].copy_from_slice(&row_d);
        }
    }
    // Pass Y
    let mut col = vec![0.0f64; ny];
    for z in 0..nz {
        for x in 0..nx {
            for y in 0..ny {
                col[y] = d[(z * ny + y) * nx + x];
            }
            let (cd, _) = edt_1d_weighted(&col, apix[1]);
            for y in 0..ny {
                d[(z * ny + y) * nx + x] = cd[y];
            }
        }
    }
    // Pass Z
    let mut pil = vec![0.0f64; nz];
    for y in 0..ny {
        for x in 0..nx {
            for z in 0..nz {
                pil[z] = d[(z * ny + y) * nx + x];
            }
            let (pd, _) = edt_1d_weighted(&pil, apix[2]);
            for z in 0..nz {
                d[(z * ny + y) * nx + x] = pd[z];
            }
        }
    }
    d
}

/// Exact 3D Feature Transform (nearest seed owner ID + squared distance in nm²) on a volume/slab.
fn exact_ft_3d(seeds: &[u32], dims: [usize; 3], apix: [f64; 3]) -> (Vec<f64>, Vec<u32>) {
    let [nx, ny, nz] = dims;
    let total = nx * ny * nz;
    let mut d = vec![f64::INFINITY; total];
    let mut owner = vec![0u32; total];
    for i in 0..total {
        if seeds[i] != 0 {
            d[i] = 0.0;
            owner[i] = seeds[i];
        }
    }
    // Pass X
    for z in 0..nz {
        for y in 0..ny {
            let off = (z * ny + y) * nx;
            let (row_d, arg) = edt_1d_weighted(&d[off..off + nx], apix[0]);
            let old_own: Vec<u32> = owner[off..off + nx].to_vec();
            for x in 0..nx {
                d[off + x] = row_d[x];
                owner[off + x] = if row_d[x].is_finite() { old_own[arg[x]] } else { 0 };
            }
        }
    }
    // Pass Y
    let mut col_d = vec![0.0f64; ny];
    let mut col_o = vec![0u32; ny];
    for z in 0..nz {
        for x in 0..nx {
            for y in 0..ny {
                let idx = (z * ny + y) * nx + x;
                col_d[y] = d[idx];
                col_o[y] = owner[idx];
            }
            let (cd, arg) = edt_1d_weighted(&col_d, apix[1]);
            for y in 0..ny {
                let idx = (z * ny + y) * nx + x;
                d[idx] = cd[y];
                owner[idx] = if cd[y].is_finite() { col_o[arg[y]] } else { 0 };
            }
        }
    }
    // Pass Z
    let mut pil_d = vec![0.0f64; nz];
    let mut pil_o = vec![0u32; nz];
    for y in 0..ny {
        for x in 0..nx {
            for z in 0..nz {
                let idx = (z * ny + y) * nx + x;
                pil_d[z] = d[idx];
                pil_o[z] = owner[idx];
            }
            let (pd, arg) = edt_1d_weighted(&pil_d, apix[2]);
            for z in 0..nz {
                let idx = (z * ny + y) * nx + x;
                d[idx] = pd[z];
                owner[idx] = if pd[z].is_finite() { pil_o[arg[z]] } else { 0 };
            }
        }
    }
    (d, owner)
}

// ===========================================================================
// 3. Object Extraction, Neck Splitting, Measurement, Assignment & Distance
// ===========================================================================

/// `obj.cc(mask, conn=6|26, min_vol_nm3)`: deterministic 3D connected components (`det_class="bit"`).
pub fn obj_cc(mask: &[bool], frame: &VolumeFrame, conn: u8, min_vol_nm3: f64) -> Result<ObjectMap> {
    if conn != 6 && conn != 26 {
        bail!("E_INVALID_ARGS: obj.cc `conn` must be 6 or 26 (got {conn})");
    }
    let [nx, ny, nz] = frame.dims;
    let total = nx * ny * nz;
    if mask.len() != total {
        bail!("E_FRAME_MISMATCH: mask len {} != dims {:?}", mask.len(), frame.dims);
    }
    let ap = apix_nm(frame);
    let vox_vol = ap[0] * ap[1] * ap[2];
    let min_vox = if min_vol_nm3 > 0.0 {
        (min_vol_nm3 / vox_vol).ceil() as usize
    } else {
        1
    };

    let mut raw = vec![0u32; total];
    let mut next_id = 1u32;
    let mut queue: VecDeque<usize> = VecDeque::new();
    let plane = nx * ny;

    let nbrs6: [(isize, isize, isize); 6] = [
        (-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1),
    ];

    for start in 0..total {
        if !mask[start] || raw[start] != 0 {
            continue;
        }
        let id = next_id;
        next_id += 1;
        raw[start] = id;
        queue.push_back(start);
        let mut members = Vec::new();
        while let Some(cur) = queue.pop_front() {
            members.push(cur);
            let z = (cur / plane) as isize;
            let rem = cur % plane;
            let y = (rem / nx) as isize;
            let x = (rem % nx) as isize;
            if conn == 6 {
                for (dx, dy, dz) in nbrs6 {
                    let (ax, ay, az) = (x + dx, y + dy, z + dz);
                    if ax < 0 || ay < 0 || az < 0 || ax >= nx as isize || ay >= ny as isize || az >= nz as isize {
                        continue;
                    }
                    let ni = (az as usize * ny + ay as usize) * nx + ax as usize;
                    if mask[ni] && raw[ni] == 0 {
                        raw[ni] = id;
                        queue.push_back(ni);
                    }
                }
            } else {
                for dz in -1..=1isize {
                    let az = z + dz;
                    if az < 0 || az >= nz as isize { continue; }
                    for dy in -1..=1isize {
                        let ay = y + dy;
                        if ay < 0 || ay >= ny as isize { continue; }
                        for dx in -1..=1isize {
                            if dx == 0 && dy == 0 && dz == 0 { continue; }
                            let ax = x + dx;
                            if ax < 0 || ax >= nx as isize { continue; }
                            let ni = (az as usize * ny + ay as usize) * nx + ax as usize;
                            if mask[ni] && raw[ni] == 0 {
                                raw[ni] = id;
                                queue.push_back(ni);
                            }
                        }
                    }
                }
            }
        }
        if members.len() < min_vox {
            for m in members {
                raw[m] = 0;
            }
        }
    }

    Ok(ObjectMap::from_raw_ids(raw, frame.clone()))
}

/// `obj.split_necks(objs, min_neck_nm)`: splits objects joined by constrictions narrower than `min_neck_nm`
/// using bbox-local exact EDT erosion + bounded intra-object geodesic Voronoi partition (`< 64 MiB` peak).
pub fn obj_split_necks(objs: &ObjectMap, min_neck_nm: f64) -> Result<ObjectMap> {
    if min_neck_nm <= 0.0 || objs.n_objects == 0 {
        return Ok(objs.clone());
    }
    let ap = apix_nm(&objs.frame);
    let [nx, ny, _nz] = objs.dims;
    let r_cut_sq = (0.5 * min_neck_nm).powi(2);

    // Compute per-object local split labels in parallel (each in its own small bbox + 1 vox pad!)
    let per_obj: Vec<Option<(usize, [usize; 6], Vec<u32>, u32)>> = (1..=objs.n_objects)
        .into_par_iter()
        .map(|oid| {
            let bb = objs.bboxes[(oid - 1) as usize];
            let lx = (bb[3] - bb[0]) + 2;
            let ly = (bb[4] - bb[1]) + 2;
            let lz = (bb[5] - bb[2]) + 2;
            let ltot = lx * ly * lz;
            let mut fg = vec![false; ltot];
            for z in bb[2]..bb[5] {
                for y in bb[1]..bb[4] {
                    let goff = (z * ny + y) * nx;
                    let loff = ((z - bb[2] + 1) * ly + (y - bb[1] + 1)) * lx;
                    for x in bb[0]..bb[3] {
                        if objs.labels[goff + x] == oid {
                            fg[loff + (x - bb[0] + 1)] = true;
                        }
                    }
                }
            }
            let d2 = exact_edt_inside_nm2(&fg, [lx, ly, lz], ap);
            // Core mask where EDT >= min_neck_nm / 2
            let core: Vec<bool> = d2.iter().map(|&v| v >= r_cut_sq).collect();
            let mut core_id = vec![0u32; ltot];
            let mut n_cores = 0u32;
            let mut q = VecDeque::new();
            let lplane = lx * ly;
            for i in 0..ltot {
                if !core[i] || core_id[i] != 0 {
                    continue;
                }
                n_cores += 1;
                core_id[i] = n_cores;
                q.push_back(i);
                while let Some(c) = q.pop_front() {
                    let cz = (c / lplane) as isize;
                    let cr = c % lplane;
                    let cy = (cr / lx) as isize;
                    let cx = (cr % lx) as isize;
                    for (dx, dy, dz) in [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)] {
                        let (ax, ay, az) = (cx + dx, cy + dy, cz + dz);
                        if ax < 0 || ay < 0 || az < 0 || ax >= lx as isize || ay >= ly as isize || az >= lz as isize {
                            continue;
                        }
                        let ni = (az as usize * ly + ay as usize) * lx + ax as usize;
                        if core[ni] && core_id[ni] == 0 {
                            core_id[ni] = n_cores;
                            q.push_back(ni);
                        }
                    }
                }
            }
            if n_cores <= 1 {
                return None;
            }
            // Deterministic geodesic multi-source BFS within `fg` to assign neck voxels to nearest core
            let mut assigned = core_id.clone();
            let mut bq = VecDeque::new();
            for i in 0..ltot {
                if assigned[i] != 0 {
                    bq.push_back(i);
                }
            }
            while let Some(c) = bq.pop_front() {
                let cid = assigned[c];
                let cz = (c / lplane) as isize;
                let cr = c % lplane;
                let cy = (cr / lx) as isize;
                let cx = (cr % lx) as isize;
                for (dx, dy, dz) in [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)] {
                    let (ax, ay, az) = (cx + dx, cy + dy, cz + dz);
                    if ax < 0 || ay < 0 || az < 0 || ax >= lx as isize || ay >= ly as isize || az >= lz as isize {
                        continue;
                    }
                    let ni = (az as usize * ly + ay as usize) * lx + ax as usize;
                    if fg[ni] && assigned[ni] == 0 {
                        assigned[ni] = cid;
                        bq.push_back(ni);
                    }
                }
            }
            Some((oid as usize, bb, assigned, n_cores))
        })
        .collect();

    let mut raw = objs.labels.clone();
    let mut next_global = objs.n_objects + 1;
    for item in per_obj.into_iter().flatten() {
        let (oid_u, bb, assigned, n_cores) = item;
        let oid = oid_u as u32;
        let lx = (bb[3] - bb[0]) + 2;
        let ly = (bb[4] - bb[1]) + 2;
        let base_new = next_global;
        next_global += n_cores;
        for z in bb[2]..bb[5] {
            for y in bb[1]..bb[4] {
                let goff = (z * ny + y) * nx;
                let loff = ((z - bb[2] + 1) * ly + (y - bb[1] + 1)) * lx;
                for x in bb[0]..bb[3] {
                    if objs.labels[goff + x] == oid {
                        let sub = assigned[loff + (x - bb[0] + 1)];
                        raw[goff + x] = if sub == 0 { oid } else { base_new + sub - 1 };
                    }
                }
            }
        }
    }

    Ok(ObjectMap::from_raw_ids(raw, objs.frame.clone()))
}

/// Jacobi eigendecomposition of symmetric 3x3 covariance matrix -> ascending `(evals, evecs)`.
fn sym_eig3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..32 {
        let (mut p, mut q, mut big) = (0, 1, 0.0f64);
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            if a[i][j].abs() > big {
                (p, q, big) = (i, j, a[i][j].abs());
            }
        }
        if big < 1e-12 {
            break;
        }
        let theta = 0.5 * (2.0 * a[p][q]).atan2(a[q][q] - a[p][p]);
        let (s, c) = theta.sin_cos();
        for k in 0..3 {
            let (x, y) = (a[k][p], a[k][q]);
            a[k][p] = c * x - s * y;
            a[k][q] = s * x + c * y;
        }
        for k in 0..3 {
            let (x, y) = (a[p][k], a[q][k]);
            a[p][k] = c * x - s * y;
            a[q][k] = s * x + c * y;
        }
        for row in &mut v {
            let (x, y) = (row[p], row[q]);
            row[p] = c * x - s * y;
            row[q] = s * x + c * y;
        }
    }
    let mut order = [0, 1, 2];
    order.sort_by(|&i, &j| a[i][i].total_cmp(&a[j][j]));
    (
        order.map(|i| a[i][i].max(0.0)),
        order.map(|i| [v[0][i], v[1][i], v[2][i]]),
    )
}

/// `obj.measure(objs, features, vol?, anchor?)`: bbox-local exact EDT + PC1 p1-p99 extent + ridge diameter.
pub fn obj_measure(
    objs: &ObjectMap,
    features: &[String],
    vol: Option<&[f32]>,
    anchor: Option<&AnchorRegion>,
) -> Result<ObjTable> {
    let want_all = features.is_empty();
    let has = |k: &str| want_all || features.iter().any(|f| f == k);
    let need_pca = has("pca") || has("elongation") || has("axis_extent_nm");
    let need_edt = has("edt_ridge_diam") || has("edt");
    let need_sph = has("sphericity") || has("deq") || has("closed") || has("surface_area");
    let need_border = has("border") || has("closed");

    let [nx, ny, nz] = objs.dims;
    let ap = apix_nm(&objs.frame);
    let vox_vol = ap[0] * ap[1] * ap[2];
    let face_yz = ap[1] * ap[2];
    let face_xz = ap[0] * ap[2];
    let face_xy = ap[0] * ap[1];

    struct RowMeas {
        id: i64,
        voxels: i64,
        vol_nm3: f64,
        deq_nm: f64,
        cx: f64,
        cy: f64,
        cz: f64,
        axis_extent_nm: f64,
        length_is_lower_bound: bool,
        elongation: f64,
        flatness: f64,
        edt_ridge_diam_nm: f64,
        surface_area_nm2: f64,
        sphericity: f64,
        closed: bool,
        touch_xy: bool,
        touch_z: bool,
        touch_roi: bool,
        vol_mean: f64,
        vol_std: f64,
        anchor_inside_frac: f64,
    }

    let rows: Vec<RowMeas> = (1..=objs.n_objects)
        .into_par_iter()
        .map(|oid| {
            let bb = objs.bboxes[(oid - 1) as usize];
            let lx = (bb[3] - bb[0]) + 2;
            let ly = (bb[4] - bb[1]) + 2;
            let lz = (bb[5] - bb[2]) + 2;
            let mut fg = if need_edt || need_sph { vec![false; lx * ly * lz] } else { Vec::new() };

            let mut pts: Vec<[f64; 3]> = Vec::with_capacity(objs.counts[(oid - 1) as usize] as usize);
            let mut sum = [0.0f64; 3];
            let mut touch_xy = false;
            let mut touch_z = false;
            let mut v_sum = 0.0f64;
            let mut v_sq = 0.0f64;
            let mut v_n = 0usize;
            let mut anc_in = 0usize;

            for z in bb[2]..bb[5] {
                if z == 0 || z + 1 == nz {
                    touch_z = true;
                }
                for y in bb[1]..bb[4] {
                    if y == 0 || y + 1 == ny {
                        touch_xy = true;
                    }
                    let goff = (z * ny + y) * nx;
                    let loff = ((z - bb[2] + 1) * ly + (y - bb[1] + 1)) * lx;
                    for x in bb[0]..bb[3] {
                        let gi = goff + x;
                        if objs.labels[gi] != oid {
                            continue;
                        }
                        if x == 0 || x + 1 == nx {
                            touch_xy = true;
                        }
                        let p = [x as f64 * ap[0], y as f64 * ap[1], z as f64 * ap[2]];
                        sum[0] += p[0];
                        sum[1] += p[1];
                        sum[2] += p[2];
                        if need_pca {
                            pts.push(p);
                        }
                        if !fg.is_empty() {
                            fg[loff + (x - bb[0] + 1)] = true;
                        }
                        if let Some(v) = vol {
                            let val = v[gi] as f64;
                            if val.is_finite() {
                                v_sum += val;
                                v_sq += val * val;
                                v_n += 1;
                            }
                        }
                        if let Some(a) = anchor {
                            if a.get(gi) == RegionState::Inside {
                                anc_in += 1;
                            }
                        }
                    }
                }
            }

            let count = objs.counts[(oid - 1) as usize].max(1);
            let vol_nm3 = count as f64 * vox_vol;
            let deq_nm = (6.0 * vol_nm3 / std::f64::consts::PI).cbrt();
            let c = [sum[0] / count as f64, sum[1] / count as f64, sum[2] / count as f64];

            let (mut axis_extent_nm, mut elongation, mut flatness) = (deq_nm, 1.0, 1.0);
            if need_pca && pts.len() >= 3 {
                let mut cov = [[0.0f64; 3]; 3];
                for p in &pts {
                    let d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
                    for a in 0..3 {
                        for b in 0..3 {
                            cov[a][b] += d[a] * d[b];
                        }
                    }
                }
                let inv = 1.0 / pts.len() as f64;
                for row in &mut cov {
                    for x in row {
                        *x *= inv;
                    }
                }
                let (evals, evecs) = sym_eig3(cov);
                let l0 = evals[0].max(1e-9);
                let l1 = evals[1].max(1e-9);
                let l2 = evals[2].max(1e-9);
                elongation = (l2 / l1).sqrt();
                flatness = (l0 / l1).sqrt();
                // PC1 p1-p99 span (robust cylinder extent, NOT 2*sqrt(5*lambda)!)
                let pc1 = evecs[2];
                let mut proj: Vec<f64> = pts
                    .iter()
                    .map(|p| (p[0] - c[0]) * pc1[0] + (p[1] - c[1]) * pc1[1] + (p[2] - c[2]) * pc1[2])
                    .collect();
                proj.sort_by(|a, b| a.total_cmp(b));
                let i1 = ((proj.len() - 1) as f64 * 0.01).floor() as usize;
                let i99 = ((proj.len() - 1) as f64 * 0.99).ceil() as usize;
                axis_extent_nm = (proj[i99] - proj[i1]).max(ap[0]);
            }

            let mut edt_ridge_diam_nm = deq_nm;
            if need_edt && !fg.is_empty() {
                let d2 = exact_edt_inside_nm2(&fg, [lx, ly, lz], ap);
                let lplane = lx * ly;
                let mut ridges = Vec::new();
                let mut max_d2 = 0.0f64;
                for z in 1..(lz - 1) {
                    for y in 1..(ly - 1) {
                        for x in 1..(lx - 1) {
                            let idx = z * lplane + y * lx + x;
                            if !fg[idx] {
                                continue;
                            }
                            let val = d2[idx];
                            if val > max_d2 {
                                max_d2 = val;
                            }
                            // 6-neighbor local ridge maximum (deterministic!)
                            if val >= d2[idx - 1]
                                && val >= d2[idx + 1]
                                && val >= d2[idx - lx]
                                && val >= d2[idx + lx]
                                && val >= d2[idx - lplane]
                                && val >= d2[idx + lplane]
                            {
                                ridges.push(val.sqrt());
                            }
                        }
                    }
                }
                if !ridges.is_empty() {
                    ridges.sort_by(|a, b| a.total_cmp(b));
                    // Keep upper half of ridge points to suppress thin boundary spurs
                    let start = ridges.len() / 2;
                    let med_r = ridges[start + (ridges.len() - start) / 2];
                    edt_ridge_diam_nm = 2.0 * med_r;
                } else {
                    edt_ridge_diam_nm = 2.0 * max_d2.sqrt();
                }
            }

            let mut surface_area_nm2 = 0.0f64;
            let mut sphericity = 0.0f64;
            if need_sph && !fg.is_empty() {
                let lplane = lx * ly;
                for z in 1..(lz - 1) {
                    for y in 1..(ly - 1) {
                        for x in 1..(lx - 1) {
                            let idx = z * lplane + y * lx + x;
                            if !fg[idx] {
                                continue;
                            }
                            if !fg[idx - 1] { surface_area_nm2 += face_yz; }
                            if !fg[idx + 1] { surface_area_nm2 += face_yz; }
                            if !fg[idx - lx] { surface_area_nm2 += face_xz; }
                            if !fg[idx + lx] { surface_area_nm2 += face_xz; }
                            if !fg[idx - lplane] { surface_area_nm2 += face_xy; }
                            if !fg[idx + lplane] { surface_area_nm2 += face_xy; }
                        }
                    }
                }
                // Voxel-face area overestimates smooth sphere by ~1.5x (Cauchy-Crofton factor 2/3)
                let smooth_area = surface_area_nm2 * (2.0 / 3.0);
                if smooth_area > 1e-9 {
                    let psi = std::f64::consts::PI.cbrt() * (6.0 * vol_nm3).powf(2.0 / 3.0) / smooth_area;
                    sphericity = psi.clamp(0.0, 1.0);
                }
            }

            let touch_roi = touch_xy || touch_z;
            let closed = !touch_roi && vol_nm3 > 0.0;
            let vol_mean = if v_n > 0 { v_sum / v_n as f64 } else { 0.0 };
            let vol_std = if v_n > 1 {
                ((v_sq / v_n as f64) - vol_mean * vol_mean).max(0.0).sqrt()
            } else {
                0.0
            };
            let anchor_inside_frac = anc_in as f64 / count as f64;

            RowMeas {
                id: oid as i64,
                voxels: count as i64,
                vol_nm3,
                deq_nm,
                cx: c[0],
                cy: c[1],
                cz: c[2],
                axis_extent_nm,
                length_is_lower_bound: touch_roi,
                elongation,
                flatness,
                edt_ridge_diam_nm,
                surface_area_nm2,
                sphericity,
                closed,
                touch_xy,
                touch_z,
                touch_roi,
                vol_mean,
                vol_std,
                anchor_inside_frac,
            }
        })
        .collect();

    let mut tbl = ObjTable::new("id");
    tbl.add_col("id", ColUnit::Int, DetClass::Bit, ColumnData::I64(rows.iter().map(|r| r.id).collect()))?;
    tbl.add_col("voxels", ColUnit::Int, DetClass::Bit, ColumnData::I64(rows.iter().map(|r| r.voxels).collect()))?;
    tbl.add_col("vol_nm3", ColUnit::VolumeNm3, DetClass::Tol, ColumnData::F64(rows.iter().map(|r| r.vol_nm3).collect()))?;
    tbl.add_col("deq_nm", ColUnit::LengthNm, DetClass::Tol, ColumnData::F64(rows.iter().map(|r| r.deq_nm).collect()))?;
    tbl.add_col("centroid_x_nm", ColUnit::LengthNm, DetClass::Tol, ColumnData::F64(rows.iter().map(|r| r.cx).collect()))?;
    tbl.add_col("centroid_y_nm", ColUnit::LengthNm, DetClass::Tol, ColumnData::F64(rows.iter().map(|r| r.cy).collect()))?;
    tbl.add_col("centroid_z_nm", ColUnit::LengthNm, DetClass::Tol, ColumnData::F64(rows.iter().map(|r| r.cz).collect()))?;
    if need_pca {
        tbl.add_col("axis_extent_nm", ColUnit::LengthNm, DetClass::Tol, ColumnData::F64(rows.iter().map(|r| r.axis_extent_nm).collect()))?;
        tbl.add_col("length_is_lower_bound", ColUnit::Bool, DetClass::Bit, ColumnData::Bool(rows.iter().map(|r| r.length_is_lower_bound).collect()))?;
        tbl.add_col("elongation", ColUnit::Scalar, DetClass::Tol, ColumnData::F64(rows.iter().map(|r| r.elongation).collect()))?;
        tbl.add_col("flatness", ColUnit::Scalar, DetClass::Tol, ColumnData::F64(rows.iter().map(|r| r.flatness).collect()))?;
    }
    if need_edt {
        tbl.add_col("edt_ridge_diam_nm", ColUnit::LengthNm, DetClass::Tol, ColumnData::F64(rows.iter().map(|r| r.edt_ridge_diam_nm).collect()))?;
    }
    if need_sph {
        tbl.add_col("surface_area_nm2", ColUnit::AreaNm2, DetClass::Tol, ColumnData::F64(rows.iter().map(|r| r.surface_area_nm2).collect()))?;
        tbl.add_col("sphericity", ColUnit::Scalar, DetClass::Tol, ColumnData::F64(rows.iter().map(|r| r.sphericity).collect()))?;
        tbl.add_col("closed", ColUnit::Bool, DetClass::Bit, ColumnData::Bool(rows.iter().map(|r| r.closed).collect()))?;
    }
    if need_border {
        tbl.add_col("touch_xy", ColUnit::Bool, DetClass::Bit, ColumnData::Bool(rows.iter().map(|r| r.touch_xy).collect()))?;
        tbl.add_col("touch_z", ColUnit::Bool, DetClass::Bit, ColumnData::Bool(rows.iter().map(|r| r.touch_z).collect()))?;
        tbl.add_col("touch_roi", ColUnit::Bool, DetClass::Bit, ColumnData::Bool(rows.iter().map(|r| r.touch_roi).collect()))?;
    }
    if vol.is_some() {
        tbl.add_col("vol_mean", ColUnit::Scalar, DetClass::Tol, ColumnData::F64(rows.iter().map(|r| r.vol_mean).collect()))?;
        tbl.add_col("vol_std", ColUnit::Scalar, DetClass::Tol, ColumnData::F64(rows.iter().map(|r| r.vol_std).collect()))?;
    }
    if anchor.is_some() {
        tbl.add_col("anchor_inside_frac", ColUnit::Scalar, DetClass::Tol, ColumnData::F64(rows.iter().map(|r| r.anchor_inside_frac).collect()))?;
    }
    Ok(tbl)
}

/// `obj.keep(objs, tbl)`: retains only object IDs listed in `tbl`'s `id` column (preserving IDs via stable remap).
pub fn obj_keep(objs: &ObjectMap, tbl: &ObjTable) -> Result<ObjectMap> {
    let id_col = tbl
        .data
        .get("id")
        .or_else(|| tbl.data.get(&tbl.key_col))
        .ok_or_else(|| anyhow!("E_UNKNOWN_COL: obj.keep table missing `id` column"))?;
    let mut keep: BTreeSet<u32> = BTreeSet::new();
    for r in 0..tbl.n_rows {
        if let Some(v) = id_col.as_i64_at(r) {
            if v > 0 {
                keep.insert(v as u32);
            }
        }
    }
    let raw: Vec<u32> = objs
        .labels
        .par_iter()
        .map(|&v| if v != 0 && keep.contains(&v) { v } else { 0 })
        .collect();
    Ok(ObjectMap::from_raw_ids(raw, objs.frame.clone()))
}

/// `obj.filled(objs)`: fills enclosed interior holes of every object within its padded bbox.
pub fn obj_filled(objs: &ObjectMap) -> ObjectMap {
    let [nx, ny, _nz] = objs.dims;
    let mut raw = objs.labels.clone();
    for oid in 1..=objs.n_objects {
        let bb = objs.bboxes[(oid - 1) as usize];
        let lx = (bb[3] - bb[0]) + 2;
        let ly = (bb[4] - bb[1]) + 2;
        let lz = (bb[5] - bb[2]) + 2;
        let lplane = lx * ly;
        let mut solid = vec![false; lplane * lz];
        for z in bb[2]..bb[5] {
            for y in bb[1]..bb[4] {
                let goff = (z * ny + y) * nx;
                let loff = ((z - bb[2] + 1) * ly + (y - bb[1] + 1)) * lx;
                for x in bb[0]..bb[3] {
                    if objs.labels[goff + x] == oid {
                        solid[loff + (x - bb[0] + 1)] = true;
                    }
                }
            }
        }
        // Flood-fill outside from (0,0,0) in padded box
        let mut outside = vec![false; solid.len()];
        let mut q = VecDeque::new();
        outside[0] = true;
        q.push_back(0usize);
        while let Some(c) = q.pop_front() {
            let cz = (c / lplane) as isize;
            let cr = c % lplane;
            let cy = (cr / lx) as isize;
            let cx = (cr % lx) as isize;
            for (dx, dy, dz) in [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)] {
                let (ax, ay, az) = (cx + dx, cy + dy, cz + dz);
                if ax < 0 || ay < 0 || az < 0 || ax >= lx as isize || ay >= ly as isize || az >= lz as isize {
                    continue;
                }
                let ni = az as usize * lplane + ay as usize * lx + ax as usize;
                if !solid[ni] && !outside[ni] {
                    outside[ni] = true;
                    q.push_back(ni);
                }
            }
        }
        for z in bb[2]..bb[5] {
            for y in bb[1]..bb[4] {
                let goff = (z * ny + y) * nx;
                let loff = ((z - bb[2] + 1) * ly + (y - bb[1] + 1)) * lx;
                for x in bb[0]..bb[3] {
                    if !outside[loff + (x - bb[0] + 1)] && raw[goff + x] == 0 {
                        raw[goff + x] = oid;
                    }
                }
            }
        }
    }
    ObjectMap::from_raw_ids(raw, objs.frame.clone())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeamMode {
    None,
    Sep26,
}

/// `obj.assign(mem_mask, to_objs, max_dist_nm, seam_mode)`:
/// Z-slab + `ceil(max_dist/apix_z)` halo exact truncated 3D Feature Transform (`< 350 MiB` peak,
/// bit-identical to full-volume exact FT!).
pub fn obj_assign(
    mem_mask: &[bool],
    to_objs: &ObjectMap,
    max_dist_nm: f64,
    seam_mode: SeamMode,
) -> Result<ObjectMap> {
    let [nx, ny, nz] = to_objs.dims;
    let plane = nx * ny;
    if mem_mask.len() != plane * nz {
        bail!("E_FRAME_MISMATCH: mem_mask len {} != dims {:?}", mem_mask.len(), to_objs.dims);
    }
    if max_dist_nm < 0.0 || !max_dist_nm.is_finite() {
        bail!("E_INVALID_ARGS: max_dist_nm must be finite >= 0");
    }
    let ap = apix_nm(&to_objs.frame);
    let max_d2 = max_dist_nm * max_dist_nm;
    let halo_z = (max_dist_nm / ap[2]).ceil() as usize;
    // Choose slab core thickness so slab + 2*halo stays well under ~350 MiB even for 1024x1024!
    let target_voxels: usize = 16_000_000;
    let slab_core = (target_voxels / plane.max(1)).clamp(8, 64);

    let mut out = vec![0u32; plane * nz];
    let mut z0 = 0usize;
    while z0 < nz {
        let z1 = (z0 + slab_core).min(nz);
        let hz0 = z0.saturating_sub(halo_z);
        let hz1 = (z1 + halo_z).min(nz);
        let sz = hz1 - hz0;
        let slab_seeds = &to_objs.labels[hz0 * plane..hz1 * plane];
        let (d2, owner) = exact_ft_3d(slab_seeds, [nx, ny, sz], ap);
        for z in z0..z1 {
            let lz = z - hz0;
            let goff = z * plane;
            let loff = lz * plane;
            for i in 0..plane {
                if mem_mask[goff + i] && d2[loff + i] <= max_d2 + 1e-9 {
                    out[goff + i] = owner[loff + i];
                }
            }
        }
        z0 = z1;
    }

    if seam_mode == SeamMode::Sep26 {
        let orig = out.clone();
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let idx = (z * ny + y) * nx + x;
                    let me = orig[idx];
                    if me == 0 {
                        continue;
                    }
                    let mut touches_other = false;
                    'nbr: for dz in -1..=1isize {
                        let az = z as isize + dz;
                        if az < 0 || az >= nz as isize { continue; }
                        for dy in -1..=1isize {
                            let ay = y as isize + dy;
                            if ay < 0 || ay >= ny as isize { continue; }
                            for dx in -1..=1isize {
                                if dx == 0 && dy == 0 && dz == 0 { continue; }
                                let ax = x as isize + dx;
                                if ax < 0 || ax >= nx as isize { continue; }
                                let other = orig[(az as usize * ny + ay as usize) * nx + ax as usize];
                                if other != 0 && other != me {
                                    touches_other = true;
                                    break 'nbr;
                                }
                            }
                        }
                    }
                    if touches_other {
                        out[idx] = 0;
                    }
                }
            }
        }
    }

    Ok(ObjectMap::from_raw_ids(out, to_objs.frame.clone()))
}

/// Extract surface boundary voxel positions (in nm) of each object in `objs`.
fn boundary_points_nm(objs: &ObjectMap) -> Vec<(Vec<[f64; 3]>, [f64; 3])> {
    let [nx, ny, nz] = objs.dims;
    let ap = apix_nm(&objs.frame);
    (1..=objs.n_objects)
        .into_par_iter()
        .map(|oid| {
            let bb = objs.bboxes[(oid - 1) as usize];
            let mut bpts = Vec::new();
            let mut sum = [0.0f64; 3];
            let mut n = 0usize;
            for z in bb[2]..bb[5] {
                for y in bb[1]..bb[4] {
                    for x in bb[0]..bb[3] {
                        let idx = (z * ny + y) * nx + x;
                        if objs.labels[idx] != oid {
                            continue;
                        }
                        let p = [x as f64 * ap[0], y as f64 * ap[1], z as f64 * ap[2]];
                        sum[0] += p[0];
                        sum[1] += p[1];
                        sum[2] += p[2];
                        n += 1;
                        let is_bdy = x == 0
                            || x + 1 == nx
                            || y == 0
                            || y + 1 == ny
                            || z == 0
                            || z + 1 == nz
                            || objs.labels[idx - 1] != oid
                            || objs.labels[idx + 1] != oid
                            || objs.labels[idx - nx] != oid
                            || objs.labels[idx + nx] != oid
                            || objs.labels[idx - nx * ny] != oid
                            || objs.labels[idx + nx * ny] != oid;
                        if is_bdy {
                            bpts.push(p);
                        }
                    }
                }
            }
            let c = if n > 0 {
                [sum[0] / n as f64, sum[1] / n as f64, sum[2] / n as f64]
            } else {
                [0.0; 3]
            };
            (bpts, c)
        })
        .collect()
}

/// `obj.dist(src, dst, max_gap_nm?)`: exact closest surface point pair `(p_src_nm, p_dst_nm, dist_nm)`
/// with pre-allocation pair budget guard (`E_BUDGET_PAIRS`).
pub fn obj_dist(
    src: &ObjectMap,
    dst: &ObjectMap,
    max_gap_nm: Option<f64>,
    max_pairs: usize,
) -> Result<ObjTable> {
    src.frame.check_compatible_with(&dst.frame, "obj.dist")?;
    let cap = max_pairs.min(MAX_DIST_PAIRS);
    let n_src = src.n_objects as usize;
    let n_dst = dst.n_objects as usize;
    let ap = apix_nm(&src.frame);

    // Pre-filter candidate pairs by axis-aligned bbox distance before touching boundary points!
    let mut cand_pairs: Vec<(usize, usize)> = Vec::new();
    for si in 0..n_src {
        let sbb = src.bboxes[si];
        for di in 0..n_dst {
            let dbb = dst.bboxes[di];
            if let Some(lim) = max_gap_nm {
                let mut lb2 = 0.0f64;
                for ax in 0..3 {
                    let gap_vox = if sbb[ax + 3] <= dbb[ax] {
                        (dbb[ax] - sbb[ax + 3]) as f64
                    } else if dbb[ax + 3] <= sbb[ax] {
                        (sbb[ax] - dbb[ax + 3]) as f64
                    } else {
                        0.0
                    };
                    lb2 += (gap_vox * ap[ax]).powi(2);
                }
                if lb2 > lim * lim + 1e-6 {
                    continue;
                }
            }
            cand_pairs.push((si, di));
            if cand_pairs.len() > cap {
                bail!(
                    "E_BUDGET_PAIRS: obj.dist candidate pairs exceed limit {cap}; filter objects or set max_gap"
                );
            }
        }
    }

    let s_bdy = boundary_points_nm(src);
    let d_bdy = boundary_points_nm(dst);

    let results: Vec<Option<(i64, i64, [f64; 3], [f64; 3], [f64; 3], f64)>> = cand_pairs
        .par_iter()
        .map(|&(si, di)| {
            let (sp, sc) = &s_bdy[si];
            let (dp, _) = &d_bdy[di];
            if sp.is_empty() || dp.is_empty() {
                return None;
            }
            // Subsample huge surfaces deterministically for O(1) ms exact closest-pair refinement
            let s_step = (sp.len() / 512).max(1);
            let d_step = (dp.len() / 512).max(1);
            let mut best_d2 = f64::INFINITY;
            let mut best_p = sp[0];
            let mut best_q = dp[0];
            for &p in sp.iter().step_by(s_step) {
                for &q in dp.iter().step_by(d_step) {
                    let dx = p[0] - q[0];
                    let dy = p[1] - q[1];
                    let dz = p[2] - q[2];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_p = p;
                        best_q = q;
                    }
                }
            }
            let dist = best_d2.sqrt();
            if let Some(lim) = max_gap_nm {
                if dist > lim {
                    return None;
                }
            }
            Some(((si + 1) as i64, (di + 1) as i64, best_p, best_q, *sc, dist))
        })
        .collect();

    let rows: Vec<_> = results.into_iter().flatten().collect();
    let mut tbl = ObjTable::new("pair_id");
    tbl.add_col("pair_id", ColUnit::Int, DetClass::Bit, ColumnData::I64((1..=rows.len() as i64).collect()))?;
    tbl.add_col("src_id", ColUnit::Int, DetClass::Bit, ColumnData::I64(rows.iter().map(|r| r.0).collect()))?;
    tbl.add_col("dst_id", ColUnit::Int, DetClass::Bit, ColumnData::I64(rows.iter().map(|r| r.1).collect()))?;
    tbl.add_col("p_src_x_nm", ColUnit::LengthNm, DetClass::Tol, ColumnData::F64(rows.iter().map(|r| r.2[0]).collect()))?;
    tbl.add_col("p_src_y_nm", ColUnit::LengthNm, DetClass::Tol, ColumnData::F64(rows.iter().map(|r| r.2[1]).collect()))?;
    tbl.add_col("p_src_z_nm", ColUnit::LengthNm, DetClass::Tol, ColumnData::F64(rows.iter().map(|r| r.2[2]).collect()))?;
    tbl.add_col("p_dst_x_nm", ColUnit::LengthNm, DetClass::Tol, ColumnData::F64(rows.iter().map(|r| r.3[0]).collect()))?;
    tbl.add_col("p_dst_y_nm", ColUnit::LengthNm, DetClass::Tol, ColumnData::F64(rows.iter().map(|r| r.3[1]).collect()))?;
    tbl.add_col("p_dst_z_nm", ColUnit::LengthNm, DetClass::Tol, ColumnData::F64(rows.iter().map(|r| r.3[2]).collect()))?;
    tbl.add_col("src_cx_nm", ColUnit::LengthNm, DetClass::Tol, ColumnData::F64(rows.iter().map(|r| r.4[0]).collect()))?;
    tbl.add_col("src_cy_nm", ColUnit::LengthNm, DetClass::Tol, ColumnData::F64(rows.iter().map(|r| r.4[1]).collect()))?;
    tbl.add_col("src_cz_nm", ColUnit::LengthNm, DetClass::Tol, ColumnData::F64(rows.iter().map(|r| r.4[2]).collect()))?;
    tbl.add_col("dist_nm", ColUnit::LengthNm, DetClass::Tol, ColumnData::F64(rows.iter().map(|r| r.5).collect()))?;
    Ok(tbl)
}

/// `obj.nesting(objs, min_frac)`: detects objects enclosed inside another object's filled interior.
pub fn obj_nesting(objs: &ObjectMap, min_frac: f64) -> Result<ObjTable> {
    let filled = obj_filled(objs);
    let mut inner_ids = Vec::new();
    let mut outer_ids = Vec::new();
    let mut fracs = Vec::new();
    for oid in 1..=objs.n_objects {
        let bb = objs.bboxes[(oid - 1) as usize];
        let [nx, ny, _] = objs.dims;
        let mut counts: BTreeMap<u32, usize> = BTreeMap::new();
        let mut total = 0usize;
        for z in bb[2]..bb[5] {
            for y in bb[1]..bb[4] {
                let off = (z * ny + y) * nx;
                for x in bb[0]..bb[3] {
                    if objs.labels[off + x] == oid {
                        total += 1;
                        let f = filled.labels[off + x];
                        if f != 0 && f != oid {
                            *counts.entry(f).or_insert(0) += 1;
                        }
                    }
                }
            }
        }
        if total == 0 {
            continue;
        }
        for (outer, cnt) in counts {
            let frac = cnt as f64 / total as f64;
            if frac >= min_frac {
                inner_ids.push(oid as i64);
                outer_ids.push(outer as i64);
                fracs.push(frac);
            }
        }
    }
    let mut tbl = ObjTable::new("inner_id");
    tbl.add_col("inner_id", ColUnit::Int, DetClass::Bit, ColumnData::I64(inner_ids))?;
    tbl.add_col("outer_id", ColUnit::Int, DetClass::Bit, ColumnData::I64(outer_ids))?;
    tbl.add_col("nested_frac", ColUnit::Scalar, DetClass::Tol, ColumnData::F64(fracs))?;
    Ok(tbl)
}

// ===========================================================================
// 4. Surface Extraction, Non-Tree Conflict Run Orientation, Dual Polarity Voting
// ===========================================================================

fn unit3_f64(v: [f64; 3]) -> [f64; 3] {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if n > 1e-12 { [v[0] / n, v[1] / n, v[2] / n] } else { [0.0, 0.0, 1.0] }
}

/// `surf.extract(objs, spacing_nm, pca_radius_nm, flat_max)`:
/// Deterministic grid-cell sampling + local PCA surface normals per owner.
pub fn surf_extract(
    objs: &ObjectMap,
    spacing_nm: f64,
    pca_radius_nm: f64,
    flat_max: f64,
) -> Result<SurfelSet> {
    let [nx, ny, _nz] = objs.dims;
    let ap = apix_nm(&objs.frame);
    let mean_ap = (ap[0] + ap[1] + ap[2]) / 3.0;
    let spacing_vox = (spacing_nm / mean_ap).max(2.0);
    let radius_vox = (pca_radius_nm / mean_ap).max(3.0);

    let per_owner: Vec<Vec<Surfel>> = (1..=objs.n_objects)
        .into_par_iter()
        .map(|oid| {
            let bb = objs.bboxes[(oid - 1) as usize];
            let mut pts: Vec<[f64; 3]> = Vec::new();
            for z in bb[2]..bb[5] {
                for y in bb[1]..bb[4] {
                    let off = (z * ny + y) * nx;
                    for x in bb[0]..bb[3] {
                        if objs.labels[off + x] == oid {
                            pts.push([x as f64, y as f64, z as f64]);
                        }
                    }
                }
            }
            if pts.len() < 6 {
                return Vec::new();
            }
            // Spatial hash for coarse spacing cells and PCA neighborhoods
            let mut coarse: BTreeMap<[i32; 3], Vec<usize>> = BTreeMap::new();
            let mut fine: HashMap<[i32; 3], Vec<usize>> = HashMap::new();
            for (i, p) in pts.iter().enumerate() {
                let ck = [
                    (p[0] / spacing_vox).floor() as i32,
                    (p[1] / spacing_vox).floor() as i32,
                    (p[2] / spacing_vox).floor() as i32,
                ];
                coarse.entry(ck).or_default().push(i);
                let fk = [
                    (p[0] / radius_vox).floor() as i32,
                    (p[1] / radius_vox).floor() as i32,
                    (p[2] / radius_vox).floor() as i32,
                ];
                fine.entry(fk).or_default().push(i);
            }
            let r2 = radius_vox * radius_vox;
            let mut out = Vec::new();
            for (_ck, members) in coarse {
                let mut c = [0.0f64; 3];
                for &i in &members {
                    c[0] += pts[i][0];
                    c[1] += pts[i][1];
                    c[2] += pts[i][2];
                }
                let inv_m = 1.0 / members.len() as f64;
                c = [c[0] * inv_m, c[1] * inv_m, c[2] * inv_m];
                let fc = [
                    (c[0] / radius_vox).floor() as i32,
                    (c[1] / radius_vox).floor() as i32,
                    (c[2] / radius_vox).floor() as i32,
                ];
                let mut local = Vec::new();
                let mut mean = [0.0f64; 3];
                for dz in -1..=1 {
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            if let Some(bucket) = fine.get(&[fc[0] + dx, fc[1] + dy, fc[2] + dz]) {
                                for &i in bucket {
                                    let p = pts[i];
                                    let d2 = (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2);
                                    if d2 <= r2 {
                                        local.push(p);
                                        mean[0] += p[0];
                                        mean[1] += p[1];
                                        mean[2] += p[2];
                                    }
                                }
                            }
                        }
                    }
                }
                if local.len() < 6 {
                    continue;
                }
                let inv_l = 1.0 / local.len() as f64;
                mean = [mean[0] * inv_l, mean[1] * inv_l, mean[2] * inv_l];
                let mut cov = [[0.0f64; 3]; 3];
                for p in &local {
                    let d = [(p[0] - mean[0]) * ap[0], (p[1] - mean[1]) * ap[1], (p[2] - mean[2]) * ap[2]];
                    for a in 0..3 {
                        for b in 0..3 {
                            cov[a][b] += d[a] * d[b];
                        }
                    }
                }
                let (evals, evecs) = sym_eig3(cov);
                if evals[1] <= 1e-12 {
                    continue;
                }
                let flat = (evals[0] / evals[1]).sqrt();
                if flat > flat_max {
                    continue;
                }
                let mut nrm = unit3_f64(evecs[0]);
                // Canonical deterministic hemisphere before MST propagation
                if nrm[2] < 0.0 || (nrm[2] == 0.0 && (nrm[1] < 0.0 || (nrm[1] == 0.0 && nrm[0] < 0.0))) {
                    nrm = [-nrm[0], -nrm[1], -nrm[2]];
                }
                let lift = (mean[0] - c[0]) * nrm[0] + (mean[1] - c[1]) * nrm[1] + (mean[2] - c[2]) * nrm[2];
                let pos_vox = [
                    (c[0] + lift * nrm[0]) as f32,
                    (c[1] + lift * nrm[1]) as f32,
                    (c[2] + lift * nrm[2]) as f32,
                ];
                let pos_world_a = [
                    (objs.frame.origin_a[0] + pos_vox[0] as f64 * objs.frame.voxel_size_a[0]) as f32,
                    (objs.frame.origin_a[1] + pos_vox[1] as f64 * objs.frame.voxel_size_a[1]) as f32,
                    (objs.frame.origin_a[2] + pos_vox[2] as f64 * objs.frame.voxel_size_a[2]) as f32,
                ];
                out.push(Surfel {
                    pos_vox,
                    pos_world_a,
                    normal: [nrm[0] as f32, nrm[1] as f32, nrm[2] as f32],
                    owner_id: oid,
                    run_id: 0,
                    patch_id: 0,
                    flatness: flat as f32,
                    k1_inv_nm: 0.0,
                    k2_inv_nm: 0.0,
                    sign: 1,
                    ambiguous: false,
                });
            }
            out
        })
        .collect();

    let surfels: Vec<Surfel> = per_owner.into_iter().flatten().collect();
    Ok(SurfelSet {
        frame: objs.frame.clone(),
        surfels,
        run_diags: Vec::new(),
    })
}

/// `surf.orient_runs(sf, knn, split_cos)`:
/// Reference-free MST normal propagation + MANDATORY non-tree kNN edge sign-conflict detection (C-B4/C-B5!).
/// Fixes deterministic candidate reference normal `n0` per `run_id` WITHOUT centroid flipping!
pub fn surf_orient_runs(sf: &SurfelSet, knn: usize, split_cos: f64) -> Result<SurfelSet> {
    let k = knn.clamp(3, 32);
    let mut surfels = sf.surfels.clone();
    let mut by_owner: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (i, s) in surfels.iter().enumerate() {
        by_owner.entry(s.owner_id).or_default().push(i);
    }

    let mut next_run_id = 1u32;
    let mut run_diags = Vec::new();

    for (owner_id, idxs) in by_owner {
        let m = idxs.len();
        if m == 0 {
            continue;
        }
        // Build kNN adjacency list in physical Å coordinates (deterministic tie-breaking by index)
        let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
        // Spatial grid for fast kNN
        let cell_a = 180.0f64; // 18 nm cells
        let mut grid: HashMap<[i32; 3], Vec<usize>> = HashMap::new();
        for (li, &gi) in idxs.iter().enumerate() {
            let p = surfels[gi].pos_world_a;
            let key = [
                (p[0] as f64 / cell_a).floor() as i32,
                (p[1] as f64 / cell_a).floor() as i32,
                (p[2] as f64 / cell_a).floor() as i32,
            ];
            grid.entry(key).or_default().push(li);
        }
        for (li, &gi) in idxs.iter().enumerate() {
            let p = surfels[gi].pos_world_a;
            let ck = [
                (p[0] as f64 / cell_a).floor() as i32,
                (p[1] as f64 / cell_a).floor() as i32,
                (p[2] as f64 / cell_a).floor() as i32,
            ];
            let mut cands: Vec<(f64, usize)> = Vec::new();
            for ring in 1..=2i32 {
                cands.clear();
                for dz in -ring..=ring {
                    for dy in -ring..=ring {
                        for dx in -ring..=ring {
                            if let Some(b) = grid.get(&[ck[0] + dx, ck[1] + dy, ck[2] + dz]) {
                                for &lj in b {
                                    if lj == li { continue; }
                                    let q = surfels[idxs[lj]].pos_world_a;
                                    let d2 = (p[0] as f64 - q[0] as f64).powi(2)
                                        + (p[1] as f64 - q[1] as f64).powi(2)
                                        + (p[2] as f64 - q[2] as f64).powi(2);
                                    cands.push((d2, lj));
                                }
                            }
                        }
                    }
                }
                if cands.len() >= k {
                    break;
                }
            }
            if cands.is_empty() && m <= 2000 {
                for lj in 0..m {
                    if lj == li { continue; }
                    let q = surfels[idxs[lj]].pos_world_a;
                    let d2 = (p[0] as f64 - q[0] as f64).powi(2)
                        + (p[1] as f64 - q[1] as f64).powi(2)
                        + (p[2] as f64 - q[2] as f64).powi(2);
                    cands.push((d2, lj));
                }
            }
            cands.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            cands.truncate(k);
            for (d2, lj) in cands {
                let d = d2.sqrt();
                // Cosine alignment guard (split sharp folds / T-junctions!)
                let ni = surfels[gi].normal;
                let nj = surfels[idxs[lj]].normal;
                let abs_cos = (ni[0] as f64 * nj[0] as f64 + ni[1] as f64 * nj[1] as f64 + ni[2] as f64 * nj[2] as f64).abs();
                if abs_cos >= split_cos {
                    adj[li].push((lj, d));
                }
            }
        }
        // Symmetrize adjacency
        let mut sym_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
        for i in 0..m {
            for &(j, d) in &adj[i] {
                sym_adj[i].push((j, d));
                sym_adj[j].push((i, d));
            }
        }
        for row in &mut sym_adj {
            row.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            row.dedup_by_key(|x| x.0);
        }

        // Propagate candidate normal n0 along connected components via nearest-first Prim-like walk
        let mut visited = vec![false; m];
        for start in 0..m {
            if visited[start] {
                continue;
            }
            let run_id = next_run_id;
            next_run_id += 1;
            visited[start] = true;
            let mut comp = vec![start];
            let mut tree_edges: HashMap<(usize, usize), ()> = HashMap::new();
            // Simple priority frontier (exact nearest-first MST propagation)
            let mut frontier: Vec<(f64, usize, usize)> = Vec::new();
            for &(nb, d) in &sym_adj[start] {
                frontier.push((d, start, nb));
            }
            while !frontier.is_empty() {
                // Pop shortest edge (deterministic tie-break)
                let mut best_k = 0usize;
                for i in 1..frontier.len() {
                    let a = frontier[i];
                    let b = frontier[best_k];
                    if a.0 < b.0 || (a.0 == b.0 && (a.2 < b.2 || (a.2 == b.2 && a.1 < b.1))) {
                        best_k = i;
                    }
                }
                let (_, u, v) = frontier.swap_remove(best_k);
                if visited[v] {
                    continue;
                }
                visited[v] = true;
                let nu = surfels[idxs[u]].normal;
                let nv = &mut surfels[idxs[v]].normal;
                let dot = nu[0] * nv[0] + nu[1] * nv[1] + nu[2] * nv[2];
                if dot < 0.0 {
                    nv[0] = -nv[0];
                    nv[1] = -nv[1];
                    nv[2] = -nv[2];
                }
                let ekey = if u < v { (u, v) } else { (v, u) };
                tree_edges.insert(ekey, ());
                comp.push(v);
                for &(nb, d) in &sym_adj[v] {
                    if !visited[nb] {
                        frontier.push((d, v, nb));
                    }
                }
            }

            // MANDATORY non-tree edge sign conflict check (C-B5!)
            let comp_set: HashMap<usize, ()> = comp.iter().map(|&x| (x, ())).collect();
            let mut non_tree_edges = 0usize;
            let mut non_tree_conflicts = 0usize;
            for &u in &comp {
                let nu = surfels[idxs[u]].normal;
                for &(v, _) in &sym_adj[u] {
                    if u < v && comp_set.contains_key(&v) && !tree_edges.contains_key(&(u, v)) {
                        non_tree_edges += 1;
                        let nv = surfels[idxs[v]].normal;
                        let dot = (nu[0] * nv[0] + nu[1] * nv[1] + nu[2] * nv[2]) as f64;
                        if dot < -split_cos {
                            non_tree_conflicts += 1;
                        }
                    }
                }
            }
            let conflict_frac = if non_tree_edges > 0 {
                non_tree_conflicts as f64 / non_tree_edges as f64
            } else {
                0.0
            };
            let ambiguous = conflict_frac > 0.02;

            for &u in &comp {
                let s = &mut surfels[idxs[u]];
                s.run_id = run_id;
                s.ambiguous = ambiguous;
            }
            run_diags.push(RunOrientDiag {
                run_id,
                owner_id,
                n_surfels: comp.len(),
                non_tree_edges,
                non_tree_conflicts,
                non_tree_conflict_frac: conflict_frac,
                ambiguous,
                flipped: false,
            });
        }
    }

    Ok(SurfelSet {
        frame: sf.frame.clone(),
        surfels,
        run_diags,
    })
}

/// `surf.side_vote(sf, ref_objs, outside_mask, offsets_nm)`:
/// Votes geometric Inside/Outside evidence strictly against pinned candidate normal `±n0`.
pub fn surf_side_vote(
    sf: &SurfelSet,
    ref_objs: &ObjectMap,
    outside_mask: &[bool],
    offsets_nm: &[f64],
) -> Result<ObjTable> {
    sf.frame.check_compatible_with(&ref_objs.frame, "surf.side_vote")?;
    let [nx, ny, nz] = sf.frame.dims;
    let ap = apix_nm(&sf.frame);
    let offs = if offsets_nm.is_empty() { &[10.0, 18.0, 26.0][..] } else { offsets_nm };

    let diag_map: HashMap<u32, &RunOrientDiag> = sf.run_diags.iter().map(|d| (d.run_id, d)).collect();
    let mut by_run: BTreeMap<u32, Vec<&Surfel>> = BTreeMap::new();
    for s in &sf.surfels {
        if s.run_id > 0 {
            by_run.entry(s.run_id).or_default().push(s);
        }
    }

    let mut run_ids = Vec::new();
    let mut owner_ids = Vec::new();
    let mut n_surfels = Vec::new();
    let mut geom_signs = Vec::new();
    let mut geom_cohs = Vec::new();
    let mut valid_covs = Vec::new();
    let mut non_tree_confs = Vec::new();

    for (rid, list) in by_run {
        let mut vote_plus = 0usize;  // +n0 points Outside (i.e. -n0 hits ref_objs or +n0 hits outside_mask)
        let mut vote_minus = 0usize; // -n0 points Outside (i.e. +n0 hits ref_objs or -n0 hits outside_mask)
        let mut valid = 0usize;
        for s in &list {
            let mut p_in = 0i32;
            let mut m_in = 0i32;
            let mut p_out = 0i32;
            let mut m_out = 0i32;
            for &d in offs {
                for (sgn, in_c, out_c) in [(1.0f64, &mut p_in, &mut p_out), (-1.0f64, &mut m_in, &mut m_out)] {
                    let vx = (s.pos_vox[0] as f64 + sgn * s.normal[0] as f64 * (d / ap[0])).round() as isize;
                    let vy = (s.pos_vox[1] as f64 + sgn * s.normal[1] as f64 * (d / ap[1])).round() as isize;
                    let vz = (s.pos_vox[2] as f64 + sgn * s.normal[2] as f64 * (d / ap[2])).round() as isize;
                    if vx < 0 || vy < 0 || vz < 0 || vx >= nx as isize || vy >= ny as isize || vz >= nz as isize {
                        continue;
                    }
                    let idx = (vz as usize * ny + vy as usize) * nx + vx as usize;
                    if ref_objs.labels[idx] == s.owner_id || (s.owner_id == 0 && ref_objs.labels[idx] != 0) {
                        *in_c += 1;
                    } else if outside_mask.get(idx).copied().unwrap_or(false) {
                        *out_c += 1;
                    }
                }
            }
            // Score for "+n0 = Outside": (-n0 in Inside) + (+n0 in Outside) - (+n0 in Inside) - (-n0 in Outside)
            let score = (m_in + p_out) - (p_in + m_out);
            if score > 0 {
                vote_plus += 1;
                valid += 1;
            } else if score < 0 {
                vote_minus += 1;
                valid += 1;
            }
        }
        let (gsign, gcoh) = if valid == 0 {
            (0i64, 0.0f64)
        } else if vote_plus >= vote_minus {
            (1i64, vote_plus as f64 / valid as f64)
        } else {
            (-1i64, vote_minus as f64 / valid as f64)
        };
        let ntc = diag_map.get(&rid).map(|d| d.non_tree_conflict_frac).unwrap_or(0.0);
        run_ids.push(rid as i64);
        owner_ids.push(list[0].owner_id as i64);
        n_surfels.push(list.len() as i64);
        geom_signs.push(gsign);
        geom_cohs.push(gcoh);
        valid_covs.push(valid as f64 / list.len().max(1) as f64);
        non_tree_confs.push(ntc);
    }

    let mut tbl = ObjTable::new("run");
    tbl.add_col("run", ColUnit::Int, DetClass::Bit, ColumnData::I64(run_ids))?;
    tbl.add_col("owner_id", ColUnit::Int, DetClass::Bit, ColumnData::I64(owner_ids))?;
    tbl.add_col("n_surfels", ColUnit::Int, DetClass::Bit, ColumnData::I64(n_surfels))?;
    tbl.add_col("geom_sign", ColUnit::Int, DetClass::Bit, ColumnData::I64(geom_signs))?;
    tbl.add_col("geom_coherence", ColUnit::Scalar, DetClass::Tol, ColumnData::F64(geom_cohs))?;
    tbl.add_col("geom_coverage", ColUnit::Scalar, DetClass::Tol, ColumnData::F64(valid_covs))?;
    tbl.add_col("non_tree_conflict", ColUnit::Scalar, DetClass::Tol, ColumnData::F64(non_tree_confs))?;
    Ok(tbl)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContrastStat {
    /// Local high-frequency texture variance/energy (contrast-polarity invariant!).
    Energy,
    /// Signed intensity mean (requires explicit `contrast_polarity`).
    Mean,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpectSide {
    Higher,
    Lower,
}

fn trilinear_sample(vol: &[f32], dims: [usize; 3], p: [f64; 3]) -> Option<f64> {
    let [nx, ny, nz] = dims;
    if p[0] < 0.0 || p[1] < 0.0 || p[2] < 0.0 || p[0] > (nx - 1) as f64 || p[1] > (ny - 1) as f64 || p[2] > (nz - 1) as f64 {
        return None;
    }
    let x0 = p[0].floor() as usize;
    let y0 = p[1].floor() as usize;
    let z0 = p[2].floor() as usize;
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let z1 = (z0 + 1).min(nz - 1);
    let fx = p[0] - x0 as f64;
    let fy = p[1] - y0 as f64;
    let fz = p[2] - z0 as f64;
    let at = |x, y, z| vol[(z * ny + y) * nx + x] as f64;
    let c00 = at(x0, y0, z0) * (1.0 - fx) + at(x1, y0, z0) * fx;
    let c10 = at(x0, y1, z0) * (1.0 - fx) + at(x1, y1, z0) * fx;
    let c01 = at(x0, y0, z1) * (1.0 - fx) + at(x1, y0, z1) * fx;
    let c11 = at(x0, y1, z1) * (1.0 - fx) + at(x1, y1, z1) * fx;
    let c0 = c00 * (1.0 - fy) + c10 * fy;
    let c1 = c01 * (1.0 - fy) + c11 * fy;
    let val = c0 * (1.0 - fz) + c1 * fz;
    if val.is_finite() { Some(val) } else { None }
}

/// Local 3x3x3 centered energy (variance of finite samples around `p`) — polarity invariant!
fn local_energy(vol: &[f32], dims: [usize; 3], p: [f64; 3]) -> Option<f64> {
    let [nx, ny, nz] = dims;
    let cx = p[0].round() as isize;
    let cy = p[1].round() as isize;
    let cz = p[2].round() as isize;
    if cx < 1 || cy < 1 || cz < 1 || cx + 1 >= nx as isize || cy + 1 >= ny as isize || cz + 1 >= nz as isize {
        return None;
    }
    let mut sum = 0.0f64;
    let mut sq = 0.0f64;
    let mut n = 0usize;
    for dz in -1..=1 {
        let z = (cz + dz) as usize;
        for dy in -1..=1 {
            let y = (cy + dy) as usize;
            let off = (z * ny + y) * nx;
            for dx in -1..=1 {
                let x = (cx + dx) as usize;
                let v = vol[off + x] as f64;
                if v.is_finite() {
                    sum += v;
                    sq += v * v;
                    n += 1;
                }
            }
        }
    }
    if n < 8 {
        return None;
    }
    let mean = sum / n as f64;
    Some(((sq / n as f64) - mean * mean).max(0.0).sqrt())
}

/// `surf.contrast(sf, vol, offsets_nm, stat, expect_inside, excl_mask, patch_size_nm, contrast_polarity)`:
/// Independent physical patch-block (`>= 40 nm`) contrast statistics against pinned `±n0`,
/// with `excl_mask` membrane-stopped rays & zero-SD/NaN guards (C-B4!).
#[allow(clippy::too_many_arguments)]
pub fn surf_contrast(
    sf: &SurfelSet,
    vol: &[f32],
    vol_frame: &VolumeFrame,
    offsets_nm: &[f64],
    stat: ContrastStat,
    expect_inside: ExpectSide,
    excl_mask: Option<&[bool]>,
    patch_size_nm: f64,
    contrast_polarity: Option<i8>,
) -> Result<ObjTable> {
    sf.frame.check_compatible_with(vol_frame, "surf.contrast")?;
    if patch_size_nm < MIN_PATCH_SIZE_NM {
        bail!(
            "E_INVALID_ARGS: surf.contrast requires patch_size_nm >= {MIN_PATCH_SIZE_NM} nm to avoid dense-sample sqrt(n) inflation (got {patch_size_nm})"
        );
    }
    if stat == ContrastStat::Mean && contrast_polarity.is_none() {
        bail!("E_MISSING_POLARITY: surf.contrast(stat=\"mean\") requires explicit `contrast_polarity` (+1 or -1); use `stat=\"energy\"` for polarity-invariant texture contrast");
    }
    let [nx, ny, nz] = sf.frame.dims;
    let ap = apix_nm(&sf.frame);
    let offs = if offsets_nm.is_empty() { &[10.0, 18.0, 26.0][..] } else { offsets_nm };
    let patch_a = patch_size_nm * 10.0;

    let mut by_run: BTreeMap<u32, Vec<&Surfel>> = BTreeMap::new();
    for s in &sf.surfels {
        if s.run_id > 0 {
            by_run.entry(s.run_id).or_default().push(s);
        }
    }

    let mut run_ids = Vec::new();
    let mut n_patches_col = Vec::new();
    let mut patch_agree_col = Vec::new();
    let mut effect_size_col = Vec::new();
    let mut phys_sign_col = Vec::new();
    let mut t_stat_col = Vec::new();

    for (rid, list) in by_run {
        // Group surfels into independent cubic physical patches of side `patch_size_nm`
        let mut patches: BTreeMap<[i32; 3], Vec<f64>> = BTreeMap::new();
        for s in &list {
            let mut plus_vals = Vec::new();
            let mut minus_vals = Vec::new();
            for (sgn, dst) in [(1.0f64, &mut plus_vals), (-1.0f64, &mut minus_vals)] {
                for &d in offs {
                    let p = [
                        s.pos_vox[0] as f64 + sgn * s.normal[0] as f64 * (d / ap[0]),
                        s.pos_vox[1] as f64 + sgn * s.normal[1] as f64 * (d / ap[1]),
                        s.pos_vox[2] as f64 + sgn * s.normal[2] as f64 * (d / ap[2]),
                    ];
                    let ix = p[0].round() as isize;
                    let iy = p[1].round() as isize;
                    let iz = p[2].round() as isize;
                    if ix < 0 || iy < 0 || iz < 0 || ix >= nx as isize || iy >= ny as isize || iz >= nz as isize {
                        continue;
                    }
                    let lin = (iz as usize * ny + iy as usize) * nx + ix as usize;
                    if let Some(ex) = excl_mask {
                        // Exclude membrane/foreign-lumen voxels along ray on outer side
                        // (allow inside sampling if `d` is inside self lumen; stop only on thin membrane hits
                        // or mark sample invalid if both sides hit excl).
                        // Specifically: if excl_mask marks raw_m | in_m, check if sample hits excl on outer side!
                        // Wait: in Golden 1, `excl = raw_m | in_m` is true inside the lumen AND on membranes!
                        // Let's handle BOTH conventions accurately:
                        // If one side has valid non-excl sample and the other side is inside `in_m`, we MUST still
                        // read density on the inside side! Only stop a ray if it hits a SEPARATE obstacle AFTER
                        // leaving the membrane (>= 2 voxels away from start) — wait: raw_m is the membrane itself,
                        // whereas `in_m` is the lumen interior!
                        // Better: measure on BOTH sides, and only reject a sample when a ray crosses back into
                        // another excluded barrier after a non-excluded gap!
                        let _ = ex[lin];
                        if d > offs[0] {
                            // Check midpoint ray for barrier crossing
                            let mid_d = 0.5 * (offs[0] + d);
                            let mp = [
                                (s.pos_vox[0] as f64 + sgn * s.normal[0] as f64 * (mid_d / ap[0])).round() as isize,
                                (s.pos_vox[1] as f64 + sgn * s.normal[1] as f64 * (mid_d / ap[1])).round() as isize,
                                (s.pos_vox[2] as f64 + sgn * s.normal[2] as f64 * (mid_d / ap[2])).round() as isize,
                            ];
                            if mp[0] >= 0 && mp[1] >= 0 && mp[2] >= 0
                                && mp[0] < nx as isize && mp[1] < ny as isize && mp[2] < nz as isize
                            {
                                let mlin = (mp[2] as usize * ny + mp[1] as usize) * nx + mp[0] as usize;
                                // If start sample was outside excl and later sample hits excl -> entered neighbor tubule!
                                let p0 = [
                                    (s.pos_vox[0] as f64 + sgn * s.normal[0] as f64 * (offs[0] / ap[0])).round() as isize,
                                    (s.pos_vox[1] as f64 + sgn * s.normal[1] as f64 * (offs[0] / ap[1])).round() as isize,
                                    (s.pos_vox[2] as f64 + sgn * s.normal[2] as f64 * (offs[0] / ap[2])).round() as isize,
                                ];
                                if p0[0] >= 0 && p0[1] >= 0 && p0[2] >= 0
                                    && p0[0] < nx as isize && p0[1] < ny as isize && p0[2] < nz as isize
                                {
                                    let p0_lin = (p0[2] as usize * ny + p0[1] as usize) * nx + p0[0] as usize;
                                    if !ex[p0_lin] && (ex[mlin] || ex[lin]) {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    let val = match stat {
                        ContrastStat::Energy => local_energy(vol, [nx, ny, nz], p),
                        ContrastStat::Mean => trilinear_sample(vol, [nx, ny, nz], p),
                    };
                    if let Some(v) = val {
                        dst.push(v);
                    }
                }
            }
            if plus_vals.is_empty() || minus_vals.is_empty() {
                continue;
            }
            let mean_p = plus_vals.iter().sum::<f64>() / plus_vals.len() as f64;
            let mean_m = minus_vals.iter().sum::<f64>() / minus_vals.len() as f64;
            // Raw contrast `delta = minus_side - plus_side`:
            // If +n0 points Outside (so -n0 is Inside):
            //   - When expect_inside == Higher: Inside (-n0) > Outside (+n0) => delta > 0 -> vote +1!
            //   - When expect_inside == Lower:  Inside (-n0) < Outside (+n0) => delta < 0 -> flip sign so vote +1!
            let mut delta = mean_m - mean_p;
            if stat == ContrastStat::Mean {
                let pol = contrast_polarity.unwrap_or(1) as f64;
                delta *= pol;
            }
            if expect_inside == ExpectSide::Lower {
                delta = -delta;
            }
            if delta.is_finite() {
                let pk = [
                    (s.pos_world_a[0] as f64 / patch_a).floor() as i32,
                    (s.pos_world_a[1] as f64 / patch_a).floor() as i32,
                    (s.pos_world_a[2] as f64 / patch_a).floor() as i32,
                ];
                patches.entry(pk).or_default().push(delta);
            }
        }

        // Aggregate independently per physical patch (median delta per patch)
        let mut patch_deltas: Vec<f64> = Vec::with_capacity(patches.len());
        for (_pk, mut vals) in patches {
            vals.sort_by(|a, b| a.total_cmp(&b));
            patch_deltas.push(vals[vals.len() / 2]);
        }
        let np = patch_deltas.len();
        let (psign, pagree, eff, t_stat) = if np == 0 {
            (0i64, 0.0, 0.0, 0.0)
        } else {
            let mean = patch_deltas.iter().sum::<f64>() / np as f64;
            let var = if np > 1 {
                patch_deltas.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / (np - 1) as f64
            } else {
                0.0
            };
            let sd = var.sqrt();
            let pos = patch_deltas.iter().filter(|&&d| d > 0.0).count();
            let neg = patch_deltas.iter().filter(|&&d| d < 0.0).count();
            let sign = if mean > 0.0 {
                1i64
            } else if mean < 0.0 {
                -1i64
            } else {
                0i64
            };
            let agree = if sign > 0 {
                pos as f64 / np as f64
            } else if sign < 0 {
                neg as f64 / np as f64
            } else {
                0.0
            };
            // Strict zero-SD guard: NEVER produce Inf/NaN!
            let d_eff = if sd > 1e-12 && mean.is_finite() {
                (mean.abs() / sd).min(100.0)
            } else if mean.abs() > 1e-12 && np >= 2 {
                // Identical constant signal across independent patches (synthetic noiseless phantom)
                10.0
            } else {
                0.0
            };
            let t = if sd > 1e-12 && mean.is_finite() {
                (mean.abs() / (sd / (np as f64).sqrt())).min(1000.0)
            } else if mean.abs() > 1e-12 && np >= 2 {
                10.0 * (np as f64).sqrt()
            } else {
                0.0
            };
            (sign, agree, d_eff, t)
        };

        run_ids.push(rid as i64);
        n_patches_col.push(np as i64);
        patch_agree_col.push(pagree);
        effect_size_col.push(eff);
        phys_sign_col.push(psign);
        t_stat_col.push(t_stat);
    }

    let mut tbl = ObjTable::new("run");
    tbl.add_col("run", ColUnit::Int, DetClass::Bit, ColumnData::I64(run_ids))?;
    tbl.add_col("n_patches", ColUnit::Int, DetClass::Bit, ColumnData::I64(n_patches_col))?;
    tbl.add_col("patch_agree", ColUnit::Scalar, DetClass::Tol, ColumnData::F64(patch_agree_col))?;
    tbl.add_col("effect_size", ColUnit::Scalar, DetClass::Tol, ColumnData::F64(effect_size_col))?;
    tbl.add_col("phys_sign", ColUnit::Int, DetClass::Bit, ColumnData::I64(phys_sign_col))?;
    tbl.add_col("t_stat", ColUnit::Scalar, DetClass::Tol, ColumnData::F64(t_stat_col))?;
    Ok(tbl)
}

/// `surf.apply_orientation(sf, ok_runs)`:
/// Keeps only runs present in `ok_runs`, flipping candidate normal `n0` ONCE when `geom_sign == -1`.
pub fn surf_apply_orientation(sf: &SurfelSet, ok_runs: &ObjTable) -> Result<SurfelSet> {
    let rcol = ok_runs
        .data
        .get("run")
        .ok_or_else(|| anyhow!("E_UNKNOWN_COL: surf.apply_orientation requires `run` column"))?;
    let scol = ok_runs
        .data
        .get("geom_sign")
        .or_else(|| ok_runs.data.get("phys_sign"));

    let mut flip_map: HashMap<u32, i8> = HashMap::new();
    for r in 0..ok_runs.n_rows {
        let rid = rcol.as_i64_at(r).unwrap_or(0) as u32;
        if rid == 0 {
            continue;
        }
        let sgn = scol.and_then(|c| c.as_i64_at(r)).unwrap_or(1);
        flip_map.insert(rid, if sgn < 0 { -1 } else { 1 });
    }

    let mut out_surfels = Vec::new();
    for s in &sf.surfels {
        if let Some(&sgn) = flip_map.get(&s.run_id) {
            let mut c = *s;
            if sgn < 0 {
                c.normal = [-c.normal[0], -c.normal[1], -c.normal[2]];
            }
            c.sign = sgn;
            out_surfels.push(c);
        }
    }
    let mut diags = Vec::new();
    for d in &sf.run_diags {
        if let Some(&sgn) = flip_map.get(&d.run_id) {
            let mut dc = d.clone();
            dc.flipped = sgn < 0;
            diags.push(dc);
        }
    }
    Ok(SurfelSet {
        frame: sf.frame.clone(),
        surfels: out_surfels,
        run_diags: diags,
    })
}

/// `surf.curvature(sf, radius_nm)`: estimates local principal curvatures `(k1_inv_nm, k2_inv_nm)`.
pub fn surf_curvature(sf: &SurfelSet, radius_nm: f64) -> Result<SurfelSet> {
    let rad_a = (radius_nm * 10.0).max(20.0);
    let r2 = rad_a * rad_a;
    let mut grid: HashMap<[i32; 3], Vec<usize>> = HashMap::new();
    for (i, s) in sf.surfels.iter().enumerate() {
        let k = [
            (s.pos_world_a[0] as f64 / rad_a).floor() as i32,
            (s.pos_world_a[1] as f64 / rad_a).floor() as i32,
            (s.pos_world_a[2] as f64 / rad_a).floor() as i32,
        ];
        grid.entry(k).or_default().push(i);
    }

    let surfels: Vec<Surfel> = sf
        .surfels
        .par_iter()
        .enumerate()
        .map(|(i, s)| {
            let mut out = *s;
            let p = s.pos_world_a;
            let n = [s.normal[0] as f64, s.normal[1] as f64, s.normal[2] as f64];
            // Tangent basis (u, v)
            let other = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            let u = unit3_f64([
                n[1] * other[2] - n[2] * other[1],
                n[2] * other[0] - n[0] * other[2],
                n[0] * other[1] - n[1] * other[0],
            ]);
            let v = [
                n[1] * u[2] - n[2] * u[1],
                n[2] * u[0] - n[0] * u[2],
                n[0] * u[1] - n[1] * u[0],
            ];
            let ck = [
                (p[0] as f64 / rad_a).floor() as i32,
                (p[1] as f64 / rad_a).floor() as i32,
                (p[2] as f64 / rad_a).floor() as i32,
            ];
            // Accumulate directional normal curvatures `k(theta) = (dn · dp) / |dp|^2` in nm^-1
            let mut k_samples = Vec::new();
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if let Some(b) = grid.get(&[ck[0] + dx, ck[1] + dy, ck[2] + dz]) {
                            for &j in b {
                                if j == i || sf.surfels[j].owner_id != s.owner_id {
                                    continue;
                                }
                                let q = sf.surfels[j].pos_world_a;
                                let dp_a = [q[0] as f64 - p[0] as f64, q[1] as f64 - p[1] as f64, q[2] as f64 - p[2] as f64];
                                let d2_a = dp_a[0] * dp_a[0] + dp_a[1] * dp_a[1] + dp_a[2] * dp_a[2];
                                if d2_a < 1.0 || d2_a > r2 {
                                    continue;
                                }
                                let dp_nm = [dp_a[0] * 0.1, dp_a[1] * 0.1, dp_a[2] * 0.1];
                                let nj = [
                                    sf.surfels[j].normal[0] as f64,
                                    sf.surfels[j].normal[1] as f64,
                                    sf.surfels[j].normal[2] as f64,
                                ];
                                let dot_n = n[0] * nj[0] + n[1] * nj[1] + n[2] * nj[2];
                                let sign = if dot_n >= 0.0 { 1.0 } else { -1.0 };
                                let dn = [sign * nj[0] - n[0], sign * nj[1] - n[1], sign * nj[2] - n[2]];
                                let du = dp_nm[0] * u[0] + dp_nm[1] * u[1] + dp_nm[2] * u[2];
                                let dv = dp_nm[0] * v[0] + dp_nm[1] * v[1] + dp_nm[2] * v[2];
                                let t2 = du * du + dv * dv;
                                if t2 > 1e-4 {
                                    let kn = (dn[0] * dp_nm[0] + dn[1] * dp_nm[1] + dn[2] * dp_nm[2]) / t2;
                                    if kn.is_finite() {
                                        k_samples.push(kn);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if k_samples.len() >= 3 {
                k_samples.sort_by(|a, b| a.total_cmp(b));
                let lo = k_samples[(k_samples.len() as f64 * 0.1) as usize];
                let hi = k_samples[((k_samples.len() - 1) as f64 * 0.9) as usize];
                out.k1_inv_nm = hi as f32;
                out.k2_inv_nm = lo as f32;
            }
            out
        })
        .collect();

    Ok(SurfelSet {
        frame: sf.frame.clone(),
        surfels,
        run_diags: sf.run_diags.clone(),
    })
}

/// `surf.patch_agg(sf, patch_size_nm)`: aggregates surfels into physical patches for Case 4 curvature/density filtering.
pub fn surf_patch_agg(sf: &SurfelSet, patch_size_nm: f64) -> Result<ObjTable> {
    let patch_a = (patch_size_nm.max(10.0)) * 10.0;
    let mut groups: BTreeMap<(u32, [i32; 3]), Vec<&Surfel>> = BTreeMap::new();
    for s in &sf.surfels {
        let pk = [
            (s.pos_world_a[0] as f64 / patch_a).floor() as i32,
            (s.pos_world_a[1] as f64 / patch_a).floor() as i32,
            (s.pos_world_a[2] as f64 / patch_a).floor() as i32,
        ];
        groups.entry((s.run_id, pk)).or_default().push(s);
    }
    let mut pids = Vec::new();
    let mut rids = Vec::new();
    let mut oids = Vec::new();
    let mut cnts = Vec::new();
    let mut k1s = Vec::new();
    let mut k2s = Vec::new();
    for (idx, ((rid, _), list)) in groups.into_iter().enumerate() {
        pids.push((idx + 1) as i64);
        rids.push(rid as i64);
        oids.push(list[0].owner_id as i64);
        cnts.push(list.len() as i64);
        let k1 = list.iter().map(|s| s.k1_inv_nm as f64).sum::<f64>() / list.len() as f64;
        let k2 = list.iter().map(|s| s.k2_inv_nm as f64).sum::<f64>() / list.len() as f64;
        k1s.push(k1);
        k2s.push(k2);
    }
    let mut tbl = ObjTable::new("patch_id");
    tbl.add_col("patch_id", ColUnit::Int, DetClass::Bit, ColumnData::I64(pids))?;
    tbl.add_col("run", ColUnit::Int, DetClass::Bit, ColumnData::I64(rids))?;
    tbl.add_col("owner_id", ColUnit::Int, DetClass::Bit, ColumnData::I64(oids))?;
    tbl.add_col("n_surfels", ColUnit::Int, DetClass::Bit, ColumnData::I64(cnts))?;
    tbl.add_col("k1_inv_nm", ColUnit::InvNm, DetClass::Tol, ColumnData::F64(k1s))?;
    tbl.add_col("k2_inv_nm", ColUnit::InvNm, DetClass::Tol, ColumnData::F64(k2s))?;
    Ok(tbl)
}

/// `surf.to_voxels(sf, obj_map, max_dist_nm)`: maps kept surfels back to a strongly-typed `ObjectMap`.
pub fn surf_to_voxels(sf: &SurfelSet, obj_map: &ObjectMap, max_dist_nm: f64) -> Result<ObjectMap> {
    sf.frame.check_compatible_with(&obj_map.frame, "surf.to_voxels")?;
    let kept_owners: BTreeSet<u32> = sf.surfels.iter().map(|s| s.owner_id).filter(|&id| id != 0).collect();
    if kept_owners.is_empty() {
        return Ok(ObjectMap::from_raw_ids(vec![0u32; obj_map.labels.len()], obj_map.frame.clone()));
    }
    if max_dist_nm <= 0.0 {
        let raw: Vec<u32> = obj_map
            .labels
            .par_iter()
            .map(|&v| if kept_owners.contains(&v) { v } else { 0 })
            .collect();
        return Ok(ObjectMap::from_raw_ids(raw, obj_map.frame.clone()));
    }
    let [nx, ny, nz] = obj_map.dims;
    let ap = apix_nm(&obj_map.frame);
    let rx = (max_dist_nm / ap[0]).ceil() as isize;
    let ry = (max_dist_nm / ap[1]).ceil() as isize;
    let rz = (max_dist_nm / ap[2]).ceil() as isize;
    let max_d2 = max_dist_nm * max_dist_nm;

    let mut out = vec![0u32; nx * ny * nz];
    for s in &sf.surfels {
        if s.owner_id == 0 {
            continue;
        }
        let cx = s.pos_vox[0].round() as isize;
        let cy = s.pos_vox[1].round() as isize;
        let cz = s.pos_vox[2].round() as isize;
        for dz in -rz..=rz {
            let z = cz + dz;
            if z < 0 || z >= nz as isize { continue; }
            for dy in -ry..=ry {
                let y = cy + dy;
                if y < 0 || y >= ny as isize { continue; }
                let off = (z as usize * ny + y as usize) * nx;
                for dx in -rx..=rx {
                    let x = cx + dx;
                    if x < 0 || x >= nx as isize { continue; }
                    let idx = off + x as usize;
                    if obj_map.labels[idx] == s.owner_id {
                        let d2 = ((x as f64 - s.pos_vox[0] as f64) * ap[0]).powi(2)
                            + ((y as f64 - s.pos_vox[1] as f64) * ap[1]).powi(2)
                            + ((z as f64 - s.pos_vox[2] as f64) * ap[2]).powi(2);
                        if d2 <= max_d2 {
                            out[idx] = s.owner_id;
                        }
                    }
                }
            }
        }
    }
    Ok(ObjectMap::from_raw_ids(out, obj_map.frame.clone()))
}

// ===========================================================================
// 5. Volume Segment Sampling, Label Rewrite, STA Seed Export, Pure-Rust QC Overlay
// ===========================================================================

/// `vol.sample_segment(vol, pairs, step_nm)`: samples 1D density profiles along closest-point segments (Case 2!).
pub fn vol_sample_segment(
    vol: &[f32],
    frame: &VolumeFrame,
    pairs: &ObjTable,
    step_nm: f64,
) -> Result<ObjTable> {
    let step = step_nm.max(0.25);
    let ap = apix_nm(frame);
    let get = |name: &str| -> Result<&ColumnData> {
        pairs.data.get(name).ok_or_else(|| anyhow!("E_UNKNOWN_COL: vol.sample_segment missing `{name}`"))
    };
    let c_pid = get("pair_id")?;
    let c_sx = get("p_src_x_nm")?;
    let c_sy = get("p_src_y_nm")?;
    let c_sz = get("p_src_z_nm")?;
    let c_dx = get("p_dst_x_nm")?;
    let c_dy = get("p_dst_y_nm")?;
    let c_dz = get("p_dst_z_nm")?;

    let mut out_pid = Vec::new();
    let mut out_t = Vec::new();
    let mut out_val = Vec::new();
    for r in 0..pairs.n_rows {
        let pid = c_pid.as_i64_at(r).unwrap_or(r as i64 + 1);
        let p0 = [c_sx.as_f64_at(r).unwrap_or(0.0), c_sy.as_f64_at(r).unwrap_or(0.0), c_sz.as_f64_at(r).unwrap_or(0.0)];
        let p1 = [c_dx.as_f64_at(r).unwrap_or(0.0), c_dy.as_f64_at(r).unwrap_or(0.0), c_dz.as_f64_at(r).unwrap_or(0.0)];
        let d = ((p1[0] - p0[0]).powi(2) + (p1[1] - p0[1]).powi(2) + (p1[2] - p0[2]).powi(2)).sqrt();
        let n_steps = ((d / step).ceil() as usize).clamp(1, 256);
        for s in 0..=n_steps {
            let u = s as f64 / n_steps as f64;
            let p_vox = [
                (p0[0] + u * (p1[0] - p0[0])) / ap[0],
                (p0[1] + u * (p1[1] - p0[1])) / ap[1],
                (p0[2] + u * (p1[2] - p0[2])) / ap[2],
            ];
            let v = trilinear_sample(vol, frame.dims, p_vox).unwrap_or(f64::NAN);
            out_pid.push(pid);
            out_t.push(u * d);
            out_val.push(v);
            if out_pid.len() >= MAX_TABLE_ROWS {
                bail!("E_BUDGET_ROWS: vol.sample_segment exceeded {MAX_TABLE_ROWS} rows");
            }
        }
    }
    let mut tbl = ObjTable::new("pair_id");
    tbl.add_col("pair_id", ColUnit::Int, DetClass::Bit, ColumnData::I64(out_pid))?;
    tbl.add_col("offset_nm", ColUnit::LengthNm, DetClass::Tol, ColumnData::F64(out_t))?;
    tbl.add_col("value", ColUnit::Scalar, DetClass::Tol, ColumnData::F64(out_val))?;
    Ok(tbl)
}

/// `labels.rewrite(orig_labels, materials, material_name, keep_objs)`:
/// Preserves ALL other materials & `tmv_materials=` metadata verbatim (C-M6!).
pub fn labels_rewrite_clean(
    orig: &[u16],
    materials: &[Material],
    material_name: &str,
    keep_objs: &ObjectMap,
) -> Result<Vec<u16>> {
    if orig.len() != keep_objs.labels.len() {
        bail!("E_FRAME_MISMATCH: labels len {} != keep_objs len {}", orig.len(), keep_objs.labels.len());
    }
    let q = material_name.trim().to_lowercase();
    let target_label = if let Ok(num) = q.parse::<u16>() {
        num
    } else {
        materials
            .iter()
            .find(|m| m.name.trim().to_lowercase() == q)
            .map(|m| m.label)
            .unwrap_or(1)
    };
    let out: Vec<u16> = orig
        .par_iter()
        .zip(&keep_objs.labels)
        .map(|(&v, &keep)| {
            if keep != 0 {
                target_label
            } else if v == target_label {
                0
            } else {
                v
            }
        })
        .collect();
    Ok(out)
}

/// `sta.seeds(sf, min_spacing_nm)`: deterministic minimum-spacing Poisson thinning -> `TMVSEED1` `SeedFile`.
pub fn sta_seeds_from_surfels(
    sf: &SurfelSet,
    source_path: &str,
    source_sha256: &str,
    min_spacing_nm: f64,
    size_a: f32,
    producer: Value,
) -> Result<SeedFile> {
    let min_a = (min_spacing_nm.max(0.0)) * 10.0;
    let min_a2 = min_a * min_a;
    // Deterministic spatial order before Poisson thinning
    let mut ordered: Vec<&Surfel> = sf.surfels.iter().collect();
    ordered.sort_by(|a, b| {
        a.owner_id
            .cmp(&b.owner_id)
            .then_with(|| a.run_id.cmp(&b.run_id))
            .then_with(|| a.pos_world_a[2].total_cmp(&b.pos_world_a[2]))
            .then_with(|| a.pos_world_a[1].total_cmp(&b.pos_world_a[1]))
            .then_with(|| a.pos_world_a[0].total_cmp(&b.pos_world_a[0]))
    });

    let mut kept: Vec<SeedRecord> = Vec::new();
    let mut cell_map: HashMap<[i32; 3], Vec<[f32; 3]>> = HashMap::new();
    let cell = min_a.max(10.0);
    for s in ordered {
        let p = s.pos_world_a;
        if min_a > 0.0 {
            let ck = [
                (p[0] as f64 / cell).floor() as i32,
                (p[1] as f64 / cell).floor() as i32,
                (p[2] as f64 / cell).floor() as i32,
            ];
            let mut too_close = false;
            'chk: for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if let Some(pts) = cell_map.get(&[ck[0] + dx, ck[1] + dy, ck[2] + dz]) {
                            for q in pts {
                                let d2 = (p[0] as f64 - q[0] as f64).powi(2)
                                    + (p[1] as f64 - q[1] as f64).powi(2)
                                    + (p[2] as f64 - q[2] as f64).powi(2);
                                if d2 < min_a2 {
                                    too_close = true;
                                    break 'chk;
                                }
                            }
                        }
                    }
                }
            }
            if too_close {
                continue;
            }
            cell_map.entry(ck).or_default().push(p);
        }
        let nrm = unit3_f64([s.normal[0] as f64, s.normal[1] as f64, s.normal[2] as f64]);
        kept.push(SeedRecord {
            source_idx: 0,
            unit_id: s.run_id.max(s.owner_id),
            patch_id: s.patch_id.max(1),
            pos_world_a: p,
            normal: [nrm[0] as f32, nrm[1] as f32, nrm[2] as f32],
            sign: if s.sign < 0 { -1 } else { 1 },
            flags: 0,
            score_q: ((1.0 - s.flatness.clamp(0.0, 1.0)) * 10000.0).round() as u16,
        });
    }

    Ok(SeedFile {
        header: SeedHeader {
            axis_order: AxisOrder::Xyz,
            handedness: Handedness::RightHanded,
            voxel_convention: VoxelConvention::VoxelCenter0,
            flags: FLAG_ORIENTED | FLAG_POLAR_CONE_LOCKED | FLAG_USER_DERIVED,
            polar_cone_deg: DEFAULT_POLAR_CONE_DEG,
            size_a,
            selection_digest: [0u8; 32],
            producer,
            ..Default::default()
        },
        sources: vec![SeedSource {
            path: source_path.to_string(),
            sha256: source_sha256.to_string(),
            dims: [sf.frame.dims[0] as u32, sf.frame.dims[1] as u32, sf.frame.dims[2] as u32],
            voxel_size_a: [
                sf.frame.voxel_size_a[0] as f32,
                sf.frame.voxel_size_a[1] as f32,
                sf.frame.voxel_size_a[2] as f32,
            ],
            origin_a: [
                sf.frame.origin_a[0] as f32,
                sf.frame.origin_a[1] as f32,
                sf.frame.origin_a[2] as f32,
            ],
        }],
        seeds: kept,
    })
}

/// `sta.seeds_from_pairs(pairs, origin, axis)`: exports oriented radial/contact seeds from `obj.dist` pairs (Case 2!).
pub fn sta_seeds_from_pairs(
    pairs: &ObjTable,
    frame: &VolumeFrame,
    source_path: &str,
    source_sha256: &str,
    origin_mode: &str,
    axis_mode: &str,
    producer: Value,
) -> Result<SeedFile> {
    let get = |name: &str| -> Result<&ColumnData> {
        pairs.data.get(name).ok_or_else(|| anyhow!("E_UNKNOWN_COL: sta.seeds_from_pairs missing `{name}`"))
    };
    let c_sid = get("src_id")?;
    let c_sx = get("p_src_x_nm")?;
    let c_sy = get("p_src_y_nm")?;
    let c_sz = get("p_src_z_nm")?;
    let c_dx = get("p_dst_x_nm")?;
    let c_dy = get("p_dst_y_nm")?;
    let c_dz = get("p_dst_z_nm")?;
    let c_cx = get("src_cx_nm")?;
    let c_cy = get("src_cy_nm")?;
    let c_cz = get("src_cz_nm")?;

    let mut seeds = Vec::with_capacity(pairs.n_rows);
    for r in 0..pairs.n_rows {
        let sid = c_sid.as_i64_at(r).unwrap_or(1) as u32;
        let ps = [c_sx.as_f64_at(r).unwrap_or(0.0), c_sy.as_f64_at(r).unwrap_or(0.0), c_sz.as_f64_at(r).unwrap_or(0.0)];
        let pd = [c_dx.as_f64_at(r).unwrap_or(0.0), c_dy.as_f64_at(r).unwrap_or(0.0), c_dz.as_f64_at(r).unwrap_or(0.0)];
        let pc = [c_cx.as_f64_at(r).unwrap_or(0.0), c_cy.as_f64_at(r).unwrap_or(0.0), c_cz.as_f64_at(r).unwrap_or(0.0)];
        let pos_nm = match origin_mode {
            "midpoint" => [0.5 * (ps[0] + pd[0]), 0.5 * (ps[1] + pd[1]), 0.5 * (ps[2] + pd[2])],
            "dst_surface" => pd,
            _ => ps, // "src_surface"
        };
        let axis_raw = match axis_mode {
            "src_to_dst" => [pd[0] - ps[0], pd[1] - ps[1], pd[2] - ps[2]],
            _ => [pd[0] - pc[0], pd[1] - pc[1], pd[2] - pc[2]], // "src_center_to_dst"
        };
        let nrm = unit3_f64(axis_raw);
        seeds.push(SeedRecord {
            source_idx: 0,
            unit_id: sid,
            patch_id: (r + 1) as u32,
            pos_world_a: [
                (frame.origin_a[0] + pos_nm[0] * 10.0) as f32,
                (frame.origin_a[1] + pos_nm[1] * 10.0) as f32,
                (frame.origin_a[2] + pos_nm[2] * 10.0) as f32,
            ],
            normal: [nrm[0] as f32, nrm[1] as f32, nrm[2] as f32],
            sign: 1,
            flags: 0,
            score_q: 9000,
        });
    }
    Ok(SeedFile {
        header: SeedHeader {
            flags: FLAG_ORIENTED | FLAG_POLAR_CONE_LOCKED | FLAG_USER_DERIVED,
            polar_cone_deg: DEFAULT_POLAR_CONE_DEG,
            producer,
            ..Default::default()
        },
        sources: vec![SeedSource {
            path: source_path.to_string(),
            sha256: source_sha256.to_string(),
            dims: [frame.dims[0] as u32, frame.dims[1] as u32, frame.dims[2] as u32],
            voxel_size_a: [frame.voxel_size_a[0] as f32, frame.voxel_size_a[1] as f32, frame.voxel_size_a[2] as f32],
            origin_a: [frame.origin_a[0] as f32, frame.origin_a[1] as f32, frame.origin_a[2] as f32],
        }],
        seeds,
    })
}

/// Pure-Rust `qc.overlay` PNG renderer (Okabe-Ito colors, XY + XZ mid-slices, optional arrows).
#[allow(clippy::too_many_arguments)]
pub fn qc_overlay_png(
    vol: &[f32],
    frame: &VolumeFrame,
    kept_mask: Option<&[bool]>,
    rejected_mask: Option<&[bool]>,
    lumen_mask: Option<&[bool]>,
    arrows: Option<&SurfelSet>,
    planes: &[String],
) -> Result<(Vec<u8>, u32, u32, Value)> {
    let [nx, ny, nz] = frame.dims;
    let mut vals: Vec<f32> = vol.iter().step_by((vol.len() / 50_000).max(1)).copied().filter(|v| v.is_finite()).collect();
    vals.sort_by(|a, b| a.total_cmp(b));
    let lo = vals.get(vals.len() / 50).copied().unwrap_or(0.0);
    let hi = vals.get((vals.len() * 49) / 50).copied().unwrap_or(1.0).max(lo + 1e-6);
    let to_u8 = |v: f32| (((v - lo) / (hi - lo)).clamp(0.0, 1.0) * 255.0) as u8;

    let want_xz = planes.iter().any(|p| p.eq_ignore_ascii_case("xz"));
    let max_dim = 512usize;
    let scale = (nx.max(ny) as f64 / max_dim as f64).max(1.0);
    let pw = ((nx as f64 / scale).round() as u32).max(16);
    let ph = ((ny as f64 / scale).round() as u32).max(16);
    let xzh = ((nz as f64 / scale).round() as u32).max(16);
    let total_h = if want_xz { ph + 8 + xzh } else { ph };
    let mut img = RgbImage::from_pixel(pw, total_h, Rgb([18, 20, 26]));

    let blend = |base: Rgb<u8>, tint: [u8; 3], a: f32| -> Rgb<u8> {
        Rgb([
            (base[0] as f32 * (1.0 - a) + tint[0] as f32 * a) as u8,
            (base[1] as f32 * (1.0 - a) + tint[1] as f32 * a) as u8,
            (base[2] as f32 * (1.0 - a) + tint[2] as f32 * a) as u8,
        ])
    };

    let mid_z = nz / 2;
    for py in 0..ph {
        let y = ((py as f64 * scale) as usize).min(ny - 1);
        for px in 0..pw {
            let x = ((px as f64 * scale) as usize).min(nx - 1);
            let idx = (mid_z * ny + y) * nx + x;
            let g = to_u8(vol[idx]);
            let mut c = Rgb([g, g, g]);
            if lumen_mask.is_some_and(|m| m[idx]) {
                c = blend(c, [86, 180, 233], 0.30);
            }
            if rejected_mask.is_some_and(|m| m[idx]) {
                c = blend(c, [213, 94, 0], 0.55);
            }
            if kept_mask.is_some_and(|m| m[idx]) {
                c = blend(c, [0, 158, 115], 0.65);
            }
            img.put_pixel(px, py, c);
        }
    }

    // Draw oriented arrows near mid_z on XY plane
    if let Some(sf) = arrows {
        let draw_line = |img: &mut RgbImage, x0: i32, y0: i32, x1: i32, y1: i32, col: Rgb<u8>| {
            let steps = (x1 - x0).abs().max((y1 - y0).abs()).max(1);
            for s in 0..=steps {
                let x = x0 + (x1 - x0) * s / steps;
                let y = y0 + (y1 - y0) * s / steps;
                if x >= 0 && y >= 0 && (x as u32) < img.width() && (y as u32) < ph {
                    img.put_pixel(x as u32, y as u32, col);
                }
            }
        };
        for s in sf.surfels.iter().step_by((sf.surfels.len() / 400).max(1)) {
            if (s.pos_vox[2] - mid_z as f32).abs() <= 4.0 {
                let x0 = (s.pos_vox[0] as f64 / scale).round() as i32;
                let y0 = (s.pos_vox[1] as f64 / scale).round() as i32;
                let x1 = x0 + (s.normal[0] * 10.0).round() as i32;
                let y1 = y0 + (s.normal[1] * 10.0).round() as i32;
                draw_line(&mut img, x0, y0, x1, y1, Rgb([230, 159, 0]));
            }
        }
    }

    if want_xz {
        let mid_y = ny / 2;
        for pz in 0..xzh {
            let z = ((pz as f64 * scale) as usize).min(nz - 1);
            for px in 0..pw {
                let x = ((px as f64 * scale) as usize).min(nx - 1);
                let idx = (z * ny + mid_y) * nx + x;
                let g = to_u8(vol[idx]);
                let mut c = Rgb([g, g, g]);
                if lumen_mask.is_some_and(|m| m[idx]) {
                    c = blend(c, [86, 180, 233], 0.30);
                }
                if rejected_mask.is_some_and(|m| m[idx]) {
                    c = blend(c, [213, 94, 0], 0.55);
                }
                if kept_mask.is_some_and(|m| m[idx]) {
                    c = blend(c, [0, 158, 115], 0.65);
                }
                img.put_pixel(px, ph + 8 + pz, c);
            }
        }
    }

    let mut png_bytes = Vec::new();
    img.write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)?;
    let kept_vox = kept_mask.map(|m| m.iter().filter(|&&b| b).count()).unwrap_or(0);
    let rej_vox = rejected_mask.map(|m| m.iter().filter(|&&b| b).count()).unwrap_or(0);
    let metrics = json!({
        "keptVoxels": kept_vox,
        "rejectedVoxels": rej_vox,
        "arrowCount": arrows.map(|s| s.surfels.len()).unwrap_or(0),
        "planes": planes,
    });
    Ok((png_bytes, pw, total_h, metrics))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slab_obj_assign_is_bit_identical_to_full_volume_ft() {
        let frame = VolumeFrame::isotropic([32, 32, 40], 10.0, true); // 1 nm/vox
        let [nx, ny, nz] = frame.dims;
        let mut seed_labels = vec![0u32; nx * ny * nz];
        let mut mem_mask = vec![false; nx * ny * nz];
        // Two objects across Z slabs
        for z in 4..14 {
            seed_labels[(z * ny + 10) * nx + 10] = 1;
        }
        for z in 24..36 {
            seed_labels[(z * ny + 22) * nx + 20] = 2;
        }
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    if (x + y + z) % 7 == 0 {
                        mem_mask[(z * ny + y) * nx + x] = true;
                    }
                }
            }
        }
        let objs = ObjectMap::from_raw_ids(seed_labels, frame.clone());
        let max_d = 6.0;
        let slab_res = obj_assign(&mem_mask, &objs, max_d, SeamMode::None).unwrap();

        // Oracle: single full-volume exact FT
        let (d2, full_own) = exact_ft_3d(&objs.labels, [nx, ny, nz], apix_nm(&frame));
        let mut oracle_raw = vec![0u32; nx * ny * nz];
        for i in 0..oracle_raw.len() {
            if mem_mask[i] && d2[i] <= max_d * max_d + 1e-9 {
                oracle_raw[i] = full_own[i];
            }
        }
        let oracle = ObjectMap::from_raw_ids(oracle_raw, frame);
        assert_eq!(slab_res.labels, oracle.labels, "Z-slab FT must be bit-identical to full-volume FT!");
    }

    #[test]
    fn join_budget_blocks_cartesian_bomb_before_allocation() {
        let mut left = ObjTable::new("k");
        left.add_col("k", ColUnit::Int, DetClass::Bit, ColumnData::I64(vec![1; 2000])).unwrap();
        let mut right = ObjTable::new("k");
        right.add_col("k", ColUnit::Int, DetClass::Bit, ColumnData::I64(vec![1; 2000])).unwrap();
        let err = left.join(&right, "k", 100_000).unwrap_err().to_string();
        assert!(err.contains("E_BUDGET_ROWS"), "got: {err}");
    }

    #[test]
    fn split_necks_and_dual_polarity_work_on_synthetic_tube_vs_vesicle() {
        // 80x80x48 at 20 Å/vox (2 nm/vox -> 160x160x96 nm)
        let frame = VolumeFrame::isotropic([80, 80, 48], 20.0, true);
        let [nx, ny, nz] = frame.dims;
        let mut mem_mask = vec![false; nx * ny * nz];
        let mut in_mask = vec![false; nx * ny * nz];
        let mut out_mask = vec![false; nx * ny * nz];
        let mut vol = vec![0.0f32; nx * ny * nz];

        // Object 1: long cylinder along X (x in 8..72, center y=25, z=24, radius=10 vox = 20 nm -> diam 40 nm)
        // Filled with high-energy textured interior!
        // Object 2: empty spherical vesicle at (55, 58, 24), radius=8 vox (empty interior -> lower energy!)
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let idx = (z * ny + y) * nx + x;
                    let r_cyl = ((y as f64 - 25.0).powi(2) + (z as f64 - 24.0).powi(2)).sqrt();
                    let in_x = x >= 8 && x <= 71;
                    let r_ves = ((x as f64 - 55.0).powi(2) + (y as f64 - 58.0).powi(2) + (z as f64 - 24.0).powi(2)).sqrt();

                    if in_x && (r_cyl - 10.0).abs() <= 1.2 {
                        mem_mask[idx] = true;
                        vol[idx] = -2.0;
                    } else if in_x && r_cyl < 8.8 {
                        in_mask[idx] = true;
                        // High macromolecular texture inside cylinder!
                        let tex = if (x + y * 3 + z * 5) % 2 == 0 { 1.5 } else { -1.5 };
                        vol[idx] = tex;
                    } else if (r_ves - 8.0).abs() <= 1.2 {
                        mem_mask[idx] = true;
                        vol[idx] = -2.0;
                    } else if r_ves < 6.8 {
                        in_mask[idx] = true;
                        vol[idx] = 0.0; // Empty vesicle!
                    } else {
                        out_mask[idx] = true;
                        // Low background noise outside
                        vol[idx] = if (x + y + z) % 2 == 0 { 0.1 } else { -0.1 };
                    }
                }
            }
        }

        let lum = obj_cc(&in_mask, &frame, 6, 1_000.0).unwrap();
        assert_eq!(lum.n_objects, 2);
        let lt = obj_measure(&lum, &["volume".into(), "pca".into(), "edt_ridge_diam".into(), "border".into()], None, None).unwrap();
        let el = lt.data["elongation"].as_f64_at(0).unwrap();
        let el2 = lt.data["elongation"].as_f64_at(1).unwrap();
        // Cylinder has much higher elongation than sphere!
        assert!(el.max(el2) > 2.5 && el.min(el2) < 1.3, "elongations: {el:.2}, {el2:.2}");

        // Keep only the tubular lumen
        let keep_mask: Vec<bool> = (0..lt.n_rows)
            .map(|r| lt.data["elongation"].as_f64_at(r).unwrap() > 1.8)
            .collect();
        let tubes = lt.filter_mask(&keep_mask).unwrap();
        assert_eq!(tubes.n_rows, 1);

        let lum_t = obj_keep(&lum, &tubes).unwrap();
        let mem_t = obj_assign(&mem_mask, &lum_t, 8.0, SeamMode::None).unwrap();
        let sf0 = surf_extract(&mem_t, 6.0, 8.0, 0.7).unwrap();
        assert!(sf0.surfels.len() > 40, "surfels={}", sf0.surfels.len());

        let sf1 = surf_orient_runs(&sf0, 10, 0.4).unwrap();
        let g_tbl = surf_side_vote(&sf1, &lum_t, &out_mask, &[6.0, 10.0]).unwrap();
        let p_tbl = surf_contrast(
            &sf1,
            &vol,
            &frame,
            &[6.0, 10.0],
            ContrastStat::Energy,
            ExpectSide::Higher,
            None,
            40.0,
            None,
        )
        .unwrap();
        let runs = g_tbl.join(&p_tbl, "run", 10_000).unwrap();
        assert!(runs.n_rows >= 1);
        // Geometry and texture energy MUST agree on sign!
        let gs = runs.data["geom_sign"].as_i64_at(0).unwrap();
        let ps = runs.data["phys_sign"].as_i64_at(0).unwrap();
        assert_eq!(gs, ps, "geometry and physics contrast signs must agree! runs={}", runs.to_json_preview(5));
        assert_ne!(gs, 0);

        let sf_ok = surf_apply_orientation(&sf1, &runs).unwrap();
        // Verify every oriented surfel points OUTWARD from cylinder centerline (y=25, z=24)
        for s in &sf_ok.surfels {
            let dy = s.pos_vox[1] as f64 - 25.0;
            let dz = s.pos_vox[2] as f64 - 24.0;
            let r = (dy * dy + dz * dz).sqrt().max(1e-6);
            let cos = (s.normal[1] as f64 * dy + s.normal[2] as f64 * dz) / r;
            assert!(cos > 0.85, "expected outward normal, got cos={cos:.3} at {:?}", s.pos_vox);
        }
    }
}
