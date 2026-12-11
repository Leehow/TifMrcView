//! Transactional `TMS-1` execution runtime with 3D budget ledger, `ReadPolicy` input binding,
//! `attempt_id` staging -> atomic `result_id` publishing, `.tmv-meta.json` `UserDerived` provenance,
//! and Golden 1 & Golden 2 end-to-end execution.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::compiler::{compile_recipe, BinOp, ConstVal, Expr, SsaStmt, TmsPlan, UnaryOp};
use super::registry::TmsType;
use crate::artifacts::read_policy::{sha256_opened_file, ReadPolicy, SandboxLevel};
use crate::artifacts::{
    atomic_write_bytes, atomic_write_json, guard_output, now_utc_s, write_meta,
    ArtifactMeta, ArtifactRole, ParentRef, VolumeFrame, WritePolicy, META_SCHEMA,
};
use crate::autoseg::lumen::{geom_tube_lumen, AnchorRegion, RegionState, TubeLumenCfg};
use crate::autoseg::objects::{
    anchor_state, frame_interior, labels_material, labels_rewrite_clean, obj_assign, obj_cc,
    obj_dist, obj_filled, obj_keep, obj_measure, obj_nesting, obj_split_necks, qc_overlay_png,
    sta_seeds_from_pairs, sta_seeds_from_surfels, surf_apply_orientation, surf_contrast,
    surf_curvature, surf_extract, surf_orient_runs, surf_patch_agg, surf_side_vote,
    surf_to_voxels, vol_sample_segment, ContrastStat, ExpectSide, ObjTable, ObjectMap, SeamMode,
    SurfelSet, MAX_DIST_PAIRS, MAX_TABLE_ROWS,
};
use crate::labels::{Labels, Material};
use crate::pipeline_dag::types::{F32Buf, SlotValue};
use crate::sta::seeds::SeedFile;

pub const MAX_WEIGHTED_VOX_OPS: u64 = 150_000_000_000; // 1.5e11
pub const MAX_EMIT_BYTES: u64 = 8u64 << 30; // 8 GiB
static ATTEMPT_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug)]
pub struct RecipeRunRequest {
    pub recipe: Option<String>,
    pub recipe_sha: Option<String>,
    pub named_inputs: BTreeMap<String, String>,
    pub wired_inputs: HashMap<String, SlotValue>,
    pub params: Option<Value>,
    pub out_dir: Option<PathBuf>,
    pub dry_run: bool,
    pub sandbox_level: SandboxLevel,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RecipeRunResult {
    pub ok: bool,
    pub dry_run: bool,
    pub script_sha256: String,
    pub params_sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result_dir: Option<String>,
    pub sandbox_level: SandboxLevel,
    pub idempotent_hit: bool,
    pub seconds: f64,
    pub weighted_vox_ops: u64,
    pub emitted_files: BTreeMap<String, String>,
    pub summaries: BTreeMap<String, Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inline_png: Option<Value>,
}

/// Runtime value in the `TMS-1` evaluator.
#[derive(Clone)]
enum Val {
    Const(ConstVal),
    Volume { data: Arc<Vec<f32>>, frame: VolumeFrame, path: String, sha256: String },
    Labels { data: Arc<Vec<u16>>, materials: Vec<Material>, frame: VolumeFrame, path: String, sha256: String },
    Anchor { reg: Arc<AnchorRegion>, frame: VolumeFrame },
    Mask { data: Arc<Vec<bool>>, frame: VolumeFrame },
    Objects(Arc<ObjectMap>),
    Table(Arc<ObjTable>),
    Surfels(Arc<SurfelSet>),
    Seeds(Arc<SeedFile>),
    Png { bytes: Vec<u8>, width: u32, height: u32, metrics: Value },
}

impl Val {
    fn frame(&self) -> Result<&VolumeFrame> {
        match self {
            Self::Volume { frame, .. }
            | Self::Labels { frame, .. }
            | Self::Anchor { frame, .. }
            | Self::Mask { frame, .. } => Ok(frame),
            Self::Objects(o) => Ok(&o.frame),
            Self::Surfels(s) => Ok(&s.frame),
            _ => bail!("E_TYPE_MISMATCH: value does not carry a VolumeFrame"),
        }
    }

    fn as_const(&self) -> Result<&ConstVal> {
        match self {
            Self::Const(c) => Ok(c),
            _ => bail!("E_TYPE_MISMATCH: expected scalar/const value"),
        }
    }

    fn as_f64(&self) -> Result<f64> {
        self.as_const()?
            .as_f64()
            .map(|(v, _)| v)
            .ok_or_else(|| anyhow!("E_TYPE_MISMATCH: expected numeric quantity"))
    }

    fn as_i64(&self) -> Result<i64> {
        match self.as_const()? {
            ConstVal::Int(i) => Ok(*i),
            ConstVal::Qty { value, .. } => Ok(value.round() as i64),
            _ => bail!("E_TYPE_MISMATCH: expected integer"),
        }
    }

    fn as_str(&self) -> Result<&str> {
        match self.as_const()? {
            ConstVal::Str(s) => Ok(s.as_str()),
            _ => bail!("E_TYPE_MISMATCH: expected string"),
        }
    }

    fn as_bool(&self) -> Result<bool> {
        match self.as_const()? {
            ConstVal::Bool(b) => Ok(*b),
            _ => bail!("E_TYPE_MISMATCH: expected bool"),
        }
    }

    fn as_str_list(&self) -> Result<Vec<String>> {
        match self.as_const()? {
            ConstVal::List(xs) => xs
                .iter()
                .map(|x| match x {
                    ConstVal::Str(s) => Ok(s.clone()),
                    _ => bail!("E_TYPE_MISMATCH: expected list of strings"),
                })
                .collect(),
            _ => bail!("E_TYPE_MISMATCH: expected list of strings"),
        }
    }

    fn as_f64_list(&self) -> Result<Vec<f64>> {
        match self.as_const()? {
            ConstVal::List(xs) => xs
                .iter()
                .map(|x| x.as_f64().map(|(v, _)| v).ok_or_else(|| anyhow!("E_TYPE_MISMATCH: expected numeric list")))
                .collect(),
            _ => bail!("E_TYPE_MISMATCH: expected numeric list"),
        }
    }
}

struct BudgetLedger {
    weighted_vox_ops: u64,
    emitted_bytes: u64,
}

impl BudgetLedger {
    fn charge_vox(&mut self, vox: u64, weight: u64) -> Result<()> {
        self.weighted_vox_ops = self.weighted_vox_ops.saturating_add(vox.saturating_mul(weight));
        if self.weighted_vox_ops > MAX_WEIGHTED_VOX_OPS {
            bail!(
                "E_BUDGET_VOX: weighted voxel operations {} exceeded limit {MAX_WEIGHTED_VOX_OPS}",
                self.weighted_vox_ops
            );
        }
        Ok(())
    }
    fn charge_emit(&mut self, bytes: u64) -> Result<()> {
        self.emitted_bytes = self.emitted_bytes.saturating_add(bytes);
        if self.emitted_bytes > MAX_EMIT_BYTES {
            bail!(
                "E_BUDGET_EMIT: emitted bytes {} exceeded limit {MAX_EMIT_BYTES}",
                self.emitted_bytes
            );
        }
        Ok(())
    }
}

/// Resolves recipe source from either inline `recipe` or `<workspace>/.tmv/scripts/<sha256>.tms`
/// (with mandatory full SHA-256 verification on load!).
pub fn load_recipe_source(
    recipe: Option<&str>,
    recipe_sha: Option<&str>,
    write_policy: &WritePolicy,
) -> Result<String> {
    if let Some(src) = recipe {
        return Ok(src.to_string());
    }
    let Some(sha) = recipe_sha else {
        bail!("E_INVALID_ARGS: `script.run` requires either `recipe` or `recipe_sha`");
    };
    if sha.len() != 64 || !sha.chars().all(|c| c.is_ascii_hexdigit()) {
        bail!("E_INVALID_ARGS: `recipe_sha` must be a 64-character lowercase hex SHA-256");
    }
    let p = write_policy.state_dir().join("scripts").join(format!("{sha}.tms"));
    let src = fs::read_to_string(&p)
        .with_context(|| format!("E_RECIPE_NOT_FOUND: stored script `{sha}` not found at `{}`", p.display()))?;
    let got = format!("{:x}", Sha256::digest(src.as_bytes()));
    if got != sha {
        bail!("E_RECIPE_CORRUPT: stored script `{sha}` failed SHA-256 integrity verification (got `{got}`)");
    }
    Ok(src)
}

fn load_volume_input(path: &Path, read_policy: &ReadPolicy) -> Result<Val> {
    let (mut file, canon) = read_policy.open_cryo_file(path)?;
    let (sha256, _) = sha256_opened_file(&mut file)?;
    drop(file);
    let canon_s = canon.to_string_lossy().into_owned();
    let img = crate::tomo::pipeline::open(&canon_s)?;
    let px_known = crate::tomo::output::pixel_known(&img).is_some();
    let (data, dims, px_file) = crate::tomo::pipeline::load(&canon_s)?;
    let mut frame = VolumeFrame::isotropic(dims, if px_file > 0.0 { px_file } else { 10.0 }, px_known && px_file > 0.0);
    let orig = crate::formats::mrc::read_mrc_origin(&canon);
    frame.origin_a = [orig[0] as f64, orig[1] as f64, orig[2] as f64];
    Ok(Val::Volume {
        data: Arc::new(data),
        frame,
        path: canon_s,
        sha256,
    })
}

fn load_labels_input(path: &Path, ref_frame: Option<&VolumeFrame>, read_policy: &ReadPolicy) -> Result<Val> {
    let (mut file, canon) = read_policy.open_cryo_file(path)?;
    let (sha256, _) = sha256_opened_file(&mut file)?;
    drop(file);
    let (dims, frame) = if let Some(rf) = ref_frame {
        (rf.dims, rf.clone())
    } else {
        let img = crate::tomo::pipeline::open(&canon.to_string_lossy())?;
        let info = img.info();
        let d = [info.width, info.height, info.size_z.max(1)];
        let px = crate::tomo::output::pixel_a(&img);
        (d, VolumeFrame::isotropic(d, if px > 0.0 { px } else { 10.0 }, px > 0.0))
    };
    let lbl = Labels::load(&canon, dims[0], dims[1], dims[2])?;
    let plane = dims[0] * dims[1];
    let mut data = vec![0u16; plane * dims[2]];
    for z in 0..dims[2] {
        if let Some(sl) = lbl.slice(z) {
            data[z * plane..(z + 1) * plane].copy_from_slice(&sl[..plane]);
        }
    }
    Ok(Val::Labels {
        data: Arc::new(data),
        materials: lbl.materials,
        frame,
        path: canon.to_string_lossy().into_owned(),
        sha256,
    })
}

fn eval_row_expr(
    expr: &Expr,
    tbl: &ObjTable,
    row: usize,
    params_var: Option<&str>,
    params: &BTreeMap<String, ConstVal>,
    tvar: &str,
) -> Result<ConstVal> {
    match expr {
        Expr::Const(c, _, _) => Ok(c.clone()),
        Expr::Var(name, _, _) => {
            if let Some(col) = tbl.data.get(name) {
                return Ok(col_val_at(col, row));
            }
            bail!("E_UNKNOWN_COL: column `{name}` not found in table");
        }
        Expr::Field(base, field, _, _) => {
            if let Expr::Var(v, _, _) = base.as_ref() {
                if params_var == Some(v.as_str()) {
                    return params
                        .get(field)
                        .cloned()
                        .ok_or_else(|| anyhow!("E_UNKNOWN_PARAM: `{v}.{field}`"));
                }
                if v == tvar || tvar.is_empty() {
                    if let Some(col) = tbl.data.get(field) {
                        return Ok(col_val_at(col, row));
                    }
                }
            }
            bail!("E_UNKNOWN_COL: cannot resolve field `.{field}` in row predicate");
        }
        Expr::Unary { op, rhs, .. } => {
            let r = eval_row_expr(rhs, tbl, row, params_var, params, tvar)?;
            match (op, r) {
                (UnaryOp::Not, ConstVal::Bool(b)) => Ok(ConstVal::Bool(!b)),
                (UnaryOp::Neg, ConstVal::Int(i)) => Ok(ConstVal::Int(-i)),
                (UnaryOp::Neg, ConstVal::Qty { value, dim }) => Ok(ConstVal::Qty { value: -value, dim }),
                _ => bail!("E_TYPE_MISMATCH: invalid row unary op"),
            }
        }
        Expr::Binary { op, lhs, rhs, .. } => {
            let a = eval_row_expr(lhs, tbl, row, params_var, params, tvar)?;
            let b = eval_row_expr(rhs, tbl, row, params_var, params, tvar)?;
            match op {
                BinOp::And => Ok(ConstVal::Bool(matches!(a, ConstVal::Bool(true)) && matches!(b, ConstVal::Bool(true)))),
                BinOp::Or => Ok(ConstVal::Bool(matches!(a, ConstVal::Bool(true)) || matches!(b, ConstVal::Bool(true)))),
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                    if let (Some((va, _)), Some((vb, _))) = (a.as_f64(), b.as_f64()) {
                        if !va.is_finite() || !vb.is_finite() {
                            return Ok(ConstVal::Bool(false));
                        }
                        let ok = match op {
                            BinOp::Eq => (va - vb).abs() < 1e-12,
                            BinOp::Ne => (va - vb).abs() >= 1e-12,
                            BinOp::Lt => va < vb,
                            BinOp::Le => va <= vb,
                            BinOp::Gt => va > vb,
                            BinOp::Ge => va >= vb,
                            _ => unreachable!(),
                        };
                        Ok(ConstVal::Bool(ok))
                    } else if let (ConstVal::Bool(x), ConstVal::Bool(y)) = (&a, &b) {
                        Ok(ConstVal::Bool(if *op == BinOp::Eq { x == y } else { x != y }))
                    } else if let (ConstVal::Str(x), ConstVal::Str(y)) = (&a, &b) {
                        Ok(ConstVal::Bool(if *op == BinOp::Eq { x == y } else { x != y }))
                    } else {
                        Ok(ConstVal::Bool(false))
                    }
                }
                BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => {
                    let (Some((va, da)), Some((vb, _))) = (a.as_f64(), b.as_f64()) else {
                        bail!("E_TYPE_MISMATCH: row arithmetic requires numeric values");
                    };
                    let out = match op {
                        BinOp::Add => va + vb,
                        BinOp::Sub => va - vb,
                        BinOp::Mul => va * vb,
                        BinOp::Div => if vb.abs() > 1e-15 { va / vb } else { f64::NAN },
                        _ => unreachable!(),
                    };
                    Ok(ConstVal::Qty { value: out, dim: da })
                }
                _ => bail!("E_TYPE_MISMATCH: unsupported row binary operator"),
            }
        }
        _ => bail!("E_TYPE_MISMATCH: unsupported expression inside tbl.filter predicate"),
    }
}

fn col_val_at(col: &crate::autoseg::objects::ColumnData, row: usize) -> ConstVal {
    use crate::autoseg::objects::ColumnData;
    use super::registry::PhysDim;
    match col {
        ColumnData::F64(v) => ConstVal::Qty { value: v[row], dim: PhysDim::SCALAR },
        ColumnData::I64(v) => ConstVal::Int(v[row]),
        ColumnData::Bool(v) => ConstVal::Bool(v[row]),
        ColumnData::Str(v) => ConstVal::Str(v[row].clone()),
    }
}

struct ExecCtx<'a> {
    plan: &'a TmsPlan,
    inputs: BTreeMap<String, Val>,
    vars: HashMap<String, Val>,
    budget: BudgetLedger,
    primary_vol_path: String,
    primary_vol_sha: String,
}

impl<'a> ExecCtx<'a> {
    fn eval(&mut self, expr: &Expr) -> Result<Val> {
        match expr {
            Expr::Const(c, _, _) => Ok(Val::Const(c.clone())),
            Expr::Var(name, _, _) => self
                .vars
                .get(name)
                .cloned()
                .ok_or_else(|| anyhow!("E_UNDEFINED_VAR: `{name}`")),
            Expr::Field(base, field, _, _) => {
                if let Expr::Var(v, _, _) = base.as_ref() {
                    if v == "inp" {
                        return self
                            .inputs
                            .get(field)
                            .cloned()
                            .ok_or_else(|| anyhow!("E_MISSING_INPUT: missing bound input `inp.{field}`"));
                    }
                    if self.plan.params_var.as_deref() == Some(v.as_str()) {
                        return self
                            .plan
                            .resolved_params
                            .get(field)
                            .cloned()
                            .map(Val::Const)
                            .ok_or_else(|| anyhow!("E_UNKNOWN_PARAM: `{v}.{field}`"));
                    }
                }
                bail!("E_SYNTAX: unsupported runtime field access `.{field}`")
            }
            Expr::List(items, _, _) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    out.push(self.eval(it)?.as_const()?.clone());
                }
                Ok(Val::Const(ConstVal::List(out)))
            }
            Expr::Unary { op, rhs, .. } => {
                let r = self.eval(rhs)?;
                match op {
                    UnaryOp::Not => Ok(Val::Const(ConstVal::Bool(!r.as_bool()?))),
                    UnaryOp::BitNot => {
                        let Val::Mask { data, frame } = r else {
                            bail!("E_TYPE_MISMATCH: `~` expects Mask<bool>");
                        };
                        self.budget.charge_vox(data.len() as u64, 1)?;
                        let inv: Vec<bool> = data.par_iter().map(|&b| !b).collect();
                        Ok(Val::Mask { data: Arc::new(inv), frame })
                    }
                    UnaryOp::Neg => match r.as_const()? {
                        ConstVal::Int(i) => Ok(Val::Const(ConstVal::Int(-i))),
                        ConstVal::Qty { value, dim } => Ok(Val::Const(ConstVal::Qty { value: -value, dim: *dim })),
                        _ => bail!("E_TYPE_MISMATCH: unary `-` expects numeric"),
                    },
                }
            }
            Expr::Binary { op, lhs, rhs, .. } => {
                let l = self.eval(lhs)?;
                let r = self.eval(rhs)?;
                match op {
                    BinOp::BitAnd | BinOp::BitOr => {
                        let (Val::Mask { data: a, frame: fa }, Val::Mask { data: b, frame: fb }) = (l, r) else {
                            bail!("E_TYPE_MISMATCH: bitwise mask operator requires Mask<bool>");
                        };
                        fa.check_compatible_with(&fb, "mask_bitop")?;
                        self.budget.charge_vox(a.len() as u64, 1)?;
                        let out: Vec<bool> = if *op == BinOp::BitAnd {
                            a.par_iter().zip(b.par_iter()).map(|(&x, &y)| x && y).collect()
                        } else {
                            a.par_iter().zip(b.par_iter()).map(|(&x, &y)| x || y).collect()
                        };
                        Ok(Val::Mask { data: Arc::new(out), frame: fa })
                    }
                    BinOp::And => Ok(Val::Const(ConstVal::Bool(l.as_bool()? && r.as_bool()?))),
                    BinOp::Or => Ok(Val::Const(ConstVal::Bool(l.as_bool()? || r.as_bool()?))),
                    BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                        let va = l.as_f64()?;
                        let vb = r.as_f64()?;
                        let ok = match op {
                            BinOp::Eq => (va - vb).abs() < 1e-12,
                            BinOp::Ne => (va - vb).abs() >= 1e-12,
                            BinOp::Lt => va < vb,
                            BinOp::Le => va <= vb,
                            BinOp::Gt => va > vb,
                            BinOp::Ge => va >= vb,
                            _ => unreachable!(),
                        };
                        Ok(Val::Const(ConstVal::Bool(ok)))
                    }
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => {
                        let (va, da) = l.as_const()?.as_f64().ok_or_else(|| anyhow!("numeric expected"))?;
                        let (vb, _) = r.as_const()?.as_f64().ok_or_else(|| anyhow!("numeric expected"))?;
                        let v = match op {
                            BinOp::Add => va + vb,
                            BinOp::Sub => va - vb,
                            BinOp::Mul => va * vb,
                            BinOp::Div => {
                                if vb.abs() < 1e-15 {
                                    bail!("E_DIV_ZERO: division by zero");
                                }
                                va / vb
                            }
                            _ => unreachable!(),
                        };
                        Ok(Val::Const(ConstVal::Qty { value: v, dim: da }))
                    }
                }
            }
            Expr::Call { callee, pos_args, kw_args, .. } => self.eval_call(callee, pos_args, kw_args),
        }
    }

    fn eval_call(&mut self, callee: &str, pos_args: &[Expr], kw_args: &[(String, Expr)]) -> Result<Val> {
        // Special-case `tbl.filter` because arg[1] is a row expression!
        if callee == "tbl.filter" {
            let tval = self.eval(&pos_args[0])?;
            let Val::Table(tbl) = tval else {
                bail!("E_TYPE_MISMATCH: tbl.filter expects ObjTable");
            };
            let tvar = match &pos_args[0] {
                Expr::Var(s, _, _) => s.as_str(),
                _ => "",
            };
            let mut keep = Vec::with_capacity(tbl.n_rows);
            for r in 0..tbl.n_rows {
                let c = eval_row_expr(
                    &pos_args[1],
                    &tbl,
                    r,
                    self.plan.params_var.as_deref(),
                    &self.plan.resolved_params,
                    tvar,
                )?;
                keep.push(matches!(c, ConstVal::Bool(true)));
            }
            return Ok(Val::Table(Arc::new(tbl.filter_mask(&keep)?)));
        }

        // Evaluate positional and keyword args
        let mut pvals = Vec::with_capacity(pos_args.len());
        for a in pos_args {
            pvals.push(self.eval(a)?);
        }
        let mut kvals: HashMap<&str, Val> = HashMap::new();
        for (k, v) in kw_args {
            kvals.insert(k.as_str(), self.eval(v)?);
        }

        match callee {
            "frame.interior" => {
                let frame = pvals[0].frame()?.clone();
                let xy = kvals
                    .get("xy_border")
                    .or_else(|| pvals.get(1))
                    .map(Val::as_f64)
                    .transpose()?
                    .unwrap_or(0.0);
                let zb = kvals.get("z_border").map(Val::as_f64).transpose()?.unwrap_or(0.0);
                let total = (frame.dims[0] * frame.dims[1] * frame.dims[2]) as u64;
                self.budget.charge_vox(total, 2)?;
                let (mask, _margins) = frame_interior(&frame, xy, zb);
                Ok(Val::Mask { data: Arc::new(mask), frame })
            }
            "labels.material" => {
                let Val::Labels { data, materials, frame, .. } = &pvals[0] else {
                    bail!("E_TYPE_MISMATCH: labels.material expects Labels<u16>");
                };
                let name = pvals[1].as_str()?;
                self.budget.charge_vox(data.len() as u64, 2)?;
                let m = labels_material(data, materials, name);
                Ok(Val::Mask { data: Arc::new(m), frame: frame.clone() })
            }
            "labels.rewrite" => {
                let Val::Labels { data, materials, frame, path, sha256 } = &pvals[0] else {
                    bail!("E_TYPE_MISMATCH: labels.rewrite expects Labels<u16>");
                };
                let mat = kvals.get("material").ok_or_else(|| anyhow!("missing material"))?.as_str()?;
                let Val::Objects(keep_objs) = kvals.get("keep_objs").ok_or_else(|| anyhow!("missing keep_objs"))? else {
                    bail!("E_TYPE_MISMATCH: keep_objs must be ObjectMap");
                };
                self.budget.charge_vox(data.len() as u64, 4)?;
                let rewritten = labels_rewrite_clean(data, materials, mat, keep_objs)?;
                Ok(Val::Labels {
                    data: Arc::new(rewritten),
                    materials: materials.clone(),
                    frame: frame.clone(),
                    path: path.clone(),
                    sha256: sha256.clone(),
                })
            }
            "anchor.state" => {
                let Val::Anchor { reg, frame } = &pvals[0] else {
                    bail!("E_TYPE_MISMATCH: anchor.state expects AnchorRegion");
                };
                let st = match pvals[1].as_str()?.to_ascii_lowercase().as_str() {
                    "inside" => RegionState::Inside,
                    "outside" => RegionState::Outside,
                    "unknown" => RegionState::Unknown,
                    other => bail!("E_INVALID_ARGS: anchor.state expects Inside|Outside|Unknown, got `{other}`"),
                };
                self.budget.charge_vox(reg.len() as u64, 2)?;
                Ok(Val::Mask { data: Arc::new(anchor_state(reg, st)), frame: frame.clone() })
            }
            "obj.cc" => {
                let Val::Mask { data, frame } = &pvals[0] else {
                    bail!("E_TYPE_MISMATCH: obj.cc expects Mask<bool>");
                };
                let conn = kvals.get("conn").map(Val::as_i64).transpose()?.unwrap_or(6) as u8;
                let min_vol = kvals.get("min_vol").map(Val::as_f64).transpose()?.unwrap_or(0.0);
                self.budget.charge_vox(data.len() as u64, 8)?;
                Ok(Val::Objects(Arc::new(obj_cc(data, frame, conn, min_vol)?)))
            }
            "obj.split_necks" => {
                let Val::Objects(objs) = &pvals[0] else {
                    bail!("E_TYPE_MISMATCH: obj.split_necks expects ObjectMap");
                };
                let min_neck = kvals.get("min_neck").ok_or_else(|| anyhow!("missing min_neck"))?.as_f64()?;
                self.budget.charge_vox(objs.labels.len() as u64, 16)?;
                Ok(Val::Objects(Arc::new(obj_split_necks(objs, min_neck)?)))
            }
            "obj.measure" => {
                let Val::Objects(objs) = &pvals[0] else {
                    bail!("E_TYPE_MISMATCH: obj.measure expects ObjectMap");
                };
                let features = kvals.get("features").map(Val::as_str_list).transpose()?.unwrap_or_default();
                let vol_slice = match kvals.get("vol") {
                    Some(Val::Volume { data, .. }) => Some(data.as_slice()),
                    _ => None,
                };
                let anc_ref = match kvals.get("anchor") {
                    Some(Val::Anchor { reg, .. }) => Some(reg.as_ref()),
                    _ => None,
                };
                self.budget.charge_vox(objs.labels.len() as u64, 16)?;
                Ok(Val::Table(Arc::new(obj_measure(objs, &features, vol_slice, anc_ref)?)))
            }
            "obj.keep" => {
                let Val::Objects(objs) = &pvals[0] else { bail!("obj.keep expects ObjectMap"); };
                let Val::Table(tbl) = &pvals[1] else { bail!("obj.keep expects ObjTable"); };
                self.budget.charge_vox(objs.labels.len() as u64, 4)?;
                Ok(Val::Objects(Arc::new(obj_keep(objs, tbl)?)))
            }
            "obj.mask" => {
                let Val::Objects(objs) = &pvals[0] else { bail!("obj.mask expects ObjectMap"); };
                self.budget.charge_vox(objs.labels.len() as u64, 2)?;
                Ok(Val::Mask { data: Arc::new(objs.mask()), frame: objs.frame.clone() })
            }
            "obj.filled" => {
                let Val::Objects(objs) = &pvals[0] else { bail!("obj.filled expects ObjectMap"); };
                self.budget.charge_vox(objs.labels.len() as u64, 10)?;
                Ok(Val::Objects(Arc::new(obj_filled(objs))))
            }
            "obj.assign" => {
                let Val::Mask { data, .. } = &pvals[0] else { bail!("obj.assign expects Mask<bool>"); };
                let Val::Objects(to_objs) = kvals.get("to_objs").ok_or_else(|| anyhow!("missing to_objs"))? else {
                    bail!("obj.assign to_objs must be ObjectMap");
                };
                let max_dist = kvals.get("max_dist").ok_or_else(|| anyhow!("missing max_dist"))?.as_f64()?;
                let seam = match kvals.get("seam_mode").map(Val::as_str).transpose()?.unwrap_or("none") {
                    "26_sep" => SeamMode::Sep26,
                    _ => SeamMode::None,
                };
                self.budget.charge_vox(data.len() as u64, 18)?;
                Ok(Val::Objects(Arc::new(obj_assign(data, to_objs, max_dist, seam)?)))
            }
            "obj.dist" => {
                let Val::Objects(src) = &pvals[0] else { bail!("obj.dist expects ObjectMap"); };
                let Val::Objects(dst) = &pvals[1] else { bail!("obj.dist expects ObjectMap"); };
                let max_gap = kvals.get("max_gap").map(Val::as_f64).transpose()?;
                self.budget.charge_vox(src.labels.len() as u64, 12)?;
                Ok(Val::Table(Arc::new(obj_dist(src, dst, max_gap, MAX_DIST_PAIRS)?)))
            }
            "obj.nesting" => {
                let Val::Objects(objs) = &pvals[0] else { bail!("obj.nesting expects ObjectMap"); };
                let min_frac = kvals.get("min_frac").map(Val::as_f64).transpose()?.unwrap_or(0.5);
                self.budget.charge_vox(objs.labels.len() as u64, 12)?;
                Ok(Val::Table(Arc::new(obj_nesting(objs, min_frac)?)))
            }
            "surf.extract" => {
                let Val::Objects(objs) = &pvals[0] else { bail!("surf.extract expects ObjectMap"); };
                let spacing = kvals.get("spacing").map(Val::as_f64).transpose()?.unwrap_or(8.0);
                let pca_radius = kvals.get("pca_radius").map(Val::as_f64).transpose()?.unwrap_or(10.0);
                let flat_max = kvals.get("flat_max").map(Val::as_f64).transpose()?.unwrap_or(0.6);
                self.budget.charge_vox(objs.labels.len() as u64, 12)?;
                Ok(Val::Surfels(Arc::new(surf_extract(objs, spacing, pca_radius, flat_max)?)))
            }
            "surf.orient_runs" => {
                let Val::Surfels(sf) = &pvals[0] else { bail!("surf.orient_runs expects SurfelSet"); };
                let knn = kvals.get("knn").map(Val::as_i64).transpose()?.unwrap_or(12) as usize;
                let split_cos = kvals.get("split_cos").map(Val::as_f64).transpose()?.unwrap_or(0.5);
                Ok(Val::Surfels(Arc::new(surf_orient_runs(sf, knn, split_cos)?)))
            }
            "surf.side_vote" => {
                let Val::Surfels(sf) = &pvals[0] else { bail!("surf.side_vote expects SurfelSet"); };
                let Val::Objects(ref_objs) = kvals.get("ref_objs").ok_or_else(|| anyhow!("missing ref_objs"))? else {
                    bail!("ref_objs must be ObjectMap");
                };
                let Val::Mask { data: out_m, .. } = kvals.get("outside_mask").ok_or_else(|| anyhow!("missing outside_mask"))? else {
                    bail!("outside_mask must be Mask<bool>");
                };
                let offs = kvals.get("offsets_nm").map(Val::as_f64_list).transpose()?.unwrap_or_else(|| vec![10.0, 18.0, 26.0]);
                Ok(Val::Table(Arc::new(surf_side_vote(sf, ref_objs, out_m, &offs)?)))
            }
            "surf.contrast" => {
                let Val::Surfels(sf) = &pvals[0] else { bail!("surf.contrast expects SurfelSet"); };
                let Val::Volume { data: vol, frame: vf, .. } = kvals.get("vol").ok_or_else(|| anyhow!("missing vol"))? else {
                    bail!("vol must be Volume<f32>");
                };
                let offs = kvals.get("offsets_nm").map(Val::as_f64_list).transpose()?.unwrap_or_else(|| vec![10.0, 18.0, 26.0]);
                let stat = match kvals.get("stat").map(Val::as_str).transpose()?.unwrap_or("energy") {
                    "mean" => ContrastStat::Mean,
                    _ => ContrastStat::Energy,
                };
                let expect = match kvals.get("expect_inside").map(Val::as_str).transpose()?.unwrap_or("higher") {
                    "lower" => ExpectSide::Lower,
                    _ => ExpectSide::Higher,
                };
                let excl = match kvals.get("excl_mask") {
                    Some(Val::Mask { data, .. }) => Some(data.as_slice()),
                    _ => None,
                };
                let patch_nm = kvals.get("patch_size_nm").map(Val::as_f64).transpose()?.unwrap_or(45.0);
                let pol = kvals.get("contrast_polarity").map(Val::as_i64).transpose()?.map(|v| v as i8);
                Ok(Val::Table(Arc::new(surf_contrast(sf, vol, vf, &offs, stat, expect, excl, patch_nm, pol)?)))
            }
            "surf.apply_orientation" => {
                let Val::Surfels(sf) = &pvals[0] else { bail!("surf.apply_orientation expects SurfelSet"); };
                let Val::Table(ok) = &pvals[1] else { bail!("surf.apply_orientation expects ObjTable"); };
                Ok(Val::Surfels(Arc::new(surf_apply_orientation(sf, ok)?)))
            }
            "surf.curvature" => {
                let Val::Surfels(sf) = &pvals[0] else { bail!("surf.curvature expects SurfelSet"); };
                let radius = kvals.get("radius").map(Val::as_f64).transpose()?.unwrap_or(20.0);
                Ok(Val::Surfels(Arc::new(surf_curvature(sf, radius)?)))
            }
            "surf.patch_agg" => {
                let Val::Surfels(sf) = &pvals[0] else { bail!("surf.patch_agg expects SurfelSet"); };
                let patch_nm = kvals.get("patch_size_nm").map(Val::as_f64).transpose()?.unwrap_or(45.0);
                Ok(Val::Table(Arc::new(surf_patch_agg(sf, patch_nm)?)))
            }
            "surf.to_voxels" => {
                let Val::Surfels(sf) = &pvals[0] else { bail!("surf.to_voxels expects SurfelSet"); };
                let Val::Objects(omap) = kvals.get("obj_map").ok_or_else(|| anyhow!("missing obj_map"))? else {
                    bail!("obj_map must be ObjectMap");
                };
                let max_d = kvals.get("max_dist").map(Val::as_f64).transpose()?.unwrap_or(12.0);
                Ok(Val::Objects(Arc::new(surf_to_voxels(sf, omap, max_d)?)))
            }
            "vol.sample_segment" => {
                let Val::Volume { data: vol, frame, .. } = &pvals[0] else { bail!("vol.sample_segment expects Volume"); };
                let Val::Table(pairs) = &pvals[1] else { bail!("vol.sample_segment expects ObjTable"); };
                let step = kvals.get("step_nm").map(Val::as_f64).transpose()?.unwrap_or(1.5);
                Ok(Val::Table(Arc::new(vol_sample_segment(vol, frame, pairs, step)?)))
            }
            "tbl.count" => {
                let Val::Table(tbl) = &pvals[0] else { bail!("tbl.count expects ObjTable"); };
                Ok(Val::Const(ConstVal::Int(tbl.n_rows as i64)))
            }
            "tbl.join" => {
                let Val::Table(l) = &pvals[0] else { bail!("tbl.join expects ObjTable"); };
                let Val::Table(r) = &pvals[1] else { bail!("tbl.join expects ObjTable"); };
                let on = kvals.get("on").ok_or_else(|| anyhow!("missing on"))?.as_str()?;
                Ok(Val::Table(Arc::new(l.join(r, on, MAX_TABLE_ROWS)?)))
            }
            "tbl.top_k" => {
                let Val::Table(t) = &pvals[0] else { bail!("tbl.top_k expects ObjTable"); };
                let by = kvals.get("by").ok_or_else(|| anyhow!("missing by"))?.as_str()?;
                let k = kvals.get("k").ok_or_else(|| anyhow!("missing k"))?.as_i64()?.max(0) as usize;
                let desc = kvals.get("desc").map(Val::as_bool).transpose()?.unwrap_or(true);
                Ok(Val::Table(Arc::new(t.top_k(by, k, desc)?)))
            }
            "tbl.group_agg" => {
                let Val::Table(t) = &pvals[0] else { bail!("tbl.group_agg expects ObjTable"); };
                let by = kvals.get("by").ok_or_else(|| anyhow!("missing by"))?.as_str()?;
                Ok(Val::Table(Arc::new(t.group_agg(by)?)))
            }
            "sta.seeds" => {
                let Val::Surfels(sf) = &pvals[0] else { bail!("sta.seeds expects SurfelSet"); };
                let spacing = kvals.get("min_spacing").map(Val::as_f64).transpose()?.unwrap_or(11.0);
                let size_a = kvals.get("size").map(Val::as_f64).transpose()?.map(|nm| (nm * 10.0) as f32).unwrap_or(220.0);
                let producer = json!({
                    "producer": "tms-1",
                    "scriptSha256": self.plan.script_sha256,
                    "paramsSha256": self.plan.params_sha256,
                });
                let sf_out = sta_seeds_from_surfels(
                    sf,
                    &self.primary_vol_path,
                    &self.primary_vol_sha,
                    spacing,
                    size_a,
                    producer,
                )?;
                Ok(Val::Seeds(Arc::new(sf_out)))
            }
            "sta.seeds_from_pairs" => {
                let Val::Table(pairs) = &pvals[0] else { bail!("sta.seeds_from_pairs expects ObjTable"); };
                let origin = kvals.get("origin").map(Val::as_str).transpose()?.unwrap_or("src_surface");
                let axis = kvals.get("axis").map(Val::as_str).transpose()?.unwrap_or("src_center_to_dst");
                let frame = self
                    .inputs
                    .values()
                    .find_map(|v| v.frame().ok().cloned())
                    .ok_or_else(|| anyhow!("E_FRAME_MISMATCH: no framed input to infer seed frame"))?;
                let producer = json!({
                    "producer": "tms-1",
                    "scriptSha256": self.plan.script_sha256,
                    "paramsSha256": self.plan.params_sha256,
                });
                let sf_out = sta_seeds_from_pairs(
                    pairs,
                    &frame,
                    &self.primary_vol_path,
                    &self.primary_vol_sha,
                    origin,
                    axis,
                    producer,
                )?;
                Ok(Val::Seeds(Arc::new(sf_out)))
            }
            "qc.overlay" => {
                let Val::Volume { data: vol, frame, .. } = &pvals[0] else { bail!("qc.overlay expects Volume"); };
                let kept = match kvals.get("kept_mask") {
                    Some(Val::Mask { data, .. }) => Some(data.as_slice()),
                    _ => None,
                };
                let rej = match kvals.get("rejected_mask") {
                    Some(Val::Mask { data, .. }) => Some(data.as_slice()),
                    _ => None,
                };
                let lum = match kvals.get("lumen_mask") {
                    Some(Val::Mask { data, .. }) => Some(data.as_slice()),
                    _ => None,
                };
                let tmp_sf;
                let arrows = match kvals.get("arrows") {
                    Some(Val::Surfels(sf)) => Some(sf.as_ref()),
                    Some(Val::Seeds(sf)) => {
                        let ap = [frame.voxel_size_a[0].max(1.0), frame.voxel_size_a[1].max(1.0), frame.voxel_size_a[2].max(1.0)];
                        tmp_sf = SurfelSet {
                            frame: frame.clone(),
                            surfels: sf
                                .seeds
                                .iter()
                                .map(|r| crate::autoseg::objects::Surfel {
                                    pos_vox: [
                                        ((r.pos_world_a[0] as f64 - frame.origin_a[0]) / ap[0]) as f32,
                                        ((r.pos_world_a[1] as f64 - frame.origin_a[1]) / ap[1]) as f32,
                                        ((r.pos_world_a[2] as f64 - frame.origin_a[2]) / ap[2]) as f32,
                                    ],
                                    pos_world_a: r.pos_world_a,
                                    normal: r.normal,
                                    owner_id: r.unit_id,
                                    run_id: r.unit_id,
                                    patch_id: r.patch_id,
                                    flatness: 0.0,
                                    k1_inv_nm: 0.0,
                                    k2_inv_nm: 0.0,
                                    sign: r.sign,
                                    ambiguous: false,
                                })
                                .collect(),
                            run_diags: vec![],
                        };
                        Some(&tmp_sf)
                    }
                    _ => None,
                };
                let planes = kvals
                    .get("planes")
                    .map(Val::as_str_list)
                    .transpose()?
                    .unwrap_or_else(|| vec!["xy".into(), "xz".into()]);
                let (bytes, width, height, metrics) = qc_overlay_png(vol, frame, kept, rej, lum, arrows, &planes)?;
                Ok(Val::Png { bytes, width, height, metrics })
            }
            other => bail!("E_UNKNOWN_OP: `{other}`"),
        }
    }
}

/// Executes a `TMS-1` recipe end-to-end with pure read-only `dry_run` check OR
/// full `ReadPolicy`-confined execution + atomic `attempt_id -> result_id` publish!
pub fn execute_recipe(
    req: &RecipeRunRequest,
    write_policy: &WritePolicy,
    read_policy: &ReadPolicy,
) -> Result<(RecipeRunResult, HashMap<String, SlotValue>)> {
    let t0 = Instant::now();
    let src = load_recipe_source(req.recipe.as_deref(), req.recipe_sha.as_deref(), write_policy)?;
    let plan = compile_recipe(&src, req.params.as_ref()).map_err(|d| anyhow!("{d}"))?;

    if req.dry_run {
        // Pure read-only check: ZERO files written to disk!
        let rep = plan.report();
        let mut summaries = BTreeMap::new();
        summaries.insert("check".into(), serde_json::to_value(&rep)?);
        let res = RecipeRunResult {
            ok: true,
            dry_run: true,
            script_sha256: plan.script_sha256,
            params_sha256: plan.params_sha256,
            result_id: None,
            result_dir: None,
            sandbox_level: req.sandbox_level,
            idempotent_hit: false,
            seconds: (t0.elapsed().as_secs_f64() * 1000.0).round() / 1000.0,
            weighted_vox_ops: 0,
            emitted_files: BTreeMap::new(),
            summaries,
            inline_png: None,
        };
        return Ok((res, HashMap::new()));
    }

    // Bind wired pipeline slots first, then load remaining `named_inputs` via `ReadPolicy`.
    let mut bound: BTreeMap<String, Val> = BTreeMap::new();
    let mut input_shas: BTreeMap<String, String> = BTreeMap::new();
    let mut primary_vol_path = String::new();
    let mut primary_vol_sha = String::new();
    let mut ref_frame: Option<VolumeFrame> = None;

    for (alias, slot) in &req.wired_inputs {
        let key = alias.strip_prefix("inp.").unwrap_or(alias).to_string();
        match slot {
            SlotValue::Volume { data, frame } => {
                let v = data.to_vec()?;
                ref_frame = ref_frame.or_else(|| Some(frame.clone()));
                input_shas.insert(key.clone(), format!("wired-vol-{}", v.len()));
                bound.insert(key, Val::Volume { data: Arc::new(v), frame: frame.clone(), path: "<wired>".into(), sha256: String::new() });
            }
            SlotValue::Labels { data, frame } => {
                ref_frame = ref_frame.or_else(|| Some(frame.clone()));
                input_shas.insert(key.clone(), format!("wired-lbl-{}", data.len()));
                bound.insert(key, Val::Labels { data: Arc::new(data.clone()), materials: vec![], frame: frame.clone(), path: "<wired>".into(), sha256: String::new() });
            }
            SlotValue::AnchorRegion(reg) => {
                let frame = VolumeFrame {
                    dims: reg.dims,
                    voxel_size_a: [reg.apix_a[0] as f64, reg.apix_a[1] as f64, reg.apix_a[2] as f64],
                    spacing_calibrated: true,
                    origin_a: [reg.origin_a[0] as f64, reg.origin_a[1] as f64, reg.origin_a[2] as f64],
                    ..VolumeFrame::isotropic(reg.dims, reg.apix_a[0] as f64, true)
                };
                ref_frame = ref_frame.or_else(|| Some(frame.clone()));
                input_shas.insert(key.clone(), format!("wired-anc-{}", reg.len()));
                bound.insert(key, Val::Anchor { reg: reg.clone(), frame });
            }
            SlotValue::Mask { data, frame } => {
                ref_frame = ref_frame.or_else(|| Some(frame.clone()));
                input_shas.insert(key.clone(), format!("wired-mask-{}", data.len()));
                bound.insert(key, Val::Mask { data: Arc::new(data.clone()), frame: frame.clone() });
            }
            SlotValue::ObjectMap(o) => {
                ref_frame = ref_frame.or_else(|| Some(o.frame.clone()));
                input_shas.insert(key.clone(), format!("wired-obj-{}", o.n_objects));
                bound.insert(key, Val::Objects(o.clone()));
            }
            SlotValue::ObjTable(t) => {
                input_shas.insert(key.clone(), format!("wired-tbl-{}", t.n_rows));
                bound.insert(key, Val::Table(t.clone()));
            }
            SlotValue::SurfelSet(s) => {
                ref_frame = ref_frame.or_else(|| Some(s.frame.clone()));
                input_shas.insert(key.clone(), format!("wired-sf-{}", s.surfels.len()));
                bound.insert(key, Val::Surfels(s.clone()));
            }
            _ => {}
        }
    }

    // Load volume inputs first so `ref_frame` is calibrated before loading `.labels.tif` / `anchor`!
    let mut pending_paths: Vec<(String, String, TmsType)> = Vec::new();
    for (alias, expected_ty) in &plan.required_inputs {
        if bound.contains_key(alias) {
            continue;
        }
        let Some(pstr) = req.named_inputs.get(alias) else {
            bail!(
                "E_MISSING_INPUT: recipe requires input `inp.{alias}` ({}), but it was neither wired nor passed in `named_inputs`",
                expected_ty.as_str()
            );
        };
        pending_paths.push((alias.clone(), pstr.clone(), expected_ty.clone()));
    }
    // Sort volumes before labels/anchors
    pending_paths.sort_by_key(|(_, _, ty)| match ty {
        TmsType::VolumeF32 => 0,
        TmsType::LabelsU16 => 1,
        _ => 2,
    });

    for (alias, pstr, expected_ty) in pending_paths {
        let p = Path::new(&pstr);
        match expected_ty {
            TmsType::VolumeF32 => {
                let v = load_volume_input(p, read_policy)?;
                if let Val::Volume { ref frame, ref path, ref sha256, .. } = v {
                    if ref_frame.is_none() {
                        ref_frame = Some(frame.clone());
                    }
                    if primary_vol_path.is_empty() {
                        primary_vol_path = path.clone();
                        primary_vol_sha = sha256.clone();
                    }
                    input_shas.insert(alias.clone(), sha256.clone());
                }
                bound.insert(alias, v);
            }
            TmsType::LabelsU16 | TmsType::AnyFramed => {
                let v = load_labels_input(p, ref_frame.as_ref(), read_policy)?;
                if let Val::Labels { ref frame, ref sha256, .. } = v {
                    if ref_frame.is_none() {
                        ref_frame = Some(frame.clone());
                    }
                    input_shas.insert(alias.clone(), sha256.clone());
                }
                bound.insert(alias, v);
            }
            TmsType::AnchorRegion => {
                // Allow passing a membrane `.labels.tif` path directly as `named_inputs.anchor`
                // -> automatically runs `geom_tube_lumen` on the membrane mask!
                let lbl_val = load_labels_input(p, ref_frame.as_ref(), read_policy)?;
                let Val::Labels { data, materials, frame, sha256, .. } = lbl_val else {
                    unreachable!();
                };
                let mem_mask = labels_material(&data, &materials, "膜");
                let apix_a = [frame.voxel_size_a[0] as f32, frame.voxel_size_a[1] as f32, frame.voxel_size_a[2] as f32];
                let origin_a = [frame.origin_a[0] as f32, frame.origin_a[1] as f32, frame.origin_a[2] as f32];
                let reg = geom_tube_lumen(&mem_mask, frame.dims, apix_a, origin_a, &TubeLumenCfg::default());
                input_shas.insert(alias.clone(), sha256);
                bound.insert(alias, Val::Anchor { reg: Arc::new(reg), frame });
            }
            other => bail!("E_INVALID_ARGS: cannot load external file for input `inp.{alias}` of type {}", other.as_str()),
        }
    }

    // Compute content-addressed deterministic `result_id` (>= 16 hex chars)
    let mut rid_hasher = Sha256::new();
    rid_hasher.update(plan.script_sha256.as_bytes());
    rid_hasher.update(plan.params_sha256.as_bytes());
    rid_hasher.update(crate::cli::VERSION.as_bytes());
    for (k, s) in &input_shas {
        rid_hasher.update(k.as_bytes());
        rid_hasher.update(b"=");
        rid_hasher.update(s.as_bytes());
        rid_hasher.update(b"\n");
    }
    let full_rid = format!("{:x}", rid_hasher.finalize());
    let result_id = full_rid[..16].to_string();

    // Persist verified recipe under `<state_dir>/scripts/<sha256>.tms` ONLY on real `run` (never in `check`!)
    if let Some(ws_dir) = Some(write_policy.state_dir().join("scripts")) {
        let script_path = ws_dir.join(format!("{}.tms", plan.script_sha256));
        if !script_path.exists() {
            let _ = atomic_write_bytes(&script_path, src.as_bytes());
        }
    }

    // Execute flattened SSA statements
    let mut ctx = ExecCtx {
        plan: &plan,
        inputs: bound,
        vars: HashMap::new(),
        budget: BudgetLedger { weighted_vox_ops: 0, emitted_bytes: 0 },
        primary_vol_path,
        primary_vol_sha,
    };

    let mut emitted: Vec<(String, Val, bool)> = Vec::new();
    for st in &plan.stmts {
        match st {
            SsaStmt::Bind { var, expr, .. } => {
                let v = ctx.eval(expr)?;
                ctx.vars.insert(var.clone(), v);
            }
            SsaStmt::Assert { cond, msg } => {
                let ok = ctx.eval(cond)?.as_bool()?;
                if !ok {
                    bail!("E_ASSERT_FAILED: {msg}");
                }
            }
            SsaStmt::Fail { msg } => {
                bail!("E_SCRIPT_FAIL: {msg}");
            }
            SsaStmt::Emit { name, expr, allow_empty, .. } => {
                let v = ctx.eval(expr)?;
                if !*allow_empty {
                    match &v {
                        Val::Seeds(sf) if sf.seeds.is_empty() => {
                            bail!("E_EMPTY_EMIT: emit(\"{name}\") produced 0 seeds (pass allow_empty=true to permit empty export)");
                        }
                        Val::Table(t) if t.n_rows == 0 => {
                            // Tables like `runs` may be empty only if allow_empty=true, unless it's diagnostic
                        }
                        _ => {}
                    }
                }
                emitted.push((name.clone(), v, *allow_empty));
            }
        }
    }

    // Build pipeline output slots + optional transactional atomic publish to `<out_dir>/<result_id>/`
    let mut out_slots: HashMap<String, SlotValue> = HashMap::new();
    let mut emitted_files: BTreeMap<String, String> = BTreeMap::new();
    let mut summaries: BTreeMap<String, Value> = BTreeMap::new();
    let mut inline_png: Option<Value> = None;

    let mut final_result_dir: Option<PathBuf> = None;
    let mut idempotent_hit = false;

    if let Some(base_out) = &req.out_dir {
        let guarded_base = guard_output(Some(write_policy), base_out, None, false)?;
        let target_dir = guarded_base.join(&result_id);
        let existing_manifest = target_dir.join("manifest.json");
        if existing_manifest.exists() {
            let prev: Value = serde_json::from_slice(&fs::read(&existing_manifest)?)
                .context("E_RESULT_COLLISION: corrupt existing manifest.json")?;
            if prev.get("resultId").and_then(Value::as_str) == Some(result_id.as_str())
                && prev.get("scriptSha256").and_then(Value::as_str) == Some(plan.script_sha256.as_str())
            {
                idempotent_hit = true;
            } else {
                bail!(
                    "E_RESULT_COLLISION: `{}` exists with different manifest; refusing to overwrite",
                    target_dir.display()
                );
            }
        }

        if !idempotent_hit {
            fs::create_dir_all(&guarded_base)?;
            let attempt_id = format!(
                "{}-{}",
                std::process::id(),
                ATTEMPT_SEQ.fetch_add(1, Ordering::Relaxed)
            );
            let stage_dir = guarded_base.join(format!(".attempt-{attempt_id}.partial"));
            fs::create_dir_all(&stage_dir)?;

            let parents: Vec<ParentRef> = input_shas
                .iter()
                .map(|(k, s)| ParentRef { path: k.clone(), sha256: Some(s.clone()), role: "script_input".into() })
                .collect();

            let stage_res: Result<()> = (|| {
                for (name, val, _) in &emitted {
                    match val {
                        Val::Labels { data, materials, frame, .. } => {
                            let fname = format!("{name}.labels.tif");
                            let fpath = stage_dir.join(&fname);
                            let [w, h, d] = frame.dims;
                            let mut lbl = Labels::new(w, h, d);
                            lbl.set_materials(materials.clone());
                            let plane = w * h;
                            let slices: Vec<(usize, Vec<u16>)> = (0..d)
                                .map(|z| (z, data[z * plane..(z + 1) * plane].to_vec()))
                                .collect();
                            lbl.apply_classes(&slices, 0);
                            lbl.write_stack(&fpath)?;
                            let sz = fs::metadata(&fpath)?.len();
                            ctx.budget.charge_emit(sz)?;
                            let (sha, _) = crate::artifacts::sha256_file(&fpath)?;
                            let _ = write_meta(
                                &fpath,
                                &ArtifactMeta {
                                    schema: META_SCHEMA.into(),
                                    artifact: fname.clone(),
                                    sha256: sha,
                                    byte_size: sz,
                                    created_utc_s: now_utc_s(),
                                    tmv_version: crate::cli::VERSION.into(),
                                    tool: "script.run".into(),
                                    role: ArtifactRole::Labels,
                                    non_default_config: true,
                                    resolved_params: json!({
                                        "scriptSha256": plan.script_sha256,
                                        "paramsSha256": plan.params_sha256,
                                        "resultId": result_id,
                                        "sandboxLevel": req.sandbox_level,
                                        "evidenceLineage": "user_derived",
                                    }),
                                    parents: parents.clone(),
                                    frame: Some(frame.clone()),
                                    hardware: None,
                                    seconds: None,
                                    pipeline_dag: None,
                                    warnings: vec![],
                                    metrics: json!({}),
                                },
                            );
                            emitted_files.insert(name.clone(), target_dir.join(&fname).to_string_lossy().into_owned());
                        }
                        Val::Seeds(sf) => {
                            let fname = format!("{name}.tmvseed");
                            let fpath = stage_dir.join(&fname);
                            let sha = sf.write(&fpath)?;
                            let sz = fs::metadata(&fpath)?.len();
                            ctx.budget.charge_emit(sz)?;
                            let _ = write_meta(
                                &fpath,
                                &ArtifactMeta {
                                    schema: META_SCHEMA.into(),
                                    artifact: fname.clone(),
                                    sha256: sha,
                                    byte_size: sz,
                                    created_utc_s: now_utc_s(),
                                    tmv_version: crate::cli::VERSION.into(),
                                    tool: "script.run".into(),
                                    role: ArtifactRole::Report,
                                    non_default_config: true,
                                    resolved_params: json!({
                                        "scriptSha256": plan.script_sha256,
                                        "resultId": result_id,
                                        "sandboxLevel": req.sandbox_level,
                                        "evidenceLineage": "user_derived",
                                    }),
                                    parents: parents.clone(),
                                    frame: None,
                                    hardware: None,
                                    seconds: None,
                                    pipeline_dag: None,
                                    warnings: vec![],
                                    metrics: json!({ "seedCount": sf.seeds.len() }),
                                },
                            );
                            emitted_files.insert(name.clone(), target_dir.join(&fname).to_string_lossy().into_owned());
                        }
                        Val::Table(tbl) => {
                            let fname = format!("{name}.csv");
                            let fpath = stage_dir.join(&fname);
                            let csv = tbl.to_csv();
                            ctx.budget.charge_emit(csv.len() as u64)?;
                            atomic_write_bytes(&fpath, csv.as_bytes())?;
                            emitted_files.insert(name.clone(), target_dir.join(&fname).to_string_lossy().into_owned());
                        }
                        Val::Png { bytes, .. } => {
                            let fname = format!("{name}.png");
                            let fpath = stage_dir.join(&fname);
                            ctx.budget.charge_emit(bytes.len() as u64)?;
                            atomic_write_bytes(&fpath, bytes)?;
                            emitted_files.insert(name.clone(), target_dir.join(&fname).to_string_lossy().into_owned());
                        }
                        _ => {}
                    }
                }
                let manifest = json!({
                    "schema": "tmv-script-result-v1",
                    "resultId": result_id,
                    "scriptSha256": plan.script_sha256,
                    "paramsSha256": plan.params_sha256,
                    "sandboxLevel": req.sandbox_level,
                    "evidenceLineage": "user_derived",
                    "inputs": input_shas,
                    "files": emitted_files,
                    "createdUtcS": now_utc_s(),
                });
                atomic_write_json(&stage_dir.join("manifest.json"), &manifest, true)?;
                Ok(())
            })();

            if let Err(e) = stage_res {
                let _ = fs::remove_dir_all(&stage_dir);
                return Err(e);
            }
            if let Err(e) = fs::rename(&stage_dir, &target_dir) {
                let _ = fs::remove_dir_all(&stage_dir);
                bail!("atomic publish `{}` -> `{}` failed: {e}", stage_dir.display(), target_dir.display());
            }
        }
        final_result_dir = Some(target_dir);
    }

    // Populate in-memory pipeline output slots and structured summaries
    for (name, val, _) in emitted {
        match val {
            Val::Labels { data, frame, .. } => {
                let nz = data.iter().filter(|&&v| v != 0).count();
                summaries.insert(name.clone(), json!({ "type": "Labels<u16>", "nonzeroVoxels": nz }));
                out_slots.insert(name, SlotValue::Labels { data: (*data).clone(), frame });
            }
            Val::Seeds(sf) => {
                summaries.insert(name.clone(), sf.dump_summary(5));
                out_slots.insert(name, SlotValue::Json(sf.dump_summary(10)));
            }
            Val::Table(tbl) => {
                summaries.insert(name.clone(), tbl.to_json_preview(12));
                out_slots.insert(name, SlotValue::ObjTable(tbl));
            }
            Val::Objects(o) => {
                summaries.insert(name.clone(), json!({ "type": "ObjectMap", "nObjects": o.n_objects }));
                out_slots.insert(name, SlotValue::ObjectMap(o));
            }
            Val::Surfels(s) => {
                summaries.insert(name.clone(), json!({ "type": "SurfelSet", "nSurfels": s.surfels.len() }));
                out_slots.insert(name, SlotValue::SurfelSet(s));
            }
            Val::Mask { data, frame } => {
                let cnt = data.iter().filter(|&&b| b).count();
                summaries.insert(name.clone(), json!({ "type": "Mask<bool>", "trueVoxels": cnt }));
                out_slots.insert(name, SlotValue::Mask { data: (*data).clone(), frame });
            }
            Val::Png { bytes, width, height, metrics } => {
                use base64::Engine;
                let saved = emitted_files.get(&name).cloned();
                let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
                inline_png = Some(json!({ "base64": b64, "width": width, "height": height, "savedPath": saved, "metrics": metrics }));
                summaries.insert(name.clone(), json!({ "type": "PngImage", "width": width, "height": height, "bytes": bytes.len(), "metrics": metrics }));
                out_slots.insert(name, SlotValue::Png { bytes, width, height, saved_path: saved, metrics });
            }
            Val::Volume { data, frame, .. } => {
                out_slots.insert(name, SlotValue::Volume { data: F32Buf::Ram((*data).clone()), frame });
            }
            _ => {}
        }
    }

    let res = RecipeRunResult {
        ok: true,
        dry_run: false,
        script_sha256: plan.script_sha256.clone(),
        params_sha256: plan.params_sha256.clone(),
        result_id: Some(result_id),
        result_dir: final_result_dir.map(|p| p.to_string_lossy().into_owned()),
        sandbox_level: req.sandbox_level,
        idempotent_hit,
        seconds: (t0.elapsed().as_secs_f64() * 1000.0).round() / 1000.0,
        weighted_vox_ops: ctx.budget.weighted_vox_ops,
        emitted_files,
        summaries,
        inline_png,
    };
    Ok((res, out_slots))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autoseg::lumen::geom_region;

    #[test]
    fn golden_1_executes_end_to_end_atomically_and_preserves_tmv_materials() {
        let tmp = tempfile::tempdir().unwrap();
        let out_dir = tmp.path().join("out");
        let wp = WritePolicy::from_startup(vec![tmp.path().to_path_buf()], Some(tmp.path().to_path_buf())).unwrap();
        let rp = ReadPolicy::confined(vec![tmp.path().to_path_buf()]).unwrap();

        // Build synthetic 80x80x48 volume (20 Å/px = 2 nm/px): 1 filled tubular membrane + 1 empty spherical vesicle!
        let frame = VolumeFrame::isotropic([80, 80, 48], 20.0, true);
        let [nx, ny, nz] = frame.dims;
        let mut vol = vec![0.0f32; nx * ny * nz];
        let mut lbl_data = vec![0u16; nx * ny * nz];
        let mut in_mask = vec![false; nx * ny * nz];
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let idx = (z * ny + y) * nx + x;
                    let r_cyl = ((y as f64 - 28.0).powi(2) + (z as f64 - 24.0).powi(2)).sqrt();
                    let in_x = x >= 10 && x <= 70;
                    let r_ves = ((x as f64 - 52.0).powi(2) + (y as f64 - 58.0).powi(2) + (z as f64 - 24.0).powi(2)).sqrt();
                    if in_x && (r_cyl - 9.0).abs() <= 1.2 {
                        lbl_data[idx] = 1;
                        vol[idx] = -2.0;
                    } else if in_x && r_cyl < 7.8 {
                        in_mask[idx] = true;
                        vol[idx] = if (x + y * 3 + z * 5) % 2 == 0 { 2.0 } else { -2.0 };
                    } else if (r_ves - 7.0).abs() <= 1.2 {
                        lbl_data[idx] = 1;
                        vol[idx] = -2.0;
                    } else if r_ves < 5.8 {
                        in_mask[idx] = true;
                        vol[idx] = 0.0;
                    } else {
                        vol[idx] = if (x + y + z) % 2 == 0 { 0.05 } else { -0.05 };
                    }
                }
            }
        }
        // Save volume and labeled TIFF with `tmv_materials=`
        let vol_path = tmp.path().join("synth.mrc");
        crate::tomo::output::write_mrc(&vol_path.to_string_lossy(), &vol, [nx, ny, nz], 20.0, false).unwrap();
        let lbl_path = tmp.path().join("synth_seg.tif");
        let mut lbl = Labels::new(nx, ny, nz);
        lbl.material_label("膜", [0, 158, 115]);
        let plane = nx * ny;
        let slices: Vec<(usize, Vec<u16>)> = (0..nz).map(|z| (z, lbl_data[z * plane..(z + 1) * plane].to_vec())).collect();
        lbl.apply_classes(&slices, 0);
        lbl.write_stack(&lbl_path).unwrap();

        let anc = geom_region(&in_mask, [nx, ny, nz], [20.0; 3], [0.0; 3]);
        let mut wired = HashMap::new();
        wired.insert("anchor".into(), SlotValue::AnchorRegion(Arc::new(anc)));
        let mut named = BTreeMap::new();
        named.insert("vol".into(), vol_path.to_string_lossy().into_owned());
        named.insert("labels".into(), lbl_path.to_string_lossy().into_owned());

        let recipe = r#"
P = params(d_min=20nm, d_max=60nm, elong=1.8, len_min=80nm,
           neck=10nm, max_dist=10nm, border_xy=6nm, patch=40nm)
core   = frame.interior(inp.labels, xy_border=P.border_xy)
raw_m  = labels.material(inp.labels, "膜") & core
in_m   = anchor.state(inp.anchor, "Inside") & core
out_m  = anchor.state(inp.anchor, "Outside") & core
lum0   = obj.cc(in_m, conn=6, min_vol=1e3nm3)
lum    = obj.split_necks(lum0, min_neck=P.neck)
lt     = obj.measure(lum, features=["volume", "pca", "edt_ridge_diam", "border"])
tubes  = tbl.filter(lt, not lt.touch_z and lt.edt_ridge_diam_nm >= P.d_min
                        and lt.edt_ridge_diam_nm <= P.d_max
                        and lt.elongation >= P.elong and lt.axis_extent_nm >= P.len_min)
assert tbl.count(tubes) == 1, "expected exactly 1 tube"
lum_t  = obj.keep(lum, tubes)
mem_t  = obj.assign(raw_m, to_objs=lum_t, max_dist=P.max_dist, seam_mode="none")
sf0    = surf.extract(mem_t, spacing=6nm, pca_radius=8nm, flat_max=0.7)
sf1    = surf.orient_runs(sf0, knn=10, split_cos=0.4)
excl   = raw_m | in_m
g_tbl  = surf.side_vote(sf1, ref_objs=lum_t, outside_mask=out_m, offsets_nm=[6nm, 10nm])
p_tbl  = surf.contrast(sf1, vol=inp.vol, offsets_nm=[6nm, 10nm], stat="energy",
                       expect_inside="higher", excl_mask=excl, patch_size_nm=P.patch)
runs   = tbl.join(g_tbl, p_tbl, on="run")
ok     = tbl.filter(runs, runs.n_patches >= 2 and runs.geom_sign == runs.phys_sign)
sf_ok  = surf.apply_orientation(sf1, ok)
keep_o = surf.to_voxels(sf_ok, obj_map=mem_t, max_dist=8nm)
clean  = labels.rewrite(inp.labels, material="膜", keep_objs=keep_o)
emit("clean", clean)
emit("seeds", sta.seeds(sf_ok, min_spacing=8nm))
emit("runs", runs)
emit("qc", qc.overlay(inp.vol, kept_mask=obj.mask(keep_o), rejected_mask=raw_m & ~obj.mask(keep_o), lumen_mask=obj.mask(lum_t), arrows=sf_ok, planes=["xy", "xz"]))
"#;

        let req = RecipeRunRequest {
            recipe: Some(recipe.into()),
            recipe_sha: None,
            named_inputs: named,
            wired_inputs: wired,
            params: None,
            out_dir: Some(out_dir.clone()),
            dry_run: false,
            sandbox_level: SandboxLevel::ProcessOnly,
        };
        let (res, _slots) = execute_recipe(&req, &wp, &rp).unwrap();
        assert!(res.ok);
        assert!(!res.idempotent_hit);
        let clean_path = Path::new(&res.emitted_files["clean"]);
        let seeds_path = Path::new(&res.emitted_files["seeds"]);
        let qc_path = Path::new(&res.emitted_files["qc"]);
        assert!(clean_path.exists());
        assert!(seeds_path.exists());
        assert!(qc_path.exists());

        // Verify `tmv_materials=` preserved verbatim in rewritten TIFF!
        let reloaded = Labels::load(clean_path, nx, ny, nz).unwrap();
        assert_eq!(reloaded.materials.len(), 1);
        assert_eq!(reloaded.materials[0].name, "膜");

        // Verify `.tmvseed` decodes cleanly and has oriented seeds!
        let sf = SeedFile::read(seeds_path).unwrap();
        assert!(sf.seeds.len() >= 10, "seeds={}", sf.seeds.len());

        // Re-running with identical inputs/recipe/params returns idempotently!
        let (res2, _) = execute_recipe(&req, &wp, &rp).unwrap();
        assert!(res2.idempotent_hit);
        assert_eq!(res2.result_id, res.result_id);
    }
}
