//! Single-source-of-truth API registry for `TMS-1` (`script/registry.rs`).
//! Drives static type checking (`compiler.rs`), `tmv_help(topic="script_api")`, and CI Golden tests.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Physical unit dimension vector `(nm^nm_pow, rad^rad_pow, sd^sd_pow)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PhysDim {
    pub nm_pow: i8,
    pub rad_pow: i8,
    pub sd_pow: i8,
}

impl PhysDim {
    pub const SCALAR: Self = Self { nm_pow: 0, rad_pow: 0, sd_pow: 0 };
    pub const NM: Self = Self { nm_pow: 1, rad_pow: 0, sd_pow: 0 };
    pub const NM2: Self = Self { nm_pow: 2, rad_pow: 0, sd_pow: 0 };
    pub const NM3: Self = Self { nm_pow: 3, rad_pow: 0, sd_pow: 0 };
    pub const INV_NM: Self = Self { nm_pow: -1, rad_pow: 0, sd_pow: 0 };
    pub const RAD: Self = Self { nm_pow: 0, rad_pow: 1, sd_pow: 0 };
    pub const SD: Self = Self { nm_pow: 0, rad_pow: 0, sd_pow: 1 };

    pub fn label(self) -> &'static str {
        match (self.nm_pow, self.rad_pow, self.sd_pow) {
            (0, 0, 0) => "Scalar",
            (1, 0, 0) => "Length(nm)",
            (2, 0, 0) => "Area(nm2)",
            (3, 0, 0) => "Volume(nm3)",
            (-1, 0, 0) => "Curvature(1/nm)",
            (0, 1, 0) => "Angle(rad)",
            (0, 0, 1) => "Score(sd)",
            _ => "CompoundUnit",
        }
    }
}

/// Static handle & scalar types in `TMS-1`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TmsType {
    /// Any handle that carries a `VolumeFrame` (`VolumeF32 | LabelsU16 | AnchorRegion | MaskBool | ObjectMap`).
    AnyFramed,
    /// Any arrow-bearing handle (`SurfelSet | SeedFile`).
    AnyArrows,
    /// Any emittable handle (`LabelsU16 | SeedFile | ObjTable | PngImage | MaskBool | ObjectMap | SurfelSet`).
    AnyEmittable,
    VolumeF32,
    LabelsU16,
    AnchorRegion,
    MaskBool,
    ObjectMap,
    ObjTable,
    SurfelSet,
    SeedFile,
    PngImage,
    Bool,
    Int,
    Str,
    Qty(PhysDim),
    List(Box<TmsType>),
    /// Row predicate expression evaluated inside `tbl.filter` / `tbl.with_col`.
    RowExpr,
}

impl TmsType {
    pub fn as_str(&self) -> String {
        match self {
            Self::AnyFramed => "FramedHandle".into(),
            Self::AnyArrows => "SurfelSet|SeedFile".into(),
            Self::AnyEmittable => "EmittableHandle".into(),
            Self::VolumeF32 => "Volume<f32>".into(),
            Self::LabelsU16 => "Labels<u16>".into(),
            Self::AnchorRegion => "AnchorRegion".into(),
            Self::MaskBool => "Mask<bool>".into(),
            Self::ObjectMap => "ObjectMap".into(),
            Self::ObjTable => "ObjTable".into(),
            Self::SurfelSet => "SurfelSet".into(),
            Self::SeedFile => "SeedFile".into(),
            Self::PngImage => "PngImage".into(),
            Self::Bool => "Bool".into(),
            Self::Int => "Int".into(),
            Self::Str => "Str".into(),
            Self::Qty(d) => d.label().into(),
            Self::List(inner) => format!("List<{}>", inner.as_str()),
            Self::RowExpr => "RowExpr".into(),
        }
    }

    pub fn matches_expected(&self, expected: &Self) -> bool {
        if self == expected {
            return true;
        }
        match (self, expected) {
            (
                Self::VolumeF32 | Self::LabelsU16 | Self::AnchorRegion | Self::MaskBool | Self::ObjectMap,
                Self::AnyFramed,
            ) => true,
            (Self::SurfelSet | Self::SeedFile, Self::AnyArrows) => true,
            (
                Self::LabelsU16
                | Self::SeedFile
                | Self::ObjTable
                | Self::PngImage
                | Self::MaskBool
                | Self::ObjectMap
                | Self::SurfelSet,
                Self::AnyEmittable,
            ) => true,
            // Integer literal promotes cleanly to dimensionless Scalar
            (Self::Int, Self::Qty(d)) if *d == PhysDim::SCALAR => true,
            (Self::List(a), Self::List(b)) => a.matches_expected(b),
            _ => false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TmsParamSpec {
    pub name: &'static str,
    pub ty: TmsType,
    pub required: bool,
    pub positional: bool,
}

#[derive(Clone, Debug)]
pub struct TmsOpSpec {
    pub name: &'static str,
    pub category: &'static str,
    pub summary: &'static str,
    /// Relative voxel-pass weight for static 3D budget accounting.
    pub vox_weight: u32,
    pub params: Vec<TmsParamSpec>,
    pub ret: TmsType,
    /// Statically guaranteed output table columns (when `ret == TmsType::ObjTable`).
    pub out_cols: &'static [(&'static str, &'static str)],
}

fn p_req(name: &'static str, ty: TmsType) -> TmsParamSpec {
    TmsParamSpec { name, ty, required: true, positional: true }
}
fn p_opt(name: &'static str, ty: TmsType) -> TmsParamSpec {
    TmsParamSpec { name, ty, required: false, positional: true }
}
fn p_kw_req(name: &'static str, ty: TmsType) -> TmsParamSpec {
    TmsParamSpec { name, ty, required: true, positional: false }
}
fn p_kw(name: &'static str, ty: TmsType) -> TmsParamSpec {
    TmsParamSpec { name, ty, required: false, positional: false }
}

/// Complete single-source machine registry for `TMS-1` built-ins.
pub fn tms_api_registry() -> Vec<TmsOpSpec> {
    vec![
        // --- Frame, Labels & Anchor ---
        TmsOpSpec {
            name: "frame.interior",
            category: "frame",
            summary: "Boolean interior mask excluding physical XY/Z border margins (ceiling-rounded to pixels).",
            vox_weight: 2,
            params: vec![
                p_req("x", TmsType::AnyFramed),
                p_opt("xy_border", TmsType::Qty(PhysDim::NM)),
                p_kw("z_border", TmsType::Qty(PhysDim::NM)),
            ],
            ret: TmsType::MaskBool,
            out_cols: &[],
        },
        TmsOpSpec {
            name: "labels.material",
            category: "labels",
            summary: "Extract binary mask for a named or numeric material from a 16-bit label stack.",
            vox_weight: 2,
            params: vec![p_req("labels", TmsType::LabelsU16), p_req("name", TmsType::Str)],
            ret: TmsType::MaskBool,
            out_cols: &[],
        },
        TmsOpSpec {
            name: "labels.rewrite",
            category: "labels",
            summary: "Rewrite one named material using keep_objs while preserving all other materials & tmv_materials= verbatim.",
            vox_weight: 4,
            params: vec![
                p_req("labels", TmsType::LabelsU16),
                p_kw_req("material", TmsType::Str),
                p_kw_req("keep_objs", TmsType::ObjectMap),
            ],
            ret: TmsType::LabelsU16,
            out_cols: &[],
        },
        TmsOpSpec {
            name: "anchor.state",
            category: "anchor",
            summary: "Extract Inside, Outside, or Unknown boolean mask from a 3-state AnchorRegion.",
            vox_weight: 2,
            params: vec![p_req("anchor", TmsType::AnchorRegion), p_req("state", TmsType::Str)],
            ret: TmsType::MaskBool,
            out_cols: &[],
        },
        // --- Object extraction, neck split, measurement & assignment ---
        TmsOpSpec {
            name: "obj.cc",
            category: "obj",
            summary: "Deterministic 3D connected components (6 or 26 conn) filtered by minimum physical volume.",
            vox_weight: 8,
            params: vec![
                p_req("mask", TmsType::MaskBool),
                p_kw("conn", TmsType::Int),
                p_kw("min_vol", TmsType::Qty(PhysDim::NM3)),
            ],
            ret: TmsType::ObjectMap,
            out_cols: &[],
        },
        TmsOpSpec {
            name: "obj.split_necks",
            category: "obj",
            summary: "Split objects joined by narrow constrictions (< min_neck) using bbox-local exact 3D EDT.",
            vox_weight: 16,
            params: vec![
                p_req("objs", TmsType::ObjectMap),
                p_kw_req("min_neck", TmsType::Qty(PhysDim::NM)),
            ],
            ret: TmsType::ObjectMap,
            out_cols: &[],
        },
        TmsOpSpec {
            name: "obj.measure",
            category: "obj",
            summary: "Measure deterministic 3D morphology (bbox-local EDT ridge diameter, PC1 p1-p99 extent, elongation, sphericity, split border touch).",
            vox_weight: 16,
            params: vec![
                p_req("objs", TmsType::ObjectMap),
                p_kw("features", TmsType::List(Box::new(TmsType::Str))),
                p_kw("vol", TmsType::VolumeF32),
                p_kw("anchor", TmsType::AnchorRegion),
            ],
            ret: TmsType::ObjTable,
            out_cols: &[
                ("id", "Int"),
                ("voxels", "Int"),
                ("vol_nm3", "Volume(nm3)"),
                ("deq_nm", "Length(nm)"),
                ("centroid_x_nm", "Length(nm)"),
                ("centroid_y_nm", "Length(nm)"),
                ("centroid_z_nm", "Length(nm)"),
                ("axis_extent_nm", "Length(nm)"),
                ("length_is_lower_bound", "Bool"),
                ("elongation", "Scalar"),
                ("flatness", "Scalar"),
                ("edt_ridge_diam_nm", "Length(nm)"),
                ("surface_area_nm2", "Area(nm2)"),
                ("sphericity", "Scalar"),
                ("closed", "Bool"),
                ("touch_xy", "Bool"),
                ("touch_z", "Bool"),
                ("touch_roi", "Bool"),
                ("vol_mean", "Scalar"),
                ("vol_std", "Scalar"),
                ("anchor_inside_frac", "Scalar"),
            ],
        },
        TmsOpSpec {
            name: "obj.keep",
            category: "obj",
            summary: "Retain only object IDs present in table `tbl`.",
            vox_weight: 4,
            params: vec![p_req("objs", TmsType::ObjectMap), p_req("tbl", TmsType::ObjTable)],
            ret: TmsType::ObjectMap,
            out_cols: &[],
        },
        TmsOpSpec {
            name: "obj.mask",
            category: "obj",
            summary: "Convert non-zero voxels of ObjectMap to Mask<bool>.",
            vox_weight: 2,
            params: vec![p_req("objs", TmsType::ObjectMap)],
            ret: TmsType::MaskBool,
            out_cols: &[],
        },
        TmsOpSpec {
            name: "obj.filled",
            category: "obj",
            summary: "Fill enclosed interior holes of every object within its padded bbox.",
            vox_weight: 10,
            params: vec![p_req("objs", TmsType::ObjectMap)],
            ret: TmsType::ObjectMap,
            out_cols: &[],
        },
        TmsOpSpec {
            name: "obj.assign",
            category: "obj",
            summary: "Z-slab + halo exact truncated 3D Feature Transform assigning mask voxels to nearest object owner within max_dist.",
            vox_weight: 18,
            params: vec![
                p_req("mem_mask", TmsType::MaskBool),
                p_kw_req("to_objs", TmsType::ObjectMap),
                p_kw_req("max_dist", TmsType::Qty(PhysDim::NM)),
                p_kw("seam_mode", TmsType::Str),
            ],
            ret: TmsType::ObjectMap,
            out_cols: &[],
        },
        TmsOpSpec {
            name: "obj.dist",
            category: "obj",
            summary: "Compute exact closest surface point pairs (p_src_nm, p_dst_nm, dist_nm) between two ObjectMaps.",
            vox_weight: 12,
            params: vec![
                p_req("src_objs", TmsType::ObjectMap),
                p_req("dst_objs", TmsType::ObjectMap),
                p_kw("max_gap", TmsType::Qty(PhysDim::NM)),
            ],
            ret: TmsType::ObjTable,
            out_cols: &[
                ("pair_id", "Int"),
                ("src_id", "Int"),
                ("dst_id", "Int"),
                ("p_src_x_nm", "Length(nm)"),
                ("p_src_y_nm", "Length(nm)"),
                ("p_src_z_nm", "Length(nm)"),
                ("p_dst_x_nm", "Length(nm)"),
                ("p_dst_y_nm", "Length(nm)"),
                ("p_dst_z_nm", "Length(nm)"),
                ("src_cx_nm", "Length(nm)"),
                ("src_cy_nm", "Length(nm)"),
                ("src_cz_nm", "Length(nm)"),
                ("dist_nm", "Length(nm)"),
            ],
        },
        TmsOpSpec {
            name: "obj.nesting",
            category: "obj",
            summary: "Detect objects enclosed inside another object's filled interior.",
            vox_weight: 12,
            params: vec![
                p_req("objs", TmsType::ObjectMap),
                p_kw("min_frac", TmsType::Qty(PhysDim::SCALAR)),
            ],
            ret: TmsType::ObjTable,
            out_cols: &[("inner_id", "Int"), ("outer_id", "Int"), ("nested_frac", "Scalar")],
        },
        // --- Surface, Run Orientation & Dual Polarity ---
        TmsOpSpec {
            name: "surf.extract",
            category: "surf",
            summary: "Extract sheet surfels with local PCA normals & flatness guard per object owner.",
            vox_weight: 12,
            params: vec![
                p_req("objs", TmsType::ObjectMap),
                p_kw("spacing", TmsType::Qty(PhysDim::NM)),
                p_kw("pca_radius", TmsType::Qty(PhysDim::NM)),
                p_kw("flat_max", TmsType::Qty(PhysDim::SCALAR)),
            ],
            ret: TmsType::SurfelSet,
            out_cols: &[],
        },
        TmsOpSpec {
            name: "surf.orient_runs",
            category: "surf",
            summary: "Reference-free MST normal propagation with mandatory non-tree kNN sign-conflict check, pinning candidate normal n0 per run.",
            vox_weight: 8,
            params: vec![
                p_req("sf", TmsType::SurfelSet),
                p_kw("knn", TmsType::Int),
                p_kw("split_cos", TmsType::Qty(PhysDim::SCALAR)),
            ],
            ret: TmsType::SurfelSet,
            out_cols: &[],
        },
        TmsOpSpec {
            name: "surf.side_vote",
            category: "surf",
            summary: "Vote geometric Inside/Outside polarity strictly against pinned candidate normal +-n0.",
            vox_weight: 6,
            params: vec![
                p_req("sf", TmsType::SurfelSet),
                p_kw_req("ref_objs", TmsType::ObjectMap),
                p_kw_req("outside_mask", TmsType::MaskBool),
                p_kw("offsets_nm", TmsType::List(Box::new(TmsType::Qty(PhysDim::NM)))),
            ],
            ret: TmsType::ObjTable,
            out_cols: &[
                ("run", "Int"),
                ("owner_id", "Int"),
                ("n_surfels", "Int"),
                ("geom_sign", "Int"),
                ("geom_coherence", "Scalar"),
                ("geom_coverage", "Scalar"),
                ("non_tree_conflict", "Scalar"),
            ],
        },
        TmsOpSpec {
            name: "surf.contrast",
            category: "surf",
            summary: "Vote physical contrast polarity against pinned +-n0 using >=40nm independent spatial patches & excl_mask.",
            vox_weight: 10,
            params: vec![
                p_req("sf", TmsType::SurfelSet),
                p_kw_req("vol", TmsType::VolumeF32),
                p_kw("offsets_nm", TmsType::List(Box::new(TmsType::Qty(PhysDim::NM)))),
                p_kw("stat", TmsType::Str),
                p_kw("expect_inside", TmsType::Str),
                p_kw("excl_mask", TmsType::MaskBool),
                p_kw("patch_size_nm", TmsType::Qty(PhysDim::NM)),
                p_kw("contrast_polarity", TmsType::Int),
            ],
            ret: TmsType::ObjTable,
            out_cols: &[
                ("run", "Int"),
                ("n_patches", "Int"),
                ("patch_agree", "Scalar"),
                ("effect_size", "Scalar"),
                ("phys_sign", "Int"),
                ("t_stat", "Scalar"),
            ],
        },
        TmsOpSpec {
            name: "surf.apply_orientation",
            category: "surf",
            summary: "Keep approved runs from table `ok` and apply single unified flip where geom_sign == -1 -> Inside->Outside.",
            vox_weight: 2,
            params: vec![p_req("sf", TmsType::SurfelSet), p_req("ok", TmsType::ObjTable)],
            ret: TmsType::SurfelSet,
            out_cols: &[],
        },
        TmsOpSpec {
            name: "surf.curvature",
            category: "surf",
            summary: "Estimate local principal curvatures (k1_inv_nm, k2_inv_nm) on surfels.",
            vox_weight: 6,
            params: vec![
                p_req("sf", TmsType::SurfelSet),
                p_kw("radius", TmsType::Qty(PhysDim::NM)),
            ],
            ret: TmsType::SurfelSet,
            out_cols: &[],
        },
        TmsOpSpec {
            name: "surf.patch_agg",
            category: "surf",
            summary: "Aggregate surfel curvatures and counts into physical patches.",
            vox_weight: 4,
            params: vec![
                p_req("sf", TmsType::SurfelSet),
                p_kw("patch_size_nm", TmsType::Qty(PhysDim::NM)),
            ],
            ret: TmsType::ObjTable,
            out_cols: &[
                ("patch_id", "Int"),
                ("run", "Int"),
                ("owner_id", "Int"),
                ("n_surfels", "Int"),
                ("k1_inv_nm", "Curvature(1/nm)"),
                ("k2_inv_nm", "Curvature(1/nm)"),
            ],
        },
        TmsOpSpec {
            name: "surf.to_voxels",
            category: "surf",
            summary: "Project kept surfels back onto an ObjectMap within physical max_dist.",
            vox_weight: 6,
            params: vec![
                p_req("sf", TmsType::SurfelSet),
                p_kw_req("obj_map", TmsType::ObjectMap),
                p_kw("max_dist", TmsType::Qty(PhysDim::NM)),
            ],
            ret: TmsType::ObjectMap,
            out_cols: &[],
        },
        // --- Volume Segment Sampling ---
        TmsOpSpec {
            name: "vol.sample_segment",
            category: "vol",
            summary: "Sample 1D density profiles along closest-point segments from obj.dist.",
            vox_weight: 4,
            params: vec![
                p_req("vol", TmsType::VolumeF32),
                p_req("pairs", TmsType::ObjTable),
                p_kw("step_nm", TmsType::Qty(PhysDim::NM)),
            ],
            ret: TmsType::ObjTable,
            out_cols: &[("pair_id", "Int"), ("offset_nm", "Length(nm)"), ("value", "Scalar")],
        },
        // --- Table Operations ---
        TmsOpSpec {
            name: "tbl.filter",
            category: "tbl",
            summary: "Filter ObjTable rows using a physical-unit-checked boolean column predicate.",
            vox_weight: 1,
            params: vec![p_req("tbl", TmsType::ObjTable), p_req("pred", TmsType::RowExpr)],
            ret: TmsType::ObjTable,
            out_cols: &[],
        },
        TmsOpSpec {
            name: "tbl.count",
            category: "tbl",
            summary: "Return integer row count of an ObjTable.",
            vox_weight: 1,
            params: vec![p_req("tbl", TmsType::ObjTable)],
            ret: TmsType::Int,
            out_cols: &[],
        },
        TmsOpSpec {
            name: "tbl.join",
            category: "tbl",
            summary: "Inner hash-join two ObjTables on key column with pre-allocation row budget enforcement.",
            vox_weight: 2,
            params: vec![
                p_req("left", TmsType::ObjTable),
                p_req("right", TmsType::ObjTable),
                p_kw_req("on", TmsType::Str),
            ],
            ret: TmsType::ObjTable,
            out_cols: &[],
        },
        TmsOpSpec {
            name: "tbl.top_k",
            category: "tbl",
            summary: "Select top-K rows ordered deterministically by column.",
            vox_weight: 1,
            params: vec![
                p_req("tbl", TmsType::ObjTable),
                p_kw_req("by", TmsType::Str),
                p_kw_req("k", TmsType::Int),
                p_kw("desc", TmsType::Bool),
            ],
            ret: TmsType::ObjTable,
            out_cols: &[],
        },
        TmsOpSpec {
            name: "tbl.group_agg",
            category: "tbl",
            summary: "Group ObjTable by key column and compute counts and column means.",
            vox_weight: 2,
            params: vec![p_req("tbl", TmsType::ObjTable), p_kw_req("by", TmsType::Str)],
            ret: TmsType::ObjTable,
            out_cols: &[],
        },
        // --- STA Seeds & QC Overlay ---
        TmsOpSpec {
            name: "sta.seeds",
            category: "sta",
            summary: "Export oriented SurfelSet to canonical TMVSEED1 SeedFile with deterministic min_spacing Poisson thinning.",
            vox_weight: 4,
            params: vec![
                p_req("sf", TmsType::SurfelSet),
                p_kw("min_spacing", TmsType::Qty(PhysDim::NM)),
                p_kw("size", TmsType::Qty(PhysDim::NM)),
            ],
            ret: TmsType::SeedFile,
            out_cols: &[],
        },
        TmsOpSpec {
            name: "sta.seeds_from_pairs",
            category: "sta",
            summary: "Export oriented radial/contact seeds from obj.dist pairs to TMVSEED1 SeedFile.",
            vox_weight: 2,
            params: vec![
                p_req("pairs", TmsType::ObjTable),
                p_kw("origin", TmsType::Str),
                p_kw("axis", TmsType::Str),
            ],
            ret: TmsType::SeedFile,
            out_cols: &[],
        },
        TmsOpSpec {
            name: "qc.overlay",
            category: "qc",
            summary: "Render pure-Rust Okabe-Ito XY/XZ QC overlay PNG with kept/rejected/lumen masks and orientation arrows.",
            vox_weight: 4,
            params: vec![
                p_req("vol", TmsType::VolumeF32),
                p_kw("kept_mask", TmsType::MaskBool),
                p_kw("rejected_mask", TmsType::MaskBool),
                p_kw("lumen_mask", TmsType::MaskBool),
                p_kw("arrows", TmsType::AnyArrows),
                p_kw("planes", TmsType::List(Box::new(TmsType::Str))),
            ],
            ret: TmsType::PngImage,
            out_cols: &[],
        },
    ]
}

pub const TMS_API_REGISTRY: &str = "script/registry.rs";

pub fn find_tms_op(name: &str) -> Option<TmsOpSpec> {
    tms_api_registry().into_iter().find(|op| op.name == name)
}

/// Machine-readable documentation for `tmv_help(topic="script_api")`, generated from the
/// exact same `tms_api_registry()` table that drives `compiler.rs`!
pub fn render_script_api_docs() -> Value {
    let ops: Vec<Value> = tms_api_registry()
        .into_iter()
        .map(|op| {
            let sig: Vec<String> = op
                .params
                .iter()
                .map(|p| {
                    let opt = if p.required { "" } else { "?" };
                    format!("{}{opt}: {}", p.name, p.ty.as_str())
                })
                .collect();
            json!({
                "name": op.name,
                "category": op.category,
                "signature": format!("{}({}) -> {}", op.name, sig.join(", "), op.ret.as_str()),
                "summary": op.summary,
                "voxWeight": op.vox_weight,
                "outCols": op.out_cols.iter().map(|(c, t)| json!({"name": c, "type": t})).collect::<Vec<_>>(),
            })
        })
        .collect();
    json!({
        "ok": true,
        "topic": "script_api",
        "language": "TMS-1",
        "entrypoint": "tmv_op(op: \"script.run\", recipe: \"...\", named_inputs: \"{\\\"vol\\\":...}\", params: \"{}\", dry_run: true) or tmv_pipeline node",
        "units": ["nm", "ang", "nm2", "nm3", "deg", "rad", "sd", "/nm"],
        "forbiddenUnits": ["A (use ang)", "vox (use physical nm/ang)"],
        "controlFlow": {
            "allowed": ["SSA bindings", "params(...)", "assert <cond>, <msg>", "fail(<msg>)", "emit(<name>, <val>)", "compile-time static for x in [lit...] (<=16)", "params-only static if/elif/else"],
            "forbidden": ["def", "while", "data-dependent for", "import", "file path strings", "network/clock/random"]
        },
        "opCount": ops.len(),
        "operators": ops,
    })
}
