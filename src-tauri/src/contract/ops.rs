//! Strongly-typed L3 operator catalog (`OpSpec`), port types (`PortType`),
//! execution classes (`ExecClass`), internal peak-memory formulas, and native L3 tool projection.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Strongly-typed DAG port values preventing silent scientific misuse
/// (e.g. wiring raw Hessian `ScoreField` directly into Chambolle-Pock `LogOdds`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PortType {
    VolumeF32,
    ScoreFieldF32,
    LogOddsF32,
    EdgeCostF32,
    LabelsU16,
    MaskBool,
    HalfPair,
    Mesh3d,
    Transform4x4,
    Spectrum2d,
    VerifyField,
    AxisFieldU8,
    TrackSet,
    FilamentGraph,
    AnchorRegion,
    TrackTable,
    TrackSelection,
    ObjectMap,
    ObjTable,
    SurfelSet,
    JsonValue,
    PngImage,
}

impl PortType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::VolumeF32 => "Volume<f32>",
            Self::ScoreFieldF32 => "ScoreField<f32>",
            Self::LogOddsF32 => "LogOdds<f32>",
            Self::EdgeCostF32 => "EdgeCost<f32>",
            Self::LabelsU16 => "Labels<u16>",
            Self::MaskBool => "Mask<bool>",
            Self::HalfPair => "HalfPair",
            Self::Mesh3d => "Mesh3D",
            Self::Transform4x4 => "Transform4x4",
            Self::Spectrum2d => "Spectrum2D",
            Self::VerifyField => "VerifyField",
            Self::AxisFieldU8 => "AxisField<u8>",
            Self::TrackSet => "TrackSet",
            Self::FilamentGraph => "FilamentGraph",
            Self::AnchorRegion => "AnchorRegion",
            Self::TrackTable => "TrackTable",
            Self::TrackSelection => "TrackSelection",
            Self::ObjectMap => "ObjectMap",
            Self::ObjTable => "ObjTable",
            Self::SurfelSet => "SurfelSet",
            Self::JsonValue => "Json",
            Self::PngImage => "PngImage",
        }
    }
}

/// Execution footprint class for admission control & streaming spill decisions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecClass {
    Header,
    Slice,
    HaloTile,
    WholeRoi,
    WholeVolume,
}

impl ExecClass {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Header => "header",
            Self::Slice => "slice",
            Self::HaloTile => "halo_tile",
            Self::WholeRoi => "whole_roi",
            Self::WholeVolume => "whole_volume",
        }
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PortSpec {
    pub name: &'static str,
    pub port_type: PortType,
    pub required: bool,
    pub description: &'static str,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OpSpec {
    pub id: &'static str,
    pub category: &'static str,
    pub summary: &'static str,
    pub exec_class: ExecClass,
    pub needs_gpu: bool,
    /// Internal peak host memory multiplier in bytes per input voxel (e.g. Hessian = 16 B/vox).
    pub host_bytes_per_voxel: u64,
    /// Fixed overhead bytes on host (e.g. model buffers / FFT scratch).
    pub host_fixed_bytes: u64,
    /// Peak GPU VRAM estimate in bytes (0 for pure-CPU operators).
    pub gpu_peak_bytes: u64,
    pub inputs: &'static [PortSpec],
    pub outputs: &'static [PortSpec],
    pub params_hint: &'static str,
}

impl OpSpec {
    pub fn estimate_peak_bytes(&self, voxels: u64) -> (u64, u64) {
        let host = self
            .host_fixed_bytes
            .saturating_add(voxels.saturating_mul(self.host_bytes_per_voxel));
        (host, self.gpu_peak_bytes)
    }

    pub fn input_port(&self, name: &str) -> Option<&PortSpec> {
        self.inputs.iter().find(|p| p.name == name)
    }

    pub fn output_port(&self, name: &str) -> Option<&PortSpec> {
        self.outputs.iter().find(|p| p.name == name)
    }
}

const P_VOL_IN: &[PortSpec] = &[PortSpec { name: "volume", port_type: PortType::VolumeF32, required: false, description: "Input 3D float32 volume (or file path via `input`)" }];
const P_VOL_OUT: &[PortSpec] = &[PortSpec { name: "volume", port_type: PortType::VolumeF32, required: true, description: "Output 3D float32 volume" }];
const P_JSON_OUT: &[PortSpec] = &[PortSpec { name: "report", port_type: PortType::JsonValue, required: true, description: "Structured JSON result" }];
const P_TWO_VOL_IN: &[PortSpec] = &[
    PortSpec { name: "a", port_type: PortType::VolumeF32, required: false, description: "Primary / even volume (or `input`)" },
    PortSpec { name: "b", port_type: PortType::VolumeF32, required: false, description: "Secondary / odd volume (or `input_b`)" },
];
const P_SCORE_OUT: &[PortSpec] = &[PortSpec { name: "score", port_type: PortType::ScoreFieldF32, required: true, description: "Uncalibrated morphological/neural response field [0..1] (NOT log-odds!)" }];
const P_SCORE_IN: &[PortSpec] = &[PortSpec { name: "score", port_type: PortType::ScoreFieldF32, required: true, description: "ScoreField<f32> in [0..1]" }];
const P_LOGODDS_OUT: &[PortSpec] = &[PortSpec { name: "log_odds", port_type: PortType::LogOddsF32, required: true, description: "Calibrated foreground log-odds field ln(p/(1-p))" }];
const P_EDGE_OUT: &[PortSpec] = &[PortSpec { name: "edges", port_type: PortType::EdgeCostF32, required: true, description: "3D boundary edge weights for variational graph cut" }];
const P_CUT_UNARY_IN: &[PortSpec] = &[
    PortSpec { name: "log_odds_fg", port_type: PortType::LogOddsF32, required: true, description: "Calibrated LogOdds<f32> foreground prior (rejects raw ScoreField!)" },
    PortSpec { name: "edges", port_type: PortType::EdgeCostF32, required: false, description: "Optional EdgeCost<f32> boundary weights" },
];
const P_MASK_OUT: &[PortSpec] = &[PortSpec { name: "mask", port_type: PortType::MaskBool, required: true, description: "Binary 3D foreground mask" }];
const P_LABELS_OUT: &[PortSpec] = &[PortSpec { name: "labels", port_type: PortType::LabelsU16, required: true, description: "16-bit multi-class 3D label stack" }];
const P_MASK_IN: &[PortSpec] = &[PortSpec { name: "mask", port_type: PortType::MaskBool, required: false, description: "Binary 3D mask (or `labels` path)" }];
const P_EVAL_IN: &[PortSpec] = &[
    PortSpec { name: "pred", port_type: PortType::LabelsU16, required: false, description: "Predicted 16-bit labels (or `input` path)" },
    PortSpec { name: "gt", port_type: PortType::LabelsU16, required: false, description: "Ground-truth 16-bit labels (or `labels` path)" },
];
const P_VOL_AND_LABELS_IN: &[PortSpec] = &[
    PortSpec { name: "volume", port_type: PortType::VolumeF32, required: false, description: "Source 3D volume (or `input`)" },
    PortSpec { name: "labels", port_type: PortType::LabelsU16, required: false, description: "Optional 16-bit labels (or `labels` path)" },
];
const P_SAVE_LABELS_IN: &[PortSpec] = &[
    PortSpec { name: "labels", port_type: PortType::LabelsU16, required: false, description: "16-bit labels to save" },
    PortSpec { name: "mask", port_type: PortType::MaskBool, required: false, description: "Binary mask to convert to class-1 labels and save" },
];
const P_PNG_OUT: &[PortSpec] = &[
    PortSpec { name: "image", port_type: PortType::PngImage, required: true, description: "Annotated QC PNG sheet (<=1024px, <=256 KiB)" },
    PortSpec { name: "metrics", port_type: PortType::JsonValue, required: true, description: "Exact Rust visual QC measurements" },
];
const P_DUAL_WARP_OUT: &[PortSpec] = &[
    PortSpec { name: "volume", port_type: PortType::VolumeF32, required: true, description: "Axis-B volume warped into Axis-A frame" },
    PortSpec { name: "mask", port_type: PortType::MaskBool, required: true, description: "Valid overlap mask in Axis-A frame" },
];
const P_FIL_EVIDENCE_IN: &[PortSpec] = &[
    PortSpec { name: "volume", port_type: PortType::VolumeF32, required: false, description: "Canonical source volume (or `input` path)" },
    PortSpec { name: "excl", port_type: PortType::MaskBool, required: false, description: "Optional exclusion mask (membranes / microtubules)" },
];
const P_FIL_EVIDENCE_OUT: &[PortSpec] = &[
    PortSpec { name: "verify", port_type: PortType::VerifyField, required: true, description: "Unforgeable whitened DoG physical verification field" },
    PortSpec { name: "score", port_type: PortType::ScoreFieldF32, required: true, description: "Calibrated directional filament score field" },
    PortSpec { name: "axis", port_type: PortType::AxisFieldU8, required: true, description: "Compact 136-dir codebook u8 orientation field" },
];
const P_FIL_PYRAMID_OUT: &[PortSpec] = &[
    PortSpec { name: "tracks", port_type: PortType::TrackSet, required: true, description: "Immutable Detected tracks + Pillar 0 parent-child ledger" },
    PortSpec { name: "verify", port_type: PortType::VerifyField, required: true, description: "Unforgeable physical verification field" },
    PortSpec { name: "axis", port_type: PortType::AxisFieldU8, required: true, description: "Compact 136-dir codebook u8 orientation field" },
];
const P_FIL_BRIDGE_IN: &[PortSpec] = &[
    PortSpec { name: "tracks", port_type: PortType::TrackSet, required: true, description: "Immutable Detected TrackSet" },
    PortSpec { name: "verify", port_type: PortType::VerifyField, required: true, description: "Canonical VerifyField bound to same source" },
];
const P_FIL_BRIDGE_OUT: &[PortSpec] = &[
    PortSpec { name: "graph", port_type: PortType::FilamentGraph, required: true, description: "Immutable FilamentGraph with BridgeProof[] & JunctionRecord[]" },
    PortSpec { name: "report", port_type: PortType::JsonValue, required: true, description: "Summary counts of VerifiedGap / AmbiguousGap / ShortGapUntested / Undetermined" },
];
const P_GRAPH_IN: &[PortSpec] = &[
    PortSpec { name: "graph", port_type: PortType::FilamentGraph, required: true, description: "FilamentGraph" },
];
const P_GRAPH_OUT: &[PortSpec] = &[
    PortSpec { name: "graph", port_type: PortType::FilamentGraph, required: true, description: "FilamentGraph" },
];
const P_FIL_RASTER_IN: &[PortSpec] = &[
    PortSpec { name: "graph", port_type: PortType::FilamentGraph, required: true, description: "FilamentGraph to rasterize" },
    PortSpec { name: "selection", port_type: PortType::TrackSelection, required: false, description: "Optional TrackSelection filter" },
];
const P_REGION_OUT: &[PortSpec] = &[
    PortSpec { name: "region", port_type: PortType::AnchorRegion, required: true, description: "2-bit packed three-state AnchorRegion {Inside, Unknown, Outside}" },
];
const P_MEASURE_IN: &[PortSpec] = &[
    PortSpec { name: "graph", port_type: PortType::FilamentGraph, required: true, description: "FilamentGraph" },
    PortSpec { name: "region", port_type: PortType::AnchorRegion, required: true, description: "Three-state AnchorRegion" },
];
const P_TABLE_OUT: &[PortSpec] = &[
    PortSpec { name: "table", port_type: PortType::TrackTable, required: true, description: "Typed per-track physical measurements" },
];
const P_TABLE_IN: &[PortSpec] = &[
    PortSpec { name: "table", port_type: PortType::TrackTable, required: true, description: "Typed TrackTable from `fil.measure`" },
];
const P_SEL_OUT: &[PortSpec] = &[
    PortSpec { name: "selection", port_type: PortType::TrackSelection, required: true, description: "Non-destructive TrackSelection with per-track reasons" },
];
const P_REACH_IN: &[PortSpec] = &[
    PortSpec { name: "graph", port_type: PortType::FilamentGraph, required: true, description: "FilamentGraph" },
    PortSpec { name: "table", port_type: PortType::TrackTable, required: true, description: "TrackTable" },
    PortSpec { name: "seed", port_type: PortType::TrackSelection, required: true, description: "Seed TrackSelection (Unknown voxels excluded)" },
];
const P_VOL_EXPR_IN: &[PortSpec] = &[
    PortSpec { name: "a", port_type: PortType::VolumeF32, required: false, description: "Volume input bound as `a` (or `input` path)" },
    PortSpec { name: "b", port_type: PortType::VolumeF32, required: false, description: "Optional second volume input bound as `b` (or `input_b`)" },
    PortSpec { name: "s", port_type: PortType::ScoreFieldF32, required: false, description: "Optional ScoreField bound as `s`" },
    PortSpec { name: "m", port_type: PortType::MaskBool, required: false, description: "Optional Mask<bool> bound as `m` (0.0/1.0)" },
];
const P_VOL_EXPR_OUT: &[PortSpec] = &[
    PortSpec { name: "volume", port_type: PortType::VolumeF32, required: true, description: "UserDerived evaluated f32 volume (tagged EvidenceLineage::UserDerived)" },
    PortSpec { name: "mask", port_type: PortType::MaskBool, required: false, description: "Boolean mask when expression evaluates to Bool (or non-zero)" },
];
const P_VOL_AS_OUT: &[PortSpec] = &[
    PortSpec { name: "score", port_type: PortType::ScoreFieldF32, required: false, description: "Clamped ScoreField [0..1] when mode=score" },
    PortSpec { name: "log_odds", port_type: PortType::LogOddsF32, required: false, description: "Bounded LogOdds when mode=logodds" },
];
const P_OBJ_OUT: &[PortSpec] = &[
    PortSpec { name: "objects", port_type: PortType::ObjectMap, required: true, description: "Deterministic 3D ObjectMap (0=bg, 1..N)" },
];
const P_OBJ_IN: &[PortSpec] = &[
    PortSpec { name: "objects", port_type: PortType::ObjectMap, required: true, description: "3D ObjectMap" },
];
const P_OBJ_TBL_OUT: &[PortSpec] = &[
    PortSpec { name: "table", port_type: PortType::ObjTable, required: true, description: "Typed columnar ObjTable" },
];
const P_SURF_OUT: &[PortSpec] = &[
    PortSpec { name: "surfels", port_type: PortType::SurfelSet, required: true, description: "3D SurfelSet with PCA normals & run orientation" },
];
const P_SCRIPT_OUT: &[PortSpec] = &[
    PortSpec { name: "report", port_type: PortType::JsonValue, required: true, description: "TMS-1 execution report, result_id, and emitted artifact paths" },
    PortSpec { name: "clean", port_type: PortType::LabelsU16, required: false, description: "Optional emitted Labels<u16>" },
    PortSpec { name: "runs", port_type: PortType::ObjTable, required: false, description: "Optional emitted ObjTable" },
    PortSpec { name: "qc", port_type: PortType::PngImage, required: false, description: "Optional emitted QC overlay PNG" },
];

/// Complete catalog of real, executable L3 operators (P1 core + P2 extended).
pub const OPS: &[OpSpec] = &[
    // --- Volume & IO ---
    OpSpec {
        id: "vol.header",
        category: "vol",
        summary: "Read MRC/TIFF header dimensions, voxel spacing, origin, and calibration status without loading voxels.",
        exec_class: ExecClass::Header,
        needs_gpu: false,
        host_bytes_per_voxel: 0,
        host_fixed_bytes: 2 << 20,
        gpu_peak_bytes: 0,
        inputs: &[],
        outputs: P_JSON_OUT,
        params_hint: "input (required path)",
    },
    OpSpec {
        id: "vol.stats",
        category: "vol",
        summary: "Compute robust percentiles (p1/p50/p99), mean, std, and finite/NaN counts of a 3D volume.",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 4,
        host_fixed_bytes: 4 << 20,
        gpu_peak_bytes: 0,
        inputs: P_VOL_IN,
        outputs: P_JSON_OUT,
        params_hint: "input or volume edge",
    },
    OpSpec {
        id: "vol.crop",
        category: "vol",
        summary: "Extract a half-open 3D ROI `[x0,y0,z0,x1,y1,z1]` while tracking exact physical `VolumeFrame.roi_origin_vox`.",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 8,
        host_fixed_bytes: 2 << 20,
        gpu_peak_bytes: 0,
        inputs: P_VOL_IN,
        outputs: P_VOL_OUT,
        params_hint: "input/volume, roi=[x0,y0,z0,x1,y1,z1]",
    },
    OpSpec {
        id: "vol.resample",
        category: "vol",
        summary: "Box-average downsample a 3D volume by integer `bin` (updating calibrated `voxel_size_a` accordingly).",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 6,
        host_fixed_bytes: 4 << 20,
        gpu_peak_bytes: 0,
        inputs: P_VOL_IN,
        outputs: P_VOL_OUT,
        params_hint: "input/volume, bin (integer >= 2)",
    },
    OpSpec {
        id: "vol.standardize",
        category: "vol",
        summary: "Zero-mean unit-variance (or robust median/MAD) intensity normalization of a 3D volume.",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 8,
        host_fixed_bytes: 4 << 20,
        gpu_peak_bytes: 0,
        inputs: P_VOL_IN,
        outputs: P_VOL_OUT,
        params_hint: "input/volume, mode=zscore|robust",
    },
    OpSpec {
        id: "vol.save_mrc",
        category: "vol",
        summary: "Atomically save a float32 3D volume to `.mrc` (guarded by WritePolicy) plus `.tmv-meta.json` provenance.",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 4,
        host_fixed_bytes: 4 << 20,
        gpu_peak_bytes: 0,
        inputs: P_VOL_IN,
        outputs: P_JSON_OUT,
        params_hint: "volume, out (required guarded .mrc path)",
    },
    OpSpec {
        id: "vol.save_labels",
        category: "vol",
        summary: "Atomically save `Labels<u16>` or `Mask<bool>` to 16-bit `.labels.tif` (guarded) plus `.tmv-meta.json`.",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 4,
        host_fixed_bytes: 4 << 20,
        gpu_peak_bytes: 0,
        inputs: P_SAVE_LABELS_IN,
        outputs: P_JSON_OUT,
        params_hint: "labels or mask, out (required guarded .labels.tif path)",
    },

    // --- FFT, FSC & Visual QC ---
    OpSpec {
        id: "fft.plane_power",
        category: "fft",
        summary: "Compute averaged 2D XY/XZ log10 power spectrum and missing-wedge power ratio (Welch/Hann FFT).",
        exec_class: ExecClass::Slice,
        needs_gpu: false,
        host_bytes_per_voxel: 4,
        host_fixed_bytes: 8 << 20,
        gpu_peak_bytes: 0,
        inputs: P_VOL_IN,
        outputs: P_JSON_OUT,
        params_hint: "input/volume, mode=xz|xy, cone_deg (wedge half-angle, default 60)",
    },
    OpSpec {
        id: "fft.wedge_cut",
        category: "fft",
        summary: "Apply exact missing-wedge Fourier zeroing (`wedge::cut_wedge`) for synthetic holdout/simulation tests.",
        exec_class: ExecClass::WholeVolume,
        needs_gpu: false,
        host_bytes_per_voxel: 12,
        host_fixed_bytes: 8 << 20,
        gpu_peak_bytes: 0,
        inputs: P_VOL_IN,
        outputs: P_VOL_OUT,
        params_hint: "input/volume, cone_deg (max tilt angle e.g. 60)",
    },
    OpSpec {
        id: "qc.fsc_radial",
        category: "qc",
        summary: "3D radial half-map FSC with explicit crop box, `no_crossing` detection, and strict `HalfOrigin` check.",
        exec_class: ExecClass::WholeVolume,
        needs_gpu: false,
        host_bytes_per_voxel: 24,
        host_fixed_bytes: 16 << 20,
        gpu_peak_bytes: 0,
        inputs: P_TWO_VOL_IN,
        outputs: P_JSON_OUT,
        params_hint: "a/input, b/input_b, pixel, half_origin=true_tilt_split|true_movie_frame_split|manual_half_files",
    },
    OpSpec {
        id: "qc.fsc_conical",
        category: "qc",
        summary: "Directional Conical Z-FSC (or equatorial XY-FSC) measuring missing-wedge anisotropy & closure.",
        exec_class: ExecClass::WholeVolume,
        needs_gpu: false,
        host_bytes_per_voxel: 24,
        host_fixed_bytes: 16 << 20,
        gpu_peak_bytes: 0,
        inputs: P_TWO_VOL_IN,
        outputs: P_JSON_OUT,
        params_hint: "a/input, b/input_b, pixel, cone_deg (default 20), mode=conical_z|equatorial_xy, half_origin",
    },
    OpSpec {
        id: "qc.local_ncc",
        category: "qc",
        summary: "Streaming Z-slab double-precision 3D Gaussian-weighted local half-map NCC scalar field.",
        exec_class: ExecClass::HaloTile,
        needs_gpu: false,
        host_bytes_per_voxel: 12,
        host_fixed_bytes: 16 << 20,
        gpu_peak_bytes: 0,
        inputs: P_TWO_VOL_IN,
        outputs: P_VOL_OUT,
        params_hint: "input (even), input_b (odd), out (optional .mrc), sigma_nm (window FWHM nm), pixel",
    },
    OpSpec {
        id: "view.sheet",
        category: "view",
        summary: "Pure-Rust annotated QC sheet (`audit|slices|fft|overlay|compare`) + exact volume geometry metrics.",
        exec_class: ExecClass::Slice,
        needs_gpu: false,
        host_bytes_per_voxel: 4,
        host_fixed_bytes: 8 << 20,
        gpu_peak_bytes: 0,
        inputs: P_VOL_AND_LABELS_IN,
        outputs: P_PNG_OUT,
        params_hint: "input/volume, mode=audit|slices|fft|overlay|compare, labels, input_b, out",
    },

    // --- Geometry, Tilt, CTF, Recon, Dual ---
    OpSpec {
        id: "geometry.plane",
        category: "geometry",
        summary: "Fit lamella mid-plane `[sx, sy, z0]` and tilt angle in degrees (`tomo::auto::plane`).",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 4,
        host_fixed_bytes: 4 << 20,
        gpu_peak_bytes: 0,
        inputs: P_VOL_IN,
        outputs: P_JSON_OUT,
        params_hint: "input/volume",
    },
    OpSpec {
        id: "geometry.extent",
        category: "geometry",
        summary: "Detect specimen signal Z-bounds `[z_lo, z_hi]` and boundary clipping fraction (`tomo::auto::specimen_extent`).",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 4,
        host_fixed_bytes: 4 << 20,
        gpu_peak_bytes: 0,
        inputs: P_VOL_IN,
        outputs: P_JSON_OUT,
        params_hint: "input/volume",
    },
    OpSpec {
        id: "geometry.level",
        category: "geometry",
        summary: "Level a tilted lamella tomogram along its fitted plane (`tomo::auto::level`) and trim empty Z margins.",
        exec_class: ExecClass::WholeVolume,
        needs_gpu: false,
        host_bytes_per_voxel: 8,
        host_fixed_bytes: 8 << 20,
        gpu_peak_bytes: 0,
        inputs: P_VOL_IN,
        outputs: P_VOL_OUT,
        params_hint: "input/volume",
    },
    OpSpec {
        id: "tilt.meta",
        category: "tilt",
        summary: "Parse tilt-series metadata (`.mdoc`, `.tlt`, `.rawtlt`) returning angles, cumulative dose, and pixel size.",
        exec_class: ExecClass::Header,
        needs_gpu: false,
        host_bytes_per_voxel: 0,
        host_fixed_bytes: 2 << 20,
        gpu_peak_bytes: 0,
        inputs: &[],
        outputs: P_JSON_OUT,
        params_hint: "input (tilt series or .mdoc path)",
    },
    OpSpec {
        id: "tilt.triage",
        category: "tilt",
        summary: "Score tilt-series views for drift, blank/dark frames, and bad angles (`tomo::triage::measure`).",
        exec_class: ExecClass::Slice,
        needs_gpu: false,
        host_bytes_per_voxel: 4,
        host_fixed_bytes: 8 << 20,
        gpu_peak_bytes: 0,
        inputs: &[],
        outputs: P_JSON_OUT,
        params_hint: "input (tilt series path)",
    },
    OpSpec {
        id: "recon.deconv",
        category: "recon",
        summary: "3D Wiener/CTF-like deconvolution filter on a tomogram (`tomo::deconv`) for visual contrast enhancement.",
        exec_class: ExecClass::WholeVolume,
        needs_gpu: false,
        host_bytes_per_voxel: 12,
        host_fixed_bytes: 8 << 20,
        gpu_peak_bytes: 0,
        inputs: P_VOL_IN,
        outputs: P_VOL_OUT,
        params_hint: "input/volume, pixel, threshold (strength 0..2, default 1.0), sigma_nm (highpass_nyquist)",
    },
    OpSpec {
        id: "recon.roi_wbp_ctf3d",
        category: "recon",
        summary: "Full-width ramp-filtered 3D-CTF WBP backprojection directly into a physical ROI (streaming, memory-bounded).",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 8,
        host_fixed_bytes: 32 << 20,
        gpu_peak_bytes: 0,
        inputs: &[],
        outputs: P_VOL_OUT,
        params_hint: "input (aligned tilt series or .tomo.json), roi=[x0,y0,z0,x1,y1,z1], bin, out",
    },
    OpSpec {
        id: "dual.detect",
        category: "dual",
        summary: "Detect matching dual-axis A/B tilt-series pair from a file or folder (`tomo::dual::detect_pair`).",
        exec_class: ExecClass::Header,
        needs_gpu: false,
        host_bytes_per_voxel: 0,
        host_fixed_bytes: 2 << 20,
        gpu_peak_bytes: 0,
        inputs: &[],
        outputs: P_JSON_OUT,
        params_hint: "input (axis-A/B file or folder)",
    },
    OpSpec {
        id: "dual.register",
        category: "dual",
        summary: "Register Axis-B tomogram onto Axis-A (`tomo::dual::register_b_to_a`), returning correlation & affine+TPS warp.",
        exec_class: ExecClass::WholeVolume,
        needs_gpu: false,
        host_bytes_per_voxel: 12,
        host_fixed_bytes: 32 << 20,
        gpu_peak_bytes: 0,
        inputs: P_TWO_VOL_IN,
        outputs: P_JSON_OUT,
        params_hint: "a/input (axis A), b/input_b (axis B), out (optional reg.json)",
    },
    OpSpec {
        id: "dual.warp",
        category: "dual",
        summary: "Warp Axis-B tomogram into Axis-A physical frame using a saved registration JSON (`tomo::dual::warp_b_to_a`).",
        exec_class: ExecClass::WholeVolume,
        needs_gpu: false,
        host_bytes_per_voxel: 12,
        host_fixed_bytes: 16 << 20,
        gpu_peak_bytes: 0,
        inputs: P_TWO_VOL_IN,
        outputs: P_DUAL_WARP_OUT,
        params_hint: "a/input, b/input_b, labels (registration JSON path)",
    },
    OpSpec {
        id: "dual.combine",
        category: "dual",
        summary: "3D Fourier dual-axis combination of co-registered Axis-A and warped Axis-B (`tomo::dual::combine_fourier_3d`).",
        exec_class: ExecClass::WholeVolume,
        needs_gpu: false,
        host_bytes_per_voxel: 20,
        host_fixed_bytes: 32 << 20,
        gpu_peak_bytes: 0,
        inputs: P_TWO_VOL_IN,
        outputs: P_VOL_OUT,
        params_hint: "a/input, b/input_b, cone_deg (tilt limit deg, default 60)",
    },

    // --- Denoise & Wedge ---
    OpSpec {
        id: "denoise.icosym_apply",
        category: "denoise",
        summary: "Zero-shot 3D IcoSym-3D inference (~2s) using a portable 0.27 MB `.icosym` checkpoint with 25-band RMS recalibration.",
        exec_class: ExecClass::HaloTile,
        needs_gpu: true,
        host_bytes_per_voxel: 8,
        host_fixed_bytes: 64 << 20,
        gpu_peak_bytes: 512 << 20,
        inputs: P_VOL_IN,
        outputs: P_VOL_OUT,
        params_hint: "input/volume, labels (path to .icosym model), out",
    },
    OpSpec {
        id: "wedge.self_wiener",
        category: "wedge",
        summary: "Apply self-consistent 3D Wiener filter from measured half-map FSC curve (`wedge::apply_self_wiener_vec`).",
        exec_class: ExecClass::WholeVolume,
        needs_gpu: false,
        host_bytes_per_voxel: 16,
        host_fixed_bytes: 16 << 20,
        gpu_peak_bytes: 0,
        inputs: P_TWO_VOL_IN,
        outputs: P_VOL_OUT,
        params_hint: "a/input (even), b/input_b (odd)",
    },

    // --- 3D Segmentation (Strongly Typed: ScoreField != LogOdds!) ---
    OpSpec {
        id: "seg.sheetness",
        category: "seg",
        summary: "Multi-scale 3D Hessian planar sheetness response field (`ScoreField<f32>` in [0..1]; NOT log-odds!).",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 16,
        host_fixed_bytes: 8 << 20,
        gpu_peak_bytes: 0,
        inputs: P_VOL_IN,
        outputs: P_SCORE_OUT,
        params_hint: "input/volume, pixel, sigma_nm (sheet scale nm, default 4.5), bright",
    },
    OpSpec {
        id: "seg.score_to_logodds",
        category: "seg",
        summary: "Explicit calibrated conversion from `ScoreField<f32>` [0..1] to `LogOdds<f32>` `gain * logit(clamp(s)) - bias`.",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 8,
        host_fixed_bytes: 2 << 20,
        gpu_peak_bytes: 0,
        inputs: P_SCORE_IN,
        outputs: P_LOGODDS_OUT,
        params_hint: "score (required ScoreField<f32> edge), threshold (prior p0 in (0,1), default 0.5), sigma_nm (temperature/gain, default 2.0)",
    },
    OpSpec {
        id: "seg.edge_weights",
        category: "seg",
        summary: "Compute 3D gradient-driven boundary edge cost field `EdgeCost<f32>` for variational graph cut.",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 8,
        host_fixed_bytes: 4 << 20,
        gpu_peak_bytes: 0,
        inputs: P_VOL_IN,
        outputs: P_EDGE_OUT,
        params_hint: "input/volume, sigma_nm (gradient contrast scale, default 1.0)",
    },
    OpSpec {
        id: "seg.cut_unary",
        category: "seg",
        summary: "3D total-variation / Chambolle-Pock binary segmentation requiring calibrated `LogOdds<f32>` (rejects raw ScoreField!).",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 20,
        host_fixed_bytes: 8 << 20,
        gpu_peak_bytes: 0,
        inputs: P_CUT_UNARY_IN,
        outputs: P_MASK_OUT,
        params_hint: "log_odds_fg (LogOdds<f32>), edges (optional EdgeCost<f32>), iterations (default 24), threshold (lambda smoothness, default 0.35)",
    },
    OpSpec {
        id: "seg.sheets",
        category: "seg",
        summary: "Pure-math multi-scale 3D Hessian membrane sheet detector (`autoseg::sheets::detect_hessian_sheets`).",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 16,
        host_fixed_bytes: 8 << 20,
        gpu_peak_bytes: 0,
        inputs: P_VOL_IN,
        outputs: P_MASK_OUT,
        params_hint: "input/volume, pixel, bright",
    },
    OpSpec {
        id: "seg.rods",
        category: "seg",
        summary: "3D tubular filament/microtubule detector (`autoseg::rods::detect_rods`).",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 16,
        host_fixed_bytes: 8 << 20,
        gpu_peak_bytes: 0,
        inputs: P_VOL_IN,
        outputs: P_LABELS_OUT,
        params_hint: "input/volume, pixel, bright",
    },
    OpSpec {
        id: "seg.particles",
        category: "seg",
        summary: "Multi-scale 3D DoG/Hessian macromolecular particle detector (`autoseg::particles::detect_particles`).",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 12,
        host_fixed_bytes: 8 << 20,
        gpu_peak_bytes: 0,
        inputs: P_VOL_IN,
        outputs: P_LABELS_OUT,
        params_hint: "input/volume, pixel, bright",
    },
    OpSpec {
        id: "seg.edt_nm",
        category: "seg",
        summary: "Exact anisotropic 3D Euclidean distance transform in nanometers (`autoseg::eval::edt_3d_nm`).",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 8,
        host_fixed_bytes: 4 << 20,
        gpu_peak_bytes: 0,
        inputs: P_MASK_IN,
        outputs: P_VOL_OUT,
        params_hint: "mask (or labels path), pixel",
    },
    OpSpec {
        id: "seg.components",
        category: "seg",
        summary: "26-connected component filtering removing dust below `threshold` voxels (`scale_space::clean_components_26`).",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 8,
        host_fixed_bytes: 4 << 20,
        gpu_peak_bytes: 0,
        inputs: P_MASK_IN,
        outputs: P_MASK_OUT,
        params_hint: "mask, iterations (min_voxels, default 32)",
    },
    OpSpec {
        id: "seg.eval",
        category: "seg",
        summary: "Quantitative 3D segmentation evaluation: SurfaceDice@2nm, clDice, PQ@0.5, VI_split/merge, ARAND.",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 16,
        host_fixed_bytes: 8 << 20,
        gpu_peak_bytes: 0,
        inputs: P_EVAL_IN,
        outputs: P_JSON_OUT,
        params_hint: "pred/input, gt/labels, pixel (required calibrated Å/px)",
    },

    // --- Surface, Molecule & Fit ---
    OpSpec {
        id: "surface.extract",
        category: "surface",
        summary: "Extract Marching-Cubes 3D isosurface mesh (`.tmvm`/`.glb`/`.obj`) via `iso_pipeline`.",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 8,
        host_fixed_bytes: 16 << 20,
        gpu_peak_bytes: 0,
        inputs: P_VOL_IN,
        outputs: P_JSON_OUT,
        params_hint: "input, out, threshold (sigma), bright",
    },
    OpSpec {
        id: "fit.rigid",
        category: "fit",
        summary: "Bounded rigid-body PDB/mmCIF atomic map correlation fit (`fitmap`).",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 8,
        host_fixed_bytes: 16 << 20,
        gpu_peak_bytes: 0,
        inputs: &[],
        outputs: P_JSON_OUT,
        params_hint: "input (volume), labels (pdb/cif path), out (optional json)",
    },

    // --- Pillar 0 & 1: Filament Pyramid, 1-DOF Gap Completion & Immutable Graph ---
    OpSpec {
        id: "fil.evidence",
        category: "fil",
        summary: "Compute canonical 3D block-quantile whitened DoG VerifyField, directional score, and compact AxisField<u8>.",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 12,
        host_fixed_bytes: 16 << 20,
        gpu_peak_bytes: 0,
        inputs: P_FIL_EVIDENCE_IN,
        outputs: P_FIL_EVIDENCE_OUT,
        params_hint: "input/volume, excl?, pixel, bright",
    },
    OpSpec {
        id: "fil.pyramid_detect",
        category: "fil",
        summary: "Physical-scale adaptive `bin4->bin2` cascading inheritance filament detector returning immutable TrackSet + VerifyField + AxisField<u8>.",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 14,
        host_fixed_bytes: 24 << 20,
        gpu_peak_bytes: 0,
        inputs: P_FIL_EVIDENCE_IN,
        outputs: P_FIL_PYRAMID_OUT,
        params_hint: "input/volume, excl?, pixel, bright, mode=pyramid|native",
    },
    OpSpec {
        id: "fil.bridge",
        category: "fil",
        summary: "1-DOF contrast-verified frozen-Hermite gap completion with K=64 same-compartment decoy null, exact Blossom matching, chain pruning & ambiguity backoff.",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 4,
        host_fixed_bytes: 16 << 20,
        gpu_peak_bytes: 0,
        inputs: P_FIL_BRIDGE_IN,
        outputs: P_FIL_BRIDGE_OUT,
        params_hint: "tracks, verify, mode=actin|microtubule|flexible, threshold (z_min)",
    },
    OpSpec {
        id: "fil.junctions",
        category: "fil",
        summary: "Audit / export independent Arp2/3 tip-to-side 55-85 deg branch JunctionRecord[] without merging tracks.",
        exec_class: ExecClass::Header,
        needs_gpu: false,
        host_bytes_per_voxel: 0,
        host_fixed_bytes: 4 << 20,
        gpu_peak_bytes: 0,
        inputs: P_GRAPH_IN,
        outputs: P_GRAPH_OUT,
        params_hint: "graph",
    },
    OpSpec {
        id: "fil.rasterize",
        category: "fil",
        summary: "Rasterize FilamentGraph (and optional TrackSelection) into Mask<bool> honoring `prov=detected_only|all_verified|bridges_only`.",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 2,
        host_fixed_bytes: 4 << 20,
        gpu_peak_bytes: 0,
        inputs: P_FIL_RASTER_IN,
        outputs: P_MASK_OUT,
        params_hint: "graph, selection?, sigma_nm (paint radius, default 2.5), prov=detected_only|all_verified|bridges_only",
    },

    // --- Pillar 2: Generalizable Three-State Anatomical Anchoring ---
    OpSpec {
        id: "geom.region",
        category: "geom",
        summary: "Construct exact two-state AnchorRegion from any binary mask or ROI.",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 1,
        host_fixed_bytes: 2 << 20,
        gpu_peak_bytes: 0,
        inputs: P_MASK_IN,
        outputs: P_REGION_OUT,
        params_hint: "mask (or labels path), pixel",
    },
    OpSpec {
        id: "geom.shell",
        category: "geom",
        summary: "Construct physical EDT distance shell AnchorRegion `[lo_nm, hi_nm]` around any membrane/surface mask.",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 6,
        host_fixed_bytes: 4 << 20,
        gpu_peak_bytes: 0,
        inputs: P_MASK_IN,
        outputs: P_REGION_OUT,
        params_hint: "mask (or labels path), pixel, lo_nm, hi_nm",
    },
    OpSpec {
        id: "geom.tube_lumen",
        category: "geom",
        summary: "Missing-wedge & open-end-safe three-state tubular lumen extraction (2x zero-padded Hockney GWN + XY opposing-wall consistency + convex-cleft veto).",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 2,
        host_fixed_bytes: 48 << 20,
        gpu_peak_bytes: 0,
        inputs: P_MASK_IN,
        outputs: P_REGION_OUT,
        params_hint: "mask (or labels path), pixel, lo_nm (d_min_nm, default 30), hi_nm (d_max_nm, default 220)",
    },
    OpSpec {
        id: "fil.measure",
        category: "fil",
        summary: "Measure immutable Detected tracks against a three-state AnchorRegion (inside_nm, unknown_nm, either_end_in, local_nematic_order).",
        exec_class: ExecClass::Header,
        needs_gpu: false,
        host_bytes_per_voxel: 0,
        host_fixed_bytes: 8 << 20,
        gpu_peak_bytes: 0,
        inputs: P_MEASURE_IN,
        outputs: P_TABLE_OUT,
        params_hint: "graph, region",
    },
    OpSpec {
        id: "fil.select",
        category: "fil",
        summary: "Fixed-schema polarity-free TrackSelection (`passes_through|either_end_in|both_ends_in`, excluding Unknown & UnresolvedBundle).",
        exec_class: ExecClass::Header,
        needs_gpu: false,
        host_bytes_per_voxel: 0,
        host_fixed_bytes: 2 << 20,
        gpu_peak_bytes: 0,
        inputs: P_TABLE_IN,
        outputs: P_SEL_OUT,
        params_hint: "table, relation=passes_through|either_end_in|both_ends_in, lo_nm (min_inside_nm), threshold (min_frac_in)",
    },
    OpSpec {
        id: "fil.reach",
        category: "fil",
        summary: "Bounded BFS graph propagation from seed TrackSelection strictly across `VerifiedGap` bridges (never jumps crossings/junctions).",
        exec_class: ExecClass::Header,
        needs_gpu: false,
        host_bytes_per_voxel: 0,
        host_fixed_bytes: 2 << 20,
        gpu_peak_bytes: 0,
        inputs: P_REACH_IN,
        outputs: P_SEL_OUT,
        params_hint: "graph, table, seed, max_hops (default 2), max_outside_nm (default 220)",
    },

    // --- Pillar 3: Sandboxed Physical-Unit Expression DSL ---
    OpSpec {
        id: "vol.expr",
        category: "expr",
        summary: "Sandboxed physical-unit pointwise volume formula (Pratt parser + AST fusion + in-place reuse + streaming spill; tags output UserDerived).",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 4,
        host_fixed_bytes: 8 << 20,
        gpu_peak_bytes: 0,
        inputs: P_VOL_EXPR_IN,
        outputs: P_VOL_EXPR_OUT,
        params_hint: "a?, b?, s?, m?, expr (required), out_dtype=f32|f16|u8, nan_policy=error|propagate",
    },
    OpSpec {
        id: "vol.as",
        category: "expr",
        summary: "Explicit range-checked semantic cast from Volume<f32> to ScoreField<f32> ([0..1]) or LogOdds<f32> ([-20..20]).",
        exec_class: ExecClass::WholeRoi,
        needs_gpu: false,
        host_bytes_per_voxel: 4,
        host_fixed_bytes: 4 << 20,
        gpu_peak_bytes: 0,
        inputs: P_VOL_IN,
        outputs: P_VOL_AS_OUT,
        params_hint: "volume, mode=score|logodds",
    },
    OpSpec {
        id: "track.filter",
        category: "expr",
        summary: "Sandboxed physical-unit boolean expression filter over TrackTable (`inside_nm >= 20nm && local_nematic_order >= 0.4`).",
        exec_class: ExecClass::Header,
        needs_gpu: false,
        host_bytes_per_voxel: 0,
        host_fixed_bytes: 2 << 20,
        gpu_peak_bytes: 0,
        inputs: P_TABLE_IN,
        outputs: P_SEL_OUT,
        params_hint: "table, expr (required Bool formula with nm/ang/deg/rad/sd units)",
    },
    OpSpec {
        id: "expr.check",
        category: "expr",
        summary: "Zero-data static dry-run validator for `vol.expr` / `track.filter` formulas returning type, AST nodes, SHA-256, or E_UNIT_MISMATCH diagnostics.",
        exec_class: ExecClass::Header,
        needs_gpu: false,
        host_bytes_per_voxel: 0,
        host_fixed_bytes: 1 << 20,
        gpu_peak_bytes: 0,
        inputs: &[],
        outputs: P_JSON_OUT,
        params_hint: "expr (required), mode=track|vol, expr_schema (optional map of ident->Scalar|LengthNm|AngleRad|ScoreSd|Bool)",
    },
    // --- Sandboxed TMS-1 Script & 3D Object / Surface Algebra ---
    OpSpec {
        id: "script.run",
        category: "script",
        summary: "Compile, statically check (dry_run), or execute a sandboxed TMS-1 physical-unit SSA recipe with ReadPolicy & atomic result_id publish.",
        exec_class: ExecClass::WholeVolume,
        needs_gpu: false,
        host_bytes_per_voxel: 12,
        host_fixed_bytes: 64 << 20,
        gpu_peak_bytes: 0,
        inputs: &[],
        outputs: P_SCRIPT_OUT,
        params_hint: "recipe | recipe_sha, named_inputs (JSON map), params (JSON map), out, dry_run (pure read-only check <=20ms); see tmv_help(topic=\"script_api\")",
    },
    OpSpec {
        id: "obj.cc",
        category: "obj",
        summary: "Deterministic 3D connected components on Mask<bool> filtered by physical volume (nm3).",
        exec_class: ExecClass::WholeVolume,
        needs_gpu: false,
        host_bytes_per_voxel: 6,
        host_fixed_bytes: 8 << 20,
        gpu_peak_bytes: 0,
        inputs: P_MASK_IN,
        outputs: P_OBJ_OUT,
        params_hint: "mask, threshold (min_vol nm3), iterations (conn 6|26)",
    },
    OpSpec {
        id: "obj.measure",
        category: "obj",
        summary: "Measure 3D object morphology using bbox-local exact EDT ridge diameter, PC1 p1-p99 extent, elongation, sphericity & border touch.",
        exec_class: ExecClass::WholeVolume,
        needs_gpu: false,
        host_bytes_per_voxel: 4,
        host_fixed_bytes: 64 << 20,
        gpu_peak_bytes: 0,
        inputs: P_OBJ_IN,
        outputs: P_OBJ_TBL_OUT,
        params_hint: "objects",
    },
    OpSpec {
        id: "surf.extract",
        category: "surf",
        summary: "Extract sheet surfels with local PCA normals & flatness guard per object owner.",
        exec_class: ExecClass::WholeVolume,
        needs_gpu: false,
        host_bytes_per_voxel: 4,
        host_fixed_bytes: 32 << 20,
        gpu_peak_bytes: 0,
        inputs: P_OBJ_IN,
        outputs: P_SURF_OUT,
        params_hint: "objects, sigma_nm (spacing nm), threshold (flat_max)",
    },
    OpSpec {
        id: "pick.plan",
        category: "pick",
        summary: "Pure read-only multi-scale picking pyramid planner (bin2 OctaWedge proposal -> coarsest qualified Raw evidence, CTF band & degradation check).",
        exec_class: ExecClass::Header,
        needs_gpu: false,
        host_bytes_per_voxel: 0,
        host_fixed_bytes: 4 << 20,
        gpu_peak_bytes: 0,
        inputs: &[],
        outputs: P_JSON_OUT,
        params_hint: "input (tomogram.mrc), params JSON {diam_nm, band_lo_a, band_sel_a, band_hi_a, ctf_flipped, proposal_override, fine_raw_override}",
    },
    OpSpec {
        id: "pick.multiscale",
        category: "pick",
        summary: "Run memory-bounded multi-scale particle picking (Stage 1 bin2 proposal -> Stage 2A Raw dual-band + K=8 phase-decoy verify -> 2B joint NNLS deblend -> 2C small-target supplement) emitting TMVSEED1 + decisions.ndjson + picks.report.json.",
        exec_class: ExecClass::HaloTile,
        needs_gpu: false,
        host_bytes_per_voxel: 0,
        host_fixed_bytes: 256 << 20,
        gpu_peak_bytes: 0,
        inputs: &[],
        outputs: P_JSON_OUT,
        params_hint: "input (tomogram.mrc), out (dir), params JSON {diam_nm, template, deblend, supplement, ctf_flipped, verify_band}",
    },
];

pub fn all_ops() -> &'static [OpSpec] {
    OPS
}

pub fn find_op(id: &str) -> Option<&'static OpSpec> {
    OPS.iter().find(|o| o.id == id)
}

/// Compact search over L3 ops (returns <= 8 rows, staying <= 350 tokens).
pub fn search_ops(query: Option<&str>, category: Option<&str>, limit: usize) -> Value {
    let q = query.unwrap_or("").trim().to_ascii_lowercase();
    let cat = category.unwrap_or("").trim().to_ascii_lowercase();
    let cap = limit.clamp(1, 8);
    let mut matched = Vec::new();
    let mut total = 0usize;
    for op in OPS {
        if !cat.is_empty() && op.category != cat {
            continue;
        }
        if !q.is_empty()
            && !op.id.to_ascii_lowercase().contains(&q)
            && !op.summary.to_ascii_lowercase().contains(&q)
            && !op.category.to_ascii_lowercase().contains(&q)
        {
            continue;
        }
        total += 1;
        if matched.len() < cap {
            matched.push(json!({
                "id": op.id,
                "cat": op.category,
                "exec": op.exec_class.as_str(),
                "gpu": op.needs_gpu,
                "in": op.inputs.iter().map(|p| format!("{}:{}", p.name, p.port_type.as_str())).collect::<Vec<_>>(),
                "out": op.outputs.iter().map(|p| format!("{}:{}", p.name, p.port_type.as_str())).collect::<Vec<_>>(),
                "summary": op.summary,
            }));
        }
    }
    json!({
        "ok": true,
        "totalMatches": total,
        "returned": matched.len(),
        "ops": matched,
        "hint": "Call `tmv_ops({ op: \"<id>\" })` for full port/memory contract, or run via `tmv_op` / `tmv_pipeline`."
    })
}

/// Generates native static `tmv_op_<name>` MCP tool definitions for `--profile l3-native`.
pub fn ops_schema_native_tools() -> Vec<Value> {
    OPS.iter()
        .map(|op| {
            let tool_name = format!("tmv_op_{}", op.id.replace('.', "_"));
            let mut props = serde_json::Map::new();
            props.insert("input".into(), json!({ "type": "string" }));
            if op.inputs.len() >= 2 || matches!(op.category, "qc" | "dual" | "wedge" | "view") {
                props.insert("input_b".into(), json!({ "type": "string" }));
            }
            if matches!(op.category, "seg" | "view" | "dual" | "denoise" | "fit") {
                props.insert("labels".into(), json!({ "type": "string" }));
            }
            props.insert("out".into(), json!({ "type": "string" }));
            if matches!(op.id, "vol.crop" | "recon.roi_wbp_ctf3d") {
                props.insert("roi".into(), json!({ "type": "array", "items": { "type": "integer" } }));
            }
            props.insert("pixel".into(), json!({ "type": "number" }));
            if matches!(op.category, "seg" | "qc" | "recon") {
                props.insert("sigma_nm".into(), json!({ "type": "number" }));
                props.insert("threshold".into(), json!({ "type": "number" }));
                props.insert("iterations".into(), json!({ "type": "integer" }));
            }
            if matches!(op.category, "fft" | "qc" | "dual") {
                props.insert("cone_deg".into(), json!({ "type": "number" }));
            }
            if matches!(op.id, "vol.resample" | "recon.roi_wbp_ctf3d") {
                props.insert("bin".into(), json!({ "type": "integer" }));
            }
            if matches!(op.category, "seg" | "surface") {
                props.insert("bright".into(), json!({ "type": "boolean" }));
            }
            if matches!(op.category, "vol" | "fft" | "qc" | "view" | "seg" | "fil" | "expr") {
                props.insert("mode".into(), json!({ "type": "string" }));
            }
            if matches!(op.category, "fil" | "geom") {
                props.insert("lo_nm".into(), json!({ "type": "number" }));
                props.insert("hi_nm".into(), json!({ "type": "number" }));
                props.insert("relation".into(), json!({ "type": "string" }));
                props.insert("max_hops".into(), json!({ "type": "integer" }));
                props.insert("max_outside_nm".into(), json!({ "type": "number" }));
                props.insert("prov".into(), json!({ "type": "string" }));
            }
            if matches!(op.category, "expr") {
                props.insert("expr".into(), json!({ "type": "string" }));
                props.insert("expr_schema".into(), json!({ "type": "string" }));
                props.insert("out_dtype".into(), json!({ "type": "string" }));
                props.insert("nan_policy".into(), json!({ "type": "string" }));
            }
            if matches!(op.category, "qc") {
                props.insert("half_origin".into(), json!({ "type": "string", "enum": ["true_tilt_split", "true_movie_frame_split", "manual_half_files", "z_interleaved", "adjacent_slice_shift", "unavailable"] }));
            }
            props.insert("dry_run".into(), json!({ "type": "boolean" }));

            json!({
                "name": tool_name,
                "description": format!("EXPERT L3 `{}` ({}): {}", op.id, op.exec_class.as_str(), op.summary),
                "inputSchema": {
                    "type": "object",
                    "properties": Value::Object(props),
                    "additionalProperties": false
                }
            })
        })
        .collect()
}
