//! Scientifically honest 1-DOF contrast-verified 3D filament gap completion,
//! immutable `FilamentGraph` provenance (`Detected` vs `VerifiedBridge`),
//! independent Arp2/3 `JunctionRecord` detection, and `.tracks.json` (v2) persistence (`Pillar 1`).
//!
//! Hardened per Tri-Party Stage 4 Final Specification (`04_final_design.md` §4):
//! - Immutable `DetectedTrack` segments (never overwritten by bridging or selection).
//! - Single frozen `CubicHermite3` curve per candidate pair (zero path-optimization bias inside gaps).
//! - DoG positive-lobe guard band `h = max(2.2 nm, 1.1 * sigma1)` isolating gap interior from tips;
//!   gaps shorter than `usable_nm < max(6.0 nm, 3*apix_nm)` are recorded honestly as `ShortGapUntested`.
//! - Single-stage deterministic `K = 64` local orientation-matched same-compartment decoy pool
//!   with NO `< 5 nm` neighbor-exclusion valley bias (only coincidence `< 2 nm` for `> 50%` arc or
//!   membrane-wall ray crossing is excluded) + 4D stratified pooled empirical prominence + uniformity.
//! - Exact general-graph matching (`matching.rs`), anti-daisy-chain pruning, and ambiguity backoff.

use std::collections::{HashMap, HashSet};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::matching::{
    solve_bridge_matching, ChainConstraintCfg, EndpointKey, MatchDecision, MatchEdge,
};
use super::rods::ThinFilamentTrack;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum End {
    Start,
    End,
}

impl End {
    #[inline]
    pub fn as_u8(self) -> u8 {
        match self {
            Self::Start => 0,
            Self::End => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ScaleOrigin {
    Native,
    CoarsePriorSplit,
    CoarseInherited,
    FineResidual,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum TrackKind {
    SingleFilament,
    UnresolvedBundle,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum PointProv {
    Detected,
    VerifiedBridge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum EvidenceLineage {
    Canonical,
    UserDerived,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum EdgeKind {
    VerifiedGap,
    AmbiguousGap,
    ShortGapUntested,
    Undetermined,
    RejectedGap,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum RejectReason {
    UnstableTip,
    TooShort,
    OutOfBounds,
    HitsExclusion,
    CrossesNeighbor,
    HighCurvature,
    NonUniformHalf,
    SingleBlockDominance,
    LowDecoyCount,
    LowStratumCount,
    BelowThreshold,
    AmbiguousMatch,
    ChainConstraintPruned,
    ComponentOverflow,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum FilamentClass {
    Actin,
    Microtubule,
    Flexible,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BridgeConfig {
    pub class: FilamentClass,
    pub d_min_nm: f32,
    pub g_max_nm: f32,
    pub theta_max_deg: f32,
    pub r_min_nm: f32,
    pub max_lateral_nm: f32,
    pub lateral_snn_frac: f32,
    pub guard_band_nm: f32,
    pub min_usable_nm: f32,
    pub min_valid_decoys: u16,
    pub min_pool_stratum: usize,
    /// Minimum local contrast-prominence Z-score (`T_obs` vs local decoy median/MAD).
    pub z_min: f32,
    /// Stricter Z threshold when pooled stratum count `< min_pool_stratum`.
    pub z_min_no_pool: f32,
    /// Maximum pooled empirical p-value when `N_stratum >= min_pool_stratum`.
    pub p_pool_max: f32,
    /// Minimum MAD floor preventing division by zero on flat synthetic volumes.
    pub sigma_floor: f32,
    /// Maximum fraction of total interior contrast allowed in a single 10 nm block.
    pub max_block_share: f32,
    /// Minimum per-10nm-block Z-score (blocks dips/empty holes).
    pub min_block_z: f32,
    /// Maximum bridge fraction in any merged chain.
    pub max_bridge_frac: f32,
    /// Minimum detected length between consecutive bridges in a chain (nm).
    pub min_detected_between_nm: f32,
    /// Bending energy penalty coefficient (`r0 = 10 nm` dimensionless).
    pub bend_weight: f64,
    /// Length penalty per nm in matching weight.
    pub len_penalty_per_nm: f64,
}

impl BridgeConfig {
    pub fn for_class(class: FilamentClass) -> Self {
        let (d_min_nm, g_max_nm, theta_max_deg, r_min_nm) = match class {
            FilamentClass::Actin => (5.0, 45.0, 26.0, 25.0),
            FilamentClass::Microtubule => (8.0, 60.0, 14.0, 100.0),
            FilamentClass::Flexible => (5.0, 35.0, 30.0, 18.0),
        };
        Self {
            class,
            d_min_nm,
            g_max_nm,
            theta_max_deg,
            r_min_nm,
            max_lateral_nm: 4.5,
            lateral_snn_frac: 0.45,
            guard_band_nm: 2.2,
            min_usable_nm: 6.0,
            min_valid_decoys: 16,
            min_pool_stratum: 2000,
            z_min: 3.0,
            z_min_no_pool: 3.4,
            p_pool_max: 0.005,
            sigma_floor: 0.12,
            max_block_share: 0.60,
            min_block_z: -1.0,
            max_bridge_frac: 0.30,
            min_detected_between_nm: 24.0,
            bend_weight: 8.0,
            len_penalty_per_nm: 0.03,
        }
    }
}

impl Default for BridgeConfig {
    fn default() -> Self {
        Self::for_class(FilamentClass::Actin)
    }
}

/// Exact half-voxel physical coordinate conversion (`p_nm = origin_nm + (vox + 0.5) * apix_nm`).
#[inline]
pub fn vox_to_nm(vox: [f32; 3], apix_nm: [f32; 3], origin_nm: [f32; 3]) -> [f32; 3] {
    [
        origin_nm[0] + (vox[0] + 0.5) * apix_nm[0],
        origin_nm[1] + (vox[1] + 0.5) * apix_nm[1],
        origin_nm[2] + (vox[2] + 0.5) * apix_nm[2],
    ]
}

/// Exact inverse physical coordinate conversion (`vox = (p_nm - origin_nm) / apix_nm - 0.5`).
#[inline]
pub fn nm_to_vox(p_nm: [f32; 3], apix_nm: [f32; 3], origin_nm: [f32; 3]) -> [f32; 3] {
    [
        (p_nm[0] - origin_nm[0]) / apix_nm[0] - 0.5,
        (p_nm[1] - origin_nm[1]) / apix_nm[1] - 0.5,
        (p_nm[2] - origin_nm[2]) / apix_nm[2] - 0.5,
    ]
}

/// Frozen 3D Cubic Hermite bridge curve in physical nm coordinates.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CubicHermite3 {
    pub p0_nm: [f32; 3],
    /// Outward unit tangent leaving `p0_nm` into the gap.
    pub t0: [f32; 3],
    pub p1_nm: [f32; 3],
    /// Inward unit tangent arriving at `p1_nm` from the gap (`= -t1_outward`).
    pub t1: [f32; 3],
    pub chord_nm: f32,
}

impl CubicHermite3 {
    #[inline]
    pub fn eval(&self, u: f32) -> [f32; 3] {
        let u2 = u * u;
        let u3 = u2 * u;
        let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
        let h10 = u3 - 2.0 * u2 + u;
        let h01 = -2.0 * u3 + 3.0 * u2;
        let h11 = u3 - u2;
        let d = self.chord_nm;
        [
            h00 * self.p0_nm[0] + h10 * d * self.t0[0] + h01 * self.p1_nm[0] + h11 * d * self.t1[0],
            h00 * self.p0_nm[1] + h10 * d * self.t0[1] + h01 * self.p1_nm[1] + h11 * d * self.t1[1],
            h00 * self.p0_nm[2] + h10 * d * self.t0[2] + h01 * self.p1_nm[2] + h11 * d * self.t1[2],
        ]
    }

    #[inline]
    pub fn deriv(&self, u: f32) -> [f32; 3] {
        let u2 = u * u;
        let dh00 = 6.0 * u2 - 6.0 * u;
        let dh10 = 3.0 * u2 - 4.0 * u + 1.0;
        let dh01 = -6.0 * u2 + 6.0 * u;
        let dh11 = 3.0 * u2 - 2.0 * u;
        let d = self.chord_nm;
        [
            dh00 * self.p0_nm[0] + dh10 * d * self.t0[0] + dh01 * self.p1_nm[0] + dh11 * d * self.t1[0],
            dh00 * self.p0_nm[1] + dh10 * d * self.t0[1] + dh01 * self.p1_nm[1] + dh11 * d * self.t1[1],
            dh00 * self.p0_nm[2] + dh10 * d * self.t0[2] + dh01 * self.p1_nm[2] + dh11 * d * self.t1[2],
        ]
    }

    #[inline]
    pub fn deriv2(&self, u: f32) -> [f32; 3] {
        let d2h00 = 12.0 * u - 6.0;
        let d2h10 = 6.0 * u - 4.0;
        let d2h01 = -12.0 * u + 6.0;
        let d2h11 = 6.0 * u - 2.0;
        let d = self.chord_nm;
        [
            d2h00 * self.p0_nm[0] + d2h10 * d * self.t0[0] + d2h01 * self.p1_nm[0] + d2h11 * d * self.t1[0],
            d2h00 * self.p0_nm[1] + d2h10 * d * self.t0[1] + d2h01 * self.p1_nm[1] + d2h11 * d * self.t1[1],
            d2h00 * self.p0_nm[2] + d2h10 * d * self.t0[2] + d2h01 * self.p1_nm[2] + d2h11 * d * self.t1[2],
        ]
    }

    /// Samples the curve uniformly by arc-length (`step <= max_step_nm`), returning
    /// `(points_nm, arc_s_nm, total_arc_nm, kappa_max_inv_nm, bend_energy_dimless, has_backtrack)`.
    pub fn sample_arc(&self, max_step_nm: f32) -> (Vec<[f32; 3]>, Vec<f32>, f32, f32, f64, bool) {
        let n_sub = ((self.chord_nm / max_step_nm.max(0.25)).ceil() as usize).max(8);
        let chord_hat = normalize3(sub3(self.p1_nm, self.p0_nm));
        let mut pts = Vec::with_capacity(n_sub + 1);
        let mut s_vals = Vec::with_capacity(n_sub + 1);
        let mut arc = 0.0f32;
        let mut kappa_max = 0.0f32;
        let mut bend_energy = 0.0f64;
        let mut backtrack = false;
        let mut prev = self.eval(0.0);
        pts.push(prev);
        s_vals.push(0.0);

        for i in 1..=n_sub {
            let u = i as f32 / n_sub as f32;
            let p = self.eval(u);
            let ds = norm3(sub3(p, prev));
            arc += ds;
            pts.push(p);
            s_vals.push(arc);
            prev = p;

            let d1 = self.deriv(u);
            let d1_len = norm3(d1);
            if d1_len < 1e-4 || dot3(d1, chord_hat) / d1_len < 0.25 {
                backtrack = true;
            } else {
                let d2 = self.deriv2(u);
                let cr = cross3(d1, d2);
                let kappa = norm3(cr) / (d1_len * d1_len * d1_len).max(1e-9);
                if kappa > kappa_max {
                    kappa_max = kappa;
                }
                // Dimensionless Euler elastica bending energy with r0 = 10 nm
                bend_energy += 10.0 * (kappa as f64) * (kappa as f64) * (ds as f64);
            }
        }
        (pts, s_vals, arc, kappa_max, bend_energy, backtrack)
    }
}

/// Immutable detected track record (v2 schema, extending `ThinFilamentTrack`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DetectedTrack {
    pub id: u32,
    pub kind: TrackKind,
    pub scale_origin: ScaleOrigin,
    pub parent_trunk_id: Option<u32>,
    /// Ordered 3D centerline points in native volume voxel coordinates `(x, y, z)`.
    pub points_vox: Vec<[f32; 3]>,
    /// Ordered 3D centerline points in physical nm coordinates (`origin + (vox + 0.5) * apix`).
    pub points_nm: Vec<[f32; 3]>,
    pub length_nm: f32,
    pub mean_score: f32,
    pub verified_z: f32,
    /// Optional physical bin level on which this track was verified (`1`, `2`, or `4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_on_bin: Option<u8>,
    /// Optional scale source provenance (`"external"`, `"synth"`, or `"target"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level_source: Option<String>,
    /// Optional discovery channel (`"native"`, `"guidedSplit"`, `"unguided"`, `"coarseInherited"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discovery: Option<String>,
    /// Optional disjoint-block verification Z measured directly on the fine target volume (`bin1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_verified_z: Option<f32>,
    /// Optional coarse-trunk replication Z against 16 lateral decoys on target proxy (`CR-4`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trunk_replication_z: Option<f32>,
}

impl DetectedTrack {
    pub fn from_thin(
        tr: &ThinFilamentTrack,
        apix_nm: [f32; 3],
        origin_nm: [f32; 3],
        kind: TrackKind,
        scale_origin: ScaleOrigin,
        parent_trunk_id: Option<u32>,
    ) -> Self {
        let points_nm: Vec<[f32; 3]> = tr
            .points_vox
            .iter()
            .map(|&v| vox_to_nm(v, apix_nm, origin_nm))
            .collect();
        Self {
            id: tr.id,
            kind,
            scale_origin,
            parent_trunk_id,
            points_vox: tr.points_vox.clone(),
            points_nm,
            length_nm: tr.length_nm,
            mean_score: tr.mean_score,
            verified_z: tr.verified_z,
            verified_on_bin: None,
            level_source: None,
            discovery: None,
            target_verified_z: None,
            trunk_replication_z: None,
        }
    }
}

/// Cross-scale arc-length coverage interval ledger (`Pillar 0`, `04_final_design.md` §3.2).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ParentCoverageInterval {
    pub parent_trunk_id: u32,
    pub s0_nm: f32,
    pub s1_nm: f32,
    pub child_track_ids: Vec<u32>,
}

/// Full audit proof for every proposed/evaluated gap bridge.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BridgeProof {
    pub id: u32,
    pub ends: [(u32, End); 2],
    pub curve_nm: CubicHermite3,
    pub gap_nm: f32,
    pub usable_nm: f32,
    pub bend_deg: f32,
    pub kappa_max_inv_nm: f32,
    pub bend_energy: f32,
    pub t_obs: f32,
    pub decoy_med: f32,
    pub decoy_mad: f32,
    pub z_gap: f32,
    pub p_pool: Option<f32>,
    pub null_stratum: Option<u16>,
    pub n_null: u32,
    pub k_valid: u16,
    pub half_means: Option<[f32; 2]>,
    pub max_block_share: Option<f32>,
    pub kind: EdgeKind,
    pub reject_reason: Option<RejectReason>,
}

/// Independent tip-to-side Arp2/3 branch junction record (never merges tracks).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JunctionRecord {
    pub id: u32,
    pub tip: (u32, End),
    pub target_track_id: u32,
    pub target_s_nm: f32,
    pub dist_nm: f32,
    pub angle_deg: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MergedChainSummary {
    pub chain_id: u32,
    pub track_ids: Vec<u32>,
    pub bridge_ids: Vec<u32>,
    pub detected_nm: f32,
    pub bridged_nm: f32,
    pub span_nm: f32,
}

/// Canonical `.tracks.json` (`schema_version = 2`) immutable filament graph.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FilamentGraph {
    pub schema_version: u32,
    pub lineage: EvidenceLineage,
    pub source_sha256: Option<String>,
    pub dims: [usize; 3],
    pub apix_a: [f32; 3],
    pub origin_a: [f32; 3],
    pub tracks: Vec<DetectedTrack>,
    pub coarse_trunks: Vec<DetectedTrack>,
    pub parent_coverage: Vec<ParentCoverageInterval>,
    pub bridges: Vec<BridgeProof>,
    pub junctions: Vec<JunctionRecord>,
    pub merged_chains: Vec<MergedChainSummary>,
}

impl FilamentGraph {
    /// Returns strictly verified `Detected` single-filament tracks (`PointProv::Detected`,
    /// `TrackKind::SingleFilament`) safe for downstream `tmv dock` and `tmv sta`.
    pub fn canonical_detected_single_tracks(&self) -> Vec<&DetectedTrack> {
        if self.lineage != EvidenceLineage::Canonical {
            return Vec::new();
        }
        self.tracks
            .iter()
            .filter(|t| t.kind == TrackKind::SingleFilament)
            .collect()
    }

    pub fn verified_bridges(&self) -> impl Iterator<Item = &BridgeProof> {
        self.bridges.iter().filter(|b| b.kind == EdgeKind::VerifiedGap)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RasterProv {
    /// Only directly detected single-filament points (default for `tmv dock` / `tmv sta`).
    DetectedOnly,
    /// Detected single-filament points + `VerifiedGap` bridges (for continuity visualization).
    AllVerified,
    /// Only `VerifiedGap` bridge segments (for dashed/highlight QC overlay).
    BridgesOnly,
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}

#[inline]
fn normalize3(a: [f32; 3]) -> [f32; 3] {
    let l = norm3(a);
    if l > 1e-6 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [1.0, 0.0, 0.0]
    }
}

#[inline]
fn ortho_basis(u: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let xy = (u[0] * u[0] + u[1] * u[1]).sqrt();
    let e1 = if xy > 1e-4 {
        [-u[1] / xy, u[0] / xy, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let e2 = normalize3(cross3(u, e1));
    (e1, e2)
}

#[inline]
fn angle_deg_between(a: [f32; 3], b: [f32; 3]) -> f32 {
    dot3(a, b).clamp(-1.0, 1.0).acos().to_degrees()
}

/// Trilinear interpolation on a 3D float volume at voxel coordinates `(vx, vy, vz)`.
#[inline]
fn sample_trilinear(vol: &[f32], dims: [usize; 3], vox: [f32; 3]) -> Option<f32> {
    let [nx, ny, nz] = dims;
    let (x, y, z) = (vox[0], vox[1], vox[2]);
    if x < 0.0
        || y < 0.0
        || z < 0.0
        || x > (nx as f32 - 1.0)
        || y > (ny as f32 - 1.0)
        || z > (nz as f32 - 1.0)
    {
        return None;
    }
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let z0 = z.floor() as usize;
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let z1 = (z0 + 1).min(nz - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let fz = z - z0 as f32;

    let at = |xx: usize, yy: usize, zz: usize| vol[(zz * ny + yy) * nx + xx];
    let c000 = at(x0, y0, z0);
    let c100 = at(x1, y0, z0);
    let c010 = at(x0, y1, z0);
    let c110 = at(x1, y1, z0);
    let c001 = at(x0, y0, z1);
    let c101 = at(x1, y0, z1);
    let c011 = at(x0, y1, z1);
    let c111 = at(x1, y1, z1);

    let c00 = c000 + (c100 - c000) * fx;
    let c10 = c010 + (c110 - c010) * fx;
    let c01 = c001 + (c101 - c001) * fx;
    let c11 = c011 + (c111 - c011) * fx;
    let c0 = c00 + (c10 - c00) * fy;
    let c1 = c01 + (c11 - c01) * fy;
    Some(c0 + (c1 - c0) * fz)
}

#[inline]
fn is_excluded_vox(excl: &[bool], dims: [usize; 3], vox: [f32; 3]) -> bool {
    let [nx, ny, nz] = dims;
    let ix = vox[0].round() as isize;
    let iy = vox[1].round() as isize;
    let iz = vox[2].round() as isize;
    if ix < 0 || iy < 0 || iz < 0 || ix >= nx as isize || iy >= ny as isize || iz >= nz as isize {
        return true;
    }
    excl[(iz as usize * ny + iy as usize) * nx + ix as usize]
}

/// Checks if an 8-step straight segment between two physical points crosses any `excl` voxel.
fn ray_hits_excl(
    p_a_nm: [f32; 3],
    p_b_nm: [f32; 3],
    excl: &[bool],
    dims: [usize; 3],
    apix_nm: [f32; 3],
    origin_nm: [f32; 3],
) -> bool {
    for k in 1..=8 {
        let t = k as f32 / 8.0;
        let p = [
            p_a_nm[0] + (p_b_nm[0] - p_a_nm[0]) * t,
            p_a_nm[1] + (p_b_nm[1] - p_a_nm[1]) * t,
            p_a_nm[2] + (p_b_nm[2] - p_a_nm[2]) * t,
        ];
        if is_excluded_vox(excl, dims, nm_to_vox(p, apix_nm, origin_nm)) {
            return true;
        }
    }
    false
}

/// Computes outward unit tangent at a track endpoint by PCA over the terminal `window_nm` arc.
fn tip_pca_tangent(pts_nm: &[[f32; 3]], end: End, window_nm: f32) -> Option<[f32; 3]> {
    if pts_nm.len() < 2 {
        return None;
    }
    let mut seg: Vec<[f32; 3]> = Vec::new();
    let mut arc = 0.0f32;
    match end {
        End::Start => {
            seg.push(pts_nm[0]);
            for i in 1..pts_nm.len() {
                arc += norm3(sub3(pts_nm[i], pts_nm[i - 1]));
                seg.push(pts_nm[i]);
                if arc >= window_nm {
                    break;
                }
            }
        }
        End::End => {
            let n = pts_nm.len();
            seg.push(pts_nm[n - 1]);
            for i in (0..(n - 1)).rev() {
                arc += norm3(sub3(pts_nm[i], pts_nm[i + 1]));
                seg.push(pts_nm[i]);
                if arc >= window_nm {
                    break;
                }
            }
        }
    }
    if seg.len() < 2 {
        return None;
    }
    // Outward direction roughly points from `seg.last()` -> `seg[0]`
    let coarse_out = normalize3(sub3(seg[0], *seg.last().unwrap()));
    if seg.len() == 2 {
        return Some(coarse_out);
    }

    // 3x3 covariance matrix power iteration (8 iterations gives <1e-6 accuracy on 1D segments)
    let inv_n = 1.0 / seg.len() as f32;
    let mut mean = [0.0f32; 3];
    for p in &seg {
        mean[0] += p[0] * inv_n;
        mean[1] += p[1] * inv_n;
        mean[2] += p[2] * inv_n;
    }
    let mut cov = [[0.0f32; 3]; 3];
    for p in &seg {
        let d = sub3(*p, mean);
        for r in 0..3 {
            for c in 0..3 {
                cov[r][c] += d[r] * d[c];
            }
        }
    }
    let mut v = coarse_out;
    for _ in 0..10 {
        let nv = [
            cov[0][0] * v[0] + cov[0][1] * v[1] + cov[0][2] * v[2],
            cov[1][0] * v[0] + cov[1][1] * v[1] + cov[1][2] * v[2],
            cov[2][0] * v[0] + cov[2][1] * v[1] + cov[2][2] * v[2],
        ];
        if norm3(nv) < 1e-8 {
            return Some(coarse_out);
        }
        v = normalize3(nv);
    }
    if dot3(v, coarse_out) < 0.0 {
        v = scale3(v, -1.0);
    }
    Some(v)
}

#[derive(Clone, Copy)]
struct TrackSamplePt {
    track_id: u32,
    p_nm: [f32; 3],
    tangent: [f32; 3],
    s_nm: f32,
}

struct SpatialPointGrid {
    cell_nm: f32,
    bins: HashMap<(i32, i32, i32), Vec<usize>>,
    pts: Vec<TrackSamplePt>,
}

impl SpatialPointGrid {
    fn build(tracks: &[DetectedTrack], cell_nm: f32) -> Self {
        let mut pts = Vec::new();
        for tr in tracks {
            if tr.kind != TrackKind::SingleFilament || tr.points_nm.len() < 2 {
                continue;
            }
            let mut s = 0.0f32;
            for i in 0..tr.points_nm.len() {
                if i > 0 {
                    s += norm3(sub3(tr.points_nm[i], tr.points_nm[i - 1]));
                }
                let p_prev = tr.points_nm[i.saturating_sub(1)];
                let p_next = tr.points_nm[(i + 1).min(tr.points_nm.len() - 1)];
                let t = normalize3(sub3(p_next, p_prev));
                pts.push(TrackSamplePt {
                    track_id: tr.id,
                    p_nm: tr.points_nm[i],
                    tangent: t,
                    s_nm: s,
                });
            }
        }
        let inv = 1.0 / cell_nm.max(1.0);
        let mut bins: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
        for (i, pt) in pts.iter().enumerate() {
            let key = (
                (pt.p_nm[0] * inv).floor() as i32,
                (pt.p_nm[1] * inv).floor() as i32,
                (pt.p_nm[2] * inv).floor() as i32,
            );
            bins.entry(key).or_default().push(i);
        }
        Self { cell_nm, bins, pts }
    }

    fn query_radius<F: FnMut(&TrackSamplePt, f32)>(&self, center: [f32; 3], r_nm: f32, mut f: F) {
        let inv = 1.0 / self.cell_nm.max(1.0);
        let cx = (center[0] * inv).floor() as i32;
        let cy = (center[1] * inv).floor() as i32;
        let cz = (center[2] * inv).floor() as i32;
        let rad = (r_nm * inv).ceil() as i32;
        let r2 = r_nm * r_nm;
        for dz in -rad..=rad {
            for dy in -rad..=rad {
                for dx in -rad..=rad {
                    if let Some(list) = self.bins.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &idx in list {
                            let pt = &self.pts[idx];
                            let d = sub3(pt.p_nm, center);
                            let d2 = dot3(d, d);
                            if d2 <= r2 {
                                f(pt, d2.sqrt());
                            }
                        }
                    }
                }
            }
        }
    }
}

fn median_mad(vals: &[f32]) -> (f32, f32) {
    if vals.is_empty() {
        return (0.0, 1.0);
    }
    let mut s = vals.to_vec();
    s.sort_unstable_by(f32::total_cmp);
    let m = s.len();
    let med = if m % 2 == 1 {
        s[m / 2]
    } else {
        0.5 * (s[m / 2 - 1] + s[m / 2])
    };
    let mut devs: Vec<f32> = s.iter().map(|&v| (v - med).abs()).collect();
    devs.sort_unstable_by(f32::total_cmp);
    let mad = if m % 2 == 1 {
        devs[m / 2]
    } else {
        0.5 * (devs[m / 2 - 1] + devs[m / 2])
    };
    (med, mad)
}

/// 4D stratum key for pooled empirical null calibration (3 elev × 3 local_sd × 3 usable × 2 dense_bundle).
fn stratum_key(abs_cz: f32, local_mad: f32, usable_nm: f32, s_nn: f32) -> u16 {
    let eb = if abs_cz < 0.25 {
        0
    } else if abs_cz < 0.55 {
        1
    } else {
        2
    };
    let sb = if local_mad < 0.35 {
        0
    } else if local_mad < 0.70 {
        1
    } else {
        2
    };
    let ub = if usable_nm < 12.0 {
        0
    } else if usable_nm < 22.0 {
        1
    } else {
        2
    };
    let db = if s_nn < 14.0 { 1 } else { 0 };
    (((eb * 3 + sb) * 3 + ub) * 2 + db) as u16
}

#[derive(Clone)]
struct TipInfo {
    track_id: u32,
    end: End,
    p_nm: [f32; 3],
    t_out: [f32; 3],
    length_nm: f32,
    s_nn_nm: f32,
}

#[derive(Clone)]
struct RawProposal {
    id: u32,
    a: TipInfo,
    b: TipInfo,
    curve: CubicHermite3,
    gap_nm: f32,
    usable_nm: f32,
    bend_deg: f32,
    kappa_max: f32,
    bend_energy: f64,
    interior_pts_nm: Vec<[f32; 3]>,
    interior_s_nm: Vec<f32>,
    s_nn_pair: f32,
    short_untested: bool,
}

/// Runs the complete hardened Pillar 1 gap-completion and junction-discovery pipeline on an
/// immutable set of `DetectedTrack` segments and a canonical `verify_filt` field.
#[allow(clippy::too_many_arguments)]
pub fn link_filament_gaps(
    tracks: Vec<DetectedTrack>,
    coarse_trunks: Vec<DetectedTrack>,
    parent_coverage: Vec<ParentCoverageInterval>,
    verify_filt: &[f32],
    excl: &[bool],
    dims: [usize; 3],
    apix_a: [f32; 3],
    origin_a: [f32; 3],
    lineage: EvidenceLineage,
    source_sha256: Option<String>,
    cfg: &BridgeConfig,
) -> FilamentGraph {
    let apix_nm = [apix_a[0] * 0.1, apix_a[1] * 0.1, apix_a[2] * 0.1];
    let origin_nm = [origin_a[0] * 0.1, origin_a[1] * 0.1, origin_a[2] * 0.1];
    let apix_min_nm = apix_nm[0].min(apix_nm[1]).min(apix_nm[2]);

    let pt_grid = SpatialPointGrid::build(&tracks, 12.0);
    let track_lengths_nm: HashMap<u32, f32> = tracks
        .iter()
        .filter(|t| t.kind == TrackKind::SingleFilament)
        .map(|t| (t.id, t.length_nm))
        .collect();

    // 1. Extract stable SingleFilament endpoints (16 nm vs 10 nm PCA agreement <= 18°)
    let mut tips: Vec<TipInfo> = Vec::new();
    let mut all_single_tips: Vec<(u32, End, [f32; 3], [f32; 3])> = Vec::new();
    for tr in &tracks {
        if tr.kind != TrackKind::SingleFilament || tr.points_nm.len() < 3 {
            continue;
        }
        for &end in &[End::Start, End::End] {
            let p_nm = match end {
                End::Start => tr.points_nm[0],
                End::End => *tr.points_nm.last().unwrap(),
            };
            let Some(t16) = tip_pca_tangent(&tr.points_nm, end, 16.0) else {
                continue;
            };
            all_single_tips.push((tr.id, end, p_nm, t16));
            let Some(t10) = tip_pca_tangent(&tr.points_nm, end, 10.0) else {
                continue;
            };
            if angle_deg_between(t16, t10) > 18.0 {
                continue; // Unstable tip excluded from gap bridging
            }
            // Nearest parallel neighbor distance `s_nn` within 30 nm
            let mut s_nn = f32::INFINITY;
            pt_grid.query_radius(p_nm, 30.0, |pt, _dist| {
                if pt.track_id == tr.id {
                    return;
                }
                if dot3(pt.tangent, t16).abs() >= 0.85 {
                    let v = sub3(pt.p_nm, p_nm);
                    let along = dot3(v, t16);
                    let lat = norm3(sub3(v, scale3(t16, along)));
                    if lat > 1.5 && lat < s_nn {
                        s_nn = lat;
                    }
                }
            });
            tips.push(TipInfo {
                track_id: tr.id,
                end,
                p_nm,
                t_out: t16,
                length_nm: tr.length_nm,
                s_nn_nm: s_nn,
            });
        }
    }

    // 2. Spatial-hash geometric candidate proposal (`fil.propose`)
    let cell = cfg.g_max_nm.max(10.0);
    let inv_c = 1.0 / cell;
    let mut tip_bins: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
    for (i, tip) in tips.iter().enumerate() {
        let key = (
            (tip.p_nm[0] * inv_c).floor() as i32,
            (tip.p_nm[1] * inv_c).floor() as i32,
            (tip.p_nm[2] * inv_c).floor() as i32,
        );
        tip_bins.entry(key).or_default().push(i);
    }

    let mut proposals: Vec<RawProposal> = Vec::new();
    let mut next_pid = 1u32;
    let min_req_usable = cfg.min_usable_nm.max(3.0 * apix_min_nm);

    for i in 0..tips.len() {
        let ta = &tips[i];
        let cx = (ta.p_nm[0] * inv_c).floor() as i32;
        let cy = (ta.p_nm[1] * inv_c).floor() as i32;
        let cz = (ta.p_nm[2] * inv_c).floor() as i32;
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let Some(bucket) = tip_bins.get(&(cx + dx, cy + dy, cz + dz)) else {
                        continue;
                    };
                    for &j in bucket {
                        if j <= i {
                            continue;
                        }
                        let tb = &tips[j];
                        if ta.track_id == tb.track_id {
                            continue;
                        }
                        let diff = sub3(tb.p_nm, ta.p_nm);
                        let d = norm3(diff);
                        let d_cap = cfg.g_max_nm.min(ta.length_nm.min(tb.length_nm));
                        if d < cfg.d_min_nm || d > d_cap {
                            continue;
                        }
                        let c_hat = scale3(diff, 1.0 / d);
                        let ang_a = angle_deg_between(ta.t_out, c_hat);
                        let ang_b = angle_deg_between(tb.t_out, scale3(c_hat, -1.0));
                        let ang_ab = angle_deg_between(ta.t_out, scale3(tb.t_out, -1.0));
                        if ang_a > cfg.theta_max_deg
                            || ang_b > cfg.theta_max_deg
                            || ang_ab > cfg.theta_max_deg * 1.35
                        {
                            continue;
                        }

                        // Circular-arc-invariant transverse step `|diff ⊥ t_bar|`:
                        // Exact 0 nm on any circular arc, exact `s_nn` on any parallel-strand S-jump!
                        let t_bar_raw = sub3(ta.t_out, tb.t_out);
                        if norm3(t_bar_raw) < 1e-4 {
                            continue;
                        }
                        let t_bar = normalize3(t_bar_raw);
                        let s_nn_pair = ta.s_nn_nm.min(tb.s_nn_nm);
                        let lat_gate = cfg
                            .max_lateral_nm
                            .min(cfg.lateral_snn_frac * s_nn_pair);
                        let lat_step = norm3(sub3(diff, scale3(t_bar, dot3(diff, t_bar))));
                        if lat_step > lat_gate {
                            continue;
                        }

                        let curve = CubicHermite3 {
                            p0_nm: ta.p_nm,
                            t0: ta.t_out,
                            p1_nm: tb.p_nm,
                            t1: scale3(tb.t_out, -1.0),
                            chord_nm: d,
                        };
                        let (pts, s_vals, arc_nm, kappa_max, bend_e, backtrack) =
                            curve.sample_arc(1.0);
                        // Gate on physical smooth arc curvature `(ang_a + ang_b)/d` plus anti-kink bound
                        // (avoids rejecting real 1-voxel tip-jittered F-actin gaps via `6*Δ/d²` endpoint spikes).
                        let kappa_arc = (ang_a.to_radians() + ang_b.to_radians()) / d.max(1.0);
                        let hermite_kink_cap = 1.0 / (cfg.r_min_nm * 0.35).max(8.0);
                        if backtrack
                            || kappa_arc > (1.0 / cfg.r_min_nm.max(1.0))
                            || kappa_max > hermite_kink_cap
                        {
                            continue;
                        }

                        // Check curve does not hit excl or approach a 3rd parallel track < 4.0 nm
                        let mut blocked = false;
                        for (pi, &p) in pts.iter().enumerate() {
                            let s = s_vals[pi];
                            let vox = nm_to_vox(p, apix_nm, origin_nm);
                            if sample_trilinear(verify_filt, dims, vox).is_none()
                                || is_excluded_vox(excl, dims, vox)
                            {
                                blocked = true;
                                break;
                            }
                            // Only check interior (> 2.5 nm from own endpoints) for 3rd-track clash
                            if s > 2.5 && s < (arc_nm - 2.5) {
                                let mut hit_third = false;
                                pt_grid.query_radius(p, 4.0, |q, _dist| {
                                    if q.track_id != ta.track_id
                                        && q.track_id != tb.track_id
                                        && dot3(q.tangent, c_hat).abs() >= 0.80
                                    {
                                        hit_third = true;
                                    }
                                });
                                if hit_third {
                                    blocked = true;
                                    break;
                                }
                            }
                        }
                        if blocked {
                            continue;
                        }

                        let h = cfg.guard_band_nm;
                        let usable_nm = (arc_nm - 2.0 * h).max(0.0);
                        let mut int_pts = Vec::new();
                        let mut int_s = Vec::new();
                        for (pi, &p) in pts.iter().enumerate() {
                            let s = s_vals[pi];
                            if s >= h && s <= (arc_nm - h) {
                                int_pts.push(p);
                                int_s.push(s - h);
                            }
                        }
                        let short_untested = usable_nm < min_req_usable || int_pts.len() < 4;

                        proposals.push(RawProposal {
                            id: next_pid,
                            a: ta.clone(),
                            b: tb.clone(),
                            curve,
                            gap_nm: arc_nm,
                            usable_nm,
                            bend_deg: ang_a.max(ang_b),
                            kappa_max,
                            bend_energy: bend_e,
                            interior_pts_nm: int_pts,
                            interior_s_nm: int_s,
                            s_nn_pair,
                            short_untested,
                        });
                        next_pid += 1;
                    }
                }
            }
        }
    }

    // 3. Parallel 1-DOF verification + single-stage K=64 same-compartment decoy null (`fil.verify`)
    // Deterministic radial ring offsets: 4 radii x 16 angles = 64 pure translations
    const RADII_NM: [f32; 4] = [10.0, 15.0, 20.0, 28.0];
    const N_ANG: usize = 16;

    struct EvalResult {
        proof: BridgeProof,
        stratum: u16,
        decoy_z_samples: Vec<f32>,
        passed_local_gate: bool,
    }

    let evals: Vec<EvalResult> = proposals
        .par_iter()
        .map(|prop| {
            let ends = [(prop.a.track_id, prop.a.end), (prop.b.track_id, prop.b.end)];
            if prop.short_untested {
                return EvalResult {
                    proof: BridgeProof {
                        id: prop.id,
                        ends,
                        curve_nm: prop.curve,
                        gap_nm: prop.gap_nm,
                        usable_nm: prop.usable_nm,
                        bend_deg: prop.bend_deg,
                        kappa_max_inv_nm: prop.kappa_max,
                        bend_energy: prop.bend_energy as f32,
                        t_obs: 0.0,
                        decoy_med: 0.0,
                        decoy_mad: 0.0,
                        z_gap: 0.0,
                        p_pool: None,
                        null_stratum: None,
                        n_null: 0,
                        k_valid: 0,
                        half_means: None,
                        max_block_share: None,
                        kind: EdgeKind::ShortGapUntested,
                        reject_reason: Some(RejectReason::TooShort),
                    },
                    stratum: 0,
                    decoy_z_samples: Vec::new(),
                    passed_local_gate: false,
                };
            }

            // Sample VerifyField along frozen interior arc
            let mut obs_vals = Vec::with_capacity(prop.interior_pts_nm.len());
            for &p in &prop.interior_pts_nm {
                let v = sample_trilinear(verify_filt, dims, nm_to_vox(p, apix_nm, origin_nm))
                    .unwrap_or(0.0);
                obs_vals.push(v);
            }
            let t_obs = obs_vals.iter().sum::<f32>() / obs_vals.len().max(1) as f32;

            // Two-half means
            let half_n = obs_vals.len() / 2;
            let h0 = obs_vals[..half_n].iter().sum::<f32>() / half_n.max(1) as f32;
            let h1 = obs_vals[half_n..].iter().sum::<f32>()
                / (obs_vals.len() - half_n).max(1) as f32;

            // Deterministic K=64 same-compartment pure-translation decoys
            let c_hat = normalize3(sub3(prop.b.p_nm, prop.a.p_nm));
            let (e1, e2) = ortho_basis(c_hat);
            let mid_nm = prop.interior_pts_nm[prop.interior_pts_nm.len() / 2];

            let mut decoy_ts = Vec::with_capacity(64);
            for &r in &RADII_NM {
                for ia in 0..N_ANG {
                    let ang = (ia as f32) * (std::f32::consts::TAU / N_ANG as f32);
                    let shift = add3(scale3(e1, r * ang.cos()), scale3(e2, r * ang.sin()));
                    let dec_mid = add3(mid_nm, shift);

                    // Compartment isolation: never cross an excl membrane wall into empty ice!
                    if ray_hits_excl(mid_nm, dec_mid, excl, dims, apix_nm, origin_nm) {
                        continue;
                    }

                    let mut sum = 0.0f32;
                    let mut bad = false;
                    let mut coincide_cnt = 0usize;
                    let m = prop.interior_pts_nm.len();
                    for &p in &prop.interior_pts_nm {
                        let dp = add3(p, shift);
                        let vox = nm_to_vox(dp, apix_nm, origin_nm);
                        if is_excluded_vox(excl, dims, vox) {
                            bad = true;
                            break;
                        }
                        let Some(val) = sample_trilinear(verify_filt, dims, vox) else {
                            bad = true;
                            break;
                        };
                        sum += val;

                        // Coincidence-only check (< 2.0 nm); NO <5 nm exclusion (zero valley bias!)
                        let mut near_self = false;
                        pt_grid.query_radius(dp, 2.0, |_q, _dist| {
                            near_self = true;
                        });
                        if near_self {
                            coincide_cnt += 1;
                        }
                    }
                    if bad || coincide_cnt * 2 > m {
                        continue;
                    }
                    decoy_ts.push(sum / m as f32);
                }
            }

            let k_valid = decoy_ts.len() as u16;
            if k_valid < cfg.min_valid_decoys {
                return EvalResult {
                    proof: BridgeProof {
                        id: prop.id,
                        ends,
                        curve_nm: prop.curve,
                        gap_nm: prop.gap_nm,
                        usable_nm: prop.usable_nm,
                        bend_deg: prop.bend_deg,
                        kappa_max_inv_nm: prop.kappa_max,
                        bend_energy: prop.bend_energy as f32,
                        t_obs,
                        decoy_med: 0.0,
                        decoy_mad: 0.0,
                        z_gap: 0.0,
                        p_pool: None,
                        null_stratum: None,
                        n_null: 0,
                        k_valid,
                        half_means: Some([h0, h1]),
                        max_block_share: None,
                        kind: EdgeKind::Undetermined,
                        reject_reason: Some(RejectReason::LowDecoyCount),
                    },
                    stratum: 0,
                    decoy_z_samples: Vec::new(),
                    passed_local_gate: false,
                };
            }

            let (dec_med, dec_mad) = median_mad(&decoy_ts);
            let sigma0 = (1.4826 * dec_mad).max(cfg.sigma_floor);
            let z_gap = (t_obs - dec_med) / sigma0;
            let strat = stratum_key(c_hat[2].abs(), dec_mad, prop.usable_nm, prop.s_nn_pair);

            // Symmetry-standardized decoy Z-scores for pooled stratum null
            let mut dec_zs = Vec::with_capacity(decoy_ts.len());
            for (di, &tv) in decoy_ts.iter().enumerate() {
                // Leave-one-out median/MAD (fast O(K) slice since K <= 64)
                let mut others = Vec::with_capacity(decoy_ts.len() - 1);
                for (oj, &ov) in decoy_ts.iter().enumerate() {
                    if oj != di {
                        others.push(ov);
                    }
                }
                let (om, omad) = median_mad(&others);
                let osig = (1.4826 * omad).max(cfg.sigma_floor);
                dec_zs.push((tv - om) / osig);
            }

            // 10 nm block uniformity check (kills single-ribosome bright blob false bridges!)
            let n_blocks = ((prop.usable_nm / 10.0).floor() as usize).max(1);
            let mut block_means = Vec::with_capacity(n_blocks);
            if n_blocks >= 2 {
                let mut b_sums = vec![0.0f32; n_blocks];
                let mut b_cnts = vec![0usize; n_blocks];
                for (si, &s) in prop.interior_s_nm.iter().enumerate() {
                    let bi = ((s / prop.usable_nm.max(1e-3)) * n_blocks as f32).floor() as usize;
                    let bi = bi.min(n_blocks - 1);
                    b_sums[bi] += obs_vals[si];
                    b_cnts[bi] += 1;
                }
                for bi in 0..n_blocks {
                    if b_cnts[bi] > 0 {
                        block_means.push(b_sums[bi] / b_cnts[bi] as f32);
                    }
                }
            }
            let (max_share, block_ok) = if block_means.len() >= 2 {
                let pos_sum: f32 = block_means
                    .iter()
                    .map(|&m| (m - dec_med).max(0.0))
                    .sum();
                let max_pos = block_means
                    .iter()
                    .map(|&m| (m - dec_med).max(0.0))
                    .fold(0.0f32, f32::max);
                let share = if pos_sum > 1e-5 { max_pos / pos_sum } else { 1.0 };
                let min_bz = block_means
                    .iter()
                    .map(|&m| (m - dec_med) / sigma0)
                    .fold(f32::INFINITY, f32::min);
                (
                    Some(share),
                    share <= cfg.max_block_share && min_bz >= cfg.min_block_z,
                )
            } else {
                (None, true)
            };

            let mut rej = None;
            if h0 <= 0.0 || h1 <= 0.0 {
                rej = Some(RejectReason::NonUniformHalf);
            } else if !block_ok {
                rej = Some(RejectReason::SingleBlockDominance);
            }

            let passed_local_gate = rej.is_none();

            EvalResult {
                proof: BridgeProof {
                    id: prop.id,
                    ends,
                    curve_nm: prop.curve,
                    gap_nm: prop.gap_nm,
                    usable_nm: prop.usable_nm,
                    bend_deg: prop.bend_deg,
                    kappa_max_inv_nm: prop.kappa_max,
                    bend_energy: prop.bend_energy as f32,
                    t_obs,
                    decoy_med: dec_med,
                    decoy_mad: dec_mad,
                    z_gap,
                    p_pool: None,
                    null_stratum: Some(strat),
                    n_null: 0,
                    k_valid,
                    half_means: Some([h0, h1]),
                    max_block_share: max_share,
                    kind: if passed_local_gate {
                        EdgeKind::VerifiedGap
                    } else {
                        EdgeKind::RejectedGap
                    },
                    reject_reason: rej,
                },
                stratum: strat,
                decoy_z_samples: dec_zs,
                passed_local_gate,
            }
        })
        .collect();

    // 4. Build stratified empirical null pools & compute `p_pool`
    let mut pools: HashMap<u16, Vec<f32>> = HashMap::new();
    for ev in &evals {
        if !ev.decoy_z_samples.is_empty() {
            pools
                .entry(ev.stratum)
                .or_default()
                .extend_from_slice(&ev.decoy_z_samples);
        }
    }
    for v in pools.values_mut() {
        v.sort_unstable_by(f32::total_cmp);
    }

    let mut proofs: Vec<BridgeProof> = Vec::with_capacity(evals.len());
    let mut match_candidates: Vec<MatchEdge> = Vec::new();

    for ev in evals {
        let mut pr = ev.proof;
        if ev.passed_local_gate {
            let strat = ev.stratum;
            let pool = pools.get(&strat);
            let n_null = pool.map(|v| v.len()).unwrap_or(0);
            pr.n_null = n_null as u32;
            let passed_stat = if n_null >= cfg.min_pool_stratum {
                let slice = pool.unwrap();
                let ge_idx = slice.partition_point(|&z| z < pr.z_gap);
                let n_ge = n_null - ge_idx;
                let p = (1 + n_ge) as f32 / (n_null + 1) as f32;
                pr.p_pool = Some(p);
                pr.z_gap >= cfg.z_min && p <= cfg.p_pool_max
            } else {
                pr.p_pool = None;
                pr.z_gap >= cfg.z_min_no_pool
            };

            if passed_stat {
                let weight = (pr.z_gap as f64)
                    - cfg.len_penalty_per_nm * (pr.gap_nm as f64)
                    - cfg.bend_weight * (pr.bend_energy as f64);
                if weight > 0.0 {
                    match_candidates.push(MatchEdge {
                        id: pr.id,
                        u: (pr.ends[0].0, pr.ends[0].1.as_u8()),
                        v: (pr.ends[1].0, pr.ends[1].1.as_u8()),
                        weight,
                        z_gap: pr.z_gap,
                        gap_nm: pr.gap_nm,
                    });
                } else {
                    pr.kind = EdgeKind::RejectedGap;
                    pr.reject_reason = Some(RejectReason::BelowThreshold);
                }
            } else {
                pr.kind = EdgeKind::RejectedGap;
                pr.reject_reason = Some(RejectReason::BelowThreshold);
            }
        }
        proofs.push(pr);
    }

    // 5. Global exact degree-1 matching + anti-daisy-chain pruning + ambiguity backoff (`fil.link`)
    let match_cfg = ChainConstraintCfg {
        max_bridge_frac: cfg.max_bridge_frac,
        min_detected_between_nm: cfg.min_detected_between_nm,
        ..ChainConstraintCfg::default()
    };
    let outcome = solve_bridge_matching(&match_candidates, &track_lengths_nm, &match_cfg);

    let mut matched_ends: HashSet<EndpointKey> = HashSet::new();
    for pr in &mut proofs {
        if let Some(&dec) = outcome.decisions.get(&pr.id) {
            match dec {
                MatchDecision::Accepted => {
                    pr.kind = EdgeKind::VerifiedGap;
                    pr.reject_reason = None;
                    matched_ends.insert((pr.ends[0].0, pr.ends[0].1.as_u8()));
                    matched_ends.insert((pr.ends[1].0, pr.ends[1].1.as_u8()));
                }
                MatchDecision::Ambiguous => {
                    pr.kind = EdgeKind::AmbiguousGap;
                    pr.reject_reason = Some(RejectReason::AmbiguousMatch);
                }
                MatchDecision::PrunedByChainConstraint => {
                    pr.kind = EdgeKind::RejectedGap;
                    pr.reject_reason = Some(RejectReason::ChainConstraintPruned);
                }
                MatchDecision::ComponentOverflow => {
                    pr.kind = EdgeKind::Undetermined;
                    pr.reject_reason = Some(RejectReason::ComponentOverflow);
                }
                MatchDecision::NotSelected => {
                    pr.kind = EdgeKind::RejectedGap;
                    pr.reject_reason = Some(RejectReason::BelowThreshold);
                }
            }
        }
    }

    let merged_chains: Vec<MergedChainSummary> = outcome
        .chains
        .into_iter()
        .enumerate()
        .map(|(i, c)| MergedChainSummary {
            chain_id: (i + 1) as u32,
            track_ids: c.track_ids,
            bridge_ids: c.bridge_ids,
            detected_nm: c.detected_nm,
            bridged_nm: c.bridged_nm,
            span_nm: c.detected_nm + c.bridged_nm,
        })
        .collect();

    // 6. Independent Arp2/3 tip-to-side junction candidate detection (`fil.junctions`)
    let mut junctions: Vec<JunctionRecord> = Vec::new();
    let mut next_jid = 1u32;
    for &(tid, end, p_nm, t_out) in &all_single_tips {
        if matched_ends.contains(&(tid, end.as_u8())) {
            continue;
        }
        let mut best: Option<(u32, f32, f32, f32)> = None;
        pt_grid.query_radius(p_nm, 10.0, |pt, dist| {
            if pt.track_id == tid {
                return;
            }
            let ang = angle_deg_between(t_out, pt.tangent);
            let ang_acute = ang.min(180.0 - ang);
            if (55.0..=85.0).contains(&ang_acute) {
                if best.is_none() || dist < best.unwrap().2 {
                    best = Some((pt.track_id, pt.s_nm, dist, ang_acute));
                }
            }
        });
        if let Some((target_id, s_nm, dist_nm, angle_deg)) = best {
            junctions.push(JunctionRecord {
                id: next_jid,
                tip: (tid, end),
                target_track_id: target_id,
                target_s_nm: s_nm,
                dist_nm,
                angle_deg,
            });
            next_jid += 1;
        }
    }

    FilamentGraph {
        schema_version: 2,
        lineage,
        source_sha256,
        dims,
        apix_a,
        origin_a,
        tracks,
        coarse_trunks,
        parent_coverage,
        bridges: proofs,
        junctions,
        merged_chains,
    }
}

/// Rasterizes a `FilamentGraph` (and optional selected track ID set) into a 3D binary mask
/// honoring `RasterProv` (`DetectedOnly` vs `AllVerified` vs `BridgesOnly`).
pub fn rasterize_filament_graph(
    graph: &FilamentGraph,
    selected_track_ids: Option<&HashSet<u32>>,
    paint_r_nm: f32,
    prov: RasterProv,
) -> Vec<bool> {
    let [nx, ny, nz] = graph.dims;
    let total = nx * ny * nz;
    let mut mask = vec![false; total];
    let apix_nm = [
        (graph.apix_a[0] * 0.1).max(0.05),
        (graph.apix_a[1] * 0.1).max(0.05),
        (graph.apix_a[2] * 0.1).max(0.05),
    ];
    let origin_nm = [
        graph.origin_a[0] * 0.1,
        graph.origin_a[1] * 0.1,
        graph.origin_a[2] * 0.1,
    ];
    let rx = (paint_r_nm / apix_nm[0]).ceil() as isize;
    let ry = (paint_r_nm / apix_nm[1]).ceil() as isize;
    let rz = (paint_r_nm / apix_nm[2]).ceil() as isize;
    let r2 = paint_r_nm * paint_r_nm;

    let mut paint_pt_nm = |p_nm: [f32; 3]| {
        let vox = nm_to_vox(p_nm, apix_nm, origin_nm);
        let cx = vox[0].round() as isize;
        let cy = vox[1].round() as isize;
        let cz = vox[2].round() as isize;
        for dz in -rz..=rz {
            let zz = cz + dz;
            if zz < 0 || zz >= nz as isize {
                continue;
            }
            let dz_nm = (zz as f32 - vox[2]) * apix_nm[2];
            for dy in -ry..=ry {
                let yy = cy + dy;
                if yy < 0 || yy >= ny as isize {
                    continue;
                }
                let dy_nm = (yy as f32 - vox[1]) * apix_nm[1];
                for dx in -rx..=rx {
                    let xx = cx + dx;
                    if xx < 0 || xx >= nx as isize {
                        continue;
                    }
                    let dx_nm = (xx as f32 - vox[0]) * apix_nm[0];
                    if dx_nm * dx_nm + dy_nm * dy_nm + dz_nm * dz_nm <= r2 {
                        mask[(zz as usize * ny + yy as usize) * nx + xx as usize] = true;
                    }
                }
            }
        }
    };

    if matches!(prov, RasterProv::DetectedOnly | RasterProv::AllVerified) {
        for tr in &graph.tracks {
            if tr.kind != TrackKind::SingleFilament {
                continue;
            }
            if let Some(sel) = selected_track_ids {
                if !sel.contains(&tr.id) {
                    continue;
                }
            }
            for &p_nm in &tr.points_nm {
                paint_pt_nm(p_nm);
            }
        }
    }

    if matches!(prov, RasterProv::AllVerified | RasterProv::BridgesOnly) {
        for br in graph.verified_bridges() {
            if let Some(sel) = selected_track_ids {
                if !sel.contains(&br.ends[0].0) || !sel.contains(&br.ends[1].0) {
                    continue;
                }
            }
            let (pts, _, _, _, _, _) = br.curve_nm.sample_arc(1.0);
            for p_nm in pts {
                paint_pt_nm(p_nm);
            }
        }
    }

    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(st: &mut u64) -> f32 {
        *st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*st >> 33) as f32) / (u32::MAX as f32) - 0.5
    }

    fn make_straight_track(id: u32, x0: usize, x1: usize, y: f32, z: f32, apix_nm: f32) -> DetectedTrack {
        let mut pts_vox = Vec::new();
        let mut pts_nm = Vec::new();
        for x in x0..=x1 {
            let v = [x as f32, y, z];
            pts_vox.push(v);
            pts_nm.push(vox_to_nm(v, [apix_nm; 3], [0.0; 3]));
        }
        let len = (x1 - x0) as f32 * apix_nm;
        DetectedTrack {
            id,
            kind: TrackKind::SingleFilament,
            scale_origin: ScaleOrigin::Native,
            parent_trunk_id: None,
            points_vox: pts_vox,
            points_nm: pts_nm,
            length_nm: len,
            mean_score: 6.0,
            verified_z: 7.0,
            verified_on_bin: None,
            level_source: None,
            discovery: None,
            target_verified_z: None,
            trunk_replication_z: None,
        }
    }

    #[test]
    fn bridges_true_weak_gap_and_rejects_empty_and_ribosome_gaps() {
        let dims = [120, 96, 48];
        let apix_a = [10.0, 10.0, 10.0]; // 1.0 nm/px
        let total = dims[0] * dims[1] * dims[2];
        let excl = vec![false; total];

        // Background zero-mean Gaussian-like noise (SD ~ 0.6)
        let mut st = 12345u64;
        let mut base = vec![0.0f32; total];
        for v in &mut base {
            *v = (lcg(&mut st) + lcg(&mut st) + lcg(&mut st) + lcg(&mut st)) * 0.9;
        }

        // Tracks:
        // Row A (y=30): x=10..45 and x=65..100 (20 nm gap) WITH genuine weak continuous ridge (+1.6 SD)
        // Row B (y=66): x=10..45 and x=65..100 (20 nm gap) TRULY EMPTY NOISE (0 signal)
        // Row C (y=48, z=36): x=10..45 and x=65..100 (20 nm gap) WITH ONLY ONE BRIGHT RIBOSOME BLOB AT x=55!
        let mut vol = base.clone();
        // Paint faint ridge in Row A gap (x=45..65, y=30, z=24)
        for x in 45..=65 {
            for dz in -2isize..=2 {
                for dy in -2isize..=2 {
                    let y = (30 + dy) as usize;
                    let z = (24 + dz) as usize;
                    let r2 = (dy * dy + dz * dz) as f32;
                    vol[(z * dims[1] + y) * dims[0] + x] += 1.6 * (-r2 / 3.0).exp();
                }
            }
        }
        // Paint single bright ribosome blob at middle of Row C gap (x=55, y=48, z=36)
        for z in 33..=39 {
            for y in 45..=51 {
                for x in 53..=57 {
                    let d2 = ((x as f32 - 55.0).powi(2)
                        + (y as f32 - 48.0).powi(2)
                        + (z as f32 - 36.0).powi(2)) as f32;
                    vol[(z * dims[1] + y) * dims[0] + x] += 3.5 * (-d2 / 3.0).exp();
                }
            }
        }

        let tracks = vec![
            make_straight_track(1, 10, 45, 30.0, 24.0, 1.0),
            make_straight_track(2, 65, 100, 30.0, 24.0, 1.0),
            make_straight_track(3, 10, 45, 66.0, 24.0, 1.0),
            make_straight_track(4, 65, 100, 66.0, 24.0, 1.0),
            make_straight_track(5, 10, 45, 48.0, 36.0, 1.0),
            make_straight_track(6, 65, 100, 48.0, 36.0, 1.0),
        ];

        let cfg = BridgeConfig::for_class(FilamentClass::Actin);
        let graph = link_filament_gaps(
            tracks,
            vec![],
            vec![],
            &vol,
            &excl,
            dims,
            apix_a,
            [0.0; 3],
            EvidenceLineage::Canonical,
            None,
            &cfg,
        );

        let find_bridge = |a: u32, b: u32| {
            graph
                .bridges
                .iter()
                .find(|br| {
                    (br.ends[0].0 == a && br.ends[1].0 == b)
                        || (br.ends[0].0 == b && br.ends[1].0 == a)
                })
                .expect("expected bridge proposal")
        };

        // Row A (true weak ridge) MUST be verified!
        let br_a = find_bridge(1, 2);
        assert_eq!(
            br_a.kind,
            EdgeKind::VerifiedGap,
            "Row A weak ridge must bridge! got {br_a:?}"
        );
        // Row B (empty noise) MUST be rejected!
        let br_b = find_bridge(3, 4);
        assert_ne!(
            br_b.kind,
            EdgeKind::VerifiedGap,
            "Row B empty noise must NOT bridge! got {br_b:?}"
        );
        // Row C (single ribosome blob in empty gap) MUST be rejected (non-uniform / single-block)!
        let br_c = find_bridge(5, 6);
        assert_ne!(
            br_c.kind,
            EdgeKind::VerifiedGap,
            "Row C single ribosome blob must NOT bridge! got {br_c:?}"
        );

        // Verify provenance separation in rasterizer
        let m_det = rasterize_filament_graph(&graph, None, 2.0, RasterProv::DetectedOnly);
        let m_all = rasterize_filament_graph(&graph, None, 2.0, RasterProv::AllVerified);
        let mid_a = (24 * dims[1] + 30) * dims[0] + 55;
        assert!(!m_det[mid_a], "DetectedOnly raster must exclude bridged gap!");
        assert!(m_all[mid_a], "AllVerified raster must include verified bridge!");
    }

    #[test]
    fn preserves_arp23_70deg_branch_as_junction_never_merged() {
        let dims = [96, 96, 32];
        let total = dims[0] * dims[1] * dims[2];
        let vol = vec![0.0f32; total];
        let excl = vec![false; total];
        // Mother filament along X at y=48, z=16; Daughter branching at 70° starting 4 nm away
        let mother = make_straight_track(1, 10, 80, 48.0, 16.0, 1.0);
        let mut d_vox = Vec::new();
        let mut d_nm = Vec::new();
        let ang = 70.0f32.to_radians();
        for k in 0..30 {
            let x = 45.0 + (k as f32) * ang.cos();
            let y = 52.0 + (k as f32) * ang.sin();
            let v = [x, y, 16.0];
            d_vox.push(v);
            d_nm.push(vox_to_nm(v, [1.0; 3], [0.0; 3]));
        }
        let daughter = DetectedTrack {
            id: 2,
            kind: TrackKind::SingleFilament,
            scale_origin: ScaleOrigin::Native,
            parent_trunk_id: None,
            points_vox: d_vox,
            points_nm: d_nm,
            length_nm: 30.0,
            mean_score: 6.0,
            verified_z: 7.0,
            verified_on_bin: None,
            level_source: None,
            discovery: None,
            target_verified_z: None,
            trunk_replication_z: None,
        };
        let graph = link_filament_gaps(
            vec![mother, daughter],
            vec![],
            vec![],
            &vol,
            &excl,
            dims,
            [10.0; 3],
            [0.0; 3],
            EvidenceLineage::Canonical,
            None,
            &BridgeConfig::default(),
        );
        assert!(graph.verified_bridges().next().is_none(), "70° branch must NEVER be bridged");
        assert_eq!(graph.junctions.len(), 1, "expected 1 Arp2/3 junction candidate");
        assert!((graph.junctions[0].angle_deg - 70.0).abs() < 3.0);
    }

    #[test]
    fn dense_parallel_bundle_empty_lane_has_zero_valley_bias_hallucination() {
        // 5 tightly packed 10 nm parallel filaments; middle filament (y=48) has a TRULY EMPTY 22 nm gap!
        // With zero <5 nm exclusion valley bias, this empty lane MUST NOT falsely bridge!
        let dims = [120, 96, 48];
        let total = dims[0] * dims[1] * dims[2];
        let excl = vec![false; total];
        let mut st = 98765u64;
        let mut vol = vec![0.0f32; total];
        for v in &mut vol {
            *v = (lcg(&mut st) + lcg(&mut st) + lcg(&mut st)) * 0.7;
        }
        // Paint 4 continuous flanking bright strands at y = 28, 38, 58, 68 with realistic Mexican-hat negative surround!
        for &cy in &[28.0f32, 38.0, 58.0, 68.0] {
            for x in 10..=110 {
                for dz in -5isize..=5 {
                    for dy in -5isize..=5 {
                        let y = (cy as isize + dy).clamp(0, dims[1] as isize - 1) as usize;
                        let z = (24 + dz).clamp(0, dims[2] as isize - 1) as usize;
                        let r2 = (dy * dy + dz * dz) as f32;
                        // Positive 2 nm core - negative 4.5 nm DoG ring
                        let dog = 2.5 * (-r2 / 5.0).exp() - 0.8 * (-r2 / 18.0).exp();
                        vol[(z * dims[1] + y) * dims[0] + x] += dog;
                    }
                }
            }
        }
        let tracks = vec![
            make_straight_track(1, 10, 110, 28.0, 24.0, 1.0),
            make_straight_track(2, 10, 110, 38.0, 24.0, 1.0),
            make_straight_track(3, 10, 44, 48.0, 24.0, 1.0), // broken middle strand!
            make_straight_track(4, 66, 110, 48.0, 24.0, 1.0),
            make_straight_track(5, 10, 110, 58.0, 24.0, 1.0),
            make_straight_track(6, 10, 110, 68.0, 24.0, 1.0),
        ];
        let graph = link_filament_gaps(
            tracks,
            vec![],
            vec![],
            &vol,
            &excl,
            dims,
            [10.0; 3],
            [0.0; 3],
            EvidenceLineage::Canonical,
            None,
            &BridgeConfig::default(),
        );
        assert!(
            graph.verified_bridges().next().is_none(),
            "empty lane inside 10 nm parallel bundle must NOT falsely bridge! bridges={:?}",
            graph.bridges
        );
    }

    #[test]
    fn phase0_320_transplanted_empty_gaps_and_bright_ends_hold_false_bridge_rate_under_1pct() {
        // Codex M5 / Claude M7 Gate: >= 300 independent empty-gap trials (with bright collinear tips
        // transplanted onto spatially-correlated cryo-ET-like DoG noise!) MUST hold empirical
        // false-bridge rate <= 1.0%!
        let dims = [128, 96, 40];
        let total = dims[0] * dims[1] * dims[2];
        let excl = vec![false; total];
        let cfg = BridgeConfig::for_class(FilamentClass::Actin);

        let mut total_tested = 0usize;
        let mut false_bridges = 0usize;
        let mut st = 0x5EED_CAFEu64;

        // 16 independent noise volumes × 20 spatially separated empty-gap pairs = 320 independent trials!
        for vol_i in 0..16u64 {
            st ^= vol_i.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut raw = vec![0.0f32; total];
            for v in &mut raw {
                *v = (lcg(&mut st) + lcg(&mut st) + lcg(&mut st) + lcg(&mut st)) * 1.1;
            }
            // Apply mild 3D box correlation (~3x3x3) mimicking DoG-filtered noise autocorrelation
            let mut vol = vec![0.0f32; total];
            for z in 1..(dims[2] - 1) {
                for y in 1..(dims[1] - 1) {
                    for x in 1..(dims[0] - 1) {
                        let mut s = 0.0f32;
                        for dz in -1isize..=1 {
                            for dy in -1isize..=1 {
                                for dx in -1isize..=1 {
                                    s += raw[((z as isize + dz) as usize * dims[1] + (y as isize + dy) as usize) * dims[0] + (x as isize + dx) as usize];
                                }
                            }
                        }
                        vol[(z * dims[1] + y) * dims[0] + x] = s / 5.2;
                    }
                }
            }

            let mut tracks = Vec::new();
            let mut next_id = 1u32;
            // 5 Y-rows × 4 Z-layers = 20 non-overlapping pairs per volume, gaps d ∈ {14, 18, 22, 28, 34} nm
            let gaps = [14usize, 18, 22, 28, 34];
            for (ri, &y_pos) in [14usize, 30, 46, 62, 78].iter().enumerate() {
                for (zi, &z_pos) in [8usize, 16, 24, 32].iter().enumerate() {
                    let g = gaps[(ri + zi) % gaps.len()];
                    let x_end1 = 64 - g / 2;
                    let x_start2 = x_end1 + g;
                    // Paint bright collinear tips (>= 40 nm each) right up to endpoints (testing guard-band spillover immunity!)
                    for x in 6..=x_end1 {
                        vol[(z_pos * dims[1] + y_pos) * dims[0] + x] += 2.5;
                    }
                    for x in x_start2..=121 {
                        vol[(z_pos * dims[1] + y_pos) * dims[0] + x] += 2.5;
                    }
                    tracks.push(make_straight_track(next_id, 6, x_end1, y_pos as f32, z_pos as f32, 1.0));
                    next_id += 1;
                    tracks.push(make_straight_track(next_id, x_start2, 121, y_pos as f32, z_pos as f32, 1.0));
                    next_id += 1;
                }
            }

            let graph = link_filament_gaps(
                tracks,
                vec![],
                vec![],
                &vol,
                &excl,
                dims,
                [10.0; 3],
                [0.0; 3],
                EvidenceLineage::Canonical,
                None,
                &cfg,
            );
            total_tested += graph.bridges.len();
            false_bridges += graph.verified_bridges().count();
        }

        let fpr = false_bridges as f64 / total_tested.max(1) as f64;
        eprintln!(
            "[Phase 0 Empty-Gap Gate] tested={total_tested}, false_bridges={false_bridges}, FPR={:.3}%",
            100.0 * fpr
        );
        assert!(total_tested >= 300, "must test >= 300 independent empty gaps, got {total_tested}");
        assert!(
            fpr <= 0.01,
            "Phase 0 empty-gap false-bridge rate {:.2}% exceeded 1.0% gate ({false_bridges}/{total_tested})!",
            100.0 * fpr
        );
    }

    #[test]
    fn phase0_artificial_knockout_recall_stratified_by_gap_length() {
        // Fixture B: Continuous 126 nm weak-contrast F-actin strands in noisy volume with artificial
        // knockouts of d ∈ {14, 20, 28, 36} nm (leaving true underlying weak density intact!).
        // Each strand spans 126 nm total so even d=36 nm satisfies the <=30% bridged-fraction rule (36/126=28.6%).
        let dims = [144, 96, 40];
        let total = dims[0] * dims[1] * dims[2];
        let excl = vec![false; total];
        let mut st = 0xA1B2_C3D4u64;
        let mut vol = vec![0.0f32; total];
        for v in &mut vol {
            *v = (lcg(&mut st) + lcg(&mut st) + lcg(&mut st) + lcg(&mut st)) * 0.85;
        }

        let gaps = [14usize, 20, 28, 36];
        let mut tracks = Vec::new();
        let mut next_id = 1u32;
        for (idx, &g) in gaps.iter().enumerate() {
            let y_pos = 18 + idx * 20;
            let z_pos = 20usize;
            // Paint continuous weak 7 nm filament (+1.55 SD) across the ENTIRE span x=8..=134!
            for x in 8..=134 {
                for dz in -2isize..=2 {
                    for dy in -2isize..=2 {
                        let y = (y_pos as isize + dy) as usize;
                        let z = (z_pos as isize + dz) as usize;
                        let r2 = (dy * dy + dz * dz) as f32;
                        vol[(z * dims[1] + y) * dims[0] + x] += 1.55 * (-r2 / 3.0).exp();
                    }
                }
            }
            let x_end1 = 71 - g / 2;
            let x_start2 = x_end1 + g;
            tracks.push(make_straight_track(next_id, 8, x_end1, y_pos as f32, z_pos as f32, 1.0));
            next_id += 1;
            tracks.push(make_straight_track(next_id, x_start2, 134, y_pos as f32, z_pos as f32, 1.0));
            next_id += 1;
        }

        let graph = link_filament_gaps(
            tracks,
            vec![],
            vec![],
            &vol,
            &excl,
            dims,
            [10.0; 3],
            [0.0; 3],
            EvidenceLineage::Canonical,
            None,
            &BridgeConfig::for_class(FilamentClass::Actin),
        );
        let recovered = graph.verified_bridges().count();
        eprintln!("[Phase 0 Knockout Recall] gaps={gaps:?}, recovered={recovered}/{}", gaps.len());
        assert_eq!(
            recovered,
            gaps.len(),
            "all 4 stratified true knockout gaps {gaps:?} must recover! got {:#?}",
            graph.bridges
        );
    }
}
