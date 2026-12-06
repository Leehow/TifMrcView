//! Multi-seed pose-consistency consensus and report-only internal seed screening
//! for tilt-image subtomogram averaging (`--seeds N`, default 4).
//!
//! Each independent seed runs the exact same alignment pipeline differing only
//! in its RNG seed (`--align-seed`), keeping identical particle ordering and
//! strict Gold-Standard half-set labels (`half ∈ {0, 1}`). For each aligned
//! particle, we form the undirected seed-agreement graph with an edge whenever
//! the pairwise SO(3) geodesic angle (`crate::spa::geom::distance`) is strictly
//! below `CONSENSUS_ANGLE_DEG` (20°):
//!
//! - Consistency score (`n_consistent`): maximum clique size of the seed graph
//!   (exact Bron–Kerbosch on bitmasks; `0` for unaligned edge picks that had no
//!   in-bounds tilt views).
//! - Subset membership (`in_subset`): `aligned && n_consistent >= ceil(3N/4)`
//!   (`≥ 3/4` for `N = 4`; same `3/4` ceiling fraction for general `N`).
//! - Consensus pose (`consensus_seed`): the active seed with the most `< 20°`
//!   neighbours, breaking degree ties by smallest summed geodesic angle to its
//!   `< 20°` neighbours (the medoid rule), then smallest seed index.
//!
//! Seed screening uses purely internal signals (zero EMD / RELION) and operates
//! in **report-only** mode (`excluded = false` for every seed): across all 8
//! reference GPU seeds (4 three-source + 4 four-source), 0 seeds suffered global
//! pose-basin collapse and the single anomalous 64³ 0.143 reading (Arm B seed 2,
//! 21.6 Å vs 17.2–17.4 Å) was an inter-half `settled()` rigid frame split
//! (~2.7°) on genuinely aligned poses rather than a bad seed. No automatic
//! exclusion threshold is fitted to `n = 0` collapses.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use super::tilt_align::{BoxChoice, SourceMetrics};
use super::{Pose, IDENTITY};
use crate::spa::geom::distance;

/// Pairwise SO(3) geodesic angle threshold (degrees) for two seeds to agree on a particle.
pub const CONSENSUS_ANGLE_DEG: f64 = 20.0;

/// Fraction of seeds required in a mutual `< 20°` clique for subset inclusion (`ceil(3N/4)`).
pub const CONSENSUS_FRACTION: f64 = 0.75;

/// Pre-coalignment inter-half rigid rotation threshold (degrees) above which a
/// seed records an explicit English warning in `guards.warnings`.
pub const INTER_HALF_ROT_WARN_DEG: f64 = 1.0;

/// Minimum mutual `< 20°` clique size for `n_seeds` independent runs: `ceil(3N / 4)`.
/// For `N = 4` this is `3` (`≥ 3/4`); for `N = 2` -> `2`, `N = 3` -> `3`, `N = 5` -> `4`,
/// `N = 6` -> `5`, `N = 8` -> `6`.
pub fn min_clique_size(n_seeds: usize) -> usize {
    if n_seeds == 0 {
        0
    } else {
        (3 * n_seeds).div_ceil(4)
    }
}

/// Exact maximum clique size of an undirected graph on at most 64 vertices
/// (`adj[v]` is the bitmask of neighbours of `v`, with bit `v` cleared),
/// restricted to vertices in `active_mask`, via Bron–Kerbosch with pivoting.
pub fn max_clique_size(adj: &[u64], active_mask: u64) -> usize {
    fn bk(adj: &[u64], r_size: usize, mut p: u64, mut x: u64, best: &mut usize) {
        if p == 0 && x == 0 {
            if r_size > *best {
                *best = r_size;
            }
            return;
        }
        if r_size + p.count_ones() as usize <= *best {
            return;
        }
        // Choose pivot `u` in `P ∪ X` maximizing `|P ∩ N(u)|`.
        let px = p | x;
        let mut best_u = px.trailing_zeros() as usize;
        let mut best_deg = 0u32;
        let mut iter = px;
        while iter != 0 {
            let u = iter.trailing_zeros() as usize;
            let deg = (p & adj[u]).count_ones();
            if deg >= best_deg {
                best_deg = deg;
                best_u = u;
            }
            iter &= iter - 1;
        }
        let mut candidates = p & !adj[best_u];
        while candidates != 0 {
            let v = candidates.trailing_zeros() as usize;
            let bit = 1u64 << v;
            bk(adj, r_size + 1, p & adj[v], x & adj[v], best);
            p &= !bit;
            x |= bit;
            candidates &= candidates - 1;
        }
    }
    if active_mask == 0 {
        return 0;
    }
    let mut best = 0usize;
    bk(adj, 0, active_mask, 0, &mut best);
    best
}

/// Inputs from one completed alignment seed for consensus combination.
#[derive(Clone, Debug)]
pub struct SeedPoses {
    pub seed: u64,
    pub poses: Vec<Pose>,
    /// True iff particle `i` had in-bounds tilt views and was actually aligned.
    pub aligned: Vec<bool>,
    /// Gold-Standard half label (`0` or `1`) of each particle.
    pub halves: Vec<u8>,
    /// Tomogram source index of each particle.
    pub source_of: Vec<usize>,
}

/// Per-particle consensus decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ParticleConsensus {
    /// Maximum `< 20°` clique size across active seeds (`0` for unaligned edge picks).
    pub n_consistent: usize,
    /// Index (`0..N`) of the chosen consensus seed.
    pub consensus_seed_idx: usize,
    /// Actual RNG seed value of the chosen consensus seed.
    pub consensus_seed: u64,
    /// True iff aligned and `n_consistent >= ceil(3N / 4)`.
    pub in_subset: bool,
    /// True iff aligned in at least one seed.
    pub aligned: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PairwisePair {
    pub pair: String,
    pub seed_a: u64,
    pub seed_b: u64,
    pub lt10_pct: f64,
    pub lt20_pct: f64,
    pub lt20_count: usize,
    pub lt45_pct: f64,
    pub n: usize,
    pub median_angle_deg: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PairwiseSummary {
    pub n: usize,
    pub pairs: Vec<PairwisePair>,
    pub lt20_mean_pct: f64,
    pub lt20_sd_pct: f64,
    pub lt20_min_pct: f64,
    pub lt20_max_pct: f64,
    pub lt10_mean_pct: f64,
    pub median_angle_mean_deg: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AgreementDistribution {
    pub n: usize,
    pub min_clique: usize,
    pub consistent_count: usize,
    pub consistent_pct: f64,
    /// `by_clique_size[k]` = count of particles with `n_consistent == k` (`k = 0..=n_seeds`).
    pub by_clique_size: Vec<usize>,
    pub h0_consistent: usize,
    pub h1_consistent: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TomogramConsensus {
    pub source: usize,
    pub name: String,
    pub total: usize,
    pub aligned: usize,
    pub unaligned: usize,
    pub consistent: usize,
    pub consistent_pct: f64,
    pub h0_consistent: usize,
    pub h1_consistent: usize,
    pub by_clique_size: Vec<usize>,
    pub pairwise_aligned: PairwiseSummary,
}

/// Structured before/after telemetry for downstream rigid half-map co-alignment.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InterHalfCoalign {
    pub rot_deg: f64,
    pub shift_a: f64,
    pub applied: bool,
    pub fsc_0143_before_a: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fsc_0143_after_a: Option<f64>,
    pub fsc_05_before_a: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fsc_05_after_a: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SeedGuards {
    pub scatter: f64,
    pub lambda_max: f64,
    pub orientation_lambda_max: [f64; 3],
    pub lopsided_px: f64,
    pub warnings: Vec<String>,
    pub total_warnings: usize,
}

/// Per-seed telemetry recorded in `per_seed[]` of the multi-seed result JSON.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SeedRecord {
    pub seed: u64,
    /// 1-based kept round index.
    pub kept_round: usize,
    pub total_rounds: usize,
    pub kept_held_out_gain: f64,
    pub kept_held_out_fit: f64,
    /// Internal aligner half-map FSC (0.143) resolution at the kept round, Å.
    pub fsc_internal_0143_a: f64,
    /// Final 64³ `from_tilts` half-map FSC (0.143) resolution, Å.
    pub fsc64_0143_a: f64,
    pub fsc64_0143_shell: f64,
    /// Final 64³ `from_tilts` half-map FSC (0.5) resolution, Å.
    pub fsc64_05_a: f64,
    /// Mean of `fsc64` over mid-resolution shells (`[N_shells/3 ..= 2*N_shells/3]`,
    /// shells 11..=22 for 64³), complementing `fsc64_05_a` without single-shell 0.143 fragility.
    pub fsc64_mid_shell_mean: f64,
    pub fsc64_dip: bool,
    pub fsc64: Vec<f64>,
    /// Pre-coalignment rigid rotation (degrees) between this seed's own 64³ half-1
    /// and half-2 maps (`settled()`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inter_half_rot_deg: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inter_half_shift_a: Option<f64>,
    /// Rotation (degrees) applied to half-2 poses by the downstream rigid half
    /// co-alignment safety net before pose consensus.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coalign_half_applied_rot_deg: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coalign_half_applied_shift_a: Option<f64>,
    /// Rotation (degrees) applied to this seed's poses to bring it into seed 0's
    /// common rigid frame before pose consensus (`0.0` for seed 0).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coalign_seed_applied_rot_deg: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coalign_seed_applied_shift_a: Option<f64>,
    /// Post-coalignment 64³ half-map FSC (0.143 / 0.5) when safety-net half
    /// co-alignment exceeded 0.5° or 0.5 Å and triggered a seed half-map re-average.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fsc64_coaligned_0143_a: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fsc64_coaligned_05_a: Option<f64>,
    /// Structured before/after record of rigid half co-alignment when applied or
    /// when `inter_half_rot_deg > INTER_HALF_ROT_WARN_DEG`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inter_half_coalign: Option<InterHalfCoalign>,
    pub guards: SeedGuards,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub per_tomogram: Vec<SourceMetrics>,
    pub device: String,
    pub box_choice: BoxChoice,
    pub align_seconds: f64,
    pub avg_seconds: f64,
    pub wall_seconds: f64,
    /// Mean pairwise `< 20°` pose agreement with the other seeds (aligned particles), %.
    pub mean_pairwise_lt20_pct: f64,
    /// Leave-one-seed-out consensus agreement: on aligned particles where the other
    /// `N - 1` seeds form a clique of size `>= min_clique_size(N - 1)`, % where this
    /// seed agrees `< 20°` with their medoid (`None` when `N < 3`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub agreement_with_others_consensus_pct: Option<f64>,
    /// Purely informational internal flags (never cause exclusion under report-only policy).
    #[serde(default)]
    pub screening_flags: Vec<String>,
    pub excluded: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SeedScreening {
    pub policy: String,
    pub excluded_seeds: Vec<u64>,
    pub cohort_median_gain: f64,
    pub cohort_median_fsc64_0143_a: f64,
    pub cohort_median_fsc64_05_a: f64,
    pub cohort_median_fsc64_mid_shell_mean: f64,
    pub cohort_median_pairwise_lt20_pct: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cohort_median_loo_consensus_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cohort_median_inter_half_rot_deg: Option<f64>,
    pub note: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MapMetrics {
    pub particles: usize,
    pub h0: usize,
    pub h1: usize,
    pub voxel_a: f64,
    pub box_px: usize,
    pub fsc_0143_a: f64,
    pub fsc_0143_shell: f64,
    pub fsc_05_a: f64,
    pub dip: bool,
    pub fsc: Vec<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub map_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub halves_paths: Option<[String; 2]>,
}

/// Complete multi-seed consensus summary serialized into `consensus_summary.json`
/// and attached to `Report` / `align_rounds.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConsensusSummary {
    pub n_seeds: usize,
    pub angle_threshold_deg: f64,
    pub min_clique_size: usize,
    pub threshold_fraction: f64,
    pub total_particles: usize,
    pub aligned_particles: usize,
    pub unaligned_particles: usize,
    pub subset_particles: usize,
    pub subset_pct: f64,
    pub h0_subset: usize,
    pub h1_subset: usize,
    /// Number of subset particles whose medoid pose came from each seed (`per_seed` order).
    pub seed_picks: Vec<usize>,
    pub intra_cluster_median_deg: f64,
    pub intra_cluster_mean_deg: f64,
    pub agreement_distribution: AgreementDistribution,
    pub pairwise_aligned: PairwiseSummary,
    pub pairwise_all: PairwiseSummary,
    pub counts_per_tomogram: Vec<TomogramConsensus>,
    /// Per-seed records (required literal key `per_seed`).
    #[serde(rename = "per_seed")]
    pub per_seed: Vec<SeedRecord>,
    pub seed_screening: SeedScreening,
    pub box_choices: Vec<BoxChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subset_map: Option<MapMetrics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub full_map: Option<MapMetrics>,
    pub subset_fallback: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub consensus_poses_csv: Option<String>,
    /// Aggregated English warnings across all seeds and consensus stages
    /// (VRAM waits, smaller GPU blocks, CPU/tomogram fallback, inter-half co-alignment > 1 deg, subset fallback).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

/// Intermediate output of `compute_consensus` (pure CPU, deterministic).
#[derive(Clone, Debug)]
pub struct ConsensusAnalysis {
    pub n_seeds: usize,
    pub min_clique: usize,
    pub per_particle: Vec<ParticleConsensus>,
    pub consensus_poses: Vec<Pose>,
    pub total_particles: usize,
    pub aligned_particles: usize,
    pub unaligned_particles: usize,
    pub subset_particles: usize,
    pub subset_pct: f64,
    pub h0_subset: usize,
    pub h1_subset: usize,
    pub seed_picks: Vec<usize>,
    pub intra_cluster_median_deg: f64,
    pub intra_cluster_mean_deg: f64,
    pub agreement_distribution: AgreementDistribution,
    pub pairwise_aligned: PairwiseSummary,
    pub pairwise_all: PairwiseSummary,
    pub counts_per_tomogram: Vec<TomogramConsensus>,
    /// Per seed `s`: `(mean_pairwise_lt20_pct, agreement_with_others_consensus_pct)`.
    pub seed_agreement: Vec<(f64, Option<f64>)>,
}

fn median_f64(mut vals: Vec<f64>) -> f64 {
    vals.retain(|v| v.is_finite());
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(f64::total_cmp);
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

fn summarize_pairwise(n_seeds: usize, seed_ids: &[u64], ang_mat: &[f64], mask: &[bool]) -> PairwiseSummary {
    let n_sub = mask.iter().filter(|&&m| m).count();
    let stride = n_seeds * n_seeds;
    let mut pairs = Vec::new();
    for a in 0..n_seeds {
        for b in (a + 1)..n_seeds {
            let mut angs = Vec::with_capacity(n_sub);
            let mut c10 = 0usize;
            let mut c20 = 0usize;
            let mut c45 = 0usize;
            for (i, &keep) in mask.iter().enumerate() {
                if !keep {
                    continue;
                }
                let d = ang_mat[i * stride + a * n_seeds + b];
                angs.push(d);
                if d < 10.0 {
                    c10 += 1;
                }
                if d < CONSENSUS_ANGLE_DEG {
                    c20 += 1;
                }
                if d < 45.0 {
                    c45 += 1;
                }
            }
            let denom = n_sub.max(1) as f64;
            pairs.push(PairwisePair {
                pair: format!("s{}-s{}", seed_ids[a], seed_ids[b]),
                seed_a: seed_ids[a],
                seed_b: seed_ids[b],
                lt10_pct: if n_sub > 0 { 100.0 * c10 as f64 / denom } else { 0.0 },
                lt20_pct: if n_sub > 0 { 100.0 * c20 as f64 / denom } else { 0.0 },
                lt20_count: c20,
                lt45_pct: if n_sub > 0 { 100.0 * c45 as f64 / denom } else { 0.0 },
                n: n_sub,
                median_angle_deg: median_f64(angs),
            });
        }
    }
    let m = pairs.len();
    if m == 0 {
        return PairwiseSummary {
            n: n_sub,
            pairs,
            lt20_mean_pct: 0.0,
            lt20_sd_pct: 0.0,
            lt20_min_pct: 0.0,
            lt20_max_pct: 0.0,
            lt10_mean_pct: 0.0,
            median_angle_mean_deg: 0.0,
        };
    }
    let mean20 = pairs.iter().map(|p| p.lt20_pct).sum::<f64>() / m as f64;
    let sd20 = if m > 1 {
        (pairs.iter().map(|p| (p.lt20_pct - mean20).powi(2)).sum::<f64>() / (m - 1) as f64).sqrt()
    } else {
        0.0
    };
    let min20 = pairs.iter().map(|p| p.lt20_pct).fold(f64::INFINITY, f64::min);
    let max20 = pairs.iter().map(|p| p.lt20_pct).fold(f64::NEG_INFINITY, f64::max);
    let mean10 = pairs.iter().map(|p| p.lt10_pct).sum::<f64>() / m as f64;
    let mean_med = pairs.iter().map(|p| p.median_angle_deg).sum::<f64>() / m as f64;
    PairwiseSummary {
        n: n_sub,
        pairs,
        lt20_mean_pct: mean20,
        lt20_sd_pct: sd20,
        lt20_min_pct: min20,
        lt20_max_pct: max20,
        lt10_mean_pct: mean10,
        median_angle_mean_deg: mean_med,
    }
}

/// Finds all maximal cliques of size `target_size` containing `required_vertex`,
/// returning the one with smallest sum of pairwise angles (for intra-cluster angle reporting).
fn best_clique_of_size(adj: &[u64], ang_row: &[f64], n_seeds: usize, active_mask: u64, required_vertex: usize, target_size: usize) -> Option<Vec<usize>> {
    fn search(
        adj: &[u64],
        ang_row: &[f64],
        n_seeds: usize,
        cur: &mut Vec<usize>,
        mut cand: u64,
        target_size: usize,
        best: &mut Option<(f64, Vec<usize>)>,
    ) {
        if cur.len() == target_size {
            let mut sum = 0.0;
            for i in 0..cur.len() {
                for j in (i + 1)..cur.len() {
                    sum += ang_row[cur[i] * n_seeds + cur[j]];
                }
            }
            if best.as_ref().is_none_or(|(b, _)| sum < *b) {
                *best = Some((sum, cur.clone()));
            }
            return;
        }
        if cur.len() + (cand.count_ones() as usize) < target_size {
            return;
        }
        while cand != 0 {
            let v = cand.trailing_zeros() as usize;
            cand &= cand - 1;
            cur.push(v);
            search(adj, ang_row, n_seeds, cur, cand & adj[v], target_size, best);
            cur.pop();
        }
    }
    if target_size == 0 {
        return None;
    }
    let mut cur = vec![required_vertex];
    let cand = active_mask & adj[required_vertex];
    let mut best = None;
    search(adj, ang_row, n_seeds, &mut cur, cand, target_size, &mut best);
    best.map(|(_, c)| c)
}

/// Computes per-particle pose consensus, agreement statistics, and leave-one-seed-out
/// agreement metrics across `seeds` (`1..=32` independent runs).
///
/// Asserts that every seed shares the exact same particle count, source assignment,
/// and Gold-Standard half-set labels (`half & 1`).
pub fn compute_consensus(seeds: &[SeedPoses], source_names: &[String]) -> Result<ConsensusAnalysis> {
    let n_seeds = seeds.len();
    if !(1..=32).contains(&n_seeds) {
        bail!("consensus requires 1..=32 seeds (got {n_seeds})");
    }
    let n_parts = seeds[0].poses.len();
    if seeds[0].aligned.len() != n_parts || seeds[0].halves.len() != n_parts || seeds[0].source_of.len() != n_parts {
        bail!("seed 0 pose/aligned/half/source lengths disagree");
    }
    let ref_halves: Vec<u8> = seeds[0].halves.iter().map(|&h| h & 1).collect();
    let ref_sources = &seeds[0].source_of;
    for (k, s) in seeds.iter().enumerate().skip(1) {
        if s.poses.len() != n_parts || s.aligned.len() != n_parts || s.halves.len() != n_parts || s.source_of.len() != n_parts {
            bail!("seed {} particle count ({}) differs from seed 0 ({n_parts})", s.seed, s.poses.len());
        }
        for i in 0..n_parts {
            if (s.halves[i] & 1) != ref_halves[i] {
                bail!(
                    "Gold-Standard half-set mismatch between seed {} and seed {} at particle {i} ({} vs {})",
                    seeds[0].seed,
                    s.seed,
                    ref_halves[i],
                    s.halves[i] & 1
                );
            }
            if s.source_of[i] != ref_sources[i] {
                bail!(
                    "tomogram source mismatch between seed {} (index 0) and seed {} (index {k}) at particle {i}",
                    seeds[0].seed,
                    s.seed
                );
            }
        }
    }

    let seed_ids: Vec<u64> = seeds.iter().map(|s| s.seed).collect();
    let min_clique = min_clique_size(n_seeds);
    let stride = n_seeds * n_seeds;
    let mut ang_mat = vec![0.0f64; n_parts * stride];
    for i in 0..n_parts {
        let base = i * stride;
        for a in 0..n_seeds {
            for b in (a + 1)..n_seeds {
                let d = distance(&seeds[a].poses[i].r, &seeds[b].poses[i].r);
                ang_mat[base + a * n_seeds + b] = d;
                ang_mat[base + b * n_seeds + a] = d;
            }
        }
    }

    let mut per_particle = Vec::with_capacity(n_parts);
    let mut consensus_poses = Vec::with_capacity(n_parts);
    let mut aligned_mask = vec![false; n_parts];
    let mut by_clique_size = vec![0usize; n_seeds + 1];
    let mut seed_picks = vec![0usize; n_seeds];
    let mut h0_subset = 0usize;
    let mut h1_subset = 0usize;
    let mut intra_angles = Vec::new();
    let mut adj = vec![0u64; n_seeds];

    // Leave-one-seed-out consensus agreement counters (for N >= 3).
    let mut other_clique_total = vec![0usize; n_seeds];
    let mut other_clique_agree = vec![0usize; n_seeds];
    let other_min_clique = if n_seeds >= 3 { min_clique_size(n_seeds - 1) } else { 0 };

    for i in 0..n_parts {
        let base = i * stride;
        let row = &ang_mat[base..base + stride];
        let mut active_mask = 0u64;
        for s in 0..n_seeds {
            if seeds[s].aligned[i] {
                active_mask |= 1u64 << s;
            }
            adj[s] = 0u64;
        }
        if active_mask == 0 {
            per_particle.push(ParticleConsensus {
                n_consistent: 0,
                consensus_seed_idx: 0,
                consensus_seed: seed_ids[0],
                in_subset: false,
                aligned: false,
            });
            consensus_poses.push(seeds[0].poses[i]);
            continue;
        }
        aligned_mask[i] = true;
        for a in 0..n_seeds {
            if (active_mask & (1u64 << a)) == 0 {
                continue;
            }
            for b in (a + 1)..n_seeds {
                if (active_mask & (1u64 << b)) == 0 {
                    continue;
                }
                if row[a * n_seeds + b] < CONSENSUS_ANGLE_DEG {
                    adj[a] |= 1u64 << b;
                    adj[b] |= 1u64 << a;
                }
            }
        }

        let mc = max_clique_size(&adj, active_mask);
        let in_subset = mc >= min_clique;
        by_clique_size[mc.min(n_seeds)] += 1;

        // Medoid consensus seed: active seed with largest <20° degree;
        // tie-break by smallest summed angle to its <20° neighbours, then smallest index.
        let mut best_s = active_mask.trailing_zeros() as usize;
        let mut best_deg = 0u32;
        let mut best_sum = f64::INFINITY;
        let mut first = true;
        for s in 0..n_seeds {
            if (active_mask & (1u64 << s)) == 0 {
                continue;
            }
            let deg = adj[s].count_ones();
            let mut sum = 0.0f64;
            let mut nbrs = adj[s];
            while nbrs != 0 {
                let u = nbrs.trailing_zeros() as usize;
                sum += row[s * n_seeds + u];
                nbrs &= nbrs - 1;
            }
            if first || deg > best_deg || (deg == best_deg && sum < best_sum) {
                first = false;
                best_s = s;
                best_deg = deg;
                best_sum = sum;
            }
        }

        if in_subset {
            seed_picks[best_s] += 1;
            if ref_halves[i] == 0 {
                h0_subset += 1;
            } else {
                h1_subset += 1;
            }
            if let Some(clique) = best_clique_of_size(&adj, row, n_seeds, active_mask, best_s, mc) {
                for x in 0..clique.len() {
                    for y in (x + 1)..clique.len() {
                        intra_angles.push(row[clique[x] * n_seeds + clique[y]]);
                    }
                }
            }
        }

        // Leave-one-seed-out consensus agreement (when N >= 3).
        if n_seeds >= 3 {
            for s in 0..n_seeds {
                let others_mask = active_mask & !(1u64 << s);
                if (others_mask.count_ones() as usize) < other_min_clique {
                    continue;
                }
                let mc_other = max_clique_size(&adj, others_mask);
                if mc_other < other_min_clique {
                    continue;
                }
                // Medoid among the other N-1 seeds.
                let mut med = others_mask.trailing_zeros() as usize;
                let mut med_deg = 0u32;
                let mut med_sum = f64::INFINITY;
                let mut f_med = true;
                let mut it = others_mask;
                while it != 0 {
                    let o = it.trailing_zeros() as usize;
                    let onbrs = adj[o] & others_mask;
                    let deg = onbrs.count_ones();
                    let mut sum = 0.0;
                    let mut m = onbrs;
                    while m != 0 {
                        let u = m.trailing_zeros() as usize;
                        sum += row[o * n_seeds + u];
                        m &= m - 1;
                    }
                    if f_med || deg > med_deg || (deg == med_deg && sum < med_sum) {
                        f_med = false;
                        med = o;
                        med_deg = deg;
                        med_sum = sum;
                    }
                    it &= it - 1;
                }
                other_clique_total[s] += 1;
                if seeds[s].aligned[i] && row[s * n_seeds + med] < CONSENSUS_ANGLE_DEG {
                    other_clique_agree[s] += 1;
                }
            }
        }

        per_particle.push(ParticleConsensus {
            n_consistent: mc,
            consensus_seed_idx: best_s,
            consensus_seed: seed_ids[best_s],
            in_subset,
            aligned: true,
        });
        consensus_poses.push(seeds[best_s].poses[i]);
    }

    let aligned_particles = aligned_mask.iter().filter(|&&a| a).count();
    let unaligned_particles = n_parts - aligned_particles;
    let subset_particles = h0_subset + h1_subset;
    let subset_pct = if aligned_particles > 0 { 100.0 * subset_particles as f64 / aligned_particles as f64 } else { 0.0 };
    let all_mask = vec![true; n_parts];
    let pairwise_aligned = summarize_pairwise(n_seeds, &seed_ids, &ang_mat, &aligned_mask);
    let pairwise_all = summarize_pairwise(n_seeds, &seed_ids, &ang_mat, &all_mask);

    // Per-seed mean pairwise <20° (on aligned) & leave-one-out consensus agreement.
    let mut seed_agreement = Vec::with_capacity(n_seeds);
    for s in 0..n_seeds {
        let mut pw_sum = 0.0;
        let mut pw_cnt = 0usize;
        for p in &pairwise_aligned.pairs {
            if p.seed_a == seed_ids[s] || p.seed_b == seed_ids[s] {
                pw_sum += p.lt20_pct;
                pw_cnt += 1;
            }
        }
        let mean_pw = if pw_cnt > 0 { pw_sum / pw_cnt as f64 } else { 100.0 };
        let loo = if n_seeds >= 3 && other_clique_total[s] > 0 {
            Some(100.0 * other_clique_agree[s] as f64 / other_clique_total[s] as f64)
        } else {
            None
        };
        seed_agreement.push((mean_pw, loo));
    }

    // Per-tomogram breakdowns.
    let n_sources = source_names
        .len()
        .max(ref_sources.iter().copied().max().map_or(0, |m| m + 1));
    let mut counts_per_tomogram = Vec::with_capacity(n_sources);
    for src in 0..n_sources {
        let mut total_s = 0usize;
        let mut aligned_s = 0usize;
        let mut consistent_s = 0usize;
        let mut h0_s = 0usize;
        let mut h1_s = 0usize;
        let mut by_s = vec![0usize; n_seeds + 1];
        let mut mask_s = vec![false; n_parts];
        for i in 0..n_parts {
            if ref_sources[i] != src {
                continue;
            }
            total_s += 1;
            if aligned_mask[i] {
                aligned_s += 1;
                mask_s[i] = true;
                by_s[per_particle[i].n_consistent.min(n_seeds)] += 1;
                if per_particle[i].in_subset {
                    consistent_s += 1;
                    if ref_halves[i] == 0 {
                        h0_s += 1;
                    } else {
                        h1_s += 1;
                    }
                }
            }
        }
        let name = source_names.get(src).cloned().unwrap_or_else(|| format!("source_{src}"));
        let pw_s = summarize_pairwise(n_seeds, &seed_ids, &ang_mat, &mask_s);
        counts_per_tomogram.push(TomogramConsensus {
            source: src,
            name,
            total: total_s,
            aligned: aligned_s,
            unaligned: total_s - aligned_s,
            consistent: consistent_s,
            consistent_pct: if aligned_s > 0 { 100.0 * consistent_s as f64 / aligned_s as f64 } else { 0.0 },
            h0_consistent: h0_s,
            h1_consistent: h1_s,
            by_clique_size: by_s,
            pairwise_aligned: pw_s,
        });
    }

    let intra_mean = if intra_angles.is_empty() { 0.0 } else { intra_angles.iter().sum::<f64>() / intra_angles.len() as f64 };
    let intra_med = median_f64(intra_angles);

    let agreement_distribution = AgreementDistribution {
        n: aligned_particles,
        min_clique,
        consistent_count: subset_particles,
        consistent_pct: subset_pct,
        by_clique_size,
        h0_consistent: h0_subset,
        h1_consistent: h1_subset,
    };

    Ok(ConsensusAnalysis {
        n_seeds,
        min_clique,
        per_particle,
        consensus_poses,
        total_particles: n_parts,
        aligned_particles,
        unaligned_particles,
        subset_particles,
        subset_pct,
        h0_subset,
        h1_subset,
        seed_picks,
        intra_cluster_median_deg: intra_med,
        intra_cluster_mean_deg: intra_mean,
        agreement_distribution,
        pairwise_aligned,
        pairwise_all,
        counts_per_tomogram,
        seed_agreement,
    })
}

/// Mean of a half-map FSC curve across its mid-resolution shell band
/// (`[n/3 ..= 2n/3]`, i.e. shells `11..=22` for a 64³ map with 33 shells),
/// giving a smooth internal quality integral that is immune to single-shell
/// CTF-trough grazes at `0.143`.
pub fn fsc_mid_shell_mean(fsc: &[f64]) -> f64 {
    let n = fsc.len();
    if n <= 2 {
        return fsc.iter().copied().sum::<f64>() / n.max(1) as f64;
    }
    let lo = (n / 3).max(2);
    let hi = ((2 * n) / 3).min(n - 1).max(lo);
    let slice = &fsc[lo..=hi];
    slice.iter().copied().sum::<f64>() / slice.len() as f64
}

/// Report-only internal seed screening across all completed seeds.
///
/// Evaluates purely internal signals (zero EMD / RELION):
/// 1. inter-half rigid rotation (`inter_half_rot_deg`),
/// 2. kept 64³ half-map FSC `0.5` crossing and mid-shell mean integral,
/// 3. leave-one-seed-out consensus agreement (`agreement_with_others_consensus_pct`),
/// 4. aligner guard warnings and FSC dips.
///
/// Never excludes any seed (`excluded = false`): across all 8 pre-Step-0 GPU
/// seeds (4 three-source + 4 four-source), 0 seeds suffered global pose-basin
/// collapse, and the sole 64³ 0.143 anomaly (4-source seed 2: 21.6 Å vs 17.2–17.4 Å)
/// was a `2.6°` inter-half `settled()` frame split (now fixed upstream by sub-voxel
/// scoring in `settled()`, reducing all 4 seeds to `0.13°–0.22°`, and further
/// guarded by the downstream rigid co-alignment safety net). With `n = 0` observed
/// pose-basin collapses, no automatic exclusion cutoff is fitted.
/// Records structured before/after half co-alignment telemetry on `rec` and,
/// when `inter_half_rot_deg > INTER_HALF_ROT_WARN_DEG` (`1.0°`), appends an
/// English warning to `rec.guards.warnings` (and increments `total_warnings`).
/// Idempotent: calling again on a record that already carries the warning does
/// not duplicate it.
pub fn apply_inter_half_guard_warning(rec: &mut SeedRecord) -> Option<String> {
    let rot = rec.inter_half_rot_deg?;
    let shift_a = rec.inter_half_shift_a.unwrap_or(0.0);
    let applied = rec.coalign_half_applied_rot_deg.is_some_and(|r| r > 0.0)
        || rec.coalign_half_applied_shift_a.is_some_and(|s| s > 0.0);
    if applied || rec.fsc64_coaligned_0143_a.is_some() || rot > INTER_HALF_ROT_WARN_DEG {
        rec.inter_half_coalign = Some(InterHalfCoalign {
            rot_deg: rot,
            shift_a,
            applied,
            fsc_0143_before_a: rec.fsc64_0143_a,
            fsc_0143_after_a: rec.fsc64_coaligned_0143_a,
            fsc_05_before_a: rec.fsc64_05_a,
            fsc_05_after_a: rec.fsc64_coaligned_05_a,
        });
    }
    if rot <= INTER_HALF_ROT_WARN_DEG {
        return None;
    }
    const PREFIX: &str = "inter-half rotation ";
    if rec.guards.warnings.iter().any(|w| w.starts_with(PREFIX)) {
        return None;
    }
    let action = if applied {
        "applied rigid co-alignment"
    } else {
        "rigid co-alignment not applied"
    };
    let fsc_part = match (rec.fsc64_coaligned_0143_a, rec.fsc64_coaligned_05_a) {
        (Some(after_143), Some(after_05)) => format!(
            "FSC 0.143 {:.2} -> {:.2} A, FSC 0.5 {:.2} -> {:.2} A",
            rec.fsc64_0143_a, after_143, rec.fsc64_05_a, after_05
        ),
        (Some(after_143), None) => format!(
            "FSC 0.143 {:.2} -> {:.2} A",
            rec.fsc64_0143_a, after_143
        ),
        (None, Some(after_05)) => format!(
            "FSC 0.143 {:.2} A, FSC 0.5 {:.2} -> {:.2} A",
            rec.fsc64_0143_a, rec.fsc64_05_a, after_05
        ),
        (None, None) => format!(
            "FSC 0.143 {:.2} A, FSC 0.5 {:.2} A",
            rec.fsc64_0143_a, rec.fsc64_05_a
        ),
    };
    let msg = format!(
        "inter-half rotation {rot:.2} deg > {INTER_HALF_ROT_WARN_DEG:.0} deg, {action}; {fsc_part}"
    );
    rec.guards.warnings.push(msg.clone());
    rec.guards.total_warnings += 1;
    Some(msg)
}

pub fn screen_seeds(per_seed: &mut [SeedRecord], seed_agreement: &[(f64, Option<f64>)]) -> SeedScreening {
    for (rec, &(mean_pw, loo)) in per_seed.iter_mut().zip(seed_agreement) {
        rec.mean_pairwise_lt20_pct = mean_pw;
        rec.agreement_with_others_consensus_pct = loo;
        rec.excluded = false;
        rec.screening_flags.clear();
        apply_inter_half_guard_warning(rec);
    }
    let med_gain = median_f64(per_seed.iter().map(|s| s.kept_held_out_gain).collect());
    let med_0143 = median_f64(per_seed.iter().map(|s| s.fsc64_0143_a).collect());
    let med_05 = median_f64(per_seed.iter().map(|s| s.fsc64_05_a).collect());
    let med_mid = median_f64(per_seed.iter().map(|s| s.fsc64_mid_shell_mean).collect());
    let med_pw = median_f64(per_seed.iter().map(|s| s.mean_pairwise_lt20_pct).collect());
    let loos: Vec<f64> = per_seed.iter().filter_map(|s| s.agreement_with_others_consensus_pct).collect();
    let med_loo = (!loos.is_empty()).then(|| median_f64(loos));
    let rots: Vec<f64> = per_seed.iter().filter_map(|s| s.inter_half_rot_deg).collect();
    let med_rot = (!rots.is_empty()).then(|| median_f64(rots));

    let n_seeds = per_seed.len();
    for rec in per_seed.iter_mut() {
        if rec.guards.total_warnings > 0 {
            rec.screening_flags.push(format!("guard_warnings({})", rec.guards.total_warnings));
        }
        if rec.fsc64_dip {
            rec.screening_flags.push("fsc64_dip".into());
        }
        if let (Some(rot), Some(m_rot)) = (rec.inter_half_rot_deg, med_rot) {
            if rot >= 1.5 && (n_seeds < 3 || rot >= 2.0 * m_rot.max(0.5)) {
                rec.screening_flags.push(format!("inter_half_frame_offset({rot:.2}deg_vs_med_{m_rot:.2}deg)"));
            }
        }
        if n_seeds >= 3 && med_05 > 0.0 && rec.fsc64_05_a > med_05 * 1.15 {
            rec.screening_flags.push(format!("fsc64_05_degraded({:.2}A_vs_med_{med_05:.2}A)", rec.fsc64_05_a));
        }
        if n_seeds >= 3 && med_mid > 0.10 && rec.fsc64_mid_shell_mean < med_mid - 0.10 {
            rec.screening_flags.push(format!("fsc64_mid_shell_low({:.3}_vs_med_{med_mid:.3})", rec.fsc64_mid_shell_mean));
        }
        if let (Some(loo), Some(m_loo)) = (rec.agreement_with_others_consensus_pct, med_loo) {
            if n_seeds >= 3 && loo < m_loo - 10.0 {
                rec.screening_flags.push(format!("loo_consensus_low({loo:.1}pct_vs_med_{m_loo:.1}pct)"));
            }
        }
    }

    SeedScreening {
        policy: "report_only".into(),
        excluded_seeds: vec![],
        cohort_median_gain: med_gain,
        cohort_median_fsc64_0143_a: med_0143,
        cohort_median_fsc64_05_a: med_05,
        cohort_median_fsc64_mid_shell_mean: med_mid,
        cohort_median_pairwise_lt20_pct: med_pw,
        cohort_median_loo_consensus_pct: med_loo,
        cohort_median_inter_half_rot_deg: med_rot,
        note: "Report-only screening (no seeds excluded; signals = inter-half rotation + 64^3 FSC 0.5 & mid-shell integral + leave-one-seed-out consensus agreement): across all 8 pre-fix GPU seeds (4 three-source + 4 four-source), n=0 seeds suffered pose-basin collapse and the sole 64^3 0.143 anomaly (4-source seed 2: 21.6 A vs 17.2-17.4 A) was a 2.6 deg inter-half settled() frame split (now fixed upstream by sub-voxel peak scoring to 0.13-0.22 deg and guarded downstream by rigid co-alignment); n=0 collapses cannot support an automatic exclusion cutoff.".into(),
    }
}

/// Measured 6-DOF rigid transformation bringing a `moving` map into the frame
/// of a `target` map (`settled()` at low-to-mid Fourier shells).
#[derive(Clone, Copy, Debug)]
pub struct RigidTransform {
    pub turn: crate::spa::geom::Mat,
    /// Shift in pixels of the `n³` map at `voxel_a` Å/px.
    pub shift_px: [f64; 3],
    pub voxel_a: f64,
    pub rot_deg: f64,
    pub shift_a: f64,
}

/// Measures the rigid 6-DOF offset bringing `moving` into the frame of `target`
/// (`n³` maps at `voxel_a` Å/px) using `tilt_align::settled` capped at low-to-mid
/// Fourier shells (`<= 12` shells) so only the 6 global rigid-frame degrees of
/// freedom are estimated with zero high-frequency coupling.
pub fn rigid_map_offset(target: &[f32], moving: &[f32], n: usize, voxel_a: f64, diameter_a: f64, fsc: &[f64]) -> RigidTransform {
    let radius = (0.5 * diameter_a / voxel_a + 2.0).min(n as f64 / 2.0 - 3.0);
    let top = (n as f64 / 2.0 - 3.0).min(12.0).max(4.0);
    let lp = super::refine::cut(fsc).clamp(4.0, top);
    let (turn, shift_px) = super::tilt_align::settled(target, moving, n, lp, radius);
    let rot_deg = distance(&turn, &IDENTITY);
    let shift_a = (shift_px[0] * shift_px[0] + shift_px[1] * shift_px[1] + shift_px[2] * shift_px[2]).sqrt() * voxel_a;
    RigidTransform { turn, shift_px, voxel_a, rot_deg, shift_a }
}

/// Applies a rigid 6-DOF frame correction `tf` (which brings `moving` into the
/// frame of `target`) to every aligned particle pose matching `target_half`
/// (`None` = both halves, `Some(h)` = only half `h`).
///
/// `Pose::t` is expressed in units of `cut_bins[i] * tomo_voxel_a[source_of[i]]` Å,
/// matching `project::from_tilts` (`at = cut.at + pose.t * cut.bin`).
pub fn apply_rigid_frame_to_poses(
    poses: &mut [Pose],
    aligned: &[bool],
    halves: &[u8],
    source_of: &[usize],
    cut_bins: &[usize],
    tomo_voxel_a: &[f64],
    target_half: Option<u8>,
    tf: &RigidTransform,
) {
    for i in 0..poses.len() {
        if !aligned[i] {
            continue;
        }
        if let Some(h) = target_half {
            if (halves[i] & 1) != (h & 1) {
                continue;
            }
        }
        let unit_a = (cut_bins[i].max(1) as f64) * tomo_voxel_a[source_of[i]].max(1e-9);
        let scale = tf.voxel_a / unit_a;
        let shift_pose = [tf.shift_px[0] * scale, tf.shift_px[1] * scale, tf.shift_px[2] * scale];
        let moved = crate::spa::geom::apply(&poses[i].r, shift_pose);
        poses[i].t = std::array::from_fn(|a| poses[i].t[a] + moved[a]);
        poses[i].r = crate::spa::geom::mul(&poses[i].r, &tf.turn);
    }
}

/// Measures the rigid 6-DOF offset `(rot_deg, shift_a)` between a single seed's
/// independent half-1 and half-2 maps (`n³` at `voxel_a` Å/px).
pub fn inter_half_offset(h1: &[f32], h2: &[f32], n: usize, voxel_a: f64, diameter_a: f64, fsc: &[f64]) -> (f64, f64) {
    let tf = rigid_map_offset(h1, h2, n, voxel_a, diameter_a, fsc);
    (tf.rot_deg, tf.shift_a)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spa::geom::{axis_angle, euler, mul};
    use crate::sta::tilt::Particle;
    use crate::sta::tilt_align::{align, AlignBox, AlignDevice, Input, Params, Settings};
    use crate::sta::tilt::Series;

    #[test]
    fn min_clique_size_matches_three_quarters_ceiling() {
        assert_eq!(min_clique_size(1), 1);
        assert_eq!(min_clique_size(2), 2);
        assert_eq!(min_clique_size(3), 3);
        assert_eq!(min_clique_size(4), 3);
        assert_eq!(min_clique_size(5), 4);
        assert_eq!(min_clique_size(6), 5);
        assert_eq!(min_clique_size(7), 6);
        assert_eq!(min_clique_size(8), 6);
    }

    #[test]
    fn bron_kerbosch_max_clique_handles_topologies() {
        // 4-clique
        let k4 = [0b1110u64, 0b1101, 0b1011, 0b0111];
        assert_eq!(max_clique_size(&k4, 0b1111), 4);
        // 3-clique {0,1,2} + isolated 3
        let k3 = [0b0110u64, 0b0101, 0b0011, 0b0000];
        assert_eq!(max_clique_size(&k3, 0b1111), 3);
        // 3-node path 0-1-2 (no 0-2 edge): connected component of 3, max clique = 2!
        let path3 = [0b0010u64, 0b0101, 0b0010, 0b0000];
        assert_eq!(max_clique_size(&path3, 0b1111), 2);
        // 4-cycle 0-1-2-3-0 (no diagonals): max clique = 2
        let c4 = [0b1010u64, 0b0101, 0b1010, 0b0101];
        assert_eq!(max_clique_size(&c4, 0b1111), 2);
        // 2+2 disjoint pairs {0,1} and {2,3}: max clique = 2
        let p22 = [0b0010u64, 0b0001, 0b1000, 0b0100];
        assert_eq!(max_clique_size(&p22, 0b1111), 2);
        // Isolated vertices: max clique = 1
        let iso = [0u64; 4];
        assert_eq!(max_clique_size(&iso, 0b1111), 1);
        assert_eq!(max_clique_size(&iso, 0), 0);
        // 5-seed graph: 4-clique {0,1,2,4} + extra vertex 3 connected to 0 and 1
        let g5 = [0b11110u64, 0b11101, 0b10011, 0b00011, 0b00111];
        assert_eq!(max_clique_size(&g5, 0b11111), 4);
    }

    /// Synthetic planted-pose project with N=4 seeds across 2 tomograms where
    /// known particles form 4/4, 3/4, 2+2, 3-node non-clique path, 1/4, and
    /// unaligned edge picks -> verifies exact clique counts, medoid choice,
    /// subset flags, half preservation, screening JSON schema, and half-mismatch guard.
    #[test]
    fn planted_multi_seed_cliques_medoid_subset_and_json_schema() {
        let base = euler(35.0, 62.0, -40.0);
        let rot_z = |deg: f64| mul(&axis_angle([0.0, 0.0, 1.0], deg), &base);
        let rot_x = |deg: f64| mul(&axis_angle([1.0, 0.0, 0.0], deg), &base);
        let rot_y = |deg: f64| mul(&axis_angle([0.0, 1.0, 0.0], deg), &base);

        // 8 particles across 2 tomograms:
        // p0 (src 0, h0): 4/4 clique, seed 2 (idx 1) sits at the center (medoid): offsets -4, 0, +3, +5 deg
        // p1 (src 0, h1): 3/4 triangle {s1, s3, s4}, s2 flipped 90 deg; s3 (idx 2) is medoid (-4, 90, 0, +3)
        // p2 (src 0, h0): 2+2 competing basins {s1, s2} at (0, 5) and {s3, s4} at (120, 122) -> max_clique = 2, not in_subset
        // p3 (src 0, h1): 3-node non-clique path s1(-14)-s2(0)-s3(+14) (s1-s3 = 28 >= 20), s4 at 100 -> max_clique = 2, not in_subset
        // p4 (src 1, h0): 1/4 isolated (0, 60, 120, 180 about distinct axes) -> max_clique = 1, not in_subset
        // p5 (src 1, h1): 4/4 clique, s4 (idx 3) is medoid (+6, -5, +4, 0)
        // p6 (src 1, h0): 3/4 triangle {s2, s3, s4}, s1 flipped 110 deg; s2 (idx 1) is medoid (110, 0, +2, -3)
        // p7 (src 1, h1): unaligned edge pick (aligned=false in all seeds, identical IDENTITY poses!) -> n_consistent=0, in_subset=false
        let mats: Vec<[crate::spa::geom::Mat; 4]> = vec![
            [rot_z(-4.0), rot_z(0.0), rot_z(3.0), rot_z(5.0)],
            [rot_z(-4.0), rot_x(90.0), rot_z(0.0), rot_z(3.0)],
            [rot_z(0.0), rot_z(5.0), rot_x(120.0), mul(&axis_angle([0.0, 0.0, 1.0], 2.0), &rot_x(120.0))],
            [rot_z(-14.0), rot_z(0.0), rot_z(14.0), rot_y(100.0)],
            [base, rot_x(60.0), rot_y(120.0), rot_z(150.0)],
            [rot_z(6.0), rot_z(-5.0), rot_z(4.0), rot_z(0.0)],
            [rot_y(110.0), rot_z(0.0), rot_z(2.0), rot_z(-3.0)],
            [IDENTITY, IDENTITY, IDENTITY, IDENTITY],
        ];
        let sources = vec![0, 0, 0, 0, 1, 1, 1, 1];
        let halves = vec![0, 1, 0, 1, 0, 1, 0, 1];
        let aligned = vec![true, true, true, true, true, true, true, false];

        let seeds: Vec<SeedPoses> = (0..4)
            .map(|s| SeedPoses {
                seed: (s + 1) as u64,
                poses: (0..8)
                    .map(|i| Pose { r: mats[i][s], t: [s as f64, i as f64, 0.0], score: if aligned[i] { 20.0 + s as f32 } else { 0.0 } })
                    .collect(),
                aligned: aligned.clone(),
                halves: halves.clone(),
                source_of: sources.clone(),
            })
            .collect();

        let source_names = vec!["TS_A".to_string(), "TS_B".to_string()];
        let res = compute_consensus(&seeds, &source_names).unwrap();

        assert_eq!(res.n_seeds, 4);
        assert_eq!(res.min_clique, 3);
        assert_eq!(res.total_particles, 8);
        assert_eq!(res.aligned_particles, 7);
        assert_eq!(res.unaligned_particles, 1);
        assert_eq!(res.subset_particles, 4);
        assert_eq!((res.h0_subset, res.h1_subset), (2, 2));

        // Exact per-particle assertions:
        let expected = [
            (4, 2u64, true, true),  // p0: 4/4, medoid = seed 2
            (3, 3u64, true, true),  // p1: 3/4, medoid = seed 3
            (2, 3u64, false, true), // p2: 2+2 -> tight pair {s3,s4} has 2 deg < 5 deg, tie breaks to s3
            (2, 2u64, false, true), // p3: 3-node path -> max clique = 2 (NOT 3!), degree-2 center s2
            (1, 1u64, false, true), // p4: 1/4 isolated
            (4, 4u64, true, true),  // p5: 4/4, medoid = seed 4
            (3, 2u64, true, true),  // p6: 3/4, medoid = seed 2
            (0, 1u64, false, false), // p7: unaligned edge pick excluded from subset!
        ];
        for (i, &(exp_mc, exp_seed, exp_sub, exp_al)) in expected.iter().enumerate() {
            let p = res.per_particle[i];
            assert_eq!(p.n_consistent, exp_mc, "p{i} n_consistent");
            assert_eq!(p.consensus_seed, exp_seed, "p{i} consensus_seed");
            assert_eq!(p.in_subset, exp_sub, "p{i} in_subset");
            assert_eq!(p.aligned, exp_al, "p{i} aligned");
            // Consensus pose matches the chosen seed's exact pose.
            assert_eq!(res.consensus_poses[i].t[0], (exp_seed - 1) as f64, "p{i} pose from chosen seed");
        }

        // Agreement distribution (aligned only = 7): 4/4=2, 3/4=2, 2/4=2, 1/4=1
        assert_eq!(res.agreement_distribution.by_clique_size, vec![0, 1, 2, 2, 2]);
        assert_eq!(res.counts_per_tomogram.len(), 2);
        assert_eq!((res.counts_per_tomogram[0].aligned, res.counts_per_tomogram[0].consistent), (4, 2));
        assert_eq!((res.counts_per_tomogram[1].aligned, res.counts_per_tomogram[1].consistent, res.counts_per_tomogram[1].unaligned), (3, 2, 1));

        // Screening & JSON schema check:
        let dummy_box = BoxChoice {
            policy: AlignBox::Auto,
            global_box_px: 32,
            local_box_px: Some(64),
            fsc_res_a: Some(29.5),
            band_cap_a: Some(33.18),
            fsc_shell: Some(14.6),
            band_cap_shell: Some(13.0),
            reason: "auto -> 64 px".into(),
        };
        let mut per_seed: Vec<SeedRecord> = (0..4)
            .map(|k| SeedRecord {
                seed: (k + 1) as u64,
                kept_round: 10,
                total_rounds: 12,
                kept_held_out_gain: 3.8 - 0.05 * k as f64,
                kept_held_out_fit: 0.83,
                fsc_internal_0143_a: 29.0,
                fsc64_0143_a: 21.5 + 0.1 * k as f64,
                fsc64_0143_shell: 20.0,
                fsc64_05_a: 25.5,
                fsc64_mid_shell_mean: 0.65,
                fsc64_dip: false,
                fsc64: vec![1.0, 0.9, 0.5, 0.1],
                inter_half_rot_deg: Some(if k == 1 { 2.7 } else { 0.7 }),
                inter_half_shift_a: Some(0.5),
                coalign_half_applied_rot_deg: Some(if k == 1 { 2.7 } else { 0.7 }),
                coalign_half_applied_shift_a: Some(0.5),
                coalign_seed_applied_rot_deg: Some(0.0),
                coalign_seed_applied_shift_a: Some(0.0),
                fsc64_coaligned_0143_a: None,
                fsc64_coaligned_05_a: None,
                inter_half_coalign: None,
                guards: SeedGuards { scatter: 1.5, lambda_max: 0.38, orientation_lambda_max: [0.35, 0.36, 0.38], lopsided_px: 1.0, warnings: vec![], total_warnings: 0 },
                per_tomogram: vec![],
                device: "CPU".into(),
                box_choice: dummy_box.clone(),
                align_seconds: 10.0,
                avg_seconds: 2.0,
                wall_seconds: 12.0,
                mean_pairwise_lt20_pct: 0.0,
                agreement_with_others_consensus_pct: None,
                screening_flags: vec![],
                excluded: false,
            })
            .collect();
        let screening = screen_seeds(&mut per_seed, &res.seed_agreement);
        assert_eq!(screening.policy, "report_only");
        assert!(screening.excluded_seeds.is_empty());
        assert!(per_seed.iter().all(|s| !s.excluded));
        // Seed 2 (k=1) gets purely informational inter_half_frame_offset flag (never excluded)
        // AND an explicit English guard warning because its inter-half rotation (2.7 deg) > 1 deg;
        // seeds 3 & 4 (k=2,3) have 100% LOO agreement and normal 0.7 deg inter-half rotation -> no flags or warnings.
        assert!(per_seed[1].screening_flags.iter().any(|f| f.starts_with("inter_half_frame_offset")));
        assert_eq!(per_seed[1].guards.total_warnings, 1);
        assert!(per_seed[1].guards.warnings.iter().any(|w| w.contains("inter-half rotation 2.70 deg > 1 deg")));
        assert!(per_seed[2].guards.warnings.is_empty());
        assert!(per_seed[2].screening_flags.is_empty(), "unexpected flags on clean seed 3: {:?}", per_seed[2].screening_flags);
        assert!(per_seed[3].guards.warnings.is_empty());
        assert!(per_seed[3].screening_flags.is_empty(), "unexpected flags on clean seed 4: {:?}", per_seed[3].screening_flags);

        let summary = ConsensusSummary {
            n_seeds: res.n_seeds,
            angle_threshold_deg: CONSENSUS_ANGLE_DEG,
            min_clique_size: res.min_clique,
            threshold_fraction: CONSENSUS_FRACTION,
            total_particles: res.total_particles,
            aligned_particles: res.aligned_particles,
            unaligned_particles: res.unaligned_particles,
            subset_particles: res.subset_particles,
            subset_pct: res.subset_pct,
            h0_subset: res.h0_subset,
            h1_subset: res.h1_subset,
            seed_picks: res.seed_picks.clone(),
            intra_cluster_median_deg: res.intra_cluster_median_deg,
            intra_cluster_mean_deg: res.intra_cluster_mean_deg,
            agreement_distribution: res.agreement_distribution.clone(),
            pairwise_aligned: res.pairwise_aligned.clone(),
            pairwise_all: res.pairwise_all.clone(),
            counts_per_tomogram: res.counts_per_tomogram.clone(),
            box_choices: per_seed.iter().map(|s| s.box_choice.clone()).collect(),
            per_seed,
            seed_screening: screening,
            subset_map: None,
            full_map: None,
            subset_fallback: false,
            consensus_poses_csv: Some("consensus_poses.csv".into()),
            warnings: vec![],
        };
        let v = serde_json::to_value(&summary).unwrap();
        assert_eq!(v["per_seed"].as_array().unwrap().len(), 4);
        assert_eq!(v["nSeeds"], 4);
        assert_eq!(v["minCliqueSize"], 3);
        assert_eq!(v["subsetParticles"], 4);
        assert_eq!(v["unalignedParticles"], 1);
        assert_eq!(v["seedScreening"]["policy"], "report_only");
        assert_eq!(v["countsPerTomogram"].as_array().unwrap().len(), 2);
        assert_eq!(v["boxChoices"].as_array().unwrap().len(), 4);

        // Half-set mismatch between seeds MUST be rejected!
        let mut bad_seeds = seeds.clone();
        bad_seeds[2].halves[0] ^= 1;
        let err = compute_consensus(&bad_seeds, &source_names).unwrap_err();
        assert!(err.to_string().contains("half-set mismatch"), "{err}");
    }

    #[test]
    fn inter_half_offset_recovers_planted_rotation() {
        use crate::sta::tilt::tests::phantom64;
        let vol = phantom64();
        let fsc = vec![1.0; 33];
        // Identical halves -> ~0 deg.
        let (rot0, _) = inter_half_offset(&vol, &vol, 64, 4.0, 14.0 * 8.0, &fsc);
        assert!(rot0 < 0.25, "identical halves rotation too large: {rot0}");
        // Rotated by 2.66 deg about (+0.62, +0.56, -0.52) (exact Arm B seed-2 axis)
        // plus a sub-voxel shift [0.45, -0.35, 0.55] px.
        let r = axis_angle([0.62, 0.56, -0.52], 2.66);
        let shift_in = [0.45, -0.35, 0.55];
        let tilted = crate::sta::cc::transform(&vol, 64, &r, shift_in);
        let tf = rigid_map_offset(&vol, &tilted, 64, 4.0, 14.0 * 8.0, &fsc);
        assert!((tf.rot_deg - 2.66).abs() < 0.35, "expected ~2.66 deg inter-half rotation, got {:.2} deg", tf.rot_deg);
        let want_sh_a = (shift_in[0].powi(2) + shift_in[1].powi(2) + shift_in[2].powi(2)).sqrt() * 4.0;
        assert!((tf.shift_a - want_sh_a).abs() < 0.6, "expected ~{want_sh_a:.2} A shift, got {:.2} A", tf.shift_a);

        // Verify apply_rigid_frame_to_poses brings a split half-1 pose back to the anchor frame:
        // If tilted(v) = vol(r * v + shift_in), a particle whose half-1 pose drifted by (r, shift_in)
        // satisfies hyp_r = p_r * r and hyp_t = p_r * shift_in (in map pixels = voxel_a / unit_a).
        let base_r = euler(42.0, 71.0, -25.0);
        let unit_a = 8.0; // tomo_voxel=8.0, cut_bin=1 -> 1 pose.t unit = 8 A = 2 map px
        let drift_pose_t = crate::spa::geom::apply(&base_r, [shift_in[0] * 4.0 / unit_a, shift_in[1] * 4.0 / unit_a, shift_in[2] * 4.0 / unit_a]);
        let mut poses = vec![
            Pose { r: base_r, t: [0.0; 3], score: 10.0 },                                  // half 0 (untouched)
            Pose { r: mul(&base_r, &r), t: drift_pose_t, score: 10.0 },                    // half 1 (split)
            Pose { r: IDENTITY, t: [0.0; 3], score: 0.0 },                                 // unaligned (untouched)
        ];
        apply_rigid_frame_to_poses(&mut poses, &[true, true, false], &[0, 1, 1], &[0, 0, 0], &[1, 1, 1], &[unit_a], Some(1), &tf);
        assert_eq!(distance(&poses[0].r, &base_r), 0.0, "half 0 must be untouched");
        assert_eq!(distance(&poses[2].r, &IDENTITY), 0.0, "unaligned particle must be untouched");
        let rem_ang = distance(&poses[1].r, &base_r);
        let rem_shift_a = (0..3).map(|a| (poses[1].t[a] * unit_a).powi(2)).sum::<f64>().sqrt();
        assert!(rem_ang < 0.35, "residual rotation after rigid co-alignment too large: {rem_ang:.3} deg");
        assert!(rem_shift_a < 0.6, "residual shift after rigid co-alignment too large: {rem_shift_a:.3} A");
    }

    /// End-to-end synthetic multi-seed consensus parity between CPU and GPU
    /// (plus N=1 single-seed identity): runs 4 independent seeds on synthetic
    /// 16-particle tilt images on CPU and GPU, feeds both into the CPU consensus
    /// step, and verifies matching clique counts, subset flags, and poses.
    #[test]
    fn multi_seed_consensus_cpu_gpu_parity_and_n1_identity() {
        use crate::sta::tilt::tests::{particles, phantom, series, N};
        let truth = particles(16);
        let thetas: Vec<f64> = (0..21).map(|i| -60.0 + 6.0 * i as f64).collect();
        let defocus: Vec<f64> = (0..21).map(|i| 18000.0 + 400.0 * i as f64).collect();
        let base_ser = series(&truth, &thetas, Some(&defocus));
        let source_of = vec![0usize; truth.len()];
        let halves: Vec<u8> = truth.iter().map(|p| (p.half & 1) as u8).collect();
        let open = |_: usize| -> Result<Series> {
            Ok(Series {
                stack: base_ser.stack.clone(),
                w: base_ser.w,
                h: base_ser.h,
                views: base_ser.views.clone(),
                pixel_a: base_ser.pixel_a,
                gradient: base_ser.gradient,
                optics: base_ser.optics,
                grid: base_ser.grid,
                fold: base_ser.fold,
                window: 0.0,
                fixes: base_ser.fixes.clone(),
            })
        };
        let mut rng = crate::spa::Rng(7);
        let picks: Vec<Particle> = truth
            .iter()
            .map(|p| Particle {
                at: std::array::from_fn(|a| p.at[a] + 0.8 * rng.gauss().clamp(-1.2, 1.2)),
                r: IDENTITY,
                half: p.half,
            })
            .collect();
        let ref_vol = phantom();

        let run_seeds = |device: AlignDevice, n_seeds: usize| -> (Vec<SeedPoses>, Vec<super::super::tilt_align::Outcome>) {
            let mut sp = Vec::with_capacity(n_seeds);
            let mut outs = Vec::with_capacity(n_seeds);
            for k in 0..n_seeds {
                let seed = 1 + k as u64;
                let mut parts = picks.clone();
                let set = Settings {
                    start_res_a: 40.0,
                    global_rounds: 2,
                    local_steps: vec![3.75],
                    device,
                    box_px: AlignBox::Px32,
                    seed,
                    ..Settings::default()
                };
                let inp = Input { b: N, sources: 1, source_of: &source_of, open: &open, local: None };
                let params = Params {
                    diameter_a: 14.0 * 8.0,
                    settings: &set,
                    de_novo: false,
                    oriented: false,
                    seed,
                    probe: None,
                    watch: None,
                    plant: None,
                    local_start: None,
                };
                let out = align(&inp, &mut parts, &ref_vol, &[IDENTITY], &params, &|_, _, _| {}, &|_| {}).unwrap();
                let poses: Vec<Pose> = parts
                    .iter()
                    .zip(&picks)
                    .zip(&out.scores)
                    .map(|((p, orig), &sc)| Pose {
                        r: p.r,
                        t: std::array::from_fn(|a| p.at[a] - orig.at[a]),
                        score: sc,
                    })
                    .collect();
                sp.push(SeedPoses {
                    seed,
                    poses,
                    aligned: out.aligned.clone(),
                    halves: halves.clone(),
                    source_of: source_of.clone(),
                });
                outs.push(out);
            }
            (sp, outs)
        };

        // 1. N=1 bit-for-bit identity check (direct single-seed vs N=1 seed run).
        let (sp_n1, out_n1) = run_seeds(AlignDevice::Cpu, 1);
        let (_sp_n1_b, out_n1_b) = run_seeds(AlignDevice::Cpu, 1);
        assert_eq!(out_n1[0].halves[0], out_n1_b[0].halves[0]);
        assert_eq!(out_n1[0].scores, out_n1_b[0].scores);
        let cons_n1 = compute_consensus(&sp_n1, &["syn".into()]).unwrap();
        assert_eq!(cons_n1.min_clique, 1);
        assert_eq!(cons_n1.subset_particles, 16);
        for i in 0..16 {
            assert_eq!(cons_n1.consensus_poses[i].r, sp_n1[0].poses[i].r);
            assert_eq!(cons_n1.consensus_poses[i].t, sp_n1[0].poses[i].t);
        }

        // 2. N=4 multi-seed consensus on CPU:
        let (sp_cpu, _) = run_seeds(AlignDevice::Cpu, 4);
        let cons_cpu = compute_consensus(&sp_cpu, &["syn".into()]).unwrap();
        assert_eq!(cons_cpu.n_seeds, 4);
        assert_eq!(cons_cpu.min_clique, 3);
        assert!(cons_cpu.subset_particles >= 10, "expected majority consistent on clean synthetic phantom, got {}", cons_cpu.subset_particles);

        // 3. GPU parity when GPU is available (or required via TMV_REQUIRE_GPU):
        if crate::sta::tilt_align_gpu::GpuCtx::select(AlignDevice::Auto, 64 << 20).unwrap().is_none() {
            assert!(std::env::var_os("TMV_REQUIRE_GPU").is_none(), "GPU required by TMV_REQUIRE_GPU");
            return;
        }
        let (sp_gpu, outs_gpu) = run_seeds(AlignDevice::Gpu, 4);
        assert!(outs_gpu.iter().all(|o| o.device != "CPU"));
        let cons_gpu = compute_consensus(&sp_gpu, &["syn".into()]).unwrap();
        eprintln!(
            "multi-seed CPU vs GPU consensus parity: subset CPU={}/16 vs GPU={}/16 (pw<20 CPU={:.1}% vs GPU={:.1}%)",
            cons_cpu.subset_particles,
            cons_gpu.subset_particles,
            cons_cpu.pairwise_aligned.lt20_mean_pct,
            cons_gpu.pairwise_aligned.lt20_mean_pct
        );
        // Same subset size (within 1 particle for tiny float tie-breaks) and high pose agreement on shared subset.
        assert!(
            cons_cpu.subset_particles.abs_diff(cons_gpu.subset_particles) <= 1,
            "CPU subset {} vs GPU subset {}",
            cons_cpu.subset_particles,
            cons_gpu.subset_particles
        );
        let mut shared = 0usize;
        let mut agree = 0usize;
        for i in 0..16 {
            if cons_cpu.per_particle[i].in_subset && cons_gpu.per_particle[i].in_subset {
                shared += 1;
                if distance(&cons_cpu.consensus_poses[i].r, &cons_gpu.consensus_poses[i].r) < 5.0 {
                    agree += 1;
                }
            }
        }
        assert!(shared >= 10 && agree == shared, "CPU/GPU consensus poses diverged: {agree}/{shared}");
    }

    /// Product requirement: when inter-half rotation exceeds 1 deg, `guards.warnings`
    /// must carry an English warning with before/after FSC values and structured
    /// `interHalfCoalign` telemetry; rotations <= 1 deg must stay warning-free.
    #[test]
    fn inter_half_rotation_warning_and_before_after_recorded() {
        let dummy_box = BoxChoice {
            policy: AlignBox::Auto,
            global_box_px: 32,
            local_box_px: Some(64),
            fsc_res_a: Some(29.94),
            band_cap_a: Some(33.18),
            fsc_shell: Some(14.41),
            band_cap_shell: Some(13.0),
            reason: "auto -> 64 px".into(),
        };
        let make_rec = |seed: u64, rot: f64, shift: f64, b143: f64, a143: Option<f64>, b05: f64, a05: Option<f64>| SeedRecord {
            seed,
            kept_round: 10,
            total_rounds: 12,
            kept_held_out_gain: 3.30,
            kept_held_out_fit: 0.78,
            fsc_internal_0143_a: 20.97,
            fsc64_0143_a: b143,
            fsc64_0143_shell: 19.80,
            fsc64_05_a: b05,
            fsc64_mid_shell_mean: 0.45,
            fsc64_dip: false,
            fsc64: vec![1.0, 0.8, 0.5, 0.1],
            inter_half_rot_deg: Some(rot),
            inter_half_shift_a: Some(shift),
            coalign_half_applied_rot_deg: Some(rot),
            coalign_half_applied_shift_a: Some(shift),
            coalign_seed_applied_rot_deg: Some(0.44),
            coalign_seed_applied_shift_a: Some(0.14),
            fsc64_coaligned_0143_a: a143,
            fsc64_coaligned_05_a: a05,
            inter_half_coalign: None,
            guards: SeedGuards { scatter: 1.52, lambda_max: 0.38, orientation_lambda_max: [0.37, 0.38, 0.35], lopsided_px: 1.22, warnings: vec![], total_warnings: 0 },
            per_tomogram: vec![],
            device: "CUDA".into(),
            box_choice: dummy_box.clone(),
            align_seconds: 221.5,
            avg_seconds: 56.4,
            wall_seconds: 278.3,
            mean_pairwise_lt20_pct: 49.64,
            agreement_with_others_consensus_pct: Some(84.91),
            screening_flags: vec![],
            excluded: false,
        };

        let mut recs = vec![
            make_rec(1, 0.67, 0.21, 21.11, Some(21.09), 24.77, Some(24.81)),
            make_rec(2, 1.00, 0.15, 21.35, Some(21.34), 25.24, Some(25.22)),
            make_rec(3, 2.27, 0.26, 21.79, Some(21.56), 26.13, Some(25.17)),
        ];
        // Direct call + subsequent screen_seeds() must be idempotent (no duplicate warnings).
        assert!(apply_inter_half_guard_warning(&mut recs[0]).is_none());
        assert!(apply_inter_half_guard_warning(&mut recs[1]).is_none());
        let w = apply_inter_half_guard_warning(&mut recs[2]).expect("expected warning for 2.27 deg > 1 deg");
        assert!(w.contains("inter-half rotation 2.27 deg > 1 deg"), "unexpected warning text: {w}");
        assert!(w.contains("applied rigid co-alignment"), "unexpected warning text: {w}");
        assert!(w.contains("FSC 0.143 21.79 -> 21.56 A"), "missing 0.143 before/after: {w}");
        assert!(w.contains("FSC 0.5 26.13 -> 25.17 A"), "missing 0.5 before/after: {w}");

        let agr = vec![(50.7, Some(86.6)), (50.1, Some(86.0)), (49.6, Some(84.9))];
        let _ = screen_seeds(&mut recs, &agr);
        // Below and at boundary (0.67 deg, 1.00 deg): zero warnings.
        assert!(recs[0].guards.warnings.is_empty() && recs[0].guards.total_warnings == 0);
        assert!(recs[1].guards.warnings.is_empty() && recs[1].guards.total_warnings == 0);
        // Above threshold (2.27 deg): exactly one warning (idempotent), structured before/after in JSON.
        assert_eq!(recs[2].guards.warnings.len(), 1);
        assert_eq!(recs[2].guards.total_warnings, 1);
        let jv = serde_json::to_value(&recs[2]).unwrap();
        assert_eq!(jv["guards"]["warnings"].as_array().unwrap().len(), 1);
        assert_eq!(jv["guards"]["totalWarnings"], 1);
        assert_eq!(jv["interHalfCoalign"]["applied"], true);
        assert!((jv["interHalfCoalign"]["fsc0143BeforeA"].as_f64().unwrap() - 21.79).abs() < 1e-6);
        assert!((jv["interHalfCoalign"]["fsc0143AfterA"].as_f64().unwrap() - 21.56).abs() < 1e-6);
        assert!((jv["interHalfCoalign"]["fsc05BeforeA"].as_f64().unwrap() - 26.13).abs() < 1e-6);
        assert!((jv["interHalfCoalign"]["fsc05AfterA"].as_f64().unwrap() - 25.17).abs() < 1e-6);
    }
}
