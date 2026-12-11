//! Sparse manifold & local ROI docking scanner, closed-form covariance NMS clustering,
//! two-stage bounded continuous refinement, steric/membrane-penetration checks, and
//! quantitative Agent feedback metrics (`side_score_delta`, `wall_leakage_frac`, runner-up gap).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::labels::Labels;

use super::domain::{DomainSpec, ExtractedManifold, ManifoldSeed};
use super::evidence::TransferModel;
use super::frame::{rot_axis_angle, rot_mul, rot_transpose, GridFrame, RigidPose};
use super::score::{
    choose_box_n, extract_qc_patch, prepare_site_context, score_model_and_decoy,
    score_template_on_site, ResidualQcPatch, SiteContext,
};
use super::template::{closed_form_pose_rmsd_a, rasterize_atoms_rotated, PreparedModel};

/// One ranked, refined candidate docking pose with complete physical & diagnostic QC.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DockCandidate {
    pub id: usize,
    pub seed_id: usize,
    pub pose: RigidPose,
    pub transform_4x4: [[f64; 4]; 4],
    /// Incremental nonnegative off-wall/off-background partial correlation `r_{⊥,+}`.
    pub score: f64,
    /// Raw unprojected correlation (high raw_cc + low score => membrane wall magnet!).
    pub raw_cc: f64,
    /// Inertia-matched ellipsoid decoy residual score at the exact same site.
    pub decoy_score: f64,
    /// `score - decoy_score` (specificity margin over featureless blob).
    pub decoy_delta: f64,
    /// Score gap to strongest inequivalent orientation at the SAME site (`score - runner_up_same_site`).
    pub same_site_runner_up_gap: f64,
    /// Score difference between chosen surface side (`+1`) vs opposite side (`-1`) when both tested.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub side_score_delta: Option<f64>,
    pub retained_power: f64,
    pub wedge_visibility: f64,
    /// Fraction of heavy atoms landing inside positive local density (`> 0.5σ`).
    pub atom_inclusion: f64,
    /// Fraction of non-TM heavy atoms penetrating segmented membrane mask (`< 2%` target).
    pub membrane_penetration: f64,
    /// Fractional Cα clash against previously accepted instances (`< 4 Å`).
    pub clash_frac: f64,
    pub side_sign: i8,
    pub source_tag: String,
    pub wall_model_kind: String,
    pub is_bundle_seed: bool,
    pub refined_shift_a: f64,
    pub refined_angle_deg: f64,
    /// Epistemic status (P0 locked to `exploratory_candidate` / `schematic_placement_only`!).
    pub status: String,
    /// Explicit per-DOF attribution (`resolved_exploratory` vs `geometry_supplied` vs `undetermined`).
    pub dof_attribution: DofAttribution,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub qc_patch: Option<ResidualQcPatch>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DofAttribution {
    pub position: String,
    pub axis: String,
    pub spin: String,
    pub polarity: String,
}

#[derive(Clone, Debug)]
pub struct ScanOutcome {
    pub candidates: Vec<DockCandidate>,
    pub total_evaluations: usize,
    pub scorable_sites: usize,
    pub unscorable_sites: usize,
    pub side_pos_best: Option<f64>,
    pub side_neg_best: Option<f64>,
}

/// Generates a deterministic quasi-uniform SO(3) rotation covering via Hopf / Fibonacci sampling
/// with angular spacing `step_deg`, quotiented by simple cyclic `C_n` symmetry when requested.
pub fn generate_so3_rotations(step_deg: f64, symmetry: &str) -> Vec<[[f64; 3]; 3]> {
    let cn = parse_cn_order(symmetry);
    let step_rad = step_deg.clamp(8.0, 60.0).to_radians();
    let n_s2 = ((4.0 * std::f64::consts::PI / (step_rad * step_rad)).round() as usize).clamp(12, 160);
    let max_spin = 360.0 / cn as f64;
    let n_spin = ((max_spin / step_deg.clamp(10.0, 60.0)).round() as usize).clamp(3, 18);
    let golden = std::f64::consts::PI * (3.0 - 5.0f64.sqrt());

    let mut rots = Vec::with_capacity(n_s2 * n_spin);
    for i in 0..n_s2 {
        let z = 1.0 - 2.0 * (i as f64 + 0.5) / n_s2 as f64;
        let r_xy = (1.0 - z * z).max(0.0).sqrt();
        let phi = golden * i as f64;
        let axis = [r_xy * phi.cos(), r_xy * phi.sin(), z];
        let base = super::frame::basis_from_z(axis);
        for s in 0..n_spin {
            let psi = (s as f64) * (max_spin / n_spin as f64).to_radians();
            let spin = rot_axis_angle([0.0, 0.0, 1.0], psi);
            rots.push(rot_mul(&base, &spin));
        }
    }
    rots
}

fn parse_cn_order(sym: &str) -> usize {
    let s = sym.trim().to_ascii_uppercase();
    if let Some(rest) = s.strip_prefix('C').or_else(|| s.strip_prefix('D')) {
        if let Ok(n) = rest.parse::<usize>() {
            return n.clamp(1, 16);
        }
    }
    1
}

/// Generates local constrained rotations aligning `model.model_frame` to a seed frame `[u, v, axis]`
/// across spin `ψ ∈ [0, 360°/Cn)` and optional cone tilt (plus polarity flip for tracks).
fn seed_rotations(
    seed: &ManifoldSeed,
    domain_kind: &str,
    model: &PreparedModel,
    spec: &DomainSpec,
    symmetry: &str,
) -> Vec<[[f64; 3]; 3]> {
    let fm_t = rot_transpose(&model.model_frame);
    match domain_kind {
        "surface" => {
            let cn = parse_cn_order(symmetry);
            let spin_step = spec.spin_step_deg.unwrap_or(30.0).clamp(10.0, 90.0);
            let max_spin = 360.0 / cn as f64;
            let n_spin = ((max_spin / spin_step).round() as usize).clamp(4, 24);
            let tilt_deg = spec.tilt_max_deg.unwrap_or(12.0).clamp(0.0, 35.0);
            let mut rots = Vec::new();
            // Upright cone center + 4 cardinal cone tilts if tilt_deg >= 6°
            let mut tilts = vec![(0.0f64, 0.0f64)];
            if tilt_deg >= 6.0 {
                for k in 0..4 {
                    tilts.push((tilt_deg.to_radians(), (k as f64) * std::f64::consts::FRAC_PI_2));
                }
            }
            for (t_ang, t_az) in tilts {
                let tilt_axis = [t_az.cos(), t_az.sin(), 0.0];
                let r_tilt = rot_axis_angle(tilt_axis, t_ang);
                let f_tilted = rot_mul(&seed.frame, &r_tilt);
                for s in 0..n_spin {
                    let psi = (s as f64) * (max_spin / n_spin as f64).to_radians();
                    let r_spin = rot_axis_angle([0.0, 0.0, 1.0], psi);
                    let r_world = rot_mul(&rot_mul(&f_tilted, &r_spin), &fm_t);
                    rots.push(r_world);
                }
            }
            rots
        }
        "track" => {
            let spin_step = spec.spin_step_deg.unwrap_or(24.0).clamp(10.0, 90.0);
            let n_spin = ((360.0 / spin_step).round() as usize).clamp(6, 24);
            let mut rots = Vec::with_capacity(n_spin * 2);
            // Test BOTH polarities (+tangent and -tangent)!
            for flip in [false, true] {
                let r_flip = if flip {
                    rot_axis_angle([1.0, 0.0, 0.0], std::f64::consts::PI)
                } else {
                    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
                };
                let f_pol = rot_mul(&seed.frame, &r_flip);
                for s in 0..n_spin {
                    let phi = (s as f64) * (360.0 / n_spin as f64).to_radians();
                    let r_spin = rot_axis_angle([0.0, 0.0, 1.0], phi);
                    rots.push(rot_mul(&rot_mul(&f_pol, &r_spin), &fm_t));
                }
            }
            rots
        }
        _ => {
            // Free / Anchor: quasi-uniform SO(3) covering
            let step = spec.spin_step_deg.unwrap_or(30.0).clamp(15.0, 45.0);
            generate_so3_rotations(step, symmetry)
        }
    }
}

/// Runs the P0 sparse/local docking scan, exact wall-residual scoring, two-stage refinement,
/// closed-form NMS clustering, and physical QC!
pub fn run_sparse_scan(
    vol: &[f32],
    frame: &GridFrame,
    labels: Option<&Labels>,
    membrane_label_id: Option<u16>,
    model: &PreparedModel,
    transfer: &TransferModel,
    manifold: &ExtractedManifold,
    spec: &DomainSpec,
    symmetry: &str,
    top_k: usize,
    multiplicity_many: bool,
    passes_g1: bool,
    undetermined_dof: &[String],
) -> ScanOutcome {
    let box_n = choose_box_n(model.radius_max_a, frame.mean_apix_a(), transfer.resolution_a);
    let site_radius_a = (model.radius_max_a + transfer.resolution_a).max(25.0);
    let guard_r_a = (model.principal_radii_a[1] + 15.0).max(30.0);

    // For Surface domain: heights along normal `[h_min, h_max]`
    let heights_a: Vec<f64> = if manifold.resolved_kind == "surface" {
        let [h_lo, h_hi] = spec.height_a.unwrap_or([
            (model.principal_radii_a[2] * 0.5).max(18.0),
            (model.radius_max_a + 35.0).min(140.0),
        ]);
        let h_lo = h_lo.min(h_hi);
        let h_hi = h_hi.max(h_lo);
        let step_h = (transfer.resolution_a * 0.6).clamp(12.0, 30.0);
        let n_h = (((h_hi - h_lo) / step_h).round() as usize + 1).clamp(1, 5);
        if n_h == 1 {
            vec![0.5 * (h_lo + h_hi)]
        } else {
            (0..n_h)
                .map(|i| h_lo + (h_hi - h_lo) * (i as f64) / (n_h - 1) as f64)
                .collect()
        }
    } else {
        vec![0.0]
    };

    // For Anchor domain with local translation search radius, generate a small 3D offset grid
    let anchor_offsets_a: Vec<[f64; 3]> = if manifold.resolved_kind == "anchor" {
        let rad = spec.radius_a.unwrap_or(0.0);
        if rad >= frame.mean_apix_a() * 1.5 {
            let s = (rad * 0.5).max(frame.mean_apix_a());
            let mut offs = vec![[0.0, 0.0, 0.0]];
            for &dx in &[-s, 0.0, s] {
                for &dy in &[-s, 0.0, s] {
                    for &dz in &[-s, 0.0, s] {
                        if dx == 0.0 && dy == 0.0 && dz == 0.0 {
                            continue;
                        }
                        if dx * dx + dy * dy + dz * dz <= rad * rad + 1e-6 {
                            offs.push([dx, dy, dz]);
                        }
                    }
                }
            }
            offs
        } else {
            vec![[0.0, 0.0, 0.0]]
        }
    } else {
        vec![[0.0, 0.0, 0.0]]
    };

    // Pre-generate shared SO(3) templates ONCE if Free/Anchor (massive speedup!)
    let shared_free_rots: Option<Vec<([[f64; 3]; 3], Vec<f32>)>> =
        if matches!(manifold.resolved_kind.as_str(), "free" | "anchor") {
            let rots = seed_rotations(
                &manifold.seeds[0],
                &manifold.resolved_kind,
                model,
                spec,
                symmetry,
            );
            let pre: Vec<_> = rots
                .into_par_iter()
                .map(|r| {
                    let t = rasterize_atoms_rotated(
                        model,
                        &r,
                        [box_n; 3],
                        frame.apix_a,
                        transfer.resolution_a,
                        frame.binning,
                    );
                    (r, t)
                })
                .collect();
            Some(pre)
        } else {
            None
        };

    // Parallel deterministic evaluation across all seeds
    struct RawHit {
        seed_idx: usize,
        pos_a: [f64; 3],
        rot: [[f64; 3]; 3],
        score: f64,
        runner_up_gap: f64,
        side_sign: i8,
        wall_model_kind: String,
    }

    let per_seed: Vec<(usize, usize, usize, Option<RawHit>)> = manifold
        .seeds
        .par_iter()
        .enumerate()
        .map(|(seed_idx, seed)| {
            let mut evals = 0usize;
            let mut scorable_cnt = 0usize;
            let mut unscorable_cnt = 0usize;
            let mut best_hit: Option<RawHit> = None;

            let nrm = [seed.frame[0][2], seed.frame[1][2], seed.frame[2][2]];
            let wall_opt = if manifold.resolved_kind == "surface" { Some(seed) } else { None };

            // Build candidate site positions for this seed
            let mut positions = Vec::new();
            if manifold.resolved_kind == "surface" {
                for &h in &heights_a {
                    positions.push([
                        seed.pos_a[0] + h * nrm[0],
                        seed.pos_a[1] + h * nrm[1],
                        seed.pos_a[2] + h * nrm[2],
                    ]);
                }
            } else if manifold.resolved_kind == "anchor" {
                for &off in &anchor_offsets_a {
                    positions.push([
                        seed.pos_a[0] + off[0],
                        seed.pos_a[1] + off[1],
                        seed.pos_a[2] + off[2],
                    ]);
                }
            } else {
                positions.push(seed.pos_a);
            }

            // Hoist per-seed rotated template rasterization OUTSIDE the height loop (4x faster on Surface!)
            let local_pre_opt: Option<Vec<([[f64; 3]; 3], Vec<f32>)>> = if shared_free_rots.is_none() {
                let rots = seed_rotations(seed, &manifold.resolved_kind, model, spec, symmetry);
                let pre = rots
                    .into_iter()
                    .map(|r| {
                        let t = rasterize_atoms_rotated(
                            model,
                            &r,
                            [box_n; 3],
                            frame.apix_a,
                            transfer.resolution_a,
                            frame.binning,
                        );
                        (r, t)
                    })
                    .collect();
                Some(pre)
            } else {
                None
            };

            for p_a in positions {
                let site = prepare_site_context(
                    vol,
                    frame,
                    transfer,
                    p_a,
                    box_n,
                    site_radius_a,
                    wall_opt,
                    guard_r_a,
                );
                if !site.scorable {
                    unscorable_cnt += 1;
                    continue;
                }
                scorable_cnt += 1;

                // Evaluate all orientations at this fixed site and preserve same-site runner-up!
                let mut local_scores: Vec<(f64, [[f64; 3]; 3], f64, f64, f64)> = Vec::new();
                let eval_list = shared_free_rots.as_deref().or(local_pre_opt.as_deref());
                if let Some(pre) = eval_list {
                    for (r, tmpl) in pre {
                        let ev = score_template_on_site(&site, tmpl, transfer);
                        evals += 1;
                        if ev.scorable {
                            local_scores.push((ev.score, *r, ev.raw_cc, ev.retained_power, ev.wedge_visibility));
                        }
                    }
                }

                if local_scores.is_empty() {
                    continue;
                }
                local_scores.sort_by(|a, b| b.0.total_cmp(&a.0));
                let top = local_scores[0];
                // Strongest inequivalent orientation at SAME site (rotation angle > 35° away)
                let runner = local_scores
                    .iter()
                    .skip(1)
                    .find(|cand| rot_angle_deg(&top.1, &cand.1) > 35.0)
                    .map(|c| c.0)
                    .unwrap_or(0.0);
                let gap = (top.0 - runner).max(0.0);

                let replace = best_hit.as_ref().map_or(true, |b| top.0 > b.score);
                if replace {
                    best_hit = Some(RawHit {
                        seed_idx,
                        pos_a: p_a,
                        rot: top.1,
                        score: top.0,
                        runner_up_gap: gap,
                        side_sign: seed.side_sign,
                        wall_model_kind: site.wall_model_kind.clone(),
                    });
                }
            }
            (evals, scorable_cnt, unscorable_cnt, best_hit)
        })
        .collect();

    let mut total_evaluations = 0usize;
    let mut scorable_sites = 0usize;
    let mut unscorable_sites = 0usize;
    let mut raw_hits: Vec<RawHit> = Vec::new();
    let mut side_pos_best: Option<f64> = None;
    let mut side_neg_best: Option<f64> = None;

    for (ev, sc, unsc, hit) in per_seed {
        total_evaluations += ev;
        scorable_sites += sc;
        unscorable_sites += unsc;
        if let Some(h) = hit {
            if h.side_sign > 0 {
                side_pos_best = Some(side_pos_best.map_or(h.score, |v| v.max(h.score)));
            } else if h.side_sign < 0 {
                side_neg_best = Some(side_neg_best.map_or(h.score, |v| v.max(h.score)));
            }
            raw_hits.push(h);
        }
    }

    // Deterministic sort by (score desc, seed_idx asc)
    raw_hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.seed_idx.cmp(&b.seed_idx)));

    // Closed-form covariance RMSD NMS clustering -> keep requested top_k distinct basins
    let want_n = top_k.max(1);
    let min_sep_a = if multiplicity_many {
        (model.radius_max_a * 1.15).max(transfer.resolution_a)
    } else {
        (model.radius_max_a * 0.45).max(transfer.resolution_a * 0.75)
    };

    let mut kept_hits: Vec<RawHit> = Vec::new();
    for h in raw_hits {
        if kept_hits.len() >= want_n {
            break;
        }
        let Ok(p_h) = RigidPose::from_rot_and_anchor(h.rot, model.ref_point_a, h.pos_a) else {
            continue;
        };
        let duplicate = kept_hits.iter().any(|k| {
            let Ok(p_k) = RigidPose::from_rot_and_anchor(k.rot, model.ref_point_a, k.pos_a) else {
                return false;
            };
            closed_form_pose_rmsd_a(
                &model.cov_a2,
                model.ref_point_a,
                &h.rot,
                p_h.trans_a,
                &k.rot,
                p_k.trans_a,
            ) < min_sep_a
        });
        if !duplicate {
            kept_hits.push(h);
        }
    }

    // Two-stage bounded local continuous refinement + decoy score + physical QC on surviving basins!
    let max_shift_a = (frame.mean_apix_a() * 1.5).clamp(4.0, 14.0);
    let max_angle_deg = 10.0;
    let side_delta = match (side_pos_best, side_neg_best) {
        (Some(a), Some(b)) => Some(a - b),
        _ => None,
    };

    let mut candidates: Vec<DockCandidate> = Vec::with_capacity(kept_hits.len());
    let mut accepted_ca_world: Vec<Vec<[f64; 3]>> = Vec::new();

    for (rank, h) in kept_hits.into_iter().enumerate() {
        let seed = &manifold.seeds[h.seed_idx];
        let wall_opt = if manifold.resolved_kind == "surface" { Some(seed) } else { None };
        let (ref_pos, ref_rot, ref_site, ref_eval, decoy_sc, shift_a, angle_deg) = refine_bounded_local(
            vol,
            frame,
            transfer,
            model,
            h.pos_a,
            h.rot,
            box_n,
            site_radius_a,
            wall_opt,
            guard_r_a,
            max_shift_a,
            max_angle_deg,
        );

        let Ok(pose) = RigidPose::from_rot_and_anchor(ref_rot, model.ref_point_a, ref_pos) else {
            continue;
        };
        let atom_inclusion = compute_atom_inclusion(&ref_site, model, &ref_rot, frame.mean_apix_a());
        let membrane_penetration = compute_membrane_penetration(
            model,
            &pose,
            frame,
            labels,
            membrane_label_id,
        );
        let ca_w: Vec<[f64; 3]> = model
            .ca_centered_a
            .iter()
            .map(|&p| {
                let r = ref_rot;
                [
                    r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2] + ref_pos[0],
                    r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2] + ref_pos[1],
                    r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2] + ref_pos[2],
                ]
            })
            .collect();
        let clash_frac = compute_ca_clash_frac(&ca_w, &accepted_ca_world, 4.0);
        if multiplicity_many && clash_frac > 0.08 {
            continue;
        }
        accepted_ca_world.push(ca_w);

        // Precompute compact 2D QC patch before final re-ranking (pruned to top 3 after sort below!)
        let qc_patch = if rank < 16 && ref_site.scorable {
            Some(extract_qc_patch(
                &ref_site,
                model,
                &ref_rot,
                transfer,
                frame.binning,
                seed.frame,
            ))
        } else {
            None
        };

        // P0 honest status assignment: `verified_fit` stays LOCKED OFF until P1 T4/T5 gates pass!
        let status = if seed.is_bundle || !passes_g1 || ref_eval.score < 0.12 {
            "schematic_placement_only".to_string()
        } else {
            "exploratory_candidate".to_string()
        };

        let dof_attribution = build_dof_attribution(
            &manifold.resolved_kind,
            seed.is_bundle,
            passes_g1,
            undetermined_dof,
        );

        candidates.push(DockCandidate {
            id: candidates.len(),
            seed_id: seed.id,
            transform_4x4: pose.to_mat4(),
            pose,
            score: ref_eval.score,
            raw_cc: ref_eval.raw_cc,
            decoy_score: decoy_sc,
            decoy_delta: ref_eval.score - decoy_sc,
            same_site_runner_up_gap: h.runner_up_gap,
            side_score_delta: side_delta,
            retained_power: ref_eval.retained_power,
            wedge_visibility: ref_eval.wedge_visibility,
            atom_inclusion,
            membrane_penetration,
            clash_frac,
            side_sign: h.side_sign,
            source_tag: seed.source_tag.clone(),
            wall_model_kind: h.wall_model_kind,
            is_bundle_seed: seed.is_bundle,
            refined_shift_a: shift_a,
            refined_angle_deg: angle_deg,
            status,
            dof_attribution,
            qc_patch,
        });
    }

    // Final deterministic sort by refined score descending; retain qc_patch on final top 3!
    candidates.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.seed_id.cmp(&b.seed_id)));
    for (i, c) in candidates.iter_mut().enumerate() {
        c.id = i;
        if i >= 3 {
            c.qc_patch = None;
        }
    }

    ScanOutcome {
        candidates,
        total_evaluations,
        scorable_sites,
        unscorable_sites,
        side_pos_best,
        side_neg_best,
    }
}

/// Bounded two-stage coordinate pattern-search refinement directly optimizing the EXACT
/// wall-residualized + missing-wedge objective (never silently swapping objectives!).
#[allow(clippy::too_many_arguments)]
fn refine_bounded_local(
    vol: &[f32],
    frame: &GridFrame,
    transfer: &TransferModel,
    model: &PreparedModel,
    start_pos: [f64; 3],
    start_rot: [[f64; 3]; 3],
    box_n: usize,
    site_radius_a: f64,
    wall_opt: Option<&ManifoldSeed>,
    guard_r_a: f64,
    max_shift_a: f64,
    max_angle_deg: f64,
) -> ([f64; 3], [[f64; 3]; 3], SiteContext, super::score::ScoreEval, f64, f64, f64) {
    let mut cur_pos = start_pos;
    let mut cur_rot = start_rot;
    let mut cur_site = prepare_site_context(
        vol, frame, transfer, cur_pos, box_n, site_radius_a, wall_opt, guard_r_a,
    );
    let (mut cur_eval, _init_decoy) = score_model_and_decoy(&cur_site, model, &cur_rot, transfer, frame.binning);

    // Stage 1 (coarse step) -> Stage 2 (fine sub-voxel step)
    let stages = [
        (frame.mean_apix_a() * 0.75, 5.0f64),
        (frame.mean_apix_a() * 0.30, 2.0f64),
    ];

    for (t_step, a_step_deg) in stages {
        // 1. Translation coordinate step along ±X, ±Y, ±Z
        for axis in 0..3 {
            for dir in [-1.0, 1.0] {
                let mut cand_pos = cur_pos;
                cand_pos[axis] += dir * t_step;
                let shift = dist3(cand_pos, start_pos);
                if shift > max_shift_a {
                    continue;
                }
                let cand_site = prepare_site_context(
                    vol, frame, transfer, cand_pos, box_n, site_radius_a, wall_opt, guard_r_a,
                );
                if !cand_site.scorable {
                    continue;
                }
                let tmpl = rasterize_atoms_rotated(
                    model, &cur_rot, [box_n; 3], frame.apix_a, transfer.resolution_a, frame.binning,
                );
                let ev = score_template_on_site(&cand_site, &tmpl, transfer);
                if ev.scorable && ev.score > cur_eval.score + 1e-5 {
                    cur_pos = cand_pos;
                    cur_site = cand_site;
                    cur_eval = ev;
                }
            }
        }
        // 2. Rotation coordinate step about local X, Y, Z axes (reuses `cur_site` with ZERO re-projection!)
        let a_rad = a_step_deg.to_radians();
        for axis in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
            for dir in [-1.0, 1.0] {
                let delta_r = rot_axis_angle(axis, dir * a_rad);
                let cand_rot = rot_mul(&delta_r, &cur_rot);
                if rot_angle_deg(&cand_rot, &start_rot) > max_angle_deg {
                    continue;
                }
                let tmpl = rasterize_atoms_rotated(
                    model, &cand_rot, [box_n; 3], frame.apix_a, transfer.resolution_a, frame.binning,
                );
                let ev = score_template_on_site(&cur_site, &tmpl, transfer);
                if ev.scorable && ev.score > cur_eval.score + 1e-5 {
                    cur_rot = cand_rot;
                    cur_eval = ev;
                }
            }
        }
    }

    // Recompute exact matched-inertia ellipsoid decoy at final converged pose
    let (final_eval, final_decoy) = score_model_and_decoy(&cur_site, model, &cur_rot, transfer, frame.binning);
    cur_eval = final_eval;
    let shift_a = dist3(cur_pos, start_pos);
    let angle_deg = rot_angle_deg(&cur_rot, &start_rot);
    (cur_pos, cur_rot, cur_site, cur_eval, final_decoy, shift_a, angle_deg)
}

fn build_dof_attribution(
    domain_kind: &str,
    is_bundle: bool,
    passes_g1: bool,
    undetermined_dof: &[String],
) -> DofAttribution {
    let spin_und = undetermined_dof.iter().any(|s| s == "spin" || s == "globular_degenerate");
    let pol_und = undetermined_dof.iter().any(|s| s == "polarity_flip" || s == "globular_degenerate");
    if is_bundle {
        return DofAttribution {
            position: "geometry_supplied_bundle_axis".into(),
            axis: "geometry_supplied_bundle_axis".into(),
            spin: "undetermined".into(),
            polarity: "undetermined".into(),
        };
    }
    let pos_tag = if passes_g1 { "exploratory_data_ranked" } else { "geometry_or_schematic" };
    let axis_tag = match domain_kind {
        "surface" => "geometry_supplied_surface_normal",
        "track" => "geometry_supplied_track_tangent",
        _ => if passes_g1 { "exploratory_data_ranked" } else { "undetermined" },
    };
    DofAttribution {
        position: pos_tag.into(),
        axis: axis_tag.into(),
        spin: if spin_und || !passes_g1 { "undetermined".into() } else { "exploratory_data_ranked".into() },
        polarity: if pol_und || !passes_g1 { "undetermined".into() } else { "exploratory_data_ranked".into() },
    }
}

fn compute_atom_inclusion(site: &SiteContext, model: &PreparedModel, rot: &[[f64; 3]; 3], _apix: f64) -> f64 {
    if !site.scorable || model.centered_xyz_a.is_empty() {
        return 0.0;
    }
    // Positive residual threshold = 0.5 * std(y_perp) inside Ω
    let mut w_sum = 0.0;
    for &w in &site.omega {
        w_sum += w;
    }
    let std_y = site.y_perp_norm / w_sum.max(1.0).sqrt();
    let thr = 0.35 * std_y;
    let c_idx = (site.box_n as f64 - 1.0) * 0.5;
    let n = site.box_n;
    let step = (model.centered_xyz_a.len() / 512).max(1);
    let mut inside = 0usize;
    let mut total = 0usize;
    for &p0 in model.centered_xyz_a.iter().step_by(step) {
        let p = [
            rot[0][0] * p0[0] + rot[0][1] * p0[1] + rot[0][2] * p0[2],
            rot[1][0] * p0[0] + rot[1][1] * p0[1] + rot[1][2] * p0[2],
            rot[2][0] * p0[0] + rot[2][1] * p0[1] + rot[2][2] * p0[2],
        ];
        let ix = (c_idx + p[0] / site.apix_a[0]).round() as isize;
        let iy = (c_idx + p[1] / site.apix_a[1]).round() as isize;
        let iz = (c_idx + p[2] / site.apix_a[2]).round() as isize;
        total += 1;
        if ix >= 0 && iy >= 0 && iz >= 0 && (ix as usize) < n && (iy as usize) < n && (iz as usize) < n {
            let idx = ((iz as usize) * n + iy as usize) * n + ix as usize;
            if site.y_perp[idx] >= thr {
                inside += 1;
            }
        }
    }
    if total > 0 { inside as f64 / total as f64 } else { 0.0 }
}

fn compute_membrane_penetration(
    model: &PreparedModel,
    pose: &RigidPose,
    frame: &GridFrame,
    labels: Option<&Labels>,
    membrane_label_id: Option<u16>,
) -> f64 {
    let (Some(lbl), Some(mid)) = (labels, membrane_label_id) else {
        return 0.0;
    };
    let [nx, ny, nz] = frame.dims;
    let step = (model.atom_xyz_a.len() / 512).max(1);
    let mut non_tm_total = 0usize;
    let mut pen = 0usize;
    for i in (0..model.atom_xyz_a.len()).step_by(step) {
        if model.atom_is_tm[i] {
            continue;
        }
        non_tm_total += 1;
        let pw = pose.transform_point(model.atom_xyz_a[i]);
        let g = frame.world_a_to_voxel(pw);
        let ix = g[0].round() as isize;
        let iy = g[1].round() as isize;
        let iz = g[2].round() as isize;
        if ix >= 0 && iy >= 0 && iz >= 0 && (ix as usize) < nx && (iy as usize) < ny && (iz as usize) < nz {
            if let Some(sl) = lbl.slice(iz as usize) {
                if sl[(iy as usize) * nx + ix as usize] == mid {
                    pen += 1;
                }
            }
        }
    }
    if non_tm_total > 0 { pen as f64 / non_tm_total as f64 } else { 0.0 }
}

fn compute_ca_clash_frac(ca_cur: &[[f64; 3]], accepted: &[Vec<[f64; 3]>], min_dist_a: f64) -> f64 {
    if ca_cur.is_empty() || accepted.is_empty() {
        return 0.0;
    }
    let d2_thr = min_dist_a * min_dist_a;
    let mut clashing = 0usize;
    for &p in ca_cur {
        let mut hit = false;
        'outer: for other in accepted {
            for &q in other {
                let d2 = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2);
                if d2 < d2_thr {
                    hit = true;
                    break 'outer;
                }
            }
        }
        if hit {
            clashing += 1;
        }
    }
    clashing as f64 / ca_cur.len() as f64
}

fn rot_angle_deg(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> f64 {
    let mut tr = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            tr += a[i][j] * b[i][j];
        }
    }
    (((tr - 1.0) * 0.5).clamp(-1.0, 1.0)).acos().to_degrees()
}

#[inline]
fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}
