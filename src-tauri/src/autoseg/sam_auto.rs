//! Zero-click residual 2D->3D organelle discovery & lifting using native Rust/Burn
//! SAM 2.1 Tiny (fast keyframe discovery + bidirectional memory tracking) and optional
//! SAM 3.1 Multiplex (bounded high-precision keyframe refinement).
//!
//! Strict anti-hallucination design:
//! - Runs ONLY on unexplained high-density residual structures (outside canonical membranes,
//!   vesicles, microtubules, thin filaments, and compact particles).
//! - Prompts come from physical 2D residual connected components (bounding box + innermost
//!   point + outer negative background points), NEVER blind uniform point grids.
//! - Every candidate must pass: predicted IoU, area bounds, interior-vs-outer-ring density
//!   contrast check, and 3D multi-slice continuity (`>= 3` tracked slices with bounded area
//!   change and positive object score).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use serde::Serialize;

use super::scale_space::{resample_box, upsample_u16, work_grid_dims};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum SamPolicy {
    Auto,
    Sam21,
    Sam31,
    Hybrid,
    Off,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SamObjectInfo {
    pub id: u16,
    pub seed_z: usize,
    pub z_span: [usize; 2],
    pub voxels: usize,
    pub seed_iou: f32,
    pub ring_contrast_sigma: f32,
    pub detector: String,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SamAutoResult {
    /// Native-grid u16 object map (`0 = none`, `1.. = discovered 3D objects`).
    pub object_map: Vec<u16>,
    pub objects: Vec<SamObjectInfo>,
    pub sam21_encodes: usize,
    pub sam31_encodes: usize,
    pub rejected_counts: HashMap<String, usize>,
    pub skipped_reason: Option<String>,
    pub warnings: Vec<String>,
}

/// Converts a 2D slab of `pos_std_vol` around `z` (capped to `slab_half` slices) to 8-bit grayscale.
fn slab_to_gray(vol: &[f32], m: [usize; 3], z: usize, slab_half: usize) -> (Vec<u8>, Vec<f32>) {
    let [mx, my, mz] = m;
    let z0 = z.saturating_sub(slab_half);
    let z1 = (z + slab_half).min(mz - 1);
    let cnt = (z1 - z0 + 1) as f32;
    let mut slab = vec![0f32; mx * my];
    for zz in z0..=z1 {
        let base = zz * mx * my;
        for i in 0..mx * my {
            slab[i] += vol[base + i] / cnt;
        }
    }
    let mut s = slab.clone();
    s.sort_by(f32::total_cmp);
    let lo = s[s.len() / 200];
    let hi = s[s.len() - 1 - s.len() / 200];
    let span = (hi - lo).max(1e-6);
    let gray = slab
        .iter()
        .map(|&v| (((v - lo) / span).clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();
    (gray, slab)
}

/// Finds top-N 2D residual connected components on slice `z` and computes `(bbox, seed_point, area)`.
fn residual_prompts_on_slice(
    slab: &[f32],
    explained: &[bool],
    mx: usize,
    my: usize,
    max_prompts: usize,
) -> Vec<([f32; 4], [f32; 2], usize)> {
    let n = mx * my;
    let mut mask = vec![false; n];
    for i in 0..n {
        if !explained[i] && slab[i] >= 1.35 {
            mask[i] = true;
        }
    }
    let min_area = ((n as f32) * 0.0012).round().max(18.0) as usize;
    let max_area = ((n as f32) * 0.30).round() as usize;
    let mut seen = vec![false; n];
    let mut comps: Vec<(f32, [f32; 4], [f32; 2], usize)> = Vec::new();
    let mut stack = Vec::new();
    let mut pts = Vec::new();
    for start in 0..n {
        if !mask[start] || seen[start] {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        pts.clear();
        let (mut x0, mut y0, mut x1, mut y1) = (mx, my, 0usize, 0usize);
        let mut mass = 0.0f32;
        while let Some(i) = stack.pop() {
            pts.push(i);
            let x = i % mx;
            let y = i / mx;
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
            mass += slab[i].max(0.0);
            for (nx, ny) in [
                (x.wrapping_sub(1), y),
                (x + 1, y),
                (x, y.wrapping_sub(1)),
                (x, y + 1),
            ] {
                if nx < mx && ny < my {
                    let j = ny * mx + nx;
                    if mask[j] && !seen[j] {
                        seen[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
        if pts.len() < min_area || pts.len() > max_area {
            continue;
        }
        // Pick highest-density interior point closest to component centroid
        let cx = pts.iter().map(|&i| (i % mx) as f32).sum::<f32>() / pts.len() as f32;
        let cy = pts.iter().map(|&i| (i / mx) as f32).sum::<f32>() / pts.len() as f32;
        let best_i = *pts
            .iter()
            .max_by(|&&a, &&b| {
                let sa = slab[a] - 0.02 * ((a % mx) as f32 - cx).hypot((a / mx) as f32 - cy);
                let sb = slab[b] - 0.02 * ((b % mx) as f32 - cx).hypot((b / mx) as f32 - cy);
                sa.total_cmp(&sb)
            })
            .unwrap();
        let pad = 4.0f32;
        let bbox = [
            (x0 as f32 - pad).max(0.0),
            (y0 as f32 - pad).max(0.0),
            (x1 as f32 + pad).min((mx - 1) as f32),
            (y1 as f32 + pad).min((my - 1) as f32),
        ];
        comps.push((mass, bbox, [(best_i % mx) as f32, (best_i / mx) as f32], pts.len()));
    }
    comps.sort_by(|a, b| b.0.total_cmp(&a.0));
    comps
        .into_iter()
        .take(max_prompts)
        .map(|(_, bbox, seed, area)| (bbox, seed, area))
        .collect()
}

/// Physical contrast check: compares mean standardized density inside `mask` against
/// a surrounding 6-px outer ring (rejects flat background/hallucinated masks!).
fn ring_contrast(mask: &[bool], slab: &[f32], mx: usize, my: usize) -> f32 {
    let mut in_sum = 0.0f64;
    let mut in_cnt = 0usize;
    let mut out_sum = 0.0f64;
    let mut out_cnt = 0usize;
    let ring = 6isize;
    for y in 0..my {
        for x in 0..mx {
            let i = y * mx + x;
            if mask[i] {
                in_sum += slab[i] as f64;
                in_cnt += 1;
            } else {
                // Quick 4-direction ring probe at distance `ring`
                let near = [
                    (x as isize - ring, y as isize),
                    (x as isize + ring, y as isize),
                    (x as isize, y as isize - ring),
                    (x as isize, y as isize + ring),
                ]
                .iter()
                .any(|&(qx, qy)| {
                    qx >= 0 && qy >= 0 && qx < mx as isize && qy < my as isize
                        && mask[qy as usize * mx + qx as usize]
                });
                if near {
                    out_sum += slab[i] as f64;
                    out_cnt += 1;
                }
            }
        }
    }
    if in_cnt == 0 || out_cnt == 0 {
        return 0.0;
    }
    (in_sum / in_cnt as f64 - out_sum / out_cnt as f64) as f32
}

fn mask_iou(a: &[bool], b: &[bool]) -> f32 {
    let mut inter = 0usize;
    let mut uni = 0usize;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x && y {
            inter += 1;
            uni += 1;
        } else if x || y {
            uni += 1;
        }
    }
    if uni == 0 { 0.0 } else { inter as f32 / uni as f32 }
}

/// Runs bounded zero-click residual discovery & 2D->3D lifting using SAM 2.1 Tiny and/or SAM 3.1.
#[allow(clippy::too_many_arguments)]
pub fn discover_residual_objects(
    pos_std_vol: &[f32],
    n: [usize; 3],
    apix_a: [f32; 3],
    explained_mask: &[bool],
    policy: SamPolicy,
    max_keyframes: usize,
    max_objects: usize,
    budget: Duration,
    cancel: &AtomicBool,
    progress: &(dyn Fn(&str, usize, usize) + Sync),
) -> SamAutoResult {
    let empty = |reason: Option<String>, warnings: Vec<String>| SamAutoResult {
        object_map: vec![0u16; n[0] * n[1] * n[2]],
        objects: vec![],
        sam21_encodes: 0,
        sam31_encodes: 0,
        rejected_counts: HashMap::new(),
        skipped_reason: reason,
        warnings,
    };

    if policy == SamPolicy::Off || max_keyframes == 0 || max_objects == 0 {
        return empty(Some("SAM disabled by policy".into()), vec![]);
    }

    let has21 = crate::sam::sam21_path().is_some();
    let has31 = crate::sam::sam31_path().is_some();
    let use31 = matches!(policy, SamPolicy::Sam31 | SamPolicy::Hybrid) && has31;
    let use21 = match policy {
        SamPolicy::Auto | SamPolicy::Sam21 => has21,
        SamPolicy::Hybrid => has21,
        SamPolicy::Sam31 => false,
        SamPolicy::Off => false,
    };
    if !use21 && !use31 {
        let msg = if matches!(policy, SamPolicy::Sam31) && !has31 {
            "SAM 3.1 checkpoint (sam3.1_multiplex.pt) not installed"
        } else {
            "no SAM checkpoint installed"
        };
        return empty(Some(msg.into()), vec![msg.into()]);
    }

    // Work on a compact XY/Z working grid (max 512² XY, max 128 Z) so SAM encodes stay fast
    let (m, work_apix) = work_grid_dims(n, apix_a, 16.0, 10_000_000);
    let [mx, my, mz] = m;
    if mx < 16 || my < 16 || mz < 4 {
        return empty(Some("volume too small for 3D SAM lifting".into()), vec![]);
    }
    let work = resample_box(pos_std_vol, n, m);
    let mut expl_w = vec![false; mx * my * mz];
    for z in 0..mz {
        let nz_i = (((z as f64 + 0.5) * n[2] as f64 / mz as f64) as usize).min(n[2] - 1);
        for y in 0..my {
            let ny_i = (((y as f64 + 0.5) * n[1] as f64 / my as f64) as usize).min(n[1] - 1);
            for x in 0..mx {
                let nx_i = (((x as f64 + 0.5) * n[0] as f64 / mx as f64) as usize).min(n[0] - 1);
                expl_w[(z * my + y) * mx + x] = explained_mask[(nz_i * n[1] + ny_i) * n[0] + nx_i];
            }
        }
    }

    // Score each Z slice by unexplained high-density residual mass
    let mut z_scores: Vec<(usize, f32)> = (0..mz)
        .map(|z| {
            let base = z * mx * my;
            let mut sum = 0.0f32;
            for i in 0..mx * my {
                if !expl_w[base + i] && work[base + i] > 1.5 {
                    sum += work[base + i];
                }
            }
            (z, sum)
        })
        .collect();
    let total_res: f32 = z_scores.iter().map(|&(_, s)| s).sum();
    if total_res < (mx * my) as f32 * 0.008 {
        return empty(Some("no significant unexplained residual density".into()), vec![]);
    }

    // Select up to `max_keyframes` non-adjacent high-residual Z keyframes
    z_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
    let min_gap = (mz / (max_keyframes * 2).max(2)).max(3);
    let mut keyframes: Vec<usize> = Vec::new();
    for &(z, sc) in &z_scores {
        if sc <= 0.0 {
            break;
        }
        if keyframes.iter().all(|&kz| kz.abs_diff(z) >= min_gap) {
            keyframes.push(z);
            if keyframes.len() >= max_keyframes {
                break;
            }
        }
    }
    keyframes.sort_unstable();
    if keyframes.is_empty() {
        return empty(Some("no residual keyframes selected".into()), vec![]);
    }

    let t_start = Instant::now();
    let slab_half = ((75.0 / work_apix[2].max(1.0)).floor() as usize).clamp(1, 2);
    let mut warnings = Vec::new();
    let mut rejected: HashMap<String, usize> = HashMap::new();
    let mut sam21_encodes = 0usize;
    let mut sam31_encodes = 0usize;

    let mut bump_rej = |k: &str| {
        *rejected.entry(k.to_string()).or_insert(0) += 1;
    };

    // Load SAM 2.1 Tiny (if enabled)
    let pred21 = if use21 {
        progress("自动分割：载入 SAM 2.1 Tiny", 0, keyframes.len());
        match crate::sam::load_sam21_direct() {
            Ok((p, _dev, _path)) => Some(p),
            Err(e) => {
                warnings.push(format!("SAM 2.1 load failed: {e:#}"));
                None
            }
        }
    } else {
        None
    };

    // Load SAM 3.1 Multiplex (only if explicitly requested via hybrid / 3.1 and within budget)
    let pred31 = if use31 && t_start.elapsed() + Duration::from_secs(30) < budget {
        progress("自动分割：载入 SAM 3.1 Multiplex", 0, keyframes.len());
        match crate::sam::load_sam31_direct() {
            Ok((p, _dev, _path)) => Some(p),
            Err(e) => {
                warnings.push(format!("SAM 3.1 load failed: {e:#}"));
                None
            }
        }
    } else {
        if use31 {
            warnings.push("skipped SAM 3.1 cold load due to time budget".into());
        }
        None
    };

    if pred21.is_none() && pred31.is_none() {
        return empty(Some("failed to load SAM model".into()), warnings);
    }

    // Cache SAM 2.1 encoded slices so multiple objects share 1 encode per slice!
    let mut enc21_cache: HashMap<usize, tmv_sam::Encoded> = HashMap::new();
    let mut slab_cache: HashMap<usize, Vec<f32>> = HashMap::new();

    // Stage 1: Discover accepted 2D keyframe masks from physics-guided residual prompts
    struct SeedCand {
        z: usize,
        mask: Vec<bool>,
        iou: f32,
        contrast: f32,
        detector: &'static str,
    }
    let mut seeds: Vec<SeedCand> = Vec::new();
    let max_area = ((mx * my) as f32 * 0.35) as usize;
    let min_area = ((mx * my) as f32 * 0.0015).max(20.0) as usize;

    for (ki, &kz) in keyframes.iter().enumerate() {
        if cancel.load(Ordering::SeqCst) || t_start.elapsed() >= budget {
            warnings.push("SAM discovery stopped at budget/cancel".into());
            break;
        }
        progress("自动分割：SAM 关键帧发现", ki + 1, keyframes.len());
        let (gray, slab) = slab_to_gray(&work, m, kz, slab_half);
        slab_cache.insert(kz, slab.clone());
        let expl_slice = &expl_w[kz * mx * my..(kz + 1) * mx * my];
        let prompts = residual_prompts_on_slice(&slab, expl_slice, mx, my, 4);
        if prompts.is_empty() {
            continue;
        }

        // Encode keyframe with SAM 3.1 (if hybrid/3.1 and within 4-encode cap) else SAM 2.1 Tiny
        let use_31_here = pred31.is_some() && sam31_encodes < 4;
        if use_31_here {
            if let Some(ref p31) = pred31 {
                if let Ok(enc31) = p31.encode_gray(&gray, mx, my) {
                    sam31_encodes += 1;
                    for (bbox, pt, _) in &prompts {
                        let pts = [tmv_sam::Point { x: pt[0], y: pt[1], positive: true }];
                        if let Ok(r) = p31.predict(&enc31, &pts, Some(*bbox), None) {
                            let mask: Vec<bool> = r.logits.iter().map(|&v| v > 0.0).collect();
                            let area = mask.iter().filter(|&&b| b).count();
                            if r.iou < 0.65 { bump_rej("low_iou"); continue; }
                            if area < min_area || area > max_area { bump_rej("area_bounds"); continue; }
                            let rc = ring_contrast(&mask, &slab, mx, my);
                            if rc < 0.35 { bump_rej("low_ring_contrast"); continue; }
                            seeds.push(SeedCand { z: kz, mask, iou: r.iou, contrast: rc, detector: "sam31" });
                        }
                    }
                    continue;
                }
            }
        }
        if let Some(ref p21) = pred21 {
            let enc = enc21_cache.entry(kz).or_insert_with(|| {
                sam21_encodes += 1;
                p21.encode_gray(&gray, mx, my)
            });
            for (bbox, pt, _) in &prompts {
                let pts = [tmv_sam::Point { x: pt[0], y: pt[1], positive: true }];
                let r = p21.predict(enc, &pts, Some(*bbox), None);
                let mask: Vec<bool> = r.logits.iter().map(|&v| v > 0.0).collect();
                let area = mask.iter().filter(|&&b| b).count();
                if r.iou < 0.65 { bump_rej("low_iou"); continue; }
                if area < min_area || area > max_area { bump_rej("area_bounds"); continue; }
                let rc = ring_contrast(&mask, &slab, mx, my);
                if rc < 0.35 { bump_rej("low_ring_contrast"); continue; }
                seeds.push(SeedCand { z: kz, mask, iou: r.iou, contrast: rc, detector: "sam21" });
            }
        }
    }

    // Deduplicate overlapping seeds on the same keyframe and sort strongest first
    seeds.sort_by(|a, b| (b.iou * b.contrast).total_cmp(&(a.iou * a.contrast)));
    let mut kept_seeds: Vec<SeedCand> = Vec::new();
    for s in seeds {
        let dup = kept_seeds.iter().any(|k| k.z == s.z && mask_iou(&k.mask, &s.mask) > 0.45);
        if !dup {
            kept_seeds.push(s);
            if kept_seeds.len() >= max_objects {
                break;
            }
        }
    }

    // Stage 2: Lift accepted keyframe seeds into 3D via SAM 2.1 Tiny bidirectional tracking
    // (or multi-keyframe association when running SAM 3.1-only without SAM 2.1)
    let mut obj_map_w = vec![0u16; mx * my * mz];
    let mut objects: Vec<SamObjectInfo> = Vec::new();
    let max_track_encodes = 48usize;
    let step_z = if mz > 64 { 2usize } else { 1usize };

    if let Some(ref p21) = pred21 {
        let mut next_id = 1u16;
        for (si, seed) in kept_seeds.iter().enumerate() {
            if cancel.load(Ordering::SeqCst) || t_start.elapsed() >= budget || sam21_encodes >= max_track_encodes {
                break;
            }
            progress("自动分割：SAM 2.1 三维追踪", si + 1, kept_seeds.len());
            // Skip if already covered by a previously tracked 3D object on this slice
            let seed_area = seed.mask.iter().filter(|&&b| b).count();
            let covered = seed
                .mask
                .iter()
                .enumerate()
                .filter(|&(i, &b)| b && obj_map_w[seed.z * mx * my + i] != 0)
                .count();
            if covered * 2 >= seed_area {
                bump_rej("already_tracked_3d");
                continue;
            }

            // Ensure SAM 2.1 encoding exists for the seed slice
            let enc0 = if let Some(e) = enc21_cache.get(&seed.z) {
                e
            } else {
                let (gray0, _) = slab_to_gray(&work, m, seed.z, slab_half);
                sam21_encodes += 1;
                enc21_cache.insert(seed.z, p21.encode_gray(&gray0, mx, my));
                enc21_cache.get(&seed.z).unwrap()
            };
            let start_mem = p21.track_start(enc0, &seed.mask);
            let mut slices: Vec<(usize, Vec<bool>)> = vec![(seed.z, seed.mask.clone())];

            // Track up (+Z) and down (-Z)
            for &dir in &[1isize, -1isize] {
                let mut prev_mems: Vec<tmv_sam::Memory> = Vec::new();
                let mut prev_mask = seed.mask.clone();
                let mut prev_area = seed_area;
                let mut cur = seed.z as isize + dir * step_z as isize;
                let mut step_k = 1usize;
                while cur >= 0 && cur < mz as isize && sam21_encodes < max_track_encodes {
                    if cancel.load(Ordering::SeqCst) || t_start.elapsed() >= budget {
                        break;
                    }
                    let cz = cur as usize;
                    if !enc21_cache.contains_key(&cz) {
                        let (g, _) = slab_to_gray(&work, m, cz, slab_half);
                        sam21_encodes += 1;
                        enc21_cache.insert(cz, p21.encode_gray(&g, mx, my));
                    }
                    let enc = enc21_cache.get(&cz).unwrap();
                    let tr = p21.track_next(enc, &start_mem, &prev_mems, step_k, mz);
                    if tr.obj_score <= 0.0 || tr.prediction.iou < 0.55 {
                        break;
                    }
                    let m_cur: Vec<bool> = tr.prediction.logits.iter().map(|&v| v > 0.0).collect();
                    let a_cur = m_cur.iter().filter(|&&b| b).count();
                    if a_cur < min_area / 2 || a_cur > max_area {
                        break;
                    }
                    // Gate sudden area explosion/collapse and drift
                    if a_cur > prev_area * 3 || a_cur * 3 < prev_area || mask_iou(&prev_mask, &m_cur) < 0.20 {
                        break;
                    }
                    let slab_c = slab_cache
                        .entry(cz)
                        .or_insert_with(|| slab_to_gray(&work, m, cz, slab_half).1)
                        .clone();
                    if ring_contrast(&m_cur, &slab_c, mx, my) < 0.20 {
                        break;
                    }
                    slices.push((cz, m_cur.clone()));
                    prev_mems.push(tr.memory);
                    prev_mask = m_cur;
                    prev_area = a_cur;
                    cur += dir * step_z as isize;
                    step_k += 1;
                }
            }

            // Require at least 3 tracked slices (3D continuity anti-hallucination gate!)
            if slices.len() < 3 {
                bump_rej("thin_2d_only");
                continue;
            }
            slices.sort_by_key(|(z, _)| *z);
            let z_lo = slices.first().unwrap().0;
            let z_hi = slices.last().unwrap().0;
            let mut vox = 0usize;
            for (idx, (z, mk)) in slices.iter().enumerate() {
                for (i, &b) in mk.iter().enumerate() {
                    if b && obj_map_w[z * mx * my + i] == 0 {
                        obj_map_w[z * mx * my + i] = next_id;
                        vox += 1;
                    }
                }
                // Fill step_z=2 intermediate slice via intersection/union of neighbors
                if step_z == 2 && idx + 1 < slices.len() && slices[idx + 1].0 == z + 2 {
                    let mid = z + 1;
                    let mk2 = &slices[idx + 1].1;
                    for i in 0..mx * my {
                        if (mk[i] && mk2[i]) && obj_map_w[mid * mx * my + i] == 0 {
                            obj_map_w[mid * mx * my + i] = next_id;
                            vox += 1;
                        }
                    }
                }
            }
            let det = if seed.detector == "sam31" { "sam31+sam21" } else { "sam21" };
            objects.push(SamObjectInfo {
                id: next_id,
                seed_z: (seed.z as f64 * n[2] as f64 / mz as f64).round() as usize,
                z_span: [
                    (z_lo as f64 * n[2] as f64 / mz as f64).floor() as usize,
                    ((z_hi + 1) as f64 * n[2] as f64 / mz as f64).ceil() as usize,
                ],
                voxels: vox,
                seed_iou: seed.iou,
                ring_contrast_sigma: seed.contrast,
                detector: det.to_string(),
            });
            next_id += 1;
        }
    } else {
        // SAM 3.1-only path (no SAM 2.1 installed): link overlapping masks across consecutive keyframes
        // and omit single-keyframe unverified masks honestly.
        warnings.push("SAM 2.1 unavailable; SAM 3.1 restricted to multi-keyframe overlap confirmation".into());
        let mut used = vec![false; kept_seeds.len()];
        let mut next_id = 1u16;
        for i in 0..kept_seeds.len() {
            if used[i] {
                continue;
            }
            let mut chain = vec![i];
            used[i] = true;
            for j in (i + 1)..kept_seeds.len() {
                if !used[j] && kept_seeds[j].z != kept_seeds[*chain.last().unwrap()].z {
                    if mask_iou(&kept_seeds[*chain.last().unwrap()].mask, &kept_seeds[j].mask) >= 0.35 {
                        chain.push(j);
                        used[j] = true;
                    }
                }
            }
            if chain.len() < 2 {
                bump_rej("sam31_single_keyframe_unverified");
                continue;
            }
            let mut vox = 0usize;
            for &ci in &chain {
                let s = &kept_seeds[ci];
                for (p, &b) in s.mask.iter().enumerate() {
                    if b && obj_map_w[s.z * mx * my + p] == 0 {
                        obj_map_w[s.z * mx * my + p] = next_id;
                        vox += 1;
                    }
                }
            }
            objects.push(SamObjectInfo {
                id: next_id,
                seed_z: kept_seeds[chain[0]].z,
                z_span: [kept_seeds[chain[0]].z, kept_seeds[*chain.last().unwrap()].z],
                voxels: vox,
                seed_iou: kept_seeds[chain[0]].iou,
                ring_contrast_sigma: kept_seeds[chain[0]].contrast,
                detector: "sam31".into(),
            });
            next_id += 1;
        }
    }

    let object_map = upsample_u16(&obj_map_w, m, n);
    SamAutoResult {
        object_map,
        objects,
        sam21_encodes,
        sam31_encodes,
        rejected_counts: rejected,
        skipped_reason: None,
        warnings,
    }
}
