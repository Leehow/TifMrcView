//! Diagnosis only (ignored tests, driven by environment variables): average
//! particles at poses read from a RELION `run_data.star`, with no alignment,
//! through tmv's own averaging code (tomogram route: cubes + wedge weights;
//! tilt route: `from_tilts`), to separate "tmv's alignment" from "tmv's
//! averaging". Nothing here runs in the normal program.
//!
//! DIAG_STAR   run_data.star          DIAG_TOMO    tomogram (.mrc) the tilt route reads
//! DIAG_SERIES the .tomo.json         DIAG_OUT     output folder
//! DIAG_RUN    comma list of variants `route:tr:org` (route tomo|tilt, tr 0|1 =
//!             transpose the Euler matrix, org 0|1|-1 = subtract that times
//!             rlnOrigin*Angst from the position), default "tomo:0:0"
//! DIAG_N      box (default 64)       DIAG_VOXEL   voxel Å (default 6.7404)
//! DIAG_LIMIT  use only the first k particles

use super::*;
use crate::spa::geom::{axis_angle, euler, grid, mul, transpose};
use crate::spa::Rng;
use crate::sta::cc::Engine;
use crate::sta::IDENTITY;
use crate::sta::refine::Set;

struct Row {
    cen: [f64; 3],
    org: [f64; 3],
    ang: [f64; 3],
    half: u8,
}

fn read_star(path: &str) -> Vec<Row> {
    let text = std::fs::read_to_string(path).unwrap();
    let body = text.split("data_particles").nth(1).unwrap();
    let mut cols: Vec<String> = vec![];
    let mut rows = vec![];
    for l in body.lines() {
        if l.starts_with("_rln") {
            cols.push(l.split_whitespace().next().unwrap().trim_start_matches('_').to_string());
        } else if !l.trim().is_empty() && !l.starts_with("loop_") && !l.starts_with('#') {
            let t: Vec<&str> = l.split_whitespace().collect();
            let f = |name: &str| -> f64 { t[cols.iter().position(|c| c == name).unwrap()].parse().unwrap() };
            rows.push(Row {
                cen: [f("rlnCenteredCoordinateXAngst"), f("rlnCenteredCoordinateYAngst"), f("rlnCenteredCoordinateZAngst")],
                org: [f("rlnOriginXAngst"), f("rlnOriginYAngst"), f("rlnOriginZAngst")],
                ang: [f("rlnAngleRot"), f("rlnAngleTilt"), f("rlnAnglePsi")],
                half: (f("rlnRandomSubset") as u8).saturating_sub(1),
            });
        }
    }
    rows
}

/// Position of the particle in voxels of the b2 tomogram (index = voxel centre):
/// the centred coordinates of the star are tmv's own positions minus the tomogram's
/// centre (dims/2 in X and Y, 130 voxels in Z), measured against the ground truth.
fn position(r: &Row, org: f64, voxel: f64, dims: [usize; 3]) -> [f64; 3] {
    let c = [dims[0] as f64 / 2.0, dims[1] as f64 / 2.0, 130.0];
    std::array::from_fn(|k| (r.cen[k] - org * r.org[k]) / voxel + c[k])
}

fn env(k: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| panic!("set {k}"))
}

fn say_fsc(tag: &str, fsc: &[f64], n: usize, voxel: f64) {
    let s = resolution(fsc);
    let line: Vec<String> = fsc.iter().map(|f| format!("{f:.3}")).collect();
    eprintln!("DIAG {tag}: limit {:.1} A (shell {:.2}, dip {}), curve {}", if s.limit > 0.0 { n as f64 * voxel / s.limit } else { 0.0 }, s.limit, s.dip, line.join(" "));
}

#[test]
#[ignore]
fn average_at_relion_poses() {
    let rows = read_star(&env("DIAG_STAR"));
    let out = env("DIAG_OUT");
    std::fs::create_dir_all(&out).unwrap();
    let n: usize = std::env::var("DIAG_N").ok().and_then(|s| s.parse().ok()).unwrap_or(64);
    let voxel: f64 = std::env::var("DIAG_VOXEL").ok().and_then(|s| s.parse().ok()).unwrap_or(6.7404);
    let limit: usize = std::env::var("DIAG_LIMIT").ok().and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);
    let tomo = env("DIAG_TOMO");
    let series = env("DIAG_SERIES");
    let rows: Vec<&Row> = rows.iter().take(limit).collect();
    eprintln!("DIAG {} particles", rows.len());
    let info = pipeline::open(&tomo).unwrap();
    let dims = [info.info().width, info.info().height, info.info().size_z];
    let sources = vec![Source { path: tomo.clone(), tilts: [-50.0, 50.0], look: None, series: Some(series) }];
    let radius = (0.5 * 260.0 / voxel + 2.0).min(n as f64 / 2.0 - 3.0) + 2.0;
    let mut cached: Option<(Vec<f32>, [usize; 3])> = None;
    for variant in std::env::var("DIAG_RUN").unwrap_or_else(|_| "tomo:0:0".into()).split(',') {
        let v: Vec<&str> = variant.split(':').collect();
        let (route, tr, org) = (v[0], v[1] == "1", v[2].parse::<f64>().unwrap());
        let tag = format!("{route}_tr{}_o{}", tr as u8, org);
        let rot = |r: &Row| -> Mat {
            let m = euler(r.ang[0], r.ang[1], r.ang[2]);
            if tr {
                transpose(&m)
            } else {
                m
            }
        };
        let (map, halves, fsc): (Vec<f32>, [Vec<f32>; 2], Vec<f64>) = if route == "tilt" {
            let cuts: Vec<Cut> = rows
                .iter()
                .map(|r| Cut { source: 0, at: position(r, org, voxel, dims), bin: 1, score: 0.0, strength: 0.0, darkest: 0.0, half: r.half, cube: vec![] })
                .collect();
            let poses: Vec<Pose> = rows.iter().map(|r| Pose { r: rot(r), t: [0.0; 3], score: 0.0 }).collect();
            let got = from_tilts(&sources, &cuts, &poses, n, voxel, 260.0, &[], None, false, &|_, _, _| {}).unwrap();
            (got.map, got.halves, got.fsc)
        } else {
            if cached.is_none() {
                let (vol, d, _, bin) = binned(&tomo, voxel).unwrap();
                assert_eq!(bin, 1);
                cached = Some((vol, d));
            }
            let (vol, d) = cached.as_ref().unwrap();
            let wedge = cc::wedge(n, -50.0, 50.0);
            let mut sums = [crate::sta::average::Sum::new(n), crate::sta::average::Sum::new(n)];
            for r in &rows {
                let at = position(r, org, voxel, dims);
                let c = at.map(|x| x.round().max(0.0) as usize);
                let Some(cube) = cube_around(vol, *d, c, n, 2) else { continue };
                let t: [f64; 3] = std::array::from_fn(|k| at[k] - c[k] as f64);
                sums[r.half as usize].add(&cube, &wedge, &Pose { r: rot(r), t, score: 0.0 });
            }
            let halves = [sums[0].finish(), sums[1].finish()];
            let fsc = crate::spa::post::fsc(&halves[0], &halves[1], n, radius);
            let mut all = crate::sta::average::Sum::new(n);
            all.merge(&sums[0]);
            all.merge(&sums[1]);
            (all.finish(), halves, fsc)
        };
        say_fsc(&tag, &fsc, n, voxel);
        let shape = [n, n, n];
        let file = |s: &str| Path::new(&out).join(format!("{tag}_{s}.mrc")).to_string_lossy().into_owned();
        output::write_mrc(&file("avg"), &map, shape, voxel, false).unwrap();
        output::write_mrc(&file("h1"), &halves[0], shape, voxel, false).unwrap();
        output::write_mrc(&file("h2"), &halves[1], shape, voxel, false).unwrap();
    }
}

fn hist(tag: &str, deg: &[f64]) {
    let mut v = deg.to_vec();
    v.sort_by(f64::total_cmp);
    let q = |p: f64| v[((v.len() - 1) as f64 * p) as usize];
    let f = |t: f64| v.iter().filter(|x| **x < t).count() as f64 / v.len() as f64;
    eprintln!("DIAG {tag}: angle to RELION median {:.1} q25 {:.1} q75 {:.1}; share <10° {:.2} <20° {:.2} <30° {:.2} <45° {:.2} (random: 0.00 0.00 0.01 0.03)", q(0.5), q(0.25), q(0.75), f(10.0), f(20.0), f(30.0), f(45.0));
}

/// Cubes of side `n` around the RELION positions in the tomogram binned to about `voxel_a`,
/// each with its pose (RELION's angles, the fraction of a voxel as the shift).
fn cubes_at_relion(rows: &[&Row], tomo: &str, want_voxel: f64, n: usize) -> (Vec<Vec<f32>>, Vec<Pose>, Vec<u8>, f64) {
    let info = pipeline::open(tomo).unwrap();
    let dims0 = [info.info().width, info.info().height, info.info().size_z];
    let (vol, dims, voxel, bin) = binned(tomo, want_voxel).unwrap();
    let (mut particles, mut poses, mut halves) = (vec![], vec![], vec![]);
    for r in rows {
        let p = position(r, 1.0, 6.7404, dims0);
        // Index of a binned voxel's centre, as the program does it (`binned`: voxel q averages q·bin ..).
        let q: [f64; 3] = std::array::from_fn(|k| (p[k] - (bin as f64 - 1.0) / 2.0) / bin as f64);
        let c = q.map(|x| x.round().max(0.0) as usize);
        let Some(cube) = cube_around(&vol, dims, c, n, 2) else { continue };
        particles.push(cube);
        poses.push(Pose { r: euler(r.ang[0], r.ang[1], r.ang[2]), t: std::array::from_fn(|k| q[k] - c[k] as f64), score: 0.0 });
        halves.push(r.half);
    }
    (particles, poses, halves, voxel)
}

/// Does the fine local aligner keep RELION's poses, and does it find them again from poses
/// that are off by DIAG_PERTURB degrees (list)?
#[test]
#[ignore]
fn fine_align_from_relion_poses() {
    let rows = read_star(&env("DIAG_STAR"));
    let rows: Vec<&Row> = rows.iter().collect();
    let tomo = env("DIAG_TOMO");
    let n = 64;
    let (particles, truth, halves, voxel) = cubes_at_relion(&rows, &tomo, 6.7, n);
    let wedges = vec![cc::wedge(n, -50.0, 50.0)];
    let wedge_of = vec![0usize; particles.len()];
    let radius = (0.5 * 260.0 / voxel + 2.0).min(n as f64 / 2.0 - 3.0);
    let set = Set { n, particles: &particles, wedges: &wedges, wedge_of: &wedge_of, radius };
    eprintln!("DIAG {} particles, voxel {voxel:.3}, radius {radius:.1}", particles.len());
    let mut rng = Rng(7);
    for deg in std::env::var("DIAG_PERTURB").unwrap_or_else(|_| "0".into()).split(',').map(|s| s.parse::<f64>().unwrap()) {
        let start: Vec<Pose> = truth
            .iter()
            .map(|p| {
                if deg == 0.0 {
                    return *p;
                }
                let axis = [rng.gauss(), rng.gauss(), rng.gauss()];
                Pose { r: mul(&axis_angle(axis, deg), &p.r), ..*p }
            })
            .collect();
        let h0 = set.average(&truth, |i| halves[i] == 0).finish();
        let h1 = set.average(&truth, |i| halves[i] == 1).finish();
        let before: Vec<f64> = start.iter().zip(&truth).map(|(a, b)| crate::spa::geom::distance(&a.r, &b.r)).collect();
        hist(&format!("start (perturbed {deg}°)"), &before);
        let out = crate::sta::refine::align_halves_on(None, &set, [&h0, &h1], &start, &halves, &[IDENTITY], &|_, _, _| {}, &|_| {}).unwrap();
        let after: Vec<f64> = out.poses.iter().zip(&truth).map(|(a, b)| crate::spa::geom::distance(&a.r, &b.r)).collect();
        hist(&format!("after align_halves_on from {deg}°"), &after);
        let moved: Vec<f64> = out.poses.iter().zip(&start).map(|(a, b)| crate::spa::geom::distance(&a.r, &b.r)).collect();
        hist("  moved by the aligner", &moved);
        say_fsc(&format!("fine align from {deg}°"), &out.fsc, n, voxel);
    }
}

/// The coarse stage on its own: every particle (box 32, 20 Å voxel) searched over all
/// orientations (30° grid, as `settled_on`) against tmv's own average at RELION's poses,
/// at low-pass limits (Fourier shells) in DIAG_LP; how often is RELION's orientation found?
#[test]
#[ignore]
fn coarse_global_search_against_truth() {
    let rows = read_star(&env("DIAG_STAR"));
    let rows: Vec<&Row> = rows.iter().collect();
    let tomo = env("DIAG_TOMO");
    let n = BOX;
    let (particles, truth, _halves, voxel) = cubes_at_relion(&rows, &tomo, 20.0, n);
    let wedges = vec![cc::wedge(n, -50.0, 50.0)];
    let wedge_of = vec![0usize; particles.len()];
    let radius = (0.5 * 260.0 / voxel + 2.0).min(n as f64 / 2.0 - 3.0);
    let set = Set { n, particles: &particles, wedges: &wedges, wedge_of: &wedge_of, radius };
    let model = set.average(&truth, |_| true).finish();
    let shift = (radius / 2.0).ceil().clamp(2.0, n as f64 / 4.0) as usize;
    eprintln!("DIAG {} particles, voxel {voxel:.3}, radius {radius:.1}, shell k = {:.0} Å / k", particles.len(), n as f64 * voxel);
    let rotations = grid(30.0);
    for lp in std::env::var("DIAG_LP").unwrap_or_else(|_| "5.7,9.5,13".into()).split(',').map(|s| s.parse::<f64>().unwrap()) {
        let engine = Engine::new(n, lp, 1.0, (radius + 2.0).min(n as f64 / 2.0 - 3.0));
        let prepared: Vec<_> = particles.iter().zip(&wedge_of).map(|(p, w)| engine.prepare(p, &wedges[*w])).collect();
        let found = engine.global(&prepared, &model, &rotations, shift, &|_, _| {}).unwrap();
        let err: Vec<f64> = found.iter().zip(&truth).map(|(a, b)| crate::spa::geom::distance(&a.r, &b.r)).collect();
        hist(&format!("coarse global at low-pass {lp} shells ({:.0} Å)", n as f64 * voxel / lp), &err);
        let mean_score = found.iter().map(|p| p.score as f64).sum::<f64>() / found.len() as f64;
        let truth_score: f64 = {
            let reference = engine.reference(&model);
            particles.iter().zip(&truth).map(|(p, t)| {
                let x = engine.prepare(p, &wedges[0]);
                engine.score(&x, &engine.turn(&reference, &t.r), shift).0 as f64
            }).sum::<f64>() / particles.len() as f64
        };
        eprintln!("DIAG   mean best score {mean_score:.3}, mean score at RELION's orientation {truth_score:.3}");
    }
}

/// How sharply the correlation score of the engine peaks at RELION's orientation: the mean
/// score at that orientation turned by 0, 3, 6, 12, 24, 48° about a random axis, and at its
/// transpose and a random orientation, for several low-pass limits (shells) of the fine box.
#[test]
#[ignore]
fn score_landscape_at_relion_poses() {
    let rows = read_star(&env("DIAG_STAR"));
    let rows: Vec<&Row> = rows.iter().collect();
    let tomo = env("DIAG_TOMO");
    let n = 64;
    let (particles, truth, halves, voxel) = cubes_at_relion(&rows, &tomo, 6.7, n);
    let wedges = vec![cc::wedge(n, -50.0, 50.0)];
    let wedge_of = vec![0usize; particles.len()];
    let radius = (0.5 * 260.0 / voxel + 2.0).min(n as f64 / 2.0 - 3.0);
    let set = Set { n, particles: &particles, wedges: &wedges, wedge_of: &wedge_of, radius };
    let shift = (radius / 2.0).ceil().clamp(2.0, n as f64 / 4.0) as usize;
    // Each particle against its own half's average, as the aligner does.
    let h = [set.average(&truth, |i| halves[i] == 0).finish(), set.average(&truth, |i| halves[i] == 1).finish()];
    let mut rng = Rng(11);
    for lp in std::env::var("DIAG_LP").unwrap_or_else(|_| "4.5,6.5,9.3,12".into()).split(',').map(|s| s.parse::<f64>().unwrap()) {
        let engine = Engine::new(n, lp, 1.0, (radius + 2.0).min(n as f64 / 2.0 - 3.0));
        let against = [engine.reference(&h[0]), engine.reference(&h[1])];
        let prepared: Vec<_> = particles.iter().map(|p| engine.prepare(p, &wedges[0])).collect();
        let mut line = format!("DIAG low-pass {lp} shells ({:.0} Å):", n as f64 * voxel / lp);
        for deg in [0.0, 3.0, 6.0, 12.0, 24.0, 48.0] {
            let mut sum = 0.0;
            for (i, t) in truth.iter().enumerate() {
                let axis = [rng.gauss(), rng.gauss(), rng.gauss()];
                let r = if deg == 0.0 { t.r } else { mul(&axis_angle(axis, deg), &t.r) };
                sum += engine.score(&prepared[i], &engine.turn(&against[(halves[i] & 1) as usize], &r), shift).0 as f64;
            }
            line += &format!("  {deg}°: {:.4}", sum / truth.len() as f64);
        }
        let mut tsum = 0.0;
        let mut rsum = 0.0;
        for (i, t) in truth.iter().enumerate() {
            let a = &against[(halves[i] & 1) as usize];
            tsum += engine.score(&prepared[i], &engine.turn(a, &transpose(&t.r)), shift).0 as f64;
            let axis = [rng.gauss(), rng.gauss(), rng.gauss()];
            rsum += engine.score(&prepared[i], &engine.turn(a, &axis_angle(axis, 360.0 * rng.unit())), shift).0 as f64;
        }
        line += &format!("  | transposed R: {:.4}  random R: {:.4}", tsum / truth.len() as f64, rsum / truth.len() as f64);
        eprintln!("{line}");
    }
}
