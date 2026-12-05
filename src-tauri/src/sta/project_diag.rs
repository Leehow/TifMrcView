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
//! DIAG_START  `tilt_align_from_picks`: a start map (absent: de novo)
//! DIAG_START_RES the start is trusted to this, Å (60); DIAG_START_RAW: set, the start map is taken as it is
//! DIAG_PROBE  `tilt_align_from_picks`: set, every round also scores RELION's poses
//! DIAG_CENTRED `tilt_align_from_picks`: set, start at RELION's centres
//! DIAG_DZ     Å added along Z to RELION's refined centres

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
                half: if std::env::var("DIAG_HALVES").is_ok_and(|v| v == "parity") { (rows.len() % 2) as u8 } else { (f("rlnRandomSubset") as u8).saturating_sub(1) },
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
    // DIAG_DZ: Å added along Z wherever RELION's shift is taken (see NOTES.md: its Z stands a
    // constant off where the tilt images have the particles in tmv's geometry).
    let dz: f64 = if org != 0.0 { std::env::var("DIAG_DZ").ok().and_then(|s| s.parse().ok()).unwrap_or(0.0) } else { 0.0 };
    std::array::from_fn(|k| (r.cen[k] - org * r.org[k] + if k == 2 { dz } else { 0.0 }) / voxel + c[k])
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
            let gate = ViewGate {
                max_tilt_deg: std::env::var("DIAG_MAX_TILT").ok().and_then(|s| s.parse().ok()),
                max_dose_e_a2: std::env::var("DIAG_MAX_DOSE").ok().and_then(|s| s.parse().ok()),
            };
            let got = from_tilts(&sources, &cuts, &poses, n, voxel, 260.0, &[], None, false, gate, &|_, _, _| {}).unwrap();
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

/// tmv's own alignment on the tilt images (`tilt_aligned`, what `run_places` runs), from the
/// picks alone: the star's coordinates without RELION's refined shifts, no angle of it. With
/// DIAG_START a start map (as `--start-map`), without it de novo from the picks' own average
/// as they lie. RELION's poses are only compared with, after every round: the angle between
/// the two orientations of each particle as they are, and up to one common turn of the
/// frame (a de novo model lies as it likes), and how far the centres are apart. Then the
/// average from the tilt images at the poses found, and its half-map FSC.
#[test]
#[ignore]
fn tilt_align_from_picks() {
    use crate::sta::tilt_align::Round;
    let started = std::time::Instant::now();
    let rows = read_star(&env("DIAG_STAR"));
    let out = env("DIAG_OUT");
    std::fs::create_dir_all(&out).unwrap();
    let limit: usize = std::env::var("DIAG_LIMIT").ok().and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);
    let rows: Vec<&Row> = rows.iter().take(limit).collect();
    let (tomo, series) = (env("DIAG_TOMO"), env("DIAG_SERIES"));
    let info = pipeline::open(&tomo).unwrap();
    let dims = [info.info().width, info.info().height, info.info().size_z];
    let voxel = 6.7404;
    let sources = vec![Source { path: tomo.clone(), tilts: [-50.0, 50.0], look: None, series: Some(series) }];
    // DIAG_CENTRED: start at RELION's centres (to tell the search of orientations from that of places).
    let centred = if std::env::var("DIAG_CENTRED").is_ok() { 1.0 } else { 0.0 };
    let mut cuts: Vec<Cut> = rows.iter().map(|r| Cut { source: 0, at: position(r, centred, voxel, dims), bin: 1, score: 0.0, strength: 0.0, darkest: 0.0, half: r.half, cube: vec![] }).collect();
    // RELION's answer, for comparing only.
    let mut truth: Vec<Mat> = rows.iter().map(|r| euler(r.ang[0], r.ang[1], r.ang[2])).collect();
    let mut truth_at: Vec<[f64; 3]> = rows.iter().map(|r| position(r, 1.0, voxel, dims)).collect();
    // DIAG_PLANT: a map (cubic, its own voxel) put into patches cut where there is no particle,
    // at orientations drawn uniformly, DIAG_PLANT_AMP times the map's own values; the picks
    // are off the planted centres as real picks are (deviation 10 Å in x and y, 35 Å in z).
    // "RELION" in what is printed is then the planted truth.
    let planted = std::env::var("DIAG_PLANT").ok().map(|path| {
        let map = crate::sta::own_map::read(&path).unwrap();
        let amp: f64 = std::env::var("DIAG_PLANT_AMP").ok().and_then(|s| s.parse().ok()).unwrap_or(1.0);
        let mut rng = crate::spa::Rng(std::env::var("DIAG_PLANT_SEED").ok().and_then(|s| s.parse().ok()).unwrap_or(7));
        let real = truth_at.clone();
        let (lo, hi): ([f64; 3], [f64; 3]) = (std::array::from_fn(|k| real.iter().map(|p| p[k]).fold(f64::MAX, f64::min)), std::array::from_fn(|k| real.iter().map(|p| p[k]).fold(f64::MIN, f64::max)));
        let far = |p: &[f64; 3], q: &[f64; 3], d: f64| (0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f64>() > d * d;
        let mut places: Vec<[f64; 3]> = vec![];
        let mut tries = 0;
        while places.len() < real.len() && tries < 2_000_000 {
            tries += 1;
            let p: [f64; 3] = std::array::from_fn(|k| lo[k] + (hi[k] - lo[k]) * rng.unit());
            // 300 Å from every real particle, 260 Å from the other planted ones.
            if real.iter().all(|q| far(&p, q, 300.0 / voxel)) && places.iter().all(|q| far(&p, q, 260.0 / voxel)) {
                places.push(p);
            }
        }
        assert_eq!(places.len(), real.len(), "no room for the planted particles");
        for (i, p) in places.iter().enumerate() {
            truth[i] = crate::spa::refine::random_rotation(&mut rng);
            truth_at[i] = *p;
            cuts[i].at = [p[0] + 10.0 / voxel * rng.gauss(), p[1] + 10.0 / voxel * rng.gauss(), p[2] + 35.0 / voxel * rng.gauss()];
            if centred == 1.0 {
                cuts[i].at = *p;
            }
        }
        eprintln!("DIAG planted {} particles of {path} × {amp} where there are none ({tries} draws)", places.len());
        (map, amp)
    });
    let start_res: f64 = std::env::var("DIAG_START_RES").ok().and_then(|s| s.parse().ok()).unwrap_or(60.0);
    let mut start_n = BOX;
    let (start, start_voxel, de_novo) = match std::env::var("DIAG_START") {
        // An oracle: a map taken as it is (cubic, its own voxel, contrast and centre), e.g. the
        // average at RELION's poses, to see what the search finds from the best possible start.
        Ok(path) if std::env::var("DIAG_START_RAW").is_ok() => {
            let map = crate::sta::own_map::read(&path).unwrap();
            start_n = map.n[0];
            (map.v, map.voxel_a.unwrap(), false)
        }
        Ok(path) => {
            let map = crate::sta::own_map::read(&path).unwrap();
            let fitted = crate::sta::own_map::cube_fit(&map.v, map.n, map.voxel_a.unwrap(), voxel, Some(3.0 * voxel)).unwrap();
            eprintln!("DIAG start map {path}, inverted {}", fitted.inverted);
            (fitted.cube, fitted.voxel_a, false)
        }
        Err(_) => {
            let (vol, d, coarse, bin) = binned(&tomo, 3.0 * voxel).unwrap();
            let wedge = cc::wedge(BOX, -50.0, 50.0);
            let mut sum = crate::sta::average::Sum::new(BOX);
            for c in &cuts {
                let q = c.at.map(|x| ((x - (bin as f64 - 1.0) / 2.0) / bin as f64).round().max(0.0) as usize);
                if let Some(cube) = cube(&vol, d, q) {
                    sum.add(&cube, &wedge, &Pose { r: IDENTITY, t: [0.0; 3], score: 0.0 });
                }
            }
            eprintln!("DIAG de novo: the start is the average of {} picks as they lie", sum.count);
            (sum.finish(), coarse, true)
        }
    };
    let compare = |tag: &str, r: &[Mat], at: &[[f64; 3]]| {
        let direct: Vec<f64> = r.iter().zip(&truth).map(|(a, b)| crate::spa::geom::distance(a, b)).collect();
        hist(&format!("{tag}: as they are"), &direct);
        // R_relion = R_tmv·G for one G when the two references differ by a turn: the G
        // (one of the particles' own) that most of the others agree with.
        let rel: Vec<Mat> = r.iter().zip(&truth).map(|(a, b)| mul(&transpose(a), b)).collect();
        let spread = |g: &Mat| -> Vec<f64> { rel.iter().map(|q| crate::spa::geom::distance(q, g)).collect() };
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let best = rel.iter().step_by((rel.len() / 80).max(1)).min_by(|a, b| median(spread(a)).total_cmp(&median(spread(b)))).unwrap();
        hist(&format!("{tag}: up to one common turn"), &spread(best));
        // The two references may have their centres apart by g (in the reference's frame):
        // then the centres differ by R·g. g as the mean, and what is left.
        let m = at.len() as f64;
        let g: [f64; 3] = std::array::from_fn(|k| at.iter().zip(&truth_at).zip(&truth).map(|((a, b), r)| (0..3).map(|j| r[j][k] * (a[j] - b[j])).sum::<f64>()).sum::<f64>() / m);
        let off: Vec<f64> = at.iter().zip(&truth_at).zip(&truth).map(|((a, b), r)| (0..3).map(|j| (a[j] - b[j] - (0..3).map(|k| r[j][k] * g[k]).sum::<f64>()).powi(2)).sum::<f64>().sqrt() * voxel).collect();
        let raw: Vec<f64> = at.iter().zip(&truth_at).map(|(a, b)| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt() * voxel).collect();
        let axis = |k: usize| -> (f64, f64) {
            let d: Vec<f64> = at.iter().zip(&truth_at).map(|(a, b)| (a[k] - b[k]) * voxel).collect();
            (d.iter().sum::<f64>() / m, median(d.iter().map(|v| v.abs()).collect()))
        };
        let (x, y, z) = (axis(0), axis(1), axis(2));
        eprintln!("DIAG {tag}: centres less RELION's, Å, per axis mean (median of the size): x {:.1} ({:.1}), y {:.1} ({:.1}), z {:.1} ({:.1})", x.0, x.1, y.0, y.1, z.0, z.1);
        eprintln!("DIAG {tag}: centres {:.1} Å from RELION's (median; {:.1} Å after taking off a common offset of the references of {:.1} Å; the picks: {:.1} Å)", median(raw), median(off), g.iter().map(|x| x * x).sum::<f64>().sqrt() * voxel, median(cuts.iter().zip(&truth_at).map(|(c, b)| (0..3).map(|k| (c.at[k] - b[k]).powi(2)).sum::<f64>().sqrt() * voxel).collect()));
    };
    let watch = |round: &Round| {
        let r: Vec<Mat> = round.particles.iter().map(|p| p.r).collect();
        let at: Vec<[f64; 3]> = round.particles.iter().map(|p| p.at).collect();
        let m = round.metrics;
        eprintln!(
            "DIAG guard {}: lambda_max={:.3} (X={:.3}, Y={:.3}, Z={:.3}) scatter={:.2} lopsided={:.2} low_res={:.1} gain={:.2} views={} warnings={}",
            m.round,
            m.lambda_max,
            m.orientation_lambda_max[0],
            m.orientation_lambda_max[1],
            m.orientation_lambda_max[2],
            m.scatter,
            m.lopsided_px,
            m.low_res_a,
            m.held_out_gain,
            m.views_used,
            if m.warnings.is_empty() { "none".to_string() } else { m.warnings.join(" | ") }
        );
        compare(&format!("{} [{:.0} s]", round.metrics.round, started.elapsed().as_secs_f64()), &r, &at);
    };
    let probe: Vec<crate::sta::tilt::Particle> = truth.iter().zip(&truth_at).map(|(r, at)| crate::sta::tilt::Particle { at: *at, r: *r, half: 0 }).collect();
    let mut settings = crate::sta::tilt_align::Settings { start_res_a: start_res, ..Default::default() };
    // DIAG_SEED: as `tmv sta --align-seed`; DIAG_ROUNDS: only so many rounds.
    if let Some(seed) = std::env::var("DIAG_SEED").ok().and_then(|s| s.parse().ok()) {
        settings.seed = seed;
    }
    // DIAG_MAX_TILT / DIAG_MAX_DOSE: forward through the product Settings gating params.
    if let Some(t) = std::env::var("DIAG_MAX_TILT").ok().and_then(|s| s.parse::<f64>().ok()) {
        settings.max_tilt_deg = Some(t);
    }
    if let Some(d) = std::env::var("DIAG_MAX_DOSE").ok().and_then(|s| s.parse::<f64>().ok()) {
        settings.max_dose_e_a2 = Some(d);
    }
    if let Some(r) = std::env::var("DIAG_LOW_RES").ok().and_then(|s| s.parse::<f64>().ok()) {
        settings.low_res_a = Some(r);
    }
    // DIAG_HELD: share of the views held out of the search (0 turns them off); default as `tmv sta`.
    if let Some(h) = std::env::var("DIAG_HELD").ok().and_then(|s| s.parse::<f64>().ok()) {
        settings.held_out = h;
    }
    if let Some(rounds) = std::env::var("DIAG_ROUNDS").ok().and_then(|s| s.parse::<usize>().ok()) {
        // At most this many rounds over all orientations, and none after them.
        settings.global_rounds = rounds.max(1);
        settings.local_steps.clear();
    }
    let ref_views = if std::env::var("DIAG_PLANT_RAW_AMP").is_ok_and(|v| v != "0" && !v.is_empty()) {
        None
    } else {
        let ds: crate::tomo::dataset::Dataset = serde_json::from_slice(&std::fs::read(&sources[0].series.as_ref().unwrap()).unwrap()).unwrap();
        ds.alignment.as_ref().map(|a| a.views.iter().filter(|v| !v.excluded).count())
    };
    let plant = planted.as_ref().map(|(map, amp)| crate::sta::tilt_align::Plant { map: &map.v, n: map.n[0], voxel_a: map.voxel_a.unwrap(), amp: *amp, poses: &probe, ref_views });
    let poses = tilt_aligned(&sources, &cuts, &start, start_n, start_voxel, de_novo, &settings, 260.0, &[IDENTITY], None, (std::env::var("DIAG_PROBE").is_ok() || plant.is_some()).then_some(&probe[..]), plant.as_ref(), Some(&watch), &|_, _, _| {}, &|_| {}).unwrap();
    eprintln!("DIAG aligned in {:.0} s", started.elapsed().as_secs_f64());
    if plant.is_some() {
        // The planted particles are not in the views: there is no average to make of them.
        let found: Vec<Mat> = poses.iter().map(|p| p.r).collect();
        let at: Vec<[f64; 3]> = cuts.iter().zip(&poses).map(|(c, p)| std::array::from_fn(|k| c.at[k] + p.t[k])).collect();
        compare("kept", &found, &at);
        return;
    }
    let got = from_tilts(&sources, &cuts, &poses, 64, voxel, 260.0, &[], None, false, ViewGate::from_settings(&settings), &|_, _, _| {}).unwrap();
    let tag = if de_novo { "aligned_denovo" } else { "aligned_start" };
    say_fsc(tag, &got.fsc, 64, voxel);
    let file = |s: &str| Path::new(&out).join(format!("{tag}_{s}")).to_string_lossy().into_owned();
    output::write_mrc(&file("avg.mrc"), &got.map, [64, 64, 64], voxel, false).unwrap();
    output::write_mrc(&file("h1.mrc"), &got.halves[0], [64, 64, 64], voxel, false).unwrap();
    output::write_mrc(&file("h2.mrc"), &got.halves[1], [64, 64, 64], voxel, false).unwrap();
    let mut csv = String::from("x,y,z,rot,tilt,psi,score\n");
    for (c, p) in cuts.iter().zip(&poses) {
        let a = crate::spa::geom::angles(&p.r);
        csv += &format!("{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2}\n", c.at[0] + p.t[0], c.at[1] + p.t[1], c.at[2] + p.t[2], a[0], a[1], a[2], p.score);
    }
    std::fs::write(file("poses.csv"), csv).unwrap();
    eprintln!("DIAG total {:.0} s", started.elapsed().as_secs_f64());
}
