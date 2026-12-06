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

#[derive(Clone, Debug, serde::Deserialize)]
struct DiagSourceSpec {
    name: String,
    tomo: String,
    series: String,
    #[serde(default)]
    picks: Option<String>,
    #[serde(default)]
    star: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
}

struct PickRow {
    source: usize,
    src_idx: usize,
    at: [f64; 3],
    truth_at: [f64; 3],
    truth_r: Mat,
    has_truth: bool,
    half: u8,
}

fn read_picks_csv(path: &str, source: usize, limit: Option<usize>) -> Vec<PickRow> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header: Vec<String> = lines.next().expect("empty picks csv").split(',').map(|s| s.trim().to_string()).collect();
    let col = |name: &str| header.iter().position(|c| c == name);
    let ix = col("x_voxel").or_else(|| col("x")).expect("x_voxel/x column");
    let iy = col("y_voxel").or_else(|| col("y")).expect("y_voxel/y column");
    let iz = col("z_voxel").or_else(|| col("z")).expect("z_voxel/z column");
    let isrc = col("src_idx");
    let ihalf = col("half");
    let irot = col("rot");
    let itilt = col("tilt");
    let ipsi = col("psi");
    let mut out = vec![];
    for (idx, line) in lines.enumerate() {
        if limit.is_some_and(|lim| out.len() >= lim) {
            break;
        }
        let cols: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        let at = [cols[ix].parse::<f64>().unwrap(), cols[iy].parse::<f64>().unwrap(), cols[iz].parse::<f64>().unwrap()];
        let src_idx = isrc.and_then(|c| cols.get(c).and_then(|v| v.parse::<usize>().ok())).unwrap_or(idx);
        let (truth_r, has_truth) = match (irot.and_then(|c| cols.get(c)), itilt.and_then(|c| cols.get(c)), ipsi.and_then(|c| cols.get(c))) {
            (Some(a), Some(b), Some(g)) if !a.is_empty() && !b.is_empty() && !g.is_empty() => (euler(a.parse().unwrap(), b.parse().unwrap(), g.parse().unwrap()), true),
            _ => (IDENTITY, false),
        };
        let half = ihalf
            .and_then(|c| cols.get(c).and_then(|v| v.parse::<u8>().ok()))
            .map(|h| h & 1)
            .unwrap_or((out.len() % 2) as u8);
        out.push(PickRow { source, src_idx, at, truth_at: at, truth_r, has_truth, half });
    }
    out
}

fn load_diag_sources(voxel: f64, centred: f64, global_limit: usize) -> (Vec<String>, Vec<Source>, Vec<PickRow>) {
    if let Ok(manifest_path) = std::env::var("DIAG_SOURCES") {
        let specs: Vec<DiagSourceSpec> = serde_json::from_str(&std::fs::read_to_string(&manifest_path).unwrap()).unwrap();
        assert!(!specs.is_empty(), "DIAG_SOURCES manifest is empty");
        let mut names = vec![];
        let mut sources = vec![];
        let mut all_rows = vec![];
        for (s_idx, sp) in specs.iter().enumerate() {
            names.push(sp.name.clone());
            sources.push(Source { path: sp.tomo.clone(), tilts: [-50.0, 50.0], look: None, series: Some(sp.series.clone()) });
            let lim = sp.limit.map(|l| l.min(global_limit)).or_else(|| (global_limit != usize::MAX).then_some(global_limit));
            if let Some(picks) = &sp.picks {
                all_rows.extend(read_picks_csv(picks, s_idx, lim));
            } else if let Some(star) = &sp.star {
                let info = pipeline::open(&sp.tomo).unwrap();
                let dims = [info.info().width, info.info().height, info.info().size_z];
                let rows = read_star(star);
                for (idx, r) in rows.iter().take(lim.unwrap_or(usize::MAX)).enumerate() {
                    all_rows.push(PickRow {
                        source: s_idx,
                        src_idx: idx,
                        at: position(r, centred, voxel, dims),
                        truth_at: position(r, 1.0, voxel, dims),
                        truth_r: euler(r.ang[0], r.ang[1], r.ang[2]),
                        has_truth: true,
                        half: r.half,
                    });
                }
            } else {
                panic!("DIAG_SOURCES entry {} must set either `picks` or `star`", sp.name);
            }
        }
        return (names, sources, all_rows);
    }
    // Single-source (or comma-separated multi-source) env-var path.
    let stars: Vec<String> = env("DIAG_STAR").split(',').map(|s| s.trim().to_string()).collect();
    let tomos: Vec<String> = env("DIAG_TOMO").split(',').map(|s| s.trim().to_string()).collect();
    let seriess: Vec<String> = env("DIAG_SERIES").split(',').map(|s| s.trim().to_string()).collect();
    assert_eq!(stars.len(), tomos.len(), "DIAG_STAR and DIAG_TOMO length mismatch");
    assert_eq!(stars.len(), seriess.len(), "DIAG_STAR and DIAG_SERIES length mismatch");
    let mut names = vec![];
    let mut sources = vec![];
    let mut all_rows = vec![];
    for s_idx in 0..stars.len() {
        let name = Path::new(&tomos[s_idx]).file_stem().map(|f| f.to_string_lossy().into_owned()).unwrap_or_else(|| format!("src{s_idx}"));
        names.push(name);
        sources.push(Source { path: tomos[s_idx].clone(), tilts: [-50.0, 50.0], look: None, series: Some(seriess[s_idx].clone()) });
        if stars[s_idx].ends_with(".csv") {
            let lim = (global_limit != usize::MAX).then_some(global_limit);
            all_rows.extend(read_picks_csv(&stars[s_idx], s_idx, lim));
        } else {
            let info = pipeline::open(&tomos[s_idx]).unwrap();
            let dims = [info.info().width, info.info().height, info.info().size_z];
            let rows = read_star(&stars[s_idx]);
            for (idx, r) in rows.iter().take(global_limit).enumerate() {
                all_rows.push(PickRow {
                    source: s_idx,
                    src_idx: idx,
                    at: position(r, centred, voxel, dims),
                    truth_at: position(r, 1.0, voxel, dims),
                    truth_r: euler(r.ang[0], r.ang[1], r.ang[2]),
                    has_truth: true,
                    half: r.half,
                });
            }
        }
    }
    (names, sources, all_rows)
}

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
    let out = env("DIAG_OUT");
    std::fs::create_dir_all(&out).unwrap();
    let limit: usize = std::env::var("DIAG_LIMIT").ok().and_then(|s| s.parse().ok()).unwrap_or(usize::MAX);
    let voxel: f64 = std::env::var("DIAG_VOXEL").ok().and_then(|s| s.parse().ok()).unwrap_or(6.7404);
    // DIAG_CENTRED: start at RELION's centres (to tell the search of orientations from that of places).
    let centred = if std::env::var("DIAG_CENTRED").is_ok() { 1.0 } else { 0.0 };
    let (source_names, sources, pick_rows) = load_diag_sources(voxel, centred, limit);
    let has_truth = !pick_rows.is_empty() && pick_rows.iter().all(|r| r.has_truth);
    let mut cuts: Vec<Cut> = pick_rows
        .iter()
        .map(|r| Cut { source: r.source, at: r.at, bin: 1, score: 0.0, strength: 0.0, darkest: 0.0, half: r.half, cube: vec![] })
        .collect();
    // Balance halves independently inside each tomogram whenever using CSV picks,
    // multiple sources without rlnRandomSubset, or DIAG_HALVES=parity.
    if !has_truth || std::env::var("DIAG_HALVES").is_ok_and(|v| v == "parity") {
        assign_halves(&mut cuts);
    }
    for s in 0..sources.len() {
        let h0 = cuts.iter().filter(|c| c.source == s && c.half == 0).count();
        let h1 = cuts.iter().filter(|c| c.source == s && c.half == 1).count();
        eprintln!("DIAG source {s} ({}): {} particles (h0={h0}, h1={h1})", source_names[s], h0 + h1);
    }
    // RELION's answer (or planted truth), for comparing only.
    let mut truth: Vec<Mat> = pick_rows.iter().map(|r| r.truth_r).collect();
    let mut truth_at: Vec<[f64; 3]> = pick_rows.iter().map(|r| r.truth_at).collect();
    // DIAG_PLANT: a map (cubic, its own voxel) put into patches cut where there is no particle,
    // per tomogram, at orientations drawn uniformly; the picks are off the planted centres as
    // real picks are (deviation 10 Å in x and y, 35 Å in z).
    // "RELION" in what is printed is then the planted truth.
    let planted = std::env::var("DIAG_PLANT").ok().map(|path| {
        let map = crate::sta::own_map::read(&path).unwrap();
        let amp: f64 = std::env::var("DIAG_PLANT_AMP").ok().and_then(|s| s.parse().ok()).unwrap_or(1.0);
        let amp_per_source: Option<Vec<f64>> = std::env::var("DIAG_PLANT_AMP_PER_SOURCE")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.split(',').map(|v| v.trim().parse::<f64>().unwrap()).collect());
        let min_real_a: f64 = std::env::var("DIAG_PLANT_MIN_REAL_A").ok().and_then(|s| s.parse().ok()).unwrap_or(300.0);
        let min_self_a: f64 = std::env::var("DIAG_PLANT_MIN_SELF_A").ok().and_then(|s| s.parse().ok()).unwrap_or(260.0);
        let mut rng = crate::spa::Rng(std::env::var("DIAG_PLANT_SEED").ok().and_then(|s| s.parse().ok()).unwrap_or(7));
        let min_real_vx = min_real_a / voxel;
        let min_self_vx = min_self_a / voxel;
        let cell = min_real_vx.max(min_self_vx).max(1.0);
        let key_of = |p: [f64; 3]| [(p[0] / cell).floor() as i64, (p[1] / cell).floor() as i64, (p[2] / cell).floor() as i64];
        let mut total_planted = 0usize;
        for s in 0..sources.len() {
            let idxs: Vec<usize> = (0..cuts.len()).filter(|&i| cuts[i].source == s).collect();
            if idxs.is_empty() {
                continue;
            }
            let real: Vec<[f64; 3]> = idxs.iter().map(|&i| truth_at[i]).collect();
            let lo: [f64; 3] = std::array::from_fn(|k| real.iter().map(|p| p[k]).fold(f64::MAX, f64::min));
            let hi: [f64; 3] = std::array::from_fn(|k| real.iter().map(|p| p[k]).fold(f64::MIN, f64::max));
            let mut real_grid: std::collections::HashMap<[i64; 3], Vec<[f64; 3]>> = Default::default();
            for &p in &real {
                real_grid.entry(key_of(p)).or_default().push(p);
            }
            let mut self_grid: std::collections::HashMap<[i64; 3], Vec<[f64; 3]>> = Default::default();
            let far_grid = |grid: &std::collections::HashMap<[i64; 3], Vec<[f64; 3]>>, p: [f64; 3], d: f64| -> bool {
                let k = key_of(p);
                let d2 = d * d;
                for dz in -1..=1 {
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            if let Some(list) = grid.get(&[k[0] + dx, k[1] + dy, k[2] + dz]) {
                                if list.iter().any(|q| (0..3).map(|a| (p[a] - q[a]).powi(2)).sum::<f64>() <= d2) {
                                    return false;
                                }
                            }
                        }
                    }
                }
                true
            };
            let mut places: Vec<[f64; 3]> = vec![];
            let mut tries = 0usize;
            let max_tries = (idxs.len() * 4000).max(2_000_000);
            while places.len() < idxs.len() && tries < max_tries {
                tries += 1;
                let p: [f64; 3] = std::array::from_fn(|k| lo[k] + (hi[k] - lo[k]) * rng.unit());
                if far_grid(&real_grid, p, min_real_vx) && far_grid(&self_grid, p, min_self_vx) {
                    self_grid.entry(key_of(p)).or_default().push(p);
                    places.push(p);
                }
            }
            assert_eq!(places.len(), idxs.len(), "source {s} ({}): only found room for {}/{} planted particles after {tries} draws (min_real={min_real_a} Å, min_self={min_self_a} Å)", source_names[s], places.len(), idxs.len());
            for (&i, p) in idxs.iter().zip(&places) {
                truth[i] = crate::spa::refine::random_rotation(&mut rng);
                truth_at[i] = *p;
                cuts[i].at = [p[0] + 10.0 / voxel * rng.gauss(), p[1] + 10.0 / voxel * rng.gauss(), p[2] + 35.0 / voxel * rng.gauss()];
                if centred == 1.0 {
                    cuts[i].at = *p;
                }
            }
            total_planted += places.len();
            eprintln!("DIAG planted {} particles in source {s} ({}) of {path} × {amp} ({tries} draws)", places.len(), source_names[s]);
        }
        eprintln!("DIAG planted total {total_planted} particles across {} source(s)", sources.len());
        (map, amp, amp_per_source)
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
            let (vol, d, coarse, bin) = binned(&sources[0].path, 3.0 * voxel).unwrap();
            let wedge = cc::wedge(BOX, -50.0, 50.0);
            let mut sum = crate::sta::average::Sum::new(BOX);
            for c in cuts.iter().filter(|c| c.source == 0) {
                let q = c.at.map(|x| ((x - (bin as f64 - 1.0) / 2.0) / bin as f64).round().max(0.0) as usize);
                if let Some(cube) = cube(&vol, d, q) {
                    sum.add(&cube, &wedge, &Pose { r: IDENTITY, t: [0.0; 3], score: 0.0 });
                }
            }
            eprintln!("DIAG de novo: the start is the average of {} picks as they lie", sum.count);
            (sum.finish(), coarse, true)
        }
    };
    let compare_slice = |tag: &str, idxs: &[usize], r: &[Mat], at: &[[f64; 3]], full_report: bool| {
        if idxs.is_empty() {
            return;
        }
        let direct: Vec<f64> = idxs.iter().map(|&i| crate::spa::geom::distance(&r[i], &truth[i])).collect();
        hist(&format!("{tag}: as they are"), &direct);
        if !full_report {
            return;
        }
        let rel: Vec<Mat> = idxs.iter().map(|&i| mul(&transpose(&r[i]), &truth[i])).collect();
        let spread = |g: &Mat| -> Vec<f64> { rel.iter().map(|q| crate::spa::geom::distance(q, g)).collect() };
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let best = rel.iter().step_by((rel.len() / 80).max(1)).min_by(|a, b| median(spread(a)).total_cmp(&median(spread(b)))).unwrap();
        hist(&format!("{tag}: up to one common turn"), &spread(best));
        let m = idxs.len() as f64;
        let g: [f64; 3] = std::array::from_fn(|k| idxs.iter().map(|&i| (0..3).map(|j| truth[i][j][k] * (at[i][j] - truth_at[i][j])).sum::<f64>()).sum::<f64>() / m);
        let off: Vec<f64> = idxs.iter().map(|&i| (0..3).map(|j| (at[i][j] - truth_at[i][j] - (0..3).map(|k| truth[i][j][k] * g[k]).sum::<f64>()).powi(2)).sum::<f64>().sqrt() * voxel).collect();
        let raw: Vec<f64> = idxs.iter().map(|&i| (0..3).map(|k| (at[i][k] - truth_at[i][k]).powi(2)).sum::<f64>().sqrt() * voxel).collect();
        let axis = |k: usize| -> (f64, f64) {
            let d: Vec<f64> = idxs.iter().map(|&i| (at[i][k] - truth_at[i][k]) * voxel).collect();
            (d.iter().sum::<f64>() / m, median(d.iter().map(|v| v.abs()).collect()))
        };
        let (x, y, z) = (axis(0), axis(1), axis(2));
        eprintln!("DIAG {tag}: centres less RELION's, Å, per axis mean (median of the size): x {:.1} ({:.1}), y {:.1} ({:.1}), z {:.1} ({:.1})", x.0, x.1, y.0, y.1, z.0, z.1);
        eprintln!("DIAG {tag}: centres {:.1} Å from RELION's (median; {:.1} Å after taking off a common offset of the references of {:.1} Å; the picks: {:.1} Å)", median(raw), median(off), g.iter().map(|x| x * x).sum::<f64>().sqrt() * voxel, median(idxs.iter().map(|&i| (0..3).map(|k| (cuts[i].at[k] - truth_at[i][k]).powi(2)).sum::<f64>().sqrt() * voxel).collect()));
    };
    let compare = |tag: &str, r: &[Mat], at: &[[f64; 3]]| {
        let all_idx: Vec<usize> = (0..cuts.len()).collect();
        compare_slice(tag, &all_idx, r, at, true);
        if sources.len() > 1 {
            for s in 0..sources.len() {
                let s_idx: Vec<usize> = (0..cuts.len()).filter(|&i| cuts[i].source == s).collect();
                compare_slice(&format!("{tag} [src{s} {} n={}]", source_names[s], s_idx.len()), &s_idx, r, at, false);
            }
        }
    };
    let should_compare = has_truth || planted.is_some();
    let rounds_log = std::sync::Mutex::new(Vec::<crate::sta::tilt_align::Metrics>::new());
    let mut settings = crate::sta::tilt_align::Settings { start_res_a: start_res, ..Default::default() };
    // DIAG_SEED: as `tmv sta --align-seed`; DIAG_ROUNDS: only so many rounds.
    if let Some(seed) = std::env::var("DIAG_SEED").ok().and_then(|s| s.parse().ok()) {
        settings.seed = seed;
    }
    // DIAG_MAX_TILT / DIAG_MAX_DOSE / DIAG_LOW_RES: forward through the product Settings gating params.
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
    if let Some(gr) = std::env::var("DIAG_GLOBAL_ROUNDS").ok().and_then(|s| s.parse::<usize>().ok()) {
        settings.global_rounds = gr.max(1);
    }
    if let Ok(ls) = std::env::var("DIAG_LOCAL_STEPS") {
        if ls.is_empty() || ls == "none" {
            settings.local_steps.clear();
        } else {
            settings.local_steps = ls.split(',').map(|v| v.trim().parse::<f64>().unwrap()).collect();
        }
    }
    if let Some(pat) = std::env::var("DIAG_PATIENCE").ok().and_then(|s| s.parse::<usize>().ok()) {
        settings.patience = pat.max(1);
    }
    if let Ok(dev) = std::env::var("DIAG_ALIGN_DEVICE") {
        if !dev.trim().is_empty() {
            settings.set("device", dev.trim()).unwrap();
        }
    }
    if let Ok(bx) = std::env::var("DIAG_ALIGN_BOX") {
        if !bx.trim().is_empty() {
            settings.set("box", bx.trim()).unwrap();
        }
    }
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
        {
            let mut all = rounds_log.lock().unwrap();
            all.push(m.clone());
            let _ = std::fs::write(
                Path::new(&out).join("align_rounds.json"),
                serde_json::to_vec_pretty(&serde_json::json!({ "settings": settings, "sourceNames": source_names, "rounds": *all })).unwrap_or_default(),
            );
        }
        if should_compare {
            compare(&format!("{} [{:.0} s]", round.metrics.round, started.elapsed().as_secs_f64()), &r, &at);
        }
    };
    let probe: Vec<crate::sta::tilt::Particle> = truth.iter().zip(&truth_at).map(|(r, at)| crate::sta::tilt::Particle { at: *at, r: *r, half: 0 }).collect();
    let ref_views_vec: Option<Vec<usize>> = if std::env::var("DIAG_PLANT_RAW_AMP").is_ok_and(|v| v != "0" && !v.is_empty()) {
        None
    } else {
        Some(
            sources
                .iter()
                .map(|src| {
                    let ds: crate::tomo::dataset::Dataset = serde_json::from_slice(&std::fs::read(src.series.as_ref().unwrap()).unwrap()).unwrap();
                    ds.alignment.as_ref().map_or(0, |a| a.views.iter().filter(|v| !v.excluded).count())
                })
                .collect(),
        )
    };
    let plant = planted.as_ref().map(|(map, amp, amp_per)| crate::sta::tilt_align::Plant {
        map: &map.v,
        n: map.n[0],
        voxel_a: map.voxel_a.unwrap(),
        amp: *amp,
        poses: &probe,
        ref_views: ref_views_vec.as_deref(),
        amp_per_source: amp_per.as_deref(),
    });
    let has_start_poses = std::env::var("DIAG_START_POSES").ok().is_some_and(|s| !s.trim().is_empty());
    let default_seeds = if has_start_poses || plant.is_some() { 1 } else { crate::sta::options::DEFAULT_SEEDS };
    let n_seeds: usize = std::env::var("DIAG_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(default_seeds);
    assert!(
        (crate::sta::options::MIN_SEEDS..=crate::sta::options::MAX_SEEDS).contains(&n_seeds),
        "DIAG_SEEDS={n_seeds} outside valid range {}..={}",
        crate::sta::options::MIN_SEEDS,
        crate::sta::options::MAX_SEEDS
    );
    if n_seeds >= 2 && !has_start_poses && plant.is_none() {
        eprintln!(
            "DIAG multi-seed consensus: {} particles across {} tomograms, seeds={} (start seed {}), align-box {}, device {:?}",
            cuts.len(),
            sources.len(),
            n_seeds,
            settings.seed,
            settings.box_px,
            settings.device
        );
        let diag_resume = std::env::var("DIAG_RESUME").ok().is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let mut multi = run_multi_seed_tilt_align(
            &sources,
            &source_names,
            &cuts,
            &start,
            start_n,
            start_voxel,
            de_novo,
            &settings,
            n_seeds,
            diag_resume,
            260.0,
            &[IDENTITY],
            None,
            64,
            voxel,
            Path::new(&out),
            false,
            &|_, _, _| {},
            &|_| {},
        )
        .unwrap();
        // Write consensus_poses.csv (existing pose columns + n_consistent, consensus_seed, in_subset)
        let ccsv_path = Path::new(&out).join("consensus_poses.csv");
        let mut ccsv = String::from("source,name,src_idx,x,y,z,rot,tilt,psi,score,half,n_consistent,consensus_seed,in_subset\n");
        for (((c, p), row), pc) in cuts.iter().zip(&multi.consensus_poses).zip(&pick_rows).zip(&multi.per_particle) {
            let a = crate::spa::geom::angles(&p.r);
            let (x, y, z) = (c.at[0] + p.t[0], c.at[1] + p.t[1], c.at[2] + p.t[2]);
            ccsv += &format!(
                "{},{},{},{x:.2},{y:.2},{z:.2},{:.2},{:.2},{:.2},{:.2},{},{},{},{}\n",
                c.source,
                source_names[c.source],
                row.src_idx,
                a[0],
                a[1],
                a[2],
                p.score,
                c.half & 1,
                pc.n_consistent,
                pc.consensus_seed,
                pc.in_subset
            );
        }
        std::fs::write(&ccsv_path, ccsv).unwrap();
        // Also write per-seed pose CSVs for downstream diagnostics / cross-checks.
        for sp in &multi.seed_poses {
            let mut pcsv = String::from("source,name,src_idx,x,y,z,rot,tilt,psi,score,half\n");
            for ((c, p), row) in cuts.iter().zip(&sp.poses).zip(&pick_rows) {
                let a = crate::spa::geom::angles(&p.r);
                let (x, y, z) = (c.at[0] + p.t[0], c.at[1] + p.t[1], c.at[2] + p.t[2]);
                pcsv += &format!("{},{},{},{x:.2},{y:.2},{z:.2},{:.2},{:.2},{:.2},{:.2},{}\n", c.source, source_names[c.source], row.src_idx, a[0], a[1], a[2], p.score, c.half & 1);
            }
            std::fs::write(Path::new(&out).join(format!("seed_{}_particles.csv", sp.seed)), pcsv).unwrap();
        }
        multi.summary.consensus_poses_csv = Some(ccsv_path.to_string_lossy().into_owned());
        write_consensus_outputs(Path::new(&out), &settings, &multi.summary, &multi.seed_rounds).unwrap();
        if let Some(ref fm) = multi.summary.full_map {
            say_fsc("consensus_full", &fm.fsc, 64, voxel);
        }
        if let Some(ref sm) = multi.summary.subset_map {
            say_fsc("consensus_subset", &sm.fsc, 64, voxel);
        }
        eprintln!("DIAG multi-seed total {:.0} s", started.elapsed().as_secs_f64());
        return;
    }
    let (poses, outcome) = if let Some(poses_path) = std::env::var("DIAG_START_POSES").ok().filter(|s| !s.trim().is_empty()) {
        // Test-only hook: start directly in the local stages from externally
        // saved particle poses (`aligned_start_particles.csv`), keeping the
        // original picks from `cuts` for the shift prior anchor.
        let text = std::fs::read_to_string(&poses_path).unwrap_or_else(|e| panic!("read DIAG_START_POSES {poses_path}: {e}"));
        let mut start_at: Vec<[f64; 3]> = Vec::with_capacity(cuts.len());
        let mut start_r: Vec<Mat> = Vec::with_capacity(cuts.len());
        for (idx, line) in text.lines().skip(1).filter(|l| !l.trim().is_empty()).enumerate() {
            let cols: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
            assert!(cols.len() >= 11, "DIAG_START_POSES row {idx} expected >=11 cols, got {}", cols.len());
            let src: usize = cols[0].parse().unwrap();
            let src_idx: usize = cols[2].parse().unwrap();
            let x: f64 = cols[3].parse().unwrap();
            let y: f64 = cols[4].parse().unwrap();
            let z: f64 = cols[5].parse().unwrap();
            let rot: f64 = cols[6].parse().unwrap();
            let tilt: f64 = cols[7].parse().unwrap();
            let psi: f64 = cols[8].parse().unwrap();
            let half: u8 = cols[10].parse().unwrap();
            assert_eq!(src, cuts[idx].source, "DIAG_START_POSES source mismatch at row {idx}");
            assert_eq!(src_idx, pick_rows[idx].src_idx, "DIAG_START_POSES src_idx mismatch at row {idx}");
            assert_eq!(half & 1, cuts[idx].half & 1, "DIAG_START_POSES half mismatch at row {idx}");
            start_at.push([x, y, z]);
            start_r.push(euler(rot, tilt, psi));
        }
        assert_eq!(start_at.len(), cuts.len(), "DIAG_START_POSES row count mismatch");
        let rounds_per_step: Option<usize> = std::env::var("DIAG_LOCAL_ROUNDS").ok().and_then(|s| s.parse().ok());
        eprintln!(
            "DIAG local-only start from {poses_path} ({} particles, align-box {}, local_steps {:?}, fixed rounds/step {:?})",
            start_at.len(),
            settings.box_px,
            settings.local_steps,
            rounds_per_step
        );
        tilt_aligned_local_only(
            &sources,
            &cuts,
            &start_at,
            &start_r,
            rounds_per_step,
            &start,
            start_n,
            start_voxel,
            &settings,
            260.0,
            &[IDENTITY],
            (std::env::var("DIAG_PROBE").is_ok() && has_truth).then_some(&probe[..]),
            Some(&watch),
            &|_, _, _| {},
            &|_| {},
        )
        .unwrap()
    } else {
        tilt_aligned(&sources, &cuts, &start, start_n, start_voxel, de_novo, &settings, 260.0, &[IDENTITY], None, ((std::env::var("DIAG_PROBE").is_ok() && has_truth) || plant.is_some()).then_some(&probe[..]), plant.as_ref(), Some(&watch), &|_, _, _| {}, &|_| {}).unwrap()
    };
    let _ = std::fs::write(
        Path::new(&out).join("align_rounds.json"),
        serde_json::to_vec_pretty(&serde_json::json!({ "settings": settings, "device": outcome.device, "sourceNames": source_names, "kept": outcome.kept, "boxChoice": outcome.box_choice, "rounds": outcome.rounds })).unwrap_or_default(),
    );
    eprintln!("DIAG aligned in {:.0} s (kept round {}, device {})", started.elapsed().as_secs_f64(), outcome.kept + 1, outcome.device);
    if plant.is_some() {
        // The planted particles are not in the views: there is no average to make of them.
        let found: Vec<Mat> = poses.iter().map(|p| p.r).collect();
        let at: Vec<[f64; 3]> = cuts.iter().zip(&poses).map(|(c, p)| std::array::from_fn(|k| c.at[k] + p.t[k])).collect();
        compare("kept", &found, &at);
        return;
    }
    let tag = if de_novo { "aligned_denovo" } else { "aligned_start" };
    let file = |s: &str| Path::new(&out).join(format!("{tag}_{s}")).to_string_lossy().into_owned();
    let mut csv = String::from("x,y,z,rot,tilt,psi,score\n");
    let mut pcsv = String::from("source,name,src_idx,x,y,z,rot,tilt,psi,score,half\n");
    for ((c, p), row) in cuts.iter().zip(&poses).zip(&pick_rows) {
        let a = crate::spa::geom::angles(&p.r);
        let (x, y, z) = (c.at[0] + p.t[0], c.at[1] + p.t[1], c.at[2] + p.t[2]);
        csv += &format!("{x:.2},{y:.2},{z:.2},{:.2},{:.2},{:.2},{:.2}\n", a[0], a[1], a[2], p.score);
        pcsv += &format!("{},{},{},{x:.2},{y:.2},{z:.2},{:.2},{:.2},{:.2},{:.2},{}\n", c.source, source_names[c.source], row.src_idx, a[0], a[1], a[2], p.score, c.half & 1);
    }
    std::fs::write(file("poses.csv"), csv).unwrap();
    std::fs::write(file("particles.csv"), pcsv).unwrap();
    if std::env::var("DIAG_SKIP_AVG").is_ok_and(|v| v != "0" && !v.is_empty()) {
        eprintln!("DIAG skipping final 64^3 average (DIAG_SKIP_AVG set); total {:.0} s", started.elapsed().as_secs_f64());
        return;
    }
    let got = from_tilts(&sources, &cuts, &poses, 64, voxel, 260.0, &[], None, false, ViewGate::from_settings(&settings), &|_, _, _| {}).unwrap();
    say_fsc(tag, &got.fsc, 64, voxel);
    output::write_mrc(&file("avg.mrc"), &got.map, [64, 64, 64], voxel, false).unwrap();
    output::write_mrc(&file("h1.mrc"), &got.halves[0], [64, 64, 64], voxel, false).unwrap();
    output::write_mrc(&file("h2.mrc"), &got.halves[1], [64, 64, 64], voxel, false).unwrap();
    eprintln!("DIAG total {:.0} s", started.elapsed().as_secs_f64());
}

/// Multi-source subset averaging diagnostic: reads `DIAG_SOURCES` + `DIAG_PARTICLES`
/// (`source,name,src_idx,x,y,z,rot,tilt,psi,score,half`) + `DIAG_BATCH`
/// (`tag: ALL` | `tag: SOURCE=k` | `tag: i0,i1,...`), runs `from_tilts` at box `DIAG_N`
/// (default 64) and writes `summary.json` + optional MRC maps.
#[test]
#[ignore]
fn average_poses_subset() {
    let started = std::time::Instant::now();
    let out = env("DIAG_OUT");
    std::fs::create_dir_all(&out).unwrap();
    let n: usize = std::env::var("DIAG_N").ok().and_then(|s| s.parse().ok()).unwrap_or(64);
    let voxel: f64 = std::env::var("DIAG_VOXEL").ok().and_then(|s| s.parse().ok()).unwrap_or(6.7404);
    let write_mrc = std::env::var("DIAG_WRITE_MRC").is_ok_and(|v| v != "0" && !v.is_empty());
    let gate = ViewGate {
        max_tilt_deg: std::env::var("DIAG_MAX_TILT").ok().and_then(|s| s.parse().ok()),
        max_dose_e_a2: std::env::var("DIAG_MAX_DOSE").ok().and_then(|s| s.parse().ok()),
    };
    let specs: Vec<DiagSourceSpec> = serde_json::from_str(&std::fs::read_to_string(&env("DIAG_SOURCES")).unwrap()).unwrap();
    let sources: Vec<Source> = specs.iter().map(|sp| Source { path: sp.tomo.clone(), tilts: [-50.0, 50.0], look: None, series: Some(sp.series.clone()) }).collect();
    let ptext = std::fs::read_to_string(&env("DIAG_PARTICLES")).unwrap();
    let mut all_cuts = vec![];
    let mut all_poses = vec![];
    for line in ptext.lines().skip(1).filter(|l| !l.trim().is_empty()) {
        let cols: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        assert!(cols.len() >= 11, "expected 11 cols in DIAG_PARTICLES, got {}", cols.len());
        let source: usize = cols[0].parse().unwrap();
        let x: f64 = cols[3].parse().unwrap();
        let y: f64 = cols[4].parse().unwrap();
        let z: f64 = cols[5].parse().unwrap();
        let rot: f64 = cols[6].parse().unwrap();
        let tilt: f64 = cols[7].parse().unwrap();
        let psi: f64 = cols[8].parse().unwrap();
        let score: f32 = cols[9].parse().unwrap();
        let half: u8 = cols[10].parse().unwrap();
        all_cuts.push(Cut { source, at: [x, y, z], bin: 1, score: 0.0, strength: 0.0, darkest: 0.0, half, cube: vec![] });
        all_poses.push(Pose { r: euler(rot, tilt, psi), t: [0.0; 3], score });
    }
    let batches: Vec<(String, Vec<usize>)> = std::fs::read_to_string(&env("DIAG_BATCH"))
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with('#'))
        .map(|l| {
            let (tag, spec) = l.split_once(':').unwrap();
            let spec = spec.trim();
            let idx = if spec == "ALL" {
                (0..all_cuts.len()).collect()
            } else if let Some(rest) = spec.strip_prefix("SOURCE=") {
                let s: usize = rest.trim().parse().unwrap();
                (0..all_cuts.len()).filter(|&i| all_cuts[i].source == s).collect()
            } else {
                spec.split(',').filter(|s| !s.trim().is_empty()).map(|s| s.trim().parse::<usize>().unwrap()).collect()
            };
            (tag.trim().to_string(), idx)
        })
        .collect();
    let mut summary = vec![];
    for (tag, indices) in &batches {
        let sub_cuts: Vec<Cut> = indices.iter().map(|&i| Cut { source: all_cuts[i].source, at: all_cuts[i].at, bin: 1, score: 0.0, strength: 0.0, darkest: 0.0, half: all_cuts[i].half, cube: vec![] }).collect();
        let sub_poses: Vec<Pose> = indices.iter().map(|&i| all_poses[i]).collect();
        let h0 = sub_cuts.iter().filter(|c| (c.half & 1) == 0).count();
        let h1 = sub_cuts.len() - h0;
        let got = from_tilts(&sources, &sub_cuts, &sub_poses, n, voxel, 260.0, &[], None, false, gate, &|_, _, _| {}).unwrap();
        let s = resolution(&got.fsc);
        let res_a = if s.limit > 0.0 { n as f64 * voxel / s.limit } else { 0.0 };
        let res_05_a = crate::spa::post::resolution(&got.fsc, n, voxel, 0.5);
        let mid_mean = crate::sta::consensus::fsc_mid_shell_mean(&got.fsc);
        eprintln!("DIAG subset {tag}: n={} (h0={h0}, h1={h1}) 0.143={res_a:.2} A (sh {:.2}, dip={}) 0.5={res_05_a:.2} A mid={mid_mean:.4}", indices.len(), s.limit, s.dip);
        say_fsc(tag, &got.fsc, n, voxel);
        if write_mrc {
            let shape = [n, n, n];
            let f = |suf: &str| Path::new(&out).join(format!("{tag}_{suf}.mrc")).to_string_lossy().into_owned();
            output::write_mrc(&f("avg"), &got.map, shape, voxel, false).unwrap();
            output::write_mrc(&f("h1"), &got.halves[0], shape, voxel, false).unwrap();
            output::write_mrc(&f("h2"), &got.halves[1], shape, voxel, false).unwrap();
        }
        summary.push(serde_json::json!({
            "tag": tag,
            "n": indices.len(),
            "h0": h0,
            "h1": h1,
            "resolutionA": res_a,
            "fsc05A": res_05_a,
            "fscMidShellMean": mid_mean,
            "limitShell": s.limit,
            "dip": s.dip,
            "fsc": got.fsc,
        }));
    }
    std::fs::write(Path::new(&out).join("summary.json"), serde_json::to_string_pretty(&summary).unwrap()).unwrap();
    eprintln!("DIAG average_poses_subset total {:.0} s", started.elapsed().as_secs_f64());
}

#[test]
fn multi_source_manifest_loads_and_balances_halves() {
    let dir = tempfile::tempdir().unwrap();
    let csv0 = dir.path().join("s0.csv");
    let csv1 = dir.path().join("s1.csv");
    std::fs::write(&csv0, "x_voxel,y_voxel,z_voxel,src_idx\n10.0,20.0,30.0,0\n11.0,21.0,31.0,1\n12.0,22.0,32.0,2\n").unwrap();
    std::fs::write(&csv1, "x_voxel,y_voxel,z_voxel,src_idx\n50.0,60.0,70.0,0\n51.0,61.0,71.0,1\n52.0,62.0,72.0,2\n53.0,63.0,73.0,3\n54.0,64.0,74.0,4\n").unwrap();
    let r0 = read_picks_csv(&csv0.to_string_lossy(), 0, None);
    let r1 = read_picks_csv(&csv1.to_string_lossy(), 1, Some(4));
    assert_eq!(r0.len(), 3);
    assert_eq!(r1.len(), 4);
    assert_eq!(r0[0].at, [10.0, 20.0, 30.0]);
    assert!(!r0[0].has_truth);
    let mut cuts: Vec<Cut> = r0
        .iter()
        .chain(&r1)
        .map(|r| Cut { source: r.source, at: r.at, bin: 1, score: 0.0, strength: 0.0, darkest: 0.0, half: 0, cube: vec![] })
        .collect();
    assign_halves(&mut cuts);
    assert_eq!(cuts.iter().filter(|c| c.source == 0 && c.half == 0).count(), 2);
    assert_eq!(cuts.iter().filter(|c| c.source == 0 && c.half == 1).count(), 1);
    assert_eq!(cuts.iter().filter(|c| c.source == 1 && c.half == 0).count(), 2);
    assert_eq!(cuts.iter().filter(|c| c.source == 1 && c.half == 1).count(), 2);
}

/// Planted-rotation probe for `tilt_align::settled()` on real half-maps (and
/// optional start anchor): reads `DIAG_H1`, `DIAG_H2`, optional `DIAG_ANCHOR`
/// (as fitted by `own_map::cube_fit`), plants known rotations `0, 1, 2, 3, 4 deg`
/// (with zero and fractional shifts) and reports recovered vs planted rotation
/// and shift at both 64³ (`lp=12.0` and `lp=7.19`) and 32³ (`lp=7.19`).
#[test]
#[ignore]
fn settled_planted_rotation_probe() {
    use crate::spa::geom::{axis_angle, distance, transpose};
    use crate::sta::tilt_align::settled;

    let h1_map = crate::sta::own_map::read(&env("DIAG_H1")).unwrap();
    let h2_map = crate::sta::own_map::read(&env("DIAG_H2")).unwrap();
    let n64 = h1_map.n[0];
    assert_eq!(h1_map.n, [n64, n64, n64]);
    assert_eq!(h2_map.n, [n64, n64, n64]);
    let vox64 = h1_map.voxel_a.unwrap_or(6.7404);
    let diam_a = 260.0;
    let rad64 = (0.5 * diam_a / vox64 + 2.0).min(n64 as f64 / 2.0 - 3.0);
    let vox32 = vox64 * 2.0;
    let rad32 = (0.5 * diam_a / vox32 + 2.0).min(13.0);
    let h1_32 = rescale_cube(&h1_map.v, n64, vox64, 32, vox32);
    let h2_32 = rescale_cube(&h2_map.v, n64, vox64, 32, vox32);

    let anchor_opt = std::env::var("DIAG_ANCHOR").ok().filter(|s| !s.trim().is_empty()).map(|p| {
        let m = crate::sta::own_map::read(&p).unwrap();
        let fit = crate::sta::own_map::cube_fit(&m.v, m.n, m.voxel_a.unwrap(), vox64, Some(3.0 * vox64)).unwrap();
        let a32 = rescale_cube(&fit.cube, BOX, fit.voxel_a, 32, vox32);
        let a64 = rescale_cube(&a32, 32, vox32, n64, vox64);
        (a32, a64)
    });

    // Baseline offsets before planting.
    let (r_base64, t_base64) = settled(&h1_map.v, &h2_map.v, n64, 12.0, rad64);
    eprintln!(
        "BASELINE H1 vs H2 (64^3, lp=12.0): rot={:.3} deg, shift=({:+.3},{:+.3},{:+.3}) px ({:.3} A)",
        distance(&r_base64, &IDENTITY),
        t_base64[0], t_base64[1], t_base64[2],
        (t_base64[0].powi(2) + t_base64[1].powi(2) + t_base64[2].powi(2)).sqrt() * vox64
    );

    let axes: [(&str, [f64; 3]); 2] = [
        ("ab_axis", [0.62, 0.56, -0.52]),
        ("alt_axis", [0.30, -0.80, 0.52]),
    ];
    let degs = [0.0f64, 1.0, 2.0, 3.0, 4.0];

    let run_suite = |label: &str, first: &[f32], second: &[f32], n: usize, vox: f64, lp: f64, rad: f64, shift_in: [f64; 3]| {
        eprintln!("=== SUITE {label} (box={n}, lp={lp:.2}, rad={rad:.2}, shift_in={shift_in:?} px) ===");
        for (ax_name, ax) in axes {
            for &deg in &degs {
                let r_plant = if deg == 0.0 { IDENTITY } else { axis_angle(ax, deg) };
                // cc::transform(v, n, R^T, -t) => obs(p) = v(R^T (p - c) + c - t), so obs is v rotated by R and shifted by +R*t;
                // match settled's convention: transform(v, n, R, shift) rotates by R^T (so settled recovers R^T^T = R, see consensus.rs:1209).
                let mov = cc::transform(second, n, &r_plant, shift_in);
                let (r_rec, t_rec) = settled(first, &mov, n, lp, rad);
                let rec_deg = distance(&r_rec, &IDENTITY);
                // Distance between recovered rotation and planted rotation (check both R and R^T to report exact residual).
                let err_r = distance(&r_rec, &r_plant);
                let err_rt = distance(&r_rec, &transpose(&r_plant));
                let rec_sh = (t_rec[0].powi(2) + t_rec[1].powi(2) + t_rec[2].powi(2)).sqrt();
                let plant_sh = (shift_in[0].powi(2) + shift_in[1].powi(2) + shift_in[2].powi(2)).sqrt();
                eprintln!(
                    "  {ax_name:8} planted={deg:4.1} deg ({plant_sh:.2} px) -> recovered={rec_deg:5.2} deg ({rec_sh:.2} px = {:.2} A) | err_vs_R={err_r:5.2} deg (vs_RT={err_rt:5.2} deg)",
                    rec_sh * vox
                );
            }
        }
    };

    // 1. Self H1 vs planted-rotated H1 (64^3 lp=12 & 32^3 lp=7.19)
    run_suite("H1_vs_H1_64_lp12_sh0", &h1_map.v, &h1_map.v, n64, vox64, 12.0, rad64, [0.0; 3]);
    run_suite("H1_vs_H1_64_lp12_shFrac", &h1_map.v, &h1_map.v, n64, vox64, 12.0, rad64, [0.45, -0.35, 0.55]);
    // 2. Real independent halves H1 vs planted-rotated H2 (64^3 lp=12 & 32^3 lp=7.19)
    run_suite("H1_vs_H2_64_lp12_sh0", &h1_map.v, &h2_map.v, n64, vox64, 12.0, rad64, [0.0; 3]);
    run_suite("H1_vs_H2_64_lp12_shFrac", &h1_map.v, &h2_map.v, n64, vox64, 12.0, rad64, [0.45, -0.35, 0.55]);
    run_suite("H1_vs_H2_32_lp7.19_sh0", &h1_32, &h2_32, 32, vox32, 7.19, rad32, [0.0; 3]);
    // 3. Real anchor (start map) vs real H1 (exact align() settled call at lp=7.19, 32^3 and 64^3)
    if let Some((a32, a64)) = anchor_opt {
        let (ra32, ta32) = settled(&a32, &h1_32, 32, 7.19, rad32);
        let (ra64, ta64) = settled(&a64, &h1_map.v, n64, 7.19, rad64);
        eprintln!(
            "ANCHOR vs H1 baseline: 32^3 lp=7.19 -> {:.3} deg / {:.3} px; 64^3 lp=7.19 -> {:.3} deg / {:.3} px",
            distance(&ra32, &IDENTITY), (ta32[0].powi(2)+ta32[1].powi(2)+ta32[2].powi(2)).sqrt(),
            distance(&ra64, &IDENTITY), (ta64[0].powi(2)+ta64[1].powi(2)+ta64[2].powi(2)).sqrt()
        );
        // Apply the returned correction once and call settled() a second time!
        let h1_32_corr = cc::transform(&h1_32, 32, &transpose(&ra32), ta32);
        let (ra32_2, ta32_2) = settled(&a32, &h1_32_corr, 32, 7.19, rad32);
        let h1_32_corr2 = cc::transform(&h1_32, 32, &ra32, ta32);
        let (ra32_2b, ta32_2b) = settled(&a32, &h1_32_corr2, 32, 7.19, rad32);
        eprintln!(
            "ANCHOR vs H1(after 1 settled step, 32^3 lp=7.19): with R^T -> {:.3} deg / {:.3} px | with R -> {:.3} deg / {:.3} px",
            distance(&ra32_2, &IDENTITY), (ta32_2[0].powi(2)+ta32_2[1].powi(2)+ta32_2[2].powi(2)).sqrt(),
            distance(&ra32_2b, &IDENTITY), (ta32_2b[0].powi(2)+ta32_2b[1].powi(2)+ta32_2b[2].powi(2)).sqrt()
        );
        run_suite("ANCHOR_vs_H1_32_lp7.19_sh0", &a32, &h1_32, 32, vox32, 7.19, rad32, [0.0; 3]);
    }
}
