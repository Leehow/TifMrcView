//! Deterministic phantoms exercise image tracking, model fitting, the
//! transpose identity, reconstruction quality and the actual GPU backend.
use super::*;
use recon::{Filter, Geometry, Method, Params};

fn rng(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 32) as f64 / u32::MAX as f64
}
fn corr(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len() as f64;
    let ma = a.iter().map(|&v| v as f64).sum::<f64>() / n;
    let mb = b.iter().map(|&v| v as f64).sum::<f64>() / n;
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (&a, &b) in a.iter().zip(b) {
        let (a, b) = (a as f64 - ma, b as f64 - mb);
        ab += a * b;
        aa += a * a;
        bb += b * b;
    }
    ab / (aa * bb).sqrt()
}

fn bead_series() -> (Stack, Vec<[f64; 2]>) {
    bead_series_shape(128, 128)
}

fn bead_series_shape(w: usize, h: usize) -> (Stack, Vec<[f64; 2]>) {
    bead_series_with(w, h, &|_, _| (0.0, 0.0, 1.0))
}

/// Beads seen through per-view distortions `(rotation °, tilt error °, mag)`
/// given by the view index and its nominal angle.
fn bead_series_with(w: usize, h: usize, distort: &dyn Fn(usize, f64) -> (f64, f64, f64)) -> (Stack, Vec<[f64; 2]>) {
    let mut seed = 20261030;
    let angles: Vec<f64> = (-20..=20).map(|i| i as f64 * 3.0).collect();
    let mut beads = Vec::new();
    for y in 0..4 {
        for x in 0..w / 32 {
            beads.push((
                [
                    (x as f64 + 0.5) * 32.0 - w as f64 / 2.0 + (rng(&mut seed) - 0.5) * 4.0,
                    (y as f64 + 0.5) * 32.0 - h as f64 / 2.0 + (rng(&mut seed) - 0.5) * 4.0,
                    (rng(&mut seed) - 0.5) * 10.0,
                ],
                2.0 + rng(&mut seed),
            ));
        }
    }
    let shifts: Vec<[f64; 2]> = angles
        .iter()
        .map(|a| {
            if *a == 0.0 {
                [0.0; 2]
            } else {
                [(rng(&mut seed) - 0.5) * 3.0, (rng(&mut seed) - 0.5) * 3.0]
            }
        })
        .collect();
    let mut views = Vec::new();
    for (i, &a) in angles.iter().enumerate() {
        let (rot, err, mag) = distort(i, a);
        let p = geometry::projection(a + err, 84.6 + rot);
        let mut v = vec![0.0; w * h];
        for (x, amp) in &beads {
            let q: [f64; 2] = std::array::from_fn(|k| {
                mag * (0..3).map(|j| p[k][j] * x[j]).sum::<f64>()
                    + ([w, h][k] - 1) as f64 / 2.0
                    + shifts[i][k]
            });
            for y in (q[1] as isize - 8).max(0)..(q[1] as isize + 9).min(h as isize) {
                for x in (q[0] as isize - 8).max(0)..(q[0] as isize + 9).min(w as isize) {
                    let r2 = (x as f64 - q[0]).powi(2) + (y as f64 - q[1]).powi(2);
                    v[y as usize * w + x as usize] += (amp * (-r2 / 5.0).exp()) as f32;
                }
            }
        }
        for x in &mut v {
            *x += ((rng(&mut seed) - 0.5) * 0.02) as f32;
        }
        views.push(v);
    }
    // Dose-symmetric source order is represented in the map; numerical views
    // are intentionally sorted and must never be tracked in acquisition order.
    let file_order = (0..angles.len())
        .map(|i| {
            if i <= 20 {
                40 - 2 * i
            } else {
                2 * (i - 21) + 1
            }
        })
        .collect();
    (
        Stack {
            w,
            h,
            views,
            angles,
            file_order,
        },
        shifts,
    )
}

#[test]
fn grouped_rotation_tilt_and_magnification() {
    // A slow in-plane rotation drift, a tilt scale error and a magnification
    // step in the positive half: what the shared groups are for.
    let distort = |i: usize, a: f64| (0.04 * i as f64 - 0.8, 0.02 * a, if a > 20.0 { 1.01 } else { 1.0 });
    let (st, _) = bead_series_with(256, 128, &distort);
    let patch = track::PatchConfig { nx: 8, ny: 4, size: 30 };
    let tr = track::track(&st, 84.6, patch, &|_, _| {}).unwrap();
    let plain = model::solve(&tr, &st.angles, 84.6, model::Groups::NONE).unwrap();
    let groups = model::Groups { rotation: 3, tilt: 3, mag: 3 };
    let s = model::solve(&tr, &st.angles, 84.6, groups).unwrap();
    eprintln!("residual plain {:.3} grouped {:.3}", plain.residual, s.residual);
    assert!(s.residual < 0.5 * plain.residual, "{} vs {}", s.residual, plain.residual);
    assert!(s.residual < 0.3, "grouped residual {}", s.residual);
    let zero = 20;
    for (i, &a) in st.angles.iter().enumerate() {
        // A tilt scale error trades with the depth scale of the points (a
        // gauge at small angles), so only the fit shows it, not the angles.
        let (rot, _, mag) = distort(i, a);
        let (rot0, _, _) = distort(zero, 0.0);
        // Within a group of three the truth varies by up to ±0.04°.
        assert!((s.rotations[i] - (rot - rot0)).abs() < 0.2, "view {i} rotation {} vs {}", s.rotations[i], rot - rot0);
        assert!((s.magnifications[i] - mag).abs() < 0.004, "view {i} mag {} vs {mag}", s.magnifications[i]);
    }
}

#[test]
fn phantom_tracking_axis_sweep_and_shifts() {
    let (st, truth) = bead_series();
    let (tr, s) = track_and_solve(
        &st,
        88.6,
        track::PatchConfig {
            nx: 4,
            ny: 4,
            size: 30,
        },
        &[],
        true,
        &|_, _| {},
    )
    .unwrap();
    eprintln!(
        "tracking axis={} residual={} counts={:?}",
        s.axis, s.residual, tr.counts
    );
    assert!((s.axis - 84.6).abs() <= 0.3, "axis {}", s.axis);
    assert!(s.residual < 0.5, "residual {}", s.residual);
    // x/z translation gauges are fixed at zero tilt. Remove their remaining
    // depth-origin gauge before judging the raw per-view translations.
    let r = geometry::rotation(s.axis);
    let mut num = 0.0;
    let mut den = 0.0;
    for (i, a) in st.angles.iter().enumerate() {
        let sn = a.to_radians().sin();
        for (k, row) in r.iter().enumerate() {
            num += sn * row[0] * (s.shifts[i][k] - truth[i][k]);
            den += (sn * row[0]).powi(2);
        }
    }
    let dz = num / den;
    let rms = (s
        .shifts
        .iter()
        .zip(&truth)
        .enumerate()
        .map(|(i, (a, b))| {
            (0..2)
                .map(|k| (a[k] - b[k] - dz * st.angles[i].to_radians().sin() * r[k][0]).powi(2))
                .sum::<f64>()
        })
        .sum::<f64>()
        / (2 * truth.len()) as f64)
        .sqrt();
    assert!(rms < 0.5, "shift rms {rms}");
}

/// Three Gaussian blobs per XZ slice, slightly different on each row;
/// returns the geometry, the truth [rows][z][w] and its sinograms.
fn recon_phantom() -> (Geometry, Vec<f32>, Vec<f32>, usize) {
    let (w, z, rows) = (48, 40, 5);
    let angles: Vec<_> = (-20..=20).map(|i| i as f64 * 3.0).collect();
    let g = Geometry::new(w, z, &angles, 0.0).unwrap();
    let mut truth = vec![0.0; rows * w * z];
    for y in 0..rows {
        for k in 0..w * z {
            let (x, zz) = ((k % w) as f32, (k / w) as f32);
            truth[y * w * z + k] = [(-8.0, -5.0, 2.0), (9.0, 7.0, 3.0), (-2.0, 10.0, 1.5)]
                .iter()
                .map(|(dx, dz, s)| {
                    let r2 = (x - 23.5 - dx).powi(2) + (zz - 19.5 - dz).powi(2);
                    (-r2 / (2.0 * s * s)).exp()
                })
                .sum::<f32>()
                * (1.0 + y as f32 * 0.1);
        }
    }
    let b = truth.chunks(w * z).flat_map(|x| recon::forward(&g, x)).collect();
    (g, truth, b, rows)
}

fn sirt_error(g: &Geometry, b: &[f32], x: &[f32]) -> f64 {
    let n = g.views() * g.w;
    b.chunks(n)
        .zip(x.chunks(g.z * g.w))
        .map(|(b, x)| recon::forward(g, x).iter().zip(b).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>())
        .sum::<f64>()
        .sqrt()
}

#[test]
fn projector_geometry_and_reconstruction_quality() {
    let (g, truth, b, _) = recon_phantom();
    // A blob at (x, depth v) projects to (w−1)/2 + cos θ·(x − (w−1)/2) + sin θ·v.
    let slice: Vec<f32> = (0..g.z * g.w)
        .map(|i| {
            let (x, z) = ((i % g.w) as f32 - 30.0, (i / g.w) as f32 - (g.z / 2 + 6) as f32);
            (-(x * x + z * z) / 4.5).exp()
        })
        .collect();
    let sino = recon::forward(&g, &slice);
    for (v, [c, s]) in g.trig.iter().enumerate() {
        let row = &sino[v * g.w..(v + 1) * g.w];
        let centroid = row.iter().enumerate().map(|(j, a)| j as f64 * *a as f64).sum::<f64>() / row.iter().map(|&a| a as f64).sum::<f64>();
        let want = c * (30.0 - 23.5) + s * (g.depth(g.z / 2 + 6)) + 23.5;
        assert!((centroid - want).abs() < 0.05, "view {v}: {centroid} vs {want}");
    }
    for (method, iterations) in [(Method::Wbp, 15), (Method::Sirt, 15), (Method::Sart, 3)] {
        let p = Params { thickness: g.z, method, iterations, lambda: if method == Method::Sart { 0.5 } else { 1.0 }, backend: "cpu".into(), ..Default::default() };
        let x = recon::cpu_slab(&g, &b, &p).unwrap();
        let cc = corr(&x, &truth);
        eprintln!("{method:?} phantom cc={cc}");
        assert!(cc > if method == Method::Wbp { 0.80 } else { 0.85 }, "{method:?} cc {cc}");
    }
    let errors: Vec<f64> = [2, 5, 15]
        .iter()
        .map(|&iterations| {
            let p = Params { thickness: g.z, method: Method::Sirt, iterations, backend: "cpu".into(), ..Default::default() };
            sirt_error(&g, &b, &recon::cpu_slab(&g, &b, &p).unwrap())
        })
        .collect();
    assert!(errors.windows(2).all(|e| e[1] < e[0]), "SIRT residuals {errors:?}");
    for f in [Filter::Cosine, Filter::Hamming] {
        assert!(recon::filtered(&b, g.w, f).iter().all(|v| v.is_finite()));
    }
}

#[test]
fn streaming_slabs_match_one_slab() {
    let (g, _, b, rows) = recon_phantom();
    let data: Vec<f32> = (0..g.views())
        .flat_map(|v| (0..rows).flat_map(move |y| (0..g.w).map(move |x| (y, v, x))))
        .map(|(y, v, x)| b[(y * g.views() + v) * g.w + x])
        .collect();
    let views = recon::Views { data: &data, w: g.w, h: rows, views: g.views() };
    let p = Params { thickness: g.z, backend: "cpu".into(), ..Default::default() };
    let mut out = vec![0.0; rows * g.z * g.w];
    recon::reconstruct(&views, &g, &p, &mut |y0, n, slab| {
        out[y0 * g.z * g.w..(y0 + n) * g.z * g.w].copy_from_slice(&slab);
        Ok(())
    }, &|_, _| {})
    .unwrap();
    // Streaming subtracts each view's mean over all rows first.
    let mut means = vec![0f64; g.views()];
    for (i, v) in b.iter().enumerate() {
        means[(i / g.w) % g.views()] += *v as f64 / (rows * g.w) as f64;
    }
    let centred: Vec<f32> = b.iter().enumerate().map(|(i, v)| v - means[(i / g.w) % g.views()] as f32).collect();
    let want = recon::cpu_slab(&g, &centred, &p).unwrap();
    assert!(out.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-5));
}

#[test]
fn gpu_matches_cpu() {
    let Some((dev, name)) = crate::ctf_gpu::device() else {
        eprintln!("SKIP: no GPU device");
        return;
    };
    let (g, _, b, rows) = recon_phantom();
    for method in [Method::Wbp, Method::Sirt, Method::Sart] {
        let p = Params { thickness: g.z, method, iterations: if method == Method::Sart { 3 } else { 15 }, lambda: if method == Method::Sart { 0.5 } else { 1.0 }, ..Default::default() };
        let cpu = recon::cpu_slab(&g, &b, &p).unwrap();
        let gpu = crate::ctf_gpu::guarded(|| recon_gpu::Plan::new(dev, &g, &p)?.slab(&b, rows)).unwrap().unwrap();
        let e = cpu.iter().zip(&gpu).map(|(a, b)| (*a as f64 - *b as f64).powi(2)).sum::<f64>();
        let n = cpu.iter().map(|&v| (v as f64).powi(2)).sum::<f64>();
        let rel = (e / n).sqrt();
        eprintln!("{method:?} {name} relative L2={rel}");
        assert!(rel < 1e-4);
    }
}

#[test]
fn patch_spacing_and_quality() {
    let p2k = track::PatchConfig::default_for(2048, 2048);
    assert_eq!(p2k, track::PatchConfig { nx: 10, ny: 10, size: 160 });
    let p4k = track::PatchConfig::default_for(4096, 4096);
    assert_eq!(p4k, track::PatchConfig { nx: 10, ny: 10, size: 320 });
    for p in track::PatchConfig::candidates(1024, 1024) {
        assert!(p.size <= 1024 / p.nx);
    }
    assert!(track::PatchConfig {
        nx: 8,
        ny: 8,
        size: 150
    }
    .validate(1024, 1024)
    .is_err());
    assert_eq!(quality(2.9), "<3 px");
    assert_eq!(quality(4.1), "4–7 px");
}

#[test]
fn sorted_input_and_shared_even_odd_geometry() {
    let dir = tempfile::tempdir().unwrap();
    let angles = [30.0, -30.0, 0.0, -15.0, 15.0];
    let w = 16;
    let h = 16;
    let frames: Vec<f32> = (0..5 * w * h)
        .map(|i| ((i % w) as f32 * 0.2).sin() + (i / (w * h)) as f32)
        .collect();
    let mut imgs = Vec::new();
    for (i, (name, factor)) in [("ts", 1.0), ("ts_even", 1.0), ("ts_odd", 2.0)].iter().enumerate() {
        let path = dir.path().join(format!("{name}.mrc"));
        output::write_mrc(
            path.to_str().unwrap(),
            &frames.iter().map(|v| v * factor).collect::<Vec<_>>(),
            [w, h, 5],
            2.276,
            false,
        )
        .unwrap();
        imgs.push(OpenImage::new(
            i as u64 + 1,
            crate::formats::open(&path).unwrap(),
            1 << 20,
        ));
    }
    let st = read_stack(&imgs[0], 0, 0, 1, &angles).unwrap();
    assert_eq!(st.file_order, [1, 3, 2, 4, 0]);
    assert_eq!(st.angles, [-30.0, -15.0, 0.0, 15.0, 30.0]);
    assert_eq!(st.views[0], frames[w * h..2 * w * h]);
    let a = Alignment {
        width: w,
        height: h,
        bin: 1,
        axis: 90.0,
        patch: track::PatchConfig {
            nx: 2,
            ny: 2,
            size: 8,
        },
        residual: 0.0,
        quality: quality(0.0).into(),
        views: st
            .file_order
            .iter()
            .zip(&st.angles)
            .map(|(&file_index, &angle)| View {
                file_index,
                angle,
                residual: 0.0,
                shift: [0.0; 2],
                mag: 1.0,
                rotation: 0.0,
                tilt: angle,
                tilt_set: true,
                cc: 1.0,
                contours: 10,
                flagged: false,
                excluded: file_index == 4,
            })
            .collect(),
        tracks: track::Tracks {
            observations: vec![],
            edges: vec![],
            points: 0,
            cc: vec![],
            counts: vec![],
            ms: 0.0,
            cpu_pair_ms: 0.0,
            gpu_pair_ms: None,
            backend: String::new(),
        },
        ms: 0.0,
        tilt_offset: 0.0,
        deform: None,
    };
    // The dataset finds the half stacks motion correction leaves beside the
    // stack; one alignment reconstructs all three.
    let mut d = dataset::Dataset::open(&imgs[0].info().path, 5, Some(2.276)).unwrap();
    assert!(d.even.as_deref().unwrap().ends_with("ts_even.mrc"));
    assert!(d.odd.as_deref().unwrap().ends_with("ts_odd.mrc"));
    d.angles = angles.to_vec();
    d.alignment = Some(a.clone());
    let step = pipeline::ReconStep {
        bin: 2,
        params: Params { thickness: 8, backend: "cpu".into(), ..Default::default() },
        halves: true,
        phase_flip: false,
        ctf_3d: false,
        label: None,
    };
    let out = pipeline::reconstruct(&mut d, &step, &|_, _, _| {}).unwrap();
    assert_eq!(out.paths.len(), 3);
    assert!(out.paths[0].ends_with("ts_wbp_b2.mrc") && out.paths[1].ends_with("ts_wbp_b2_even.mrc"));
    // A new project: the tomograms and their dataset go to `2_tomograms/`.
    let root = Path::new(&imgs[0].info().path).parent().unwrap().to_path_buf();
    assert!(out.paths.iter().all(|p| Path::new(p).parent() == Some(root.join("2_tomograms").as_path())), "{:?}", out.paths);
    assert!(root.join("2_tomograms/ts.tomo.json").is_file() && !root.join("ts.tomo.json").exists());
    let open = |path: &str| OpenImage::new(9, crate::formats::open(Path::new(path)).unwrap(), 1 << 20);
    use std::path::Path;
    let e = open(&out.paths[1]);
    let o = open(&out.paths[2]);
    assert_eq!((e.info().width, e.info().height, e.info().size_z), (8, 8, 8));
    assert!((output::pixel_a(&e) - 4.552).abs() < 1e-5);
    for z in 0..8 {
        let ep = e.page(z).unwrap();
        let op = o.page(z).unwrap();
        for i in 0..64 {
            assert!((2.0 * ep[0].data.get_f64(i) - op[0].data.get_f64(i)).abs() < 1e-5);
        }
    }
    let again = dataset::Dataset::open(&imgs[0].info().path, 5, None).unwrap();
    assert_eq!(again.tomograms.len(), 3);
    assert_eq!(again.tomograms[0].halves.as_ref().unwrap()[1], out.paths[2]);
    // A labelled step (the look tomogram) names the halves too, and leaves the unlabelled ones as they are.
    let mut labelled = d.clone();
    let tagged = pipeline::reconstruct(&mut labelled, &pipeline::ReconStep { label: Some("look".into()), ..step.clone() }, &|_, _, _| {}).unwrap();
    assert!(tagged.paths[0].ends_with("ts_wbp_b2_look.mrc") && tagged.paths[1].ends_with("ts_wbp_b2_look_even.mrc") && tagged.paths[2].ends_with("ts_wbp_b2_look_odd.mrc"), "{:?}", tagged.paths);
    // The look companion (and its halves) is made to look at: `3_clean/`.
    assert!(tagged.paths.iter().all(|p| Path::new(p).parent() == Some(root.join("3_clean").as_path())), "{:?}", tagged.paths);
    assert_eq!(labelled.tomograms.len(), 6);
    assert!(out.paths.iter().all(|p| labelled.tomograms.iter().any(|t| &t.path == p)));
    for p in &tagged.paths {
        std::fs::remove_file(p).unwrap();
    }
    d.optics.pixel_a = Some(2.276);
    let files = export::run(&d, "relion5", dir.path().to_str().unwrap(), 1, &|_, _| {}).unwrap();
    let series = std::fs::read_to_string(&files[1]).unwrap();
    // Four tilts kept (one excluded), each with its frame and the halves.
    assert_eq!(series.lines().filter(|l| l.starts_with("frames/")).count(), 4);
    assert!(series.contains("_rlnTomoZRot #11") && series.contains("_rlnMicrographNameOdd #15"));
    assert!(dir.path().join("ts_relion5/frames/ts_001_-30.0.mrc").exists());
    assert!(std::fs::read_to_string(&files[0]).unwrap().contains("tilt_series/ts.star"));
    let files = export::run(&d, "imod", dir.path().to_str().unwrap(), 1, &|_, _| {}).unwrap();
    let xf = std::fs::read_to_string(files.iter().find(|f| f.ends_with(".xf")).unwrap()).unwrap();
    assert_eq!(xf.lines().count(), 5);
    assert_eq!(std::fs::read_to_string(dir.path().join("ts/ts_exclude.txt")).unwrap(), "5\n");
    assert!(dir.path().join("ts/ts.st").exists());
    // Running again replaces its own outputs instead of numbering new ones.
    let out2 = pipeline::reconstruct(&mut d, &step, &|_, _, _| {}).unwrap();
    assert_eq!(out2.paths, out.paths);
    assert!(output::save(
        &imgs[0],
        &output::SaveReq {
            token: 1,
            c: 0,
            t: 0,
            alignment: a,
            bin: 1,
            path: imgs[0].info().path.clone(),
            transforms_only: true
        },
        &|_, _| {}
    )
    .is_err());
}

#[test]
fn rectangular_tracking_and_working_pixel_configs() {
    let (st, _) = bead_series_shape(384, 128);
    let patch = track::PatchConfig {
        nx: 12,
        ny: 4,
        size: 30,
    };
    let (_, s) = track_and_solve(&st, 88.6, patch, &[], true, &|_, _| {}).unwrap();
    assert!((s.axis - 84.6).abs() <= 0.3, "rectangular axis {}", s.axis);
    assert!(s.residual < 0.5, "rectangular residual {}", s.residual);
    let p = track::PatchConfig::default_for(959, 256);
    assert!((60..=150).contains(&p.size));
    assert!(p.nx > p.ny);
    assert_eq!(
        track::PatchConfig::default_for(1024, 1024),
        track::PatchConfig {
            nx: 10,
            ny: 10,
            size: 80
        }
    );
    assert_eq!(
        track::PatchConfig::default_for(2048, 2048),
        track::PatchConfig {
            nx: 10,
            ny: 10,
            size: 160
        }
    );
    for (b, want_size) in [(1, 320), (2, 320), (4, 160), (8, 80)] {
        let p = track::PatchConfig::default_for(8192 / b, 8192 / b);
        assert_eq!(p.size, want_size);
    }
    assert_eq!(auto_bin(3838, 1024), 2);
    assert_eq!(auto_bin(4096, 2048), 2);
    assert_eq!(auto_bin(8192, 8192), 8);
}

#[test]
fn batched_patch_cc_matches_cached_cpu() {
    let Some((dev, _)) = crate::ctf_gpu::device() else {
        return;
    };
    let n = 64;
    let mut seed = 42;
    let pairs: Vec<_> = (0..8)
        .map(|_| {
            let a: Vec<f32> = (0..n * n).map(|_| rng(&mut seed) as f32).collect();
            let b = (0..n * n)
                .map(|i| a[((i / n + 2) % n) * n + (i % n + 3) % n])
                .collect();
            (a, b)
        })
        .collect();
    let gpu =
        crate::ctf_gpu::guarded(|| correlation_gpu::Batch::new(dev, n).correlate(&pairs, 10.0))
            .unwrap()
            .unwrap();
    for ((a, b), g) in pairs.iter().zip(gpu) {
        let c = crate::align::patch_shift(a, b, n, 10.0);
        assert!((c.0[0] - g.0[0]).hypot(c.0[1] - g.0[1]) < 0.01);
        assert!((c.1 - g.1).abs() < 1e-4);
    }
}

#[test]
fn relion_pose_is_the_relion_projection() {
    // RELION 5 projects X to Rz(ZRot)·[cos YTilt·x + sin YTilt·z, y] + shift
    // (its rlnTomoProjX/Y rows); ours is m·R(axis + ρ)·[…] + shift.
    let v = View { file_index: 0, angle: 30.0, residual: 0.0, shift: [3.5, -2.0], mag: 1.0, rotation: 0.7, tilt: 30.4, tilt_set: true, cc: 1.0, contours: 1, flagged: false, excluded: false };
    let a = Alignment { width: 64, height: 64, bin: 1, axis: 84.6, patch: track::PatchConfig { nx: 2, ny: 2, size: 8 }, residual: 0.0, quality: String::new(), views: vec![v.clone()], tracks: track::Tracks { observations: vec![], edges: vec![], points: 0, cc: vec![], counts: vec![], ms: 0.0, cpu_pair_ms: 0.0, gpu_pair_ms: None, backend: String::new() }, ms: 0.0, tilt_offset: 0.0, deform: None };
    let [z, sx, sy] = export::relion_pose(&a, &v, 2.0);
    let x = [10.0, -7.0, 4.0];
    let (s, c) = v.tilt.to_radians().sin_cos();
    let q = [c * x[0] + s * x[2], x[1]];
    let (zs, zc) = z.to_radians().sin_cos();
    let relion = [zc * q[0] - zs * q[1] + sx / 2.0, zs * q[0] + zc * q[1] + sy / 2.0];
    let p = geometry::projection(v.tilt, a.axis + v.rotation);
    let ours: [f64; 2] = std::array::from_fn(|k| (0..3).map(|j| p[k][j] * x[j]).sum::<f64>() + v.shift[k]);
    assert!((relion[0] - ours[0]).abs() < 1e-9 && (relion[1] - ours[1]).abs() < 1e-9, "{relion:?} vs {ours:?}");
}

#[test]
fn phase_flip_turns_the_ctf_into_its_magnitude() {
    // An image seen through sin γ (one defocus, untilted); flipping must give
    // the same image seen through |sin γ|.
    let (n, pixel, df) = (64usize, 4.0, 15000.0);
    let l = crate::ctf::wavelength(300.0);
    let (a, b, w) = (std::f64::consts::PI * l, 0.5 * std::f64::consts::PI * 2.7e7 * l.powi(3), (0.07f64 / (1.0f64 - 0.0049).sqrt()).atan());
    let mut seed = 5;
    let texture: Vec<f32> = (0..n * n).map(|_| rng(&mut seed) as f32).collect();
    let fft = crate::motion::fourier::Cpu::new(n, n);
    let through = |transfer: &dyn Fn(f64) -> f64| {
        let (mut re, mut im) = (texture.clone(), vec![0.0; n * n]);
        fft.transform(&mut re, &mut im, false);
        for i in 0..n * n {
            let (fx, fy) = (crate::motion::sum::freq(i % n, n), crate::motion::sum::freq(i / n, n));
            let k2 = (fx * fx + fy * fy) / (n as f64 * pixel).powi(2);
            let g = transfer(a * df * k2 - b * k2 * k2 + w) as f32;
            re[i] *= g;
            im[i] *= g;
        }
        fft.transform(&mut re, &mut im, true);
        re
    };
    let mut seen = through(&|g| g.sin());
    let want = through(&|g| g.sin().abs());
    ctf::flip(&mut seen, n, n, &ctf::Flip {
        optics: crate::ctf::Optics::of(300.0, 2.7, 0.07),
        df1: df,
        df2: df,
        angle: 0.0,
        theta: 0.0,
        gradient: 0,
        pixel_a: pixel,
        offset: 0.0,
    });
    let err = seen.iter().zip(&want).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>();
    let norm = want.iter().map(|&v| (v as f64).powi(2)).sum::<f64>();
    assert!((err / norm).sqrt() < 1e-4, "relative error {}", (err / norm).sqrt());
}

#[test]
fn depth_and_strip_defocus_make_the_beam_height() {
    // A point at lateral u, depth v (specimen frame) in a view tilted by θ sits
    // at detector d = u cos θ + v sin θ and height h = −u sin θ + v cos θ;
    // strip gradient at d plus the slab's depth term is −gradient·h (pixels → Å).
    for &(u, v, theta, g) in &[(12.0, 5.0, 40.0, 1i8), (-30.0, -8.0, -55.0, -1), (7.0, 20.0, 10.0, 1)] {
        let (s, c) = f64::to_radians(theta).sin_cos();
        let d = u * c + v * s;
        let h = -u * s + v * c;
        let strip = g as f64 * 2.0 * f64::to_radians(theta).tan() * d;
        let total = strip + ctf::depth_defocus(v, theta, g, 2.0);
        assert!((total + g as f64 * 2.0 * h).abs() < 1e-9, "{total} vs {}", -(g as f64) * 2.0 * h);
    }
}

/// Beads at known places in a synthetic series (axis 90°, so the aligned
/// views are the stack itself), reconstructed at bin 2 and bin 4 with
/// `auto::reconstruct_look` (the code `auto::run` uses for the STA look
/// tomogram): the centroid of each bead in the raw volume must equal
/// `scale × look + offset`, and the raw one must sit where the bead was put.
/// Odd output sizes (cropped remainder) and a fractional depth offset are
/// part of it.
fn look_mapping(w: usize, h: usize, thickness: usize, z_offset: f64) {
    let dir = tempfile::tempdir().unwrap();
    let px = 3.0;
    // Beads: physical offsets from the volume's centre in stack pixels, and
    // the depth in the specimen frame (z_offset moves the volume, not them).
    let beads = [[-30.0, -26.0, 4.0], [28.0, -22.0, -9.0], [-26.0, 24.0, 11.0], [30.0, 26.0, -3.0], [0.0, 0.0, 14.0]];
    let sigma = 4.5;
    let angles: Vec<f64> = (-20..=20).map(|i| i as f64 * 3.0).collect();
    let mut data = Vec::new();
    for &a in &angles {
        let (s, c) = a.to_radians().sin_cos();
        let mut v = vec![0f32; w * h];
        for b in &beads {
            let q = [c * b[0] + s * b[2] + (w - 1) as f64 / 2.0, b[1] + (h - 1) as f64 / 2.0];
            for y in 0..h {
                for x in 0..w {
                    let r2 = (x as f64 - q[0]).powi(2) + (y as f64 - q[1]).powi(2);
                    v[y * w + x] += (-r2 / (2.0 * sigma * sigma)).exp() as f32;
                }
            }
        }
        data.extend(v);
    }
    let stack = dir.path().join("beads.mrc").to_string_lossy().into_owned();
    output::write_mrc(&stack, &data, [w, h, angles.len()], px, false).unwrap();
    let mut d = dataset::Dataset::open(&stack, angles.len(), Some(px)).unwrap();
    d.angles = angles.clone();
    d.alignment = Some(Alignment {
        width: w,
        height: h,
        bin: 1,
        axis: 90.0,
        patch: track::PatchConfig { nx: 2, ny: 2, size: 8 },
        residual: 0.0,
        quality: quality(0.0).into(),
        views: angles
            .iter()
            .enumerate()
            .map(|(i, &angle)| View { file_index: i, angle, residual: 0.0, shift: [0.0; 2], mag: 1.0, rotation: 0.0, tilt: angle, tilt_set: true, cc: 1.0, contours: 10, flagged: false, excluded: false })
            .collect(),
        tracks: track::Tracks { observations: vec![], edges: vec![], points: 0, cc: vec![], counts: vec![], ms: 0.0, cpu_pair_ms: 0.0, gpu_pair_ms: None, backend: String::new() },
        ms: 0.0,
        tilt_offset: 0.0,
        deform: None,
    });
    let raw_step = pipeline::ReconStep {
        bin: 2,
        params: Params { thickness, z_offset, backend: "cpu".into(), ..Default::default() },
        halves: false,
        phase_flip: false,
        ctf_3d: false,
        label: None,
    };
    let raw = pipeline::reconstruct(&mut d, &raw_step, &|_, _, _| {}).unwrap().paths.remove(0);
    // A display tomogram the user already has, at the look's binning (the name
    // the look tomogram used to take).
    let display = pipeline::reconstruct(&mut d, &pipeline::ReconStep { bin: 4, ..raw_step.clone() }, &|_, _, _| {}).unwrap().paths.remove(0);
    let display_bytes = std::fs::read(&display).unwrap();
    let (path, look) = auto::reconstruct_look(&mut d, &raw_step, &|_, _, _| {}).unwrap().unwrap();
    assert_eq!(path, look.path);
    // The look has a name of its own, and the display tomogram and its entry survive untouched.
    assert!(look.path.ends_with("beads_wbp_b4_look.mrc") && display.ends_with("beads_wbp_b4.mrc"), "{} {display}", look.path);
    assert_ne!(look.path, display);
    assert!(d.tomograms.iter().any(|t| t.path == display && t.kind == "full"));
    assert!(d.tomograms.iter().any(|t| t.path == look.path));
    assert_eq!(std::fs::read(&display).unwrap(), display_bytes);
    assert_eq!(look.scale, 2.0);
    let (rv, rs, _) = pipeline::load(&raw).unwrap();
    let (lv, ls, _) = pipeline::load(&look.path).unwrap();
    assert_eq!(rs, [w / 2, h / 2, thickness]);
    assert_eq!(ls, [w / 4, h / 4, thickness.div_ceil(2)]);
    // Centroid of the bead near `at` (voxel index, may be fractional).
    let find = |v: &[f32], s: [usize; 3], at: [f64; 3], reach: isize| -> [f64; 3] {
        let at_i = at.map(|x| x.round() as isize);
        let get = |p: [isize; 3]| v[(p[2] as usize * s[1] + p[1] as usize) * s[0] + p[0] as usize];
        let inside = |p: [isize; 3]| (0..3).all(|k| p[k] >= 0 && p[k] < s[k] as isize);
        let mut peak = f32::MIN;
        for z in -reach..=reach {
            for y in -reach..=reach {
                for x in -reach..=reach {
                    let p = [at_i[0] + x, at_i[1] + y, at_i[2] + z];
                    if inside(p) {
                        peak = peak.max(get(p));
                    }
                }
            }
        }
        let (mut sum, mut c) = (0.0, [0.0; 3]);
        for z in -reach - 2..=reach + 2 {
            for y in -reach - 2..=reach + 2 {
                for x in -reach - 2..=reach + 2 {
                    let p = [at_i[0] + x, at_i[1] + y, at_i[2] + z];
                    if inside(p) {
                        let wt = (get(p) - 0.5 * peak).max(0.0) as f64;
                        sum += wt;
                        for k in 0..3 {
                            c[k] += wt * p[k] as f64;
                        }
                    }
                }
            }
        }
        c.map(|x| x / sum)
    };
    let (mut worst_map, mut worst_abs) = (0f64, 0f64);
    for b in &beads {
        // Where the bead should be in the raw volume (bin 2: depth b[2]/2).
        let expect = [b[0] / 2.0 + (rs[0] - 1) as f64 / 2.0, b[1] / 2.0 + (rs[1] - 1) as f64 / 2.0, b[2] / 2.0 + (thickness - 1) as f64 / 2.0 - z_offset];
        let r = find(&rv, rs, expect, 4);
        let l = find(&lv, ls, std::array::from_fn(|k| (expect[k] - look.offset[k]) / look.scale), 3);
        let mapped: [f64; 3] = std::array::from_fn(|k| look.scale * l[k] + look.offset[k]);
        let dm = (0..3).map(|k| (mapped[k] - r[k]).abs()).fold(0.0, f64::max);
        let da = (0..3).map(|k| (r[k] - expect[k]).abs()).fold(0.0, f64::max);
        eprintln!("bead {b:?}: raw {r:.2?} expected {expect:.2?} look {l:.2?} → {mapped:.2?} (map off by {dm:.2}, raw off by {da:.2})");
        worst_map = worst_map.max(dm);
        worst_abs = worst_abs.max(da);
    }
    eprintln!("{w}x{h}x{thickness} z_offset {z_offset}: offset {:?}, worst mapping error {worst_map:.3} raw voxels, raw centroid vs placed {worst_abs:.3}", look.offset);
    assert!(worst_map < 0.3, "mapping off by {worst_map}");
    assert!(worst_abs < 0.5, "raw volume off by {worst_abs}");
}

#[test]
fn look_tomogram_maps_onto_the_raw_one() {
    // Odd sizes after binning (65×63 raw, 32×31 look: the remainder is
    // cropped), thickness 48 and a fractional depth offset.
    look_mapping(130, 126, 48, 3.7);
    // An odd thickness (look rounds up) and the offset the other way.
    look_mapping(128, 128, 49, -2.2);
}

#[test]
fn look_map_of_even_grids_is_half_a_voxel() {
    let g = |bin, n: [usize; 3], z_offset| auto::Grid { bin, n, z_offset };
    let (scale, off) = auto::look_map(g(2, [64, 64, 48], 3.7), g(4, [32, 32, 24], 1.85));
    assert_eq!(scale, 2.0);
    for o in off {
        assert!((o - 0.5).abs() < 1e-12, "{off:?}");
    }
}

#[test]
fn parallel_axis_hypotheses_preserve_geometry_and_progress() {
    let (st,_) = bead_series();
    let patch=track::PatchConfig {nx:4,ny:4,size:30};
    let starts=[88.6,70.0,100.0];
    let serial:Vec<_>=starts.iter().map(|&a|track_and_solve(&st,a,patch,&[],true,&|_,_|{}).unwrap()).collect();
    let progress=std::sync::Mutex::new(vec![]);
    let pool=rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let parallel=pool.install(||axis_trials(&st,&starts,patch,&[],true,&|n,total|progress.lock().unwrap().push((n,total))));
    assert_eq!(*progress.lock().unwrap(),vec![(0,3),(1,3),(2,3),(3,3)]);
    assert_eq!(parallel.len(),serial.len());
    for (parallel,serial) in parallel.into_iter().zip(serial) {
        let (_,a)=parallel.unwrap();let (_,b)=serial;
        assert!((a.axis-b.axis).abs()<0.01,"axis {} vs {}",a.axis,b.axis);
        assert!((a.residual-b.residual).abs()<0.005,"residual {} vs {}",a.residual,b.residual);
    }
}

#[test]
fn mdoc_dose_symmetric_pre_exposure_and_prior_dose() {
    // 1) Dose-symmetric series ordered by DateTime (acquired 0°, +3°, -3°, +6°).
    let text = "\
PixelSpacing = 2.0
[ZValue = 0]
TiltAngle = -3.0
ExposureDose = 3.0
DateTime = 10-Nov-26  12:00:20
[ZValue = 1]
TiltAngle = 0.0
ExposureDose = 3.0
DateTime = 10-Nov-26  12:00:00
[ZValue = 2]
TiltAngle = 3.0
ExposureDose = 3.0
DateTime = 10-Nov-26  12:00:10
[ZValue = 3]
TiltAngle = 6.0
ExposureDose = 3.5
DateTime = 10-Nov-26  12:00:30
";
    let m = geometry::parse_mdoc(text).unwrap();
    assert_eq!(m.pre_exposures, vec![Some(6.0), Some(0.0), Some(3.0), Some(9.0)]);

    // 2) Explicit PriorRecordDose takes precedence directly.
    let text2 = "\
[ZValue = 0]
TiltAngle = 0.0
PriorRecordDose = 1.5
[ZValue = 1]
TiltAngle = 3.0
PriorRecordDose = 4.5
";
    let m2 = geometry::parse_mdoc(text2).unwrap();
    assert_eq!(m2.pre_exposures, vec![Some(1.5), Some(4.5)]);
}

#[test]
fn odd_remainder_binning_matches_output_alignment() {
    let dir = tempfile::tempdir().unwrap();
    let (w, h, nz) = (67usize, 65usize, 3usize);
    let mut frames = vec![0.0f32; w * h * nz];
    for z in 0..nz {
        for y in 0..h {
            for x in 0..w {
                let dx = x as f64 - 33.0;
                let dy = y as f64 - 32.0;
                // Smooth linear ramp + off-center Gaussian peak.
                frames[(z * h + y) * w + x] =
                    (0.1 * x as f64 - 0.07 * y as f64 + 5.0 * (-((dx - 4.3).powi(2) + (dy + 2.7).powi(2)) / 18.0).exp()) as f32;
            }
        }
    }
    let path = dir.path().join("odd.mrc");
    output::write_mrc(path.to_str().unwrap(), &frames, [w, h, nz], 2.0, false).unwrap();
    let img = OpenImage::new(1, crate::formats::open(&path).unwrap(), 1 << 20);
    let angles = [-3.0, 0.0, 3.0];
    let st = read_stack(&img, 0, 0, 2, &angles).unwrap();
    let a = Alignment {
        width: w,
        height: h,
        bin: 2,
        axis: 90.0,
        patch: track::PatchConfig { nx: 2, ny: 2, size: 16 },
        residual: 0.0,
        quality: String::new(),
        views: (0..nz)
            .map(|i| View {
                file_index: i,
                angle: angles[i],
                residual: 0.0,
                shift: [0.0; 2],
                mag: 1.0,
                rotation: 0.0,
                tilt: angles[i],
                tilt_set: true,
                cc: 1.0,
                contours: 4,
                flagged: false,
                excluded: false,
            })
            .collect(),
        tracks: track::Tracks {
            observations: vec![],
            edges: vec![],
            points: 0,
            cc: vec![],
            counts: vec![],
            ms: 0.0,
            cpu_pair_ms: 0.0,
            gpu_pair_ms: None,
            backend: String::new(),
        },
        ms: 0.0,
        tilt_offset: 0.0,
        deform: None,
    };
    let (ali, aw, ah, _) = output::aligned(&img, &a, 2, 0, 0, &|_, _| {}).unwrap();
    assert_eq!((aw, ah), (st.w, st.h));
    let max_diff = st.views[1]
        .iter()
        .zip(&ali[aw * ah..2 * aw * ah])
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-4, "odd-remainder half-pixel mismatch: max_diff={max_diff}");
}

#[test]
fn relion5_export_roundtrip_mag_deform_hand_and_sentinel() {
    let dir = tempfile::tempdir().unwrap();
    let (w, h) = (96usize, 96usize);
    let angles = [-30.0, 3.0, 30.0];
    // View 1 has nominal angle 3.0° leveled to refined tilt 0.0° (tests the 0.0 sentinel fix!).
    let refined_tilts = [-33.0, 0.0, 27.0];
    let mags = [1.018, 1.0, 0.985];
    let shifts = [[4.2, -3.1], [0.0, 0.0], [-3.7, 2.5]];
    let rots = [0.6, 0.0, -0.5];
    // Smooth 3D deformation field active on views 0 and 2.
    let mut coeff = vec![[0.0; 3]; 9];
    // Center control point (ix=1, iy=1) moves by (+2.0, -1.5, +3.0) at s = 1.
    coeff[4] = [2.0, -1.5, 3.0];
    let deform = deform::Field {
        nx: 3,
        ny: 3,
        kt: 1,
        coeff,
        dose_norm: vec![1.0, 0.0, 0.7],
        loo_gain: 0.5,
        eff_dof: 6.0,
    };
    let a = Alignment {
        width: w,
        height: h,
        bin: 1,
        axis: 84.6,
        patch: track::PatchConfig { nx: 2, ny: 2, size: 16 },
        residual: 0.1,
        quality: "<3 px".into(),
        views: (0..3)
            .map(|i| View {
                file_index: i,
                angle: angles[i],
                residual: 0.1,
                shift: shifts[i],
                mag: mags[i],
                rotation: rots[i],
                tilt: refined_tilts[i],
                tilt_set: true,
                cc: 0.9,
                contours: 16,
                flagged: false,
                excluded: false,
            })
            .collect(),
        tracks: track::Tracks {
            observations: vec![],
            edges: vec![],
            points: 0,
            cc: vec![],
            counts: vec![],
            ms: 0.0,
            cpu_pair_ms: 0.0,
            gpu_pair_ms: None,
            backend: String::new(),
        },
        ms: 0.0,
        tilt_offset: -3.0,
        deform: Some(deform),
    };
    // Verify 0.0° refined tilt does NOT revert to nominal 3.0°.
    assert_eq!(a.views[1].refined(), 0.0);

    // Render a single 3D fiducial blob at (x, y, z) = (12.0, -8.0, 0.0) using exact project_raw.
    let pt = [12.0, -8.0, 0.0];
    let cx = (w - 1) as f64 / 2.0;
    let cy = (h - 1) as f64 / 2.0;
    let mut stack = vec![0.0f32; w * h * 3];
    for v_idx in 0..3 {
        let p = a.project_raw(v_idx, pt);
        let q = [p[0] + cx, p[1] + cy];
        for y in 0..h {
            for x in 0..w {
                let r2 = (x as f64 - q[0]).powi(2) + (y as f64 - q[1]).powi(2);
                stack[(v_idx * h + y) * w + x] = (10.0 * (-r2 / 8.0).exp()) as f32;
            }
        }
    }
    let stack_path = dir.path().join("sta.mrc");
    output::write_mrc(stack_path.to_str().unwrap(), &stack, [w, h, 3], 2.0, false).unwrap();

    for &(grad, want_hand) in &[(1i8, "-1"), (-1i8, "1")] {
        let out_dir = dir.path().join(format!("out_{grad}"));
        std::fs::create_dir_all(&out_dir).unwrap();
        let mut d = dataset::Dataset::open(&stack_path.to_string_lossy(), angles.len(), Some(2.0)).unwrap();
        d.angles = angles.to_vec();
        d.pre_exposure = vec![12.0, 0.0, 6.0];
        d.axis_hint = Some(84.6);
        d.optics = dataset::Optics { kv: 300.0, cs_mm: 2.7, amplitude: 0.07, pixel_a: Some(2.0) };
        d.alignment = Some(a.clone());
        d.ctf = Some(dataset::Ctf {
            gradient: grad,
            gradient_confidence: 5.0,
            pretilt_x: 0.0,
            tilts: (0..3)
                .map(|z| dataset::TiltCtf {
                    z,
                    df1: 30000.0,
                    df2: 30000.0,
                    angle: 0.0,
                    fit_res: 6.0,
                    score: 0.3,
                    estimated: false,
                })
                .collect(),
        });
        let files = export::run(&d, "relion5", out_dir.to_str().unwrap(), 1, &|_, _| {}).unwrap();
        let global_star = std::fs::read_to_string(&files[0]).unwrap();
        let series_star = std::fs::read_to_string(&files[1]).unwrap();
        assert!(global_star.contains(&format!("  {want_hand}  optics1")), "hand check failed: {global_star}");
        assert!(series_star.contains("12.000") && series_star.contains("6.000"), "pre_exposure missing: {series_star}");
        // Verify view 1 kept YTilt = 0.000 (not reverted to 3.000).
        let row1 = series_star.lines().find(|l| l.contains("_001_3.0.mrc")).unwrap();
        let cols: Vec<&str> = row1.split_whitespace().collect();
        assert_eq!(cols[9], "0.000", "view 1 YTilt reverted: {row1}");

        // Check that in exported frame 0 (mag=1.018 + 3D doming), RELION's rigid pose
        // hits the exact blob centroid in the exported MRC frame!
        let f0_path = out_dir.join("sta_relion5/frames/sta_000_-30.0.mrc");
        let f0 = OpenImage::new(2, crate::formats::open(&f0_path).unwrap(), 1 << 20);
        let plane = &f0.page(0).unwrap()[0];
        let (mut sx_c, mut sy_c, mut sw) = (0.0, 0.0, 0.0);
        for y in 0..h {
            for x in 0..w {
                let v = plane.data.get_f64(y * w + x);
                if v > 2.0 {
                    sx_c += x as f64 * v;
                    sy_c += y as f64 * v;
                    sw += v;
                }
            }
        }
        let got = [sx_c / sw - cx, sy_c / sw - cy];
        let [zrot, rx, ry] = export::relion_pose(&a, &a.views[0], 2.0);
        let (st, ct) = a.views[0].refined().to_radians().sin_cos();
        let q = [ct * pt[0] + st * pt[2], pt[1]];
        let (zs, zc) = zrot.to_radians().sin_cos();
        let want = [zc * q[0] - zs * q[1] + rx / 2.0, zs * q[0] + zc * q[1] + ry / 2.0];
        let err = (got[0] - want[0]).hypot(got[1] - want[1]);
        assert!(err < 0.25, "RELION-5 residual warp error {err:.3} px: got {got:?} vs want {want:?}");
    }
}

#[test]
fn tilted_thick_lamella_plane_affine_and_smooth_spline_ba() {
    let (w, h) = (256usize, 128usize);
    let mut seed = 987654321u64;
    let angles: Vec<f64> = (-20..=20).map(|i| i as f64 * 3.0).collect(); // n=41 (triggers old orphan stub!)
    let p_slope = 12.0f64.to_radians().tan();
    let q_slope = 0.08;
    let mut beads = Vec::new();
    for iy in 0..4 {
        for ix in 0..8 {
            let x = (ix as f64 + 0.5) * 32.0 - w as f64 / 2.0 + (rng(&mut seed) - 0.5) * 4.0;
            let y = (iy as f64 + 0.5) * 32.0 - h as f64 / 2.0 + (rng(&mut seed) - 0.5) * 4.0;
            let z = p_slope * x + q_slope * y + (rng(&mut seed) - 0.5) * 8.0;
            beads.push(([x, y, z], 2.0 + rng(&mut seed)));
        }
    }
    let shifts: Vec<[f64; 2]> = angles
        .iter()
        .map(|&a| if a == 0.0 { [0.0; 2] } else { [(rng(&mut seed) - 0.5) * 4.0, (rng(&mut seed) - 0.5) * 4.0] })
        .collect();
    let mut views = Vec::new();
    for (i, &a) in angles.iter().enumerate() {
        let rot = 0.03 * (i as f64 - 20.0);
        let p = geometry::projection(a, 84.6 + rot);
        let mut v = vec![0.0f32; w * h];
        for (x, amp) in &beads {
            let q: [f64; 2] = std::array::from_fn(|k| {
                (0..3).map(|j| p[k][j] * x[j]).sum::<f64>() + ([w, h][k] - 1) as f64 / 2.0 + shifts[i][k]
            });
            for y in (q[1] as isize - 7).max(0)..(q[1] as isize + 8).min(h as isize) {
                for x in (q[0] as isize - 7).max(0)..(q[0] as isize + 8).min(w as isize) {
                    let r2 = (x as f64 - q[0]).powi(2) + (y as f64 - q[1]).powi(2);
                    v[y as usize * w + x as usize] += (amp * (-r2 / 5.0).exp()) as f32;
                }
            }
        }
        for val in &mut v {
            *val += ((rng(&mut seed) - 0.5) * 0.03) as f32;
        }
        views.push(v);
    }
    let st = Stack { w, h, views, angles, file_order: (0..41).collect() };
    let plane = track::Plane { tilt_x_deg: 12.0, y_slope: 0.08, thickness_px: 10.0 };
    let patch = track::PatchConfig { nx: 8, ny: 4, size: 30 };
    let (tr, rigid) = track_and_solve_plane(&st, 87.5, patch, &[], plane, true, &|_, _| {}).unwrap();
    assert!((rigid.axis - 84.6).abs() < 0.25, "tilted lamella axis {}", rigid.axis);
    // Solve with default_for(41) (g = 5, which previously created orphan 1-view stub on view 40!).
    let groups = model::Groups::default_for(41);
    let spline = model::solve(&tr, &st.angles, rigid.axis, groups).unwrap();
    assert!(model::plausible(&spline), "smooth spline must stay plausible on n=41 (no orphan stub blowup)");
    assert!(spline.residual < rigid.residual, "spline {} vs rigid {}", spline.residual, rigid.residual);
    assert!(spline.residual < 0.15, "tilted lamella spline residual {}", spline.residual);
}

#[test]
fn loo_1d_operator_matches_3d_wbp_and_edge_cases() {
    let (w, h, z) = (64usize, 48usize, 24usize);
    let angles: Vec<f64> = (-10..=10).map(|i| i as f64 * 6.0).collect();
    let g = Geometry::new(w, z, &angles, 0.0).unwrap();
    let mut vol = vec![0.0f32; w * h * z];
    for &(bx, by, bz, r) in &[(22.0, 18.0, 9.0, 3.0), (42.0, 30.0, 15.0, 3.5), (32.0, 24.0, 12.0, 2.5)] {
        for k in 0..z {
            for y in 0..h {
                for x in 0..w {
                    let r2 = (x as f64 - bx).powi(2) + (y as f64 - by).powi(2) + (k as f64 - bz).powi(2);
                    vol[(k * h + y) * w + x] += (-r2 / (2.0 * r * r)).exp() as f32;
                }
            }
        }
    }
    // Forward project to build aligned stack [view][y][x].
    let mut stack = vec![0.0f32; angles.len() * w * h];
    for y in 0..h {
        let slice: Vec<f32> = (0..z).flat_map(|k| vol[(k * h + y) * w..(k * h + y + 1) * w].iter().copied()).collect();
        let sino = recon::forward(&g, &slice);
        for v in 0..angles.len() {
            stack[(v * h + y) * w..(v * h + y + 1) * w].copy_from_slice(&sino[v * w..(v + 1) * w]);
        }
    }
    let proj_op = quality::LooProjector::new(&stack, w, h, &angles).unwrap();
    for &target in &[2usize, 10, 16] {
        // 1D operator LOO projection.
        let p1d = proj_op.project_loo(target, z as f64, 0.0, None);
        // Full 3D WBP LOO + forward project reference.
        let other_angles: Vec<f64> = angles.iter().enumerate().filter(|&(i, _)| i != target).map(|(_, &a)| a).collect();
        let other_stack: Vec<f32> = (0..angles.len())
            .filter(|&i| i != target)
            .flat_map(|i| stack[i * w * h..(i + 1) * w * h].iter().copied())
            .collect();
        let g_loo = Geometry::new(w, z, &other_angles, 0.0).unwrap();
        let views = recon::Views { data: &other_stack, w, h, views: other_angles.len() };
        let p = Params { thickness: z, method: Method::Wbp, backend: "cpu".into(), ..Default::default() };
        let mut vol3d = vec![0.0f32; w * h * z];
        recon::reconstruct(&views, &g_loo, &p, &mut |y0, n, slab| {
            for yy in 0..n {
                for kk in 0..z {
                    let dst = (kk * h + y0 + yy) * w;
                    vol3d[dst..dst + w].copy_from_slice(&slab[(yy * z + kk) * w..(yy * z + kk + 1) * w]);
                }
            }
            Ok(())
        }, &|_, _| {}).unwrap();
        let p3d = quality::project(&vol3d, w, h, z, angles[target], 0.0).unwrap();
        let cc = corr(&p1d, &p3d);
        assert!(cc > 0.985, "1D LOO vs 3D WBP correlation too low at tilt {}°: cc={cc:.4}", angles[target]);
    }

    // Verify spread_views and HeldOut::better edge-case safety.
    let empty_a = Alignment {
        width: 16, height: 16, bin: 1, axis: 90.0,
        patch: track::PatchConfig { nx: 2, ny: 2, size: 8 },
        residual: 0.0, quality: String::new(), views: vec![],
        tracks: track::Tracks { observations: vec![], edges: vec![], points: 0, cc: vec![], counts: vec![], ms: 0.0, cpu_pair_ms: 0.0, gpu_pair_ms: None, backend: String::new() },
        ms: 0.0, tilt_offset: 0.0, deform: None,
    };
    assert!(quality::spread_views(&empty_a, 6, &[]).is_empty());
    let h1 = quality::HeldOut { resolution_a: 20.0, frc: 0.5, views: vec![0], per_view: vec![0.5] };
    let h2 = quality::HeldOut { resolution_a: 25.0, frc: 0.4, views: vec![0], per_view: vec![0.4] };
    let (_, se) = h1.better(&h2);
    assert!(!se.is_finite(), "1 common view must not report finite/zero SE");
}

#[test]
fn bad_view_coasting_and_self_loo_detection() {
    let dir = tempfile::tempdir().unwrap();
    let (mut st, _) = bead_series();
    // Corrupt view 24 (+12°) with pure high-amplitude noise!
    let bad_view = 24usize;
    let mut seed = 11223344u64;
    for v in &mut st.views[bad_view] {
        *v = ((rng(&mut seed) - 0.5) * 8.0) as f32;
    }
    let patch = track::PatchConfig { nx: 4, ny: 4, size: 30 };
    let (tr, s) = track_and_solve(&st, 87.0, patch, &[], true, &|_, _| {}).unwrap();
    // Downstream views after the corrupted view must still be tracked via coasting!
    assert!(tr.counts[bad_view + 2] >= 10, "coasting failed after bad view: {:?}", tr.counts);
    assert!((s.axis - 84.6).abs() < 0.3, "axis corrupted by bad view: {}", s.axis);

    // Save stack to disk and check that self-LOO coherent-wedge FRC flags view 24 as the worst view!
    let n = st.views.len();
    let mut ordered = vec![0.0f32; n * st.w * st.h];
    for (i, &fi) in st.file_order.iter().enumerate() {
        ordered[fi * st.w * st.h..(fi + 1) * st.w * st.h].copy_from_slice(&st.views[i]);
    }
    let path = dir.path().join("badview.mrc");
    output::write_mrc(path.to_str().unwrap(), &ordered, [st.w, st.h, n], 4.0, false).unwrap();
    let img = OpenImage::new(3, crate::formats::open(&path).unwrap(), 1 << 20);
    let al = Alignment {
        width: st.w,
        height: st.h,
        bin: 1,
        axis: s.axis,
        patch,
        residual: s.residual,
        quality: quality(s.residual).into(),
        views: (0..n)
            .map(|i| View {
                file_index: st.file_order[i],
                angle: st.angles[i],
                residual: s.per_view[i],
                shift: s.shifts[i],
                mag: s.magnifications[i],
                rotation: s.rotations[i],
                tilt: st.angles[i] + s.tilts[i],
                tilt_set: true,
                cc: tr.cc[i],
                contours: tr.counts[i],
                flagged: false,
                excluded: false,
            })
            .collect(),
        tracks: tr,
        ms: 0.0,
        tilt_offset: 0.0,
        deform: None,
    };
    let scores = quality::per_view_loo_scores(&img, &al, None, 1, 24, 0.0).unwrap();
    let worst = scores
        .iter()
        .min_by(|a, b| a.2.total_cmp(&b.2))
        .unwrap();
    assert_eq!(worst.0, st.file_order[bad_view], "self-LOO did not flag corrupted view #1: worst={worst:?}");
}

#[test]
fn dose_symmetric_3d_doming_deformation_and_rigid_rejection() {
    let (w, h) = (1024usize, 1024usize);
    let angles: Vec<f64> = (-10..=10).map(|i| i as f64 * 6.0).collect();
    // Dose-symmetric cumulative pre-exposure.
    let pre: Vec<f64> = angles.iter().map(|a| a.abs() * 1.5).collect();
    let dose_norm = deform::dose_coords(&angles, &pre);

    // True smooth 3D doming + lateral stretch growing with √(D/D_max).
    let true_disp = |xi: f64, eta: f64, s: f64| -> [f64; 3] {
        let dome = 1.0 - 0.75 * (xi * xi + eta * eta);
        [2.2 * xi * s, -1.8 * eta * s, 5.0 * dome * s]
    };

    let mut seed = 555666777u64;
    let gauss = |sd: &mut u64| -> f64 {
        // Sum of 6 uniforms -> approx N(0, 0.5).
        ((0..6).map(|_| rng(sd) - 0.5).sum::<f64>()) * 1.414
    };

    let mut obs = Vec::new();
    let grid = [-0.75, -0.375, 0.0, 0.375, 0.75];
    for (v, &ang) in angles.iter().enumerate() {
        let (st, ct) = ang.to_radians().sin_cos();
        let s = dose_norm[v];
        for &eta in &grid {
            for &xi in &grid {
                let d = true_disp(xi, eta, s);
                let u = xi * (w as f64 * 0.5) * ct;
                let vv = eta * (h as f64 * 0.5);
                let mut du = ct * d[0] + st * d[2] + 0.25 * gauss(&mut seed);
                let mut dv = d[1] + 0.25 * gauss(&mut seed);
                // Inject 5% gross outlier patches (+12 px).
                if rng(&mut seed) < 0.05 {
                    du += 12.0;
                    dv -= 9.0;
                }
                obs.push(deform::LocalObs {
                    view: v,
                    file_index: v,
                    uv: [u, vv],
                    theta: ang,
                    shift: [du, dv],
                    cc: 0.45,
                    curv: [0.02, 0.0, 0.02],
                });
            }
        }
    }
    let field = deform::fit(&obs, w, h, &dose_norm).expect("must recover genuine 3D doming");
    assert!(field.loo_gain > 0.35, "loo_gain too small: {}", field.loo_gain);

    // Evaluate held-out prediction accuracy at off-grid coordinates.
    let (mut sq_fit, mut sq_zero, mut cnt) = (0.0, 0.0, 0usize);
    for (v, &ang) in angles.iter().enumerate() {
        let (st, ct) = ang.to_radians().sin_cos();
        let s = dose_norm[v];
        for &eta in &[-0.6, -0.2, 0.2, 0.6] {
            for &xi in &[-0.6, -0.2, 0.2, 0.6] {
                let d_true = true_disp(xi, eta, s);
                let want = [ct * d_true[0] + st * d_true[2], d_true[1]];
                let u = xi * (w as f64 * 0.5) * ct;
                let vv = eta * (h as f64 * 0.5);
                let got = field.projected_shift(u, vv, ang, w, h, v);
                sq_fit += (got[0] - want[0]).powi(2) + (got[1] - want[1]).powi(2);
                sq_zero += want[0].powi(2) + want[1].powi(2);
                cnt += 1;
            }
        }
    }
    let rmse_fit = (sq_fit / cnt as f64).sqrt();
    let rmse_zero = (sq_zero / cnt as f64).sqrt();
    assert!(rmse_fit < 0.35 && rmse_fit < 0.25 * rmse_zero, "doming RMSE {rmse_fit:.3} vs zero {rmse_zero:.3}");

    // Negative control: pure zero-mean noise on a rigid specimen MUST be rejected by LOO-CV!
    let mut noise_obs = Vec::new();
    for (v, &ang) in angles.iter().enumerate() {
        let (_, ct) = ang.to_radians().sin_cos();
        for &eta in &grid {
            for &xi in &grid {
                noise_obs.push(deform::LocalObs {
                    view: v,
                    file_index: v,
                    uv: [xi * (w as f64 * 0.5) * ct, eta * (h as f64 * 0.5)],
                    theta: ang,
                    shift: [0.5 * gauss(&mut seed), 0.5 * gauss(&mut seed)],
                    cc: 0.45,
                    curv: [0.02, 0.0, 0.02],
                });
            }
        }
    }
    assert!(deform::fit(&noise_obs, w, h, &dose_norm).is_none(), "LOO-CV must reject pure noise on rigid specimen");
}

#[test]
fn refine_square_detector_and_3d_gauge() {
    let (w, h) = (128usize, 128usize);
    let mut seed = 424242u64;
    let base: Vec<f32> = (0..w * h).map(|_| (rng(&mut seed) - 0.5) as f32).collect();
    let blur = |x: f64, y: f64| -> f32 {
        let mut s = 0.0;
        for dy in -1..=1 {
            for dx in -1..=1 {
                let xx = (x + dx as f64).rem_euclid(w as f64);
                let yy = (y + dy as f64).rem_euclid(h as f64);
                s += track::sample(&base, w, h, xx.min((w - 1) as f64), yy.min((h - 1) as f64));
            }
        }
        s
    };
    let proj: Vec<f32> = (0..w * h).map(|i| blur((i % w) as f64, (i / w) as f64)).collect();
    let view: Vec<f32> = (0..w * h).map(|i| blur((i % w) as f64 - 2.4, (i / w) as f64 + 1.7)).collect();
    let patches = refine::measure_patches(&proj, &view, w, h, 0.0);
    assert!(patches.len() >= 4, "square detector must produce multiple overlapping patches, got {}", patches.len());
    let d = refine::offset(&proj, &view, w, h).unwrap();
    assert!((d[0] - 2.4).abs() < 0.2 && (d[1] + 1.7).abs() < 0.2, "got {d:?}");
}

#[test]
fn ba_tracks_3d_doming_recovery_and_rigid_rejection() {
    let (w, h) = (1024usize, 1024usize);
    let angles: Vec<f64> = (-10..=10).map(|i| i as f64 * 5.0).collect(); // 21 views, -50°..+50°
    let nv = angles.len();
    let pre_exp: Vec<f64> = angles.iter().map(|a| a.abs() * 2.0).collect();
    let dose_norm = deform::dose_coords(&angles, &pre_exp);
    let mut seed = 135792468u64;
    let gauss = |s: &mut u64| -> f64 {
        let u1 = rng(s).max(1e-12);
        let u2 = rng(s);
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    };

    let make_alignment = |doming: bool, seed: &mut u64| -> Alignment {
        let mut obs = Vec::new();
        let mut pts = 0usize;
        for gy in -2..=2 {
            for gx in -2..=2 {
                let x = gx as f64 * 165.0;
                let y = gy as f64 * 165.0;
                let z = (rng(seed) - 0.5) * 60.0;
                let xi = x / (w as f64 * 0.5);
                let eta = y / (h as f64 * 0.5);
                let dome = 1.0 - 0.8 * (xi * xi + eta * eta);
                for (v, &ang) in angles.iter().enumerate() {
                    let (st, ct) = ang.to_radians().sin_cos();
                    let s = dose_norm[v];
                    let (dx, dy, dz) = if doming {
                        (3.0 * xi * s, -2.5 * eta * s, 5.0 * dome * s)
                    } else {
                        (0.0, 0.0, 0.0)
                    };
                    let u = ct * (x + dx) + st * (z + dz) + 0.3 * gauss(seed);
                    let vv = y + dy + 0.3 * gauss(seed);
                    obs.push(track::Observation { view: v, point: pts, xy: [u, vv], cc: 0.7 });
                }
                pts += 1;
            }
        }
        Alignment {
            width: w,
            height: h,
            bin: 1,
            axis: 90.0,
            patch: track::PatchConfig { nx: 5, ny: 5, size: 64 },
            residual: 2.0,
            quality: "<3 px".into(),
            views: (0..nv)
                .map(|i| View {
                    file_index: i,
                    angle: angles[i],
                    residual: 2.0,
                    shift: [0.0; 2],
                    mag: 1.0,
                    rotation: 0.0,
                    tilt: angles[i],
                    tilt_set: true,
                    cc: 0.7,
                    contours: pts,
                    flagged: false,
                    excluded: false,
                })
                .collect(),
            tracks: track::Tracks {
                observations: obs,
                edges: vec![],
                points: pts,
                cc: vec![0.7; nv],
                counts: vec![pts; nv],
                ms: 0.0,
                cpu_pair_ms: 0.0,
                gpu_pair_ms: None,
                backend: "cpu".into(),
            },
            ms: 0.0,
            tilt_offset: 0.0,
            deform: None,
        }
    };

    // 1) Genuine 5 px 3D doming: full-tilt Schur-complement BA must recover it and drop residual > 3×!
    let mut a_dome = make_alignment(true, &mut seed);
    let (res_before, _) = deform::track_reprojection_residual(&a_dome).unwrap();
    let field = deform::fit_from_tracks(&a_dome, &dose_norm)
        .expect("full-tilt BA Schur solver must recover 5 px 3D doming");
    let peak = deform::peak_displacement(&field);
    assert!(peak > 3.5 && peak < 8.5, "unexpected peak doming displacement: {peak:.2} px");
    a_dome.deform = Some(field);
    let (res_after, _) = deform::track_reprojection_residual(&a_dome).unwrap();
    // Noise floor of 2D N(0, 0.3) Rayleigh errors is 0.3 * sqrt(pi/2) = 0.376 px.
    assert!(
        res_after < 0.42 && res_after < 0.75 * res_before,
        "post-deform track residual must reach noise floor: {res_before:.3} -> {res_after:.3} px"
    );

    // 2) Pure noise on rigid tracks: 5-fold view CV must strictly reject deformation!
    let a_rigid = make_alignment(false, &mut seed);
    assert!(
        deform::fit_from_tracks(&a_rigid, &dose_norm).is_none(),
        "5-fold view CV must reject pure noise on rigid tracks"
    );
}
