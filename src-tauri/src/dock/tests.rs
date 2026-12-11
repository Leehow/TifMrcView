//! P0 Hard Verification Suite (`T1`, `T5-lite`, `T7`, CPU bitwise determinism).

use std::io::Write;
use std::path::Path;

use crate::labels::Labels;

use super::domain::{DomainSpec, SurfaceSide};
use super::evidence::TransferModel;
use super::frame::{rot_axis_angle, GridFrame, RigidPose};
use super::io::write_dock_mmcif_assembly;
use super::template::{evaluate_feasibility, prepare_model, rasterize_atoms_rotated, ModelPrepOpts};

/// Writes a synthetic chiral off-origin L-shaped PDB (non-planar 3D asymmetric atoms so chirality &
/// all 6 rigid DOFs are uniquely defined!).
fn write_chiral_pdb(path: &Path, offset_a: [f64; 3], scale: f64) {
    // 24 atoms forming an asymmetric 3D chiral L-bracket with a side arm (distinct along X, Y, Z)
    let mut pts: Vec<[f64; 3]> = Vec::new();
    for i in 0..8 {
        pts.push([i as f64 * 3.5 * scale, 0.0, 0.0]);
    }
    for j in 1..6 {
        pts.push([0.0, j as f64 * 3.5 * scale, 0.0]);
    }
    for k in 1..4 {
        pts.push([0.0, 0.0, k as f64 * 3.5 * scale]);
    }
    // Extra chiral knob breaking mirror symmetry
    pts.push([14.0 * scale, 7.0 * scale, 5.0 * scale]);
    pts.push([17.5 * scale, 7.0 * scale, 5.0 * scale]);
    pts.push([14.0 * scale, 10.5 * scale, 5.0 * scale]);

    let mut f = std::fs::File::create(path).unwrap();
    for (idx, p) in pts.iter().enumerate() {
        let x = p[0] + offset_a[0];
        let y = p[1] + offset_a[1];
        let z = p[2] + offset_a[2];
        writeln!(
            f,
            "ATOM  {:5}  CA  ALA A{:4}    {:8.3}{:8.3}{:8.3}  1.00 20.00           C",
            idx + 1,
            idx + 1,
            x,
            y,
            z
        )
        .unwrap();
    }
    writeln!(f, "END").unwrap();
}

/// Builds a synthetic 256-byte MRC2014 header for unit testing axis order, oblique cell & origin rules.
fn write_mrc_header_file(
    path: &Path,
    dims: [i32; 3],
    nstart: [i32; 3],
    apix: [f32; 3],
    angles: [f32; 3],
    mapcrs: [i32; 3],
    origin: [f32; 3],
) {
    let mut h = [0u8; 1024];
    let wi = |buf: &mut [u8], off: usize, v: i32| buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    let wf = |buf: &mut [u8], off: usize, v: f32| buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    wi(&mut h, 0, dims[0]);
    wi(&mut h, 4, dims[1]);
    wi(&mut h, 8, dims[2]);
    wi(&mut h, 12, 2); // float32
    wi(&mut h, 16, nstart[0]);
    wi(&mut h, 20, nstart[1]);
    wi(&mut h, 24, nstart[2]);
    wi(&mut h, 28, dims[0]);
    wi(&mut h, 32, dims[1]);
    wi(&mut h, 36, dims[2]);
    wf(&mut h, 40, dims[0] as f32 * apix[0]);
    wf(&mut h, 44, dims[1] as f32 * apix[1]);
    wf(&mut h, 48, dims[2] as f32 * apix[2]);
    wf(&mut h, 52, angles[0]);
    wf(&mut h, 56, angles[1]);
    wf(&mut h, 60, angles[2]);
    wi(&mut h, 64, mapcrs[0]);
    wi(&mut h, 68, mapcrs[1]);
    wi(&mut h, 72, mapcrs[2]);
    wf(&mut h, 196, origin[0]);
    wf(&mut h, 200, origin[1]);
    wf(&mut h, 204, origin[2]);
    h[208..212].copy_from_slice(b"MAP ");
    h[212] = 0x44;
    h[213] = 0x41;
    std::fs::write(path, h).unwrap();
}

#[test]
fn t1b_mrc_axis_permutations_oblique_and_origin_conflict() {
    let dir = tempfile::tempdir().unwrap();
    // 1. All 5 non-canonical MAPC/MAPR/MAPS permutations MUST be explicitly rejected in P0!
    for perm in [[2, 1, 3], [1, 3, 2], [2, 3, 1], [3, 1, 2], [3, 2, 1]] {
        let p = dir.path().join(format!("perm_{}_{}_{}.mrc", perm[0], perm[1], perm[2]));
        write_mrc_header_file(&p, [16, 16, 16], [0, 0, 0], [5.0, 5.0, 5.0], [90.0; 3], perm, [0.0; 3]);
        let err = GridFrame::from_mrc_header(&p, None).unwrap_err().to_string();
        assert!(err.contains("E_FRAME_UNSUPPORTED_AXIS_ORDER"), "unexpected err for {perm:?}: {err}");
    }
    // 2. Oblique unit cell MUST be explicitly rejected!
    let pob = dir.path().join("oblique.mrc");
    write_mrc_header_file(&pob, [16, 16, 16], [0, 0, 0], [5.0, 5.0, 5.0], [90.0, 95.0, 90.0], [1, 2, 3], [0.0; 3]);
    let err_ob = GridFrame::from_mrc_header(&pob, None).unwrap_err().to_string();
    assert!(err_ob.contains("E_FRAME_OBLIQUE_CELL"), "unexpected oblique err: {err_ob}");

    // 3. Canonical (1,2,3) with conflicting ORIGIN vs NSTART surfaces warning and uses MRC2014 ORIGIN
    let pconf = dir.path().join("conflict.mrc");
    write_mrc_header_file(&pconf, [16, 16, 16], [10, 20, 30], [4.0, 5.0, 6.0], [90.0; 3], [1, 2, 3], [100.0, 200.0, 300.0]);
    let (fr, audit) = GridFrame::from_mrc_header(&pconf, None).unwrap();
    assert_eq!(fr.apix_a, [4.0, 5.0, 6.0]);
    assert_eq!(fr.origin_a, [100.0, 200.0, 300.0]);
    assert!(audit.origin_conflict.is_some(), "expected origin_conflict warning");
}

#[test]
fn t1a_complete_block_binning_odd_roi_sentinel_and_off_origin_chiral_recovery() {
    // 1. Odd interior ROI [1..6) binned by 2 MUST yield 2 complete blocks [1,2] & [3,4] and NEVER read sentinel at x=5 or x=6!
    let frame = GridFrame::new([12, 12, 12], [4.0, 5.0, 6.0], [120.0, -45.0, 30.0], true, "test").unwrap();
    let mut vol = vec![2.0f32; 12 * 12 * 12];
    // Plant bright sentinel immediately outside complete blocks at x=5 (odd leftover inside [1,6)) and x=6 (outside ROI)!
    for z in 0..12 {
        for y in 0..12 {
            vol[(z * 12 + y) * 12 + 5] = 1.0e6;
            vol[(z * 12 + y) * 12 + 6] = 1.0e6;
        }
    }
    let (binned, bframe) = frame.extract_complete_binned_roi(&vol, [1, 1, 1, 6, 6, 6], [2, 2, 2]).unwrap();
    assert_eq!(bframe.dims, [2, 2, 2]);
    assert!(binned.iter().all(|&v| (v - 2.0).abs() < 1e-5), "odd ROI bin leaked sentinel value!");
    // Independent known world center of bin-0 block covering native indices {1, 2} => native center 1.5!
    let w0 = bframe.voxel_to_world_a([0.0, 0.0, 0.0]);
    let expected_w0 = frame.voxel_to_world_a([1.5, 1.5, 1.5]);
    for k in 0..3 {
        assert!((w0[k] - expected_w0[k]).abs() < 1e-9, "binned origin center mismatch axis {k}");
    }

    // 2. Off-origin chiral model implanted at known pose -> anchor scan recovers exact world center & det=+1!
    let dir = tempfile::tempdir().unwrap();
    let pdb = dir.path().join("chiral.pdb");
    write_chiral_pdb(&pdb, [300.0, -150.0, 80.0], 1.0);
    let model = prepare_model(&pdb, &ModelPrepOpts::default()).unwrap();

    let vframe = GridFrame::new([32, 32, 32], [5.0, 5.0, 5.0], [50.0, 60.0, 70.0], true, "test").unwrap();
    let gt_rot = rot_axis_angle([0.3, 0.7, 0.65], 0.85);
    let gt_center_a = vframe.voxel_to_world_a([16.0, 15.0, 17.0]);
    let gt_pose = RigidPose::from_rot_and_anchor(gt_rot, model.ref_point_a, gt_center_a).unwrap();

    // Synthesize dark cryo-ET volume containing ONLY this rotated chiral model at gt_center_a!
    let sim = rasterize_atoms_rotated(&model, &gt_rot, [32, 32, 32], [5.0, 5.0, 5.0], 12.0, [1, 1, 1]);
    let mut synth_vol = vec![0.0f32; 32 * 32 * 32];
    for z in 0..32 {
        for y in 0..32 {
            for x in 0..32 {
                // Place box center (15.5) at (16, 15, 17)
                let sx = x as isize;
                let sy = y as isize + 1;
                let sz = z as isize - 1;
                if (0..32).contains(&sx) && (0..32).contains(&sy) && (0..32).contains(&sz) {
                    synth_vol[(z * 32 + y) * 32 + x] = -sim[((sz as usize) * 32 + sy as usize) * 32 + sx as usize];
                }
            }
        }
    }

    let transfer = TransferModel {
        tilts_deg: [-90.0, 90.0],
        tilt_axis_deg: 0.0,
        tilt_assumed: false,
        resolution_a: 12.0,
        resolution_assumed: false,
        polarity_sign: -1.0,
        polarity_source: "test_dark".into(),
    };
    let mut dom = DomainSpec::default();
    dom.kind = "anchor".into();
    dom.at_a = Some(vframe.voxel_to_world_a([16.0, 15.0, 17.0]));
    dom.spin_step_deg = Some(25.0);

    let (_feas, out1) = super::run_in_memory(&synth_vol, vframe.clone(), None, &model, &transfer, &dom, "C1", 3, false).unwrap();
    let (_feas2, out2) = super::run_in_memory(&synth_vol, vframe.clone(), None, &model, &transfer, &dom, "C1", 3, false).unwrap();
    assert!(!out1.candidates.is_empty());
    let best = &out1.candidates[0];
    // Bitwise CPU reproducibility check
    assert_eq!(best.score.to_bits(), out2.candidates[0].score.to_bits());
    assert_eq!(best.pose.trans_a, out2.candidates[0].pose.trans_a);

    assert!(best.score > 0.85, "expected strong synthetic chiral recovery, got {}", best.score);
    let rec_center = best.pose.transform_point(model.ref_point_a);
    let pos_err = ((rec_center[0] - gt_center_a[0]).powi(2)
        + (rec_center[1] - gt_center_a[1]).powi(2)
        + (rec_center[2] - gt_center_a[2]).powi(2))
    .sqrt();
    assert!(pos_err < 4.5, "recovered center error {pos_err:.2} Å too large");
    assert!(super::frame::det3(&best.pose.rot_mat3()) > 0.999, "pose must stay right-handed det=+1");
    let _ = gt_pose;
}

#[test]
fn t5_lite_anti_membrane_magnet_empty_wall_vs_implanted_bridge() {
    let dir = tempfile::tempdir().unwrap();
    let pdb = dir.path().join("bridge.pdb");
    write_chiral_pdb(&pdb, [0.0, 0.0, 0.0], 1.1);
    let model = prepare_model(&pdb, &ModelPrepOpts::default()).unwrap();

    // 48^3 tomogram at 8 Å/px with a strong dark lipid bilayer wall at z = 24
    let n = 48usize;
    let apix = 8.0f64;
    let frame = GridFrame::new([n, n, n], [apix; 3], [0.0; 3], true, "test").unwrap();

    let mut empty_wall = vec![0.0f32; n * n * n];
    let mut labels = Labels::new(n, n, n);
    let mut sl_mem = vec![0u16; n * n];
    for y in 4..n - 4 {
        for x in 4..n - 4 {
            sl_mem[y * n + x] = 1;
        }
    }
    labels.apply_classes(&[(24, sl_mem)], 0);

    for z in 0..n {
        let dz_a = (z as f64 - 24.0) * apix;
        // Strong bilayer headgroup double-sheet at ±14 Å (dark = negative!)
        let wall_val = -5.0 * ((-0.5 * ((dz_a - 14.0) / 7.0).powi(2)).exp()
            + (-0.5 * ((dz_a + 14.0) / 7.0).powi(2)).exp());
        for y in 0..n {
            for x in 0..n {
                // Tiny deterministic micro-noise so variance is non-zero everywhere
                let h = ((x * 73856093 ^ y * 19349663 ^ z * 83492791) & 1023) as f64 / 1024.0 - 0.5;
                empty_wall[(z * n + y) * n + x] = (wall_val + 0.08 * h) as f32;
            }
        }
    }

    // Implant bridge protein on the +Z side at (24, 24, 24 + 5) => +40 Å above membrane,
    // oriented naturally with its principal axis along the membrane normal (+Z)!
    let mut implanted = empty_wall.clone();
    let gt_rot = super::frame::rot_transpose(&model.model_frame);
    let bridge_box = rasterize_atoms_rotated(&model, &gt_rot, [16, 16, 16], [apix; 3], 18.0, [1, 1, 1]);
    let bmax = bridge_box.iter().copied().fold(0.0f32, f32::max).max(1e-6);
    for bz in 0..16 {
        for by in 0..16 {
            for bx in 0..16 {
                let vx = 24isize + bx as isize - 8;
                let vy = 24isize + by as isize - 8;
                let vz = 29isize + bz as isize - 8;
                if (0..n as isize).contains(&vx) && (0..n as isize).contains(&vy) && (0..n as isize).contains(&vz) {
                    implanted[((vz as usize) * n + vy as usize) * n + vx as usize] -=
                        2.5 * bridge_box[(bz * 16 + by) * 16 + bx] / bmax;
                }
            }
        }
    }

    let transfer = TransferModel {
        tilts_deg: [-60.0, 60.0],
        tilt_axis_deg: 0.0,
        tilt_assumed: false,
        resolution_a: 20.0,
        resolution_assumed: false,
        polarity_sign: -1.0,
        polarity_source: "test_dark".into(),
    };

    let mut dom = DomainSpec::default();
    dom.kind = "surface".into();
    dom.layer = Some("1".into());
    dom.side = SurfaceSide::Both;
    dom.height_a = Some([32.0, 48.0]);
    dom.seed_step_a = Some(20.0);
    dom.max_seeds = Some(80);
    dom.roi_vox = Some([16, 16, 16, 32, 32, 38]);

    let (_f1, out_empty) = super::run_in_memory(&empty_wall, frame.clone(), Some(&labels), &model, &transfer, &dom, "C1", 3, false).unwrap();
    let (_f2, out_imp) = super::run_in_memory(&implanted, frame.clone(), Some(&labels), &model, &transfer, &dom, "C1", 3, false).unwrap();

    let best_empty = out_empty.candidates.first().map(|c| c.score).unwrap_or(0.0);
    let best_imp = out_imp.candidates.first().expect("implanted bridge must be found!");

    assert!(
        best_imp.score > best_empty + 0.25,
        "implanted bridge residual score ({:.3}) must decisively beat empty-wall control ({:.3})!",
        best_imp.score,
        best_empty
    );
    assert!(
        best_imp.score > 0.45,
        "implanted bridge residual score {:.3} unexpectedly low",
        best_imp.score
    );
    // Recovered bridge center must sit on the +Z side of z=24!
    let rec_c = best_imp.pose.transform_point(model.ref_point_a);
    let rec_z = frame.world_a_to_voxel(rec_c)[2];
    assert!(rec_z > 25.5, "recovered bridge landed on wrong side of wall (z={rec_z:.2})");
}

#[test]
fn t7_small_protein_at_low_res_always_schematic_and_p0_cert_locked() {
    let dir = tempfile::tempdir().unwrap();
    let pdb = dir.path().join("tiny.pdb");
    write_chiral_pdb(&pdb, [0.0, 0.0, 0.0], 0.8);
    let model = prepare_model(&pdb, &ModelPrepOpts::default()).unwrap();
    assert!(model.mass_da < 50_000.0);
    let feas = evaluate_feasibility(&model, 30.0, true, 0.67, 1.0e5, 0.01);
    assert!(
        !feas.passes_g1,
        "small protein at 30 Å must fail G1 pre-data identifiability (got N_eff={:.1})",
        feas.n_eff_prior
    );

    // Also verify mmCIF multi-copy export writes valid transformed coordinates cleanly
    let out_cif = dir.path().join("out.cif");
    let frame = GridFrame::new([16, 16, 16], [5.0; 3], [0.0; 3], true, "test").unwrap();
    let manifest = super::io::DockManifest {
        schema: super::io::DOCK_SCHEMA.into(),
        software_version: "test".into(),
        plan_digest: "plan-test".into(),
        input_path: "test.mrc".into(),
        proposal_map: None,
        labels_path: None,
        model_path: pdb.to_string_lossy().into_owned(),
        model_name: model.name.clone(),
        model_sha256: model.sha256.clone(),
        model_ref_point_a: model.ref_point_a,
        model_mass_da: model.mass_da,
        is_alphafold: false,
        trimmed_atoms: 0,
        frame,
        mrc_audit: None,
        lineage: super::evidence::MapLineage::LinearRawWbp,
        transfer: TransferModel {
            tilts_deg: [-60.0, 60.0],
            tilt_axis_deg: 0.0,
            tilt_assumed: true,
            resolution_a: 30.0,
            resolution_assumed: true,
            polarity_sign: -1.0,
            polarity_source: "test".into(),
        },
        domain_kind: "anchor".into(),
        selected_layer: None,
        multiplicity: "single".into(),
        feasibility: feas,
        outcome: "schematic_placement_only".into(),
        summary: "test".into(),
        recommended_next: Some("tmv_sta".into()),
        certification_locked_p0: true,
        diagnostics: super::io::DockDiagnostics {
            seeds_extracted: 1,
            scorable_sites: 1,
            unscorable_sites: 0,
            total_evaluations: 1,
            side_pos_best: None,
            side_neg_best: None,
            side_score_delta: None,
            top_wall_leakage: 0.0,
            has_bundle_tracks: false,
        },
        instances: vec![],
        warnings: vec![],
        elapsed_s: 0.01,
    };
    write_dock_mmcif_assembly(&out_cif, &pdb, &manifest, None).unwrap();
    let txt = std::fs::read_to_string(&out_cif).unwrap();
    assert!(txt.contains("_atom_site.Cartn_x"));
}

#[test]
fn p0_mcp_validator_null_key_array_len_and_view_dock_qc() {
    use crate::contract::{validate_tool_args, Profile};
    use serde_json::json;

    // 1. Round-2 validator fix: bogus key with `null` value MUST be rejected!
    let err_null = validate_tool_args(
        Profile::L1,
        "tmv_dock",
        &json!({ "input": "a.mrc", "model": "b.pdb", "bogus_key": null }),
    );
    assert!(err_null.is_err(), "validator must reject unknown key even when value is null!");

    // 2. Array minItems/maxItems enforcement on `at_a` (must be length 3!)
    let err_len = validate_tool_args(
        Profile::L1,
        "tmv_dock",
        &json!({ "input": "a.mrc", "model": "b.pdb", "at_a": [1.0, 2.0] }),
    );
    assert!(err_len.is_err(), "validator must reject 2-element at_a array!");

    // 3. End-to-end `dock::run` + `tmv_view(preset="dock")` pure-Rust inline PNG + quantitative `dockQc`!
    let dir = tempfile::tempdir().unwrap();
    let pdb = dir.path().join("chiral.pdb");
    write_chiral_pdb(&pdb, [10.0, 20.0, 30.0], 1.2);
    let model = prepare_model(&pdb, &ModelPrepOpts::default()).unwrap();

    let n = 32usize;
    let apix = 5.0f64;
    let id_rot = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let sim = rasterize_atoms_rotated(&model, &id_rot, [n, n, n], [apix; 3], 12.0, [1, 1, 1]);
    let vol: Vec<f32> = sim.iter().map(|&v| -v).collect();
    let mrc_path = dir.path().join("synth.mrc");
    crate::tomo::output::write_mrc(mrc_path.to_str().unwrap(), &vol, [n, n, n], apix, false).unwrap();

    let dock_json = dir.path().join("fit.dock.json");
    let dock_cif = dir.path().join("fit.cif");
    let sta_csv = dir.path().join("sta_candidates.csv");
    let mut req = super::DockRequest::default();
    req.input = mrc_path.to_string_lossy().into_owned();
    req.model = pdb.to_string_lossy().into_owned();
    req.domain.kind = "anchor".into();
    req.domain.at_a = Some([15.5 * apix, 15.5 * apix, 15.5 * apix]);
    req.domain.spin_step_deg = Some(30.0);
    req.resolution_a = Some(12.0);
    req.tilts_deg = Some([-90.0, 90.0]);
    req.out_json = Some(dock_json.to_string_lossy().into_owned());
    req.out_cif = Some(dock_cif.to_string_lossy().into_owned());
    req.out_sta_csv = Some(sta_csv.to_string_lossy().into_owned());

    let manifest = super::run(&req, None).unwrap();
    assert!(manifest.certification_locked_p0);
    assert_ne!(manifest.outcome, "verified_fit", "verified_fit must stay locked in P0!");
    assert!(!manifest.instances.is_empty());
    assert!(dock_json.is_file() && dock_cif.is_file() && sta_csv.is_file());

    let qc_png = dir.path().join("dock_qc.png");
    let vr = crate::qc::render_view_sheet(
        &crate::qc::ViewRequest {
            input: mrc_path.to_string_lossy().into_owned(),
            preset: crate::qc::ViewPreset::Dock,
            at: None,
            slab_nm: None,
            roi: None,
            labels: None,
            compare: None,
            dock: Some(dock_json.to_string_lossy().into_owned()),
            pixel_override: None,
            max_size: 640,
            inline: true,
            save: Some(qc_png.to_string_lossy().into_owned()),
        },
        None,
    )
    .unwrap();
    assert!(qc_png.is_file());
    assert!(vr.png_bytes <= 256 * 1024);
    assert!(vr.png_base64.is_some());
    assert!(vr.metrics.dock_qc.is_some());
    let dq = vr.metrics.dock_qc.unwrap();
    assert!(dq["topScore"].as_f64().unwrap_or(0.0) > 0.75);
}
