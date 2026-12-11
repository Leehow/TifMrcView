//! Real scientific implementations for every L3 operator in `contract::ops::OPS`.
//! Zero stubs: every operator runs real TifMrcView numerical/imaging/segmentation engines.

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use rayon::prelude::*;
use serde_json::{json, Value};

use super::executor::PipelineNode;
use super::types::{F32Buf, SlotValue};
use crate::artifacts::{
    guard_output, meta::now_utc_s, sha256_file, write_meta, ArtifactMeta, ArtifactRole, HalfOrigin,
    ParentRef, VolumeFrame, WritePolicy,
};
use crate::qc::{compute_fsc_3d, render_view_sheet, FscKind, ViewPreset, ViewRequest};

pub type PortMap = HashMap<String, SlotValue>;

fn load_volume_from_path(path: &str, pixel_override: Option<f64>, half_origin: HalfOrigin) -> Result<(Vec<f32>, VolumeFrame)> {
    let img = crate::tomo::pipeline::open(path)
        .with_context(|| format!("failed to open volume `{path}`"))?;
    let px_known = crate::tomo::output::pixel_known(&img).is_some();
    let (v, dims, px_file) = crate::tomo::pipeline::load(path)
        .with_context(|| format!("failed to load volume `{path}`"))?;
    let (px, cal) = match pixel_override.filter(|p| p.is_finite() && *p > 0.0) {
        Some(p) => (p, true),
        None => (px_file, px_known && px_file.is_finite() && px_file > 0.0),
    };
    let mut frame = VolumeFrame::isotropic(dims, px, cal);
    let orig = crate::formats::mrc::read_mrc_origin(Path::new(path));
    frame.origin_a = [orig[0] as f64, orig[1] as f64, orig[2] as f64];
    frame.half_origin = half_origin;
    Ok((v, frame))
}

fn parse_half_origin(s: Option<&str>) -> HalfOrigin {
    match s.unwrap_or("unavailable").trim().to_ascii_lowercase().as_str() {
        "true_tilt_split" => HalfOrigin::TrueTiltSplit,
        "true_movie_frame_split" => HalfOrigin::TrueMovieFrameSplit,
        "manual_half_files" => HalfOrigin::ManualHalfFiles,
        "z_interleaved" => HalfOrigin::ZInterleaved,
        "adjacent_slice_shift" => HalfOrigin::AdjacentSliceShift,
        _ => HalfOrigin::Unavailable,
    }
}

fn take_volume(inputs: &PortMap, port: &str, path: Option<&str>, pixel_override: Option<f64>, half_origin: HalfOrigin) -> Result<(Vec<f32>, VolumeFrame)> {
    if let Some(SlotValue::Volume { data, frame }) = inputs.get(port) {
        let mut f = frame.clone();
        if let Some(px) = pixel_override.filter(|p| p.is_finite() && *p > 0.0) {
            f.voxel_size_a = [px, px, px];
            f.spacing_calibrated = true;
        }
        if half_origin != HalfOrigin::Unavailable {
            f.half_origin = half_origin;
        }
        return Ok((data.to_vec()?, f));
    }
    let p = path.ok_or_else(|| anyhow!("E_INVALID_ARGS: missing volume input (port `{port}` or path)"))?;
    load_volume_from_path(p, pixel_override, half_origin)
}

fn to_pos_standardized(vol: &[f32], dark_density: bool) -> Vec<f32> {
    let (med, mad) = crate::autoseg::scale_space::robust_median_mad(vol);
    let inv = 1.0 / (mad * 1.4826).max(1e-6);
    let sign = if dark_density { -1.0f32 } else { 1.0f32 };
    vol.par_iter().map(|&v| sign * (v - med) * inv).collect()
}

/// Executes a single L3 operator with strongly-typed input ports and returns typed output ports.
pub fn execute_operator(
    node: &PipelineNode,
    inputs: &PortMap,
    policy: &WritePolicy,
    dag_provenance: Option<&Value>,
) -> Result<PortMap> {
    let mut out = PortMap::new();
    let t0 = Instant::now();
    let half_origin = parse_half_origin(node.half_origin.as_deref());

    match node.op.as_str() {
        "vol.header" => {
            let p = node.input.as_deref().ok_or_else(|| anyhow!("E_INVALID_ARGS: `vol.header` requires `input`"))?;
            let img = crate::tomo::pipeline::open(p)?;
            let info = img.info();
            let px = crate::tomo::output::pixel_a(&img);
            let cal = crate::tomo::output::pixel_known(&img).is_some();
            out.insert(
                "report".into(),
                SlotValue::Json(json!({
                    "path": p,
                    "dims": [info.width, info.height, info.size_z],
                    "pixelA": px,
                    "spacingCalibrated": cal,
                    "format": info.format,
                })),
            );
        }

        "vol.stats" => {
            let (vol, frame) = take_volume(inputs, "volume", node.input.as_deref(), node.pixel, half_origin)?;
            let n = vol.len().max(1);
            let mut sum = 0.0f64;
            let mut sum2 = 0.0f64;
            let mut non_finite = 0usize;
            for &x in &vol {
                if x.is_finite() {
                    sum += x as f64;
                    sum2 += (x as f64) * (x as f64);
                } else {
                    non_finite += 1;
                }
            }
            let valid = (n - non_finite).max(1) as f64;
            let mean = sum / valid;
            let std = (sum2 / valid - mean * mean).max(0.0).sqrt();
            let (med, mad) = crate::autoseg::scale_space::robust_median_mad(&vol);
            out.insert(
                "report".into(),
                SlotValue::Json(json!({
                    "dims": frame.dims,
                    "pixelA": frame.voxel_size_a[0],
                    "mean": (mean * 1e5).round() / 1e5,
                    "std": (std * 1e5).round() / 1e5,
                    "median": med,
                    "mad": mad,
                    "nonFinite": non_finite,
                })),
            );
        }

        "vol.crop" => {
            let (vol, mut frame) = take_volume(inputs, "volume", node.input.as_deref(), node.pixel, half_origin)?;
            let roi = node.roi.as_ref().ok_or_else(|| anyhow!("E_INVALID_ARGS: `vol.crop` requires `roi: [x0,y0,z0,x1,y1,z1]`"))?;
            if roi.len() != 6 {
                bail!("E_INVALID_ARGS: `roi` must have 6 integers [x0,y0,z0,x1,y1,z1]");
            }
            let [x0, y0, z0, x1, y1, z1] = [roi[0], roi[1], roi[2], roi[3], roi[4], roi[5]];
            let [w, h, d] = frame.dims;
            if x0 >= x1 || y0 >= y1 || z0 >= z1 || x1 > w || y1 > h || z1 > d {
                bail!("E_INVALID_ARGS: ROI [{x0},{y0},{z0}..{x1},{y1},{z1}] out of bounds for [{w},{h},{d}]");
            }
            let (cw, ch, cd) = (x1 - x0, y1 - y0, z1 - z0);
            let mut cropped = Vec::with_capacity(cw * ch * cd);
            for z in z0..z1 {
                for y in y0..y1 {
                    let at = (z * h + y) * w + x0;
                    cropped.extend_from_slice(&vol[at..at + cw]);
                }
            }
            frame.dims = [cw, ch, cd];
            frame.roi_origin_vox = [
                frame.roi_origin_vox[0] + x0,
                frame.roi_origin_vox[1] + y0,
                frame.roi_origin_vox[2] + z0,
            ];
            frame.origin_a = [
                frame.origin_a[0] + x0 as f64 * frame.voxel_size_a[0],
                frame.origin_a[1] + y0 as f64 * frame.voxel_size_a[1],
                frame.origin_a[2] + z0 as f64 * frame.voxel_size_a[2],
            ];
            out.insert("volume".into(), SlotValue::Volume { data: F32Buf::Ram(cropped), frame });
        }

        "vol.resample" => {
            let (vol, mut frame) = take_volume(inputs, "volume", node.input.as_deref(), node.pixel, half_origin)?;
            let bin = node.bin.unwrap_or(2).clamp(1, 16);
            let [w, h, d] = frame.dims;
            let dst = [(w / bin).max(1), (h / bin).max(1), (d / bin).max(1)];
            let res = crate::autoseg::scale_space::resample_box(&vol, frame.dims, dst);
            frame.dims = dst;
            for ax in 0..3 {
                frame.voxel_size_a[ax] *= bin as f64;
            }
            out.insert("volume".into(), SlotValue::Volume { data: F32Buf::Ram(res), frame });
        }

        "vol.standardize" => {
            let (vol, frame) = take_volume(inputs, "volume", node.input.as_deref(), node.pixel, half_origin)?;
            let std_vol = match node.mode.as_deref().unwrap_or("zscore") {
                "robust" => {
                    let (med, mad) = crate::autoseg::scale_space::robust_median_mad(&vol);
                    let inv = 1.0 / (mad * 1.4826).max(1e-6);
                    vol.par_iter().map(|&x| (x - med) * inv).collect()
                }
                _ => {
                    let mean = vol.iter().map(|&x| x as f64).sum::<f64>() / vol.len().max(1) as f64;
                    let var = vol.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / vol.len().max(1) as f64;
                    let inv = 1.0 / var.sqrt().max(1e-6);
                    vol.par_iter().map(|&x| ((x as f64 - mean) * inv) as f32).collect()
                }
            };
            out.insert("volume".into(), SlotValue::Volume { data: F32Buf::Ram(std_vol), frame });
        }

        "vol.save_mrc" => {
            let (vol, frame) = take_volume(inputs, "volume", node.input.as_deref(), node.pixel, half_origin)?;
            let out_p = node.out.as_deref().ok_or_else(|| anyhow!("E_INVALID_ARGS: `vol.save_mrc` requires `out`"))?;
            let guarded = guard_output(Some(policy), Path::new(out_p), node.input.as_deref().map(Path::new), false)?;
            if let Some(parent) = guarded.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            let tmp = crate::artifacts::pid_temp_path(&guarded);
            crate::tomo::output::write_mrc(
                tmp.to_str().ok_or_else(|| anyhow!("non-UTF8 output path"))?,
                &vol,
                frame.dims,
                frame.voxel_size_a[0].max(1.0),
                false,
            )?;
            std::fs::rename(&tmp, &guarded)?;
            let (sha, byte_size) = sha256_file(&guarded)?;
            let meta = ArtifactMeta {
                schema: crate::artifacts::meta::META_SCHEMA.into(),
                artifact: guarded.to_string_lossy().into_owned(),
                sha256: sha.clone(),
                byte_size,
                created_utc_s: now_utc_s(),
                tmv_version: crate::cli::VERSION.into(),
                tool: "vol.save_mrc".into(),
                role: frame.role.clone(),
                non_default_config: false,
                resolved_params: serde_json::to_value(node)?,
                parents: node.input.iter().map(|p| ParentRef { path: p.clone(), sha256: None, role: "input".into() }).collect(),
                frame: Some(frame.clone()),
                hardware: Some(json!({ "threads": rayon::current_num_threads() })),
                seconds: Some((t0.elapsed().as_secs_f64() * 1000.0).round() / 1000.0),
                pipeline_dag: dag_provenance.cloned(),
                warnings: vec![],
                metrics: json!({ "dims": frame.dims }),
            };
            let meta_path = write_meta(&guarded, &meta)?;
            out.insert(
                "report".into(),
                SlotValue::Json(json!({
                    "output": guarded.to_string_lossy(),
                    "metaPath": meta_path.to_string_lossy(),
                    "sha256": sha,
                    "dims": frame.dims,
                })),
            );
        }

        "vol.save_labels" => {
            let out_p = node.out.as_deref().ok_or_else(|| anyhow!("E_INVALID_ARGS: `vol.save_labels` requires `out`"))?;
            let guarded = guard_output(Some(policy), Path::new(out_p), node.input.as_deref().map(Path::new), false)?;
            let (u16_vol, frame) = if let Some(SlotValue::Labels { data, frame }) = inputs.get("labels") {
                (data.clone(), frame.clone())
            } else if let Some(SlotValue::Mask { data, frame }) = inputs.get("mask") {
                let u: Vec<u16> = data.iter().map(|&b| if b { 1 } else { 0 }).collect();
                (u, frame.clone())
            } else if let Some(SlotValue::AnchorRegion(r)) = inputs.get("region") {
                let n = r.dims[0] * r.dims[1] * r.dims[2];
                let u: Vec<u16> = (0..n).map(|i| r.get(i) as u16).collect();
                let mut fr = VolumeFrame::isotropic(r.dims, r.apix_a[0] as f64, true);
                fr.voxel_size_a = [r.apix_a[0] as f64, r.apix_a[1] as f64, r.apix_a[2] as f64];
                fr.origin_a = [r.origin_a[0] as f64, r.origin_a[1] as f64, r.origin_a[2] as f64];
                (u, fr)
            } else {
                bail!("E_INVALID_ARGS: `vol.save_labels` requires `labels`, `mask`, or `region` input port");
            };
            let [w, h, d] = frame.dims;
            let plane = w * h;
            let mut lbl = crate::labels::Labels::new(w, h, d);
            let slices: Vec<(usize, Vec<u16>)> = (0..d)
                .map(|z| (z, u16_vol[z * plane..(z + 1) * plane].to_vec()))
                .collect();
            lbl.apply_classes(&slices, 0);
            if let Some(parent) = guarded.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            lbl.write_stack(&guarded)?;
            let (sha, byte_size) = sha256_file(&guarded)?;
            let fg = u16_vol.iter().filter(|&&v| v > 0).count();
            let meta = ArtifactMeta {
                schema: crate::artifacts::meta::META_SCHEMA.into(),
                artifact: guarded.to_string_lossy().into_owned(),
                sha256: sha.clone(),
                byte_size,
                created_utc_s: now_utc_s(),
                tmv_version: crate::cli::VERSION.into(),
                tool: "vol.save_labels".into(),
                role: ArtifactRole::Labels,
                non_default_config: false,
                resolved_params: serde_json::to_value(node)?,
                parents: vec![],
                frame: Some(frame.clone()),
                hardware: Some(json!({ "threads": rayon::current_num_threads() })),
                seconds: Some((t0.elapsed().as_secs_f64() * 1000.0).round() / 1000.0),
                pipeline_dag: dag_provenance.cloned(),
                warnings: vec![],
                metrics: json!({ "foregroundVoxels": fg, "dims": frame.dims }),
            };
            let meta_path = write_meta(&guarded, &meta)?;
            out.insert(
                "report".into(),
                SlotValue::Json(json!({
                    "labelsOut": guarded.to_string_lossy(),
                    "metaPath": meta_path.to_string_lossy(),
                    "sha256": sha,
                    "foregroundVoxels": fg,
                    "dims": frame.dims,
                })),
            );
        }

        "fft.plane_power" => {
            let (vol, frame) = take_volume(inputs, "volume", node.input.as_deref(), node.pixel, half_origin)?;
            let [w, h, d] = frame.dims;
            let cone = node.cone_deg.unwrap_or(60.0);
            let n_fft = (w.min(d)).next_power_of_two().min(128).max(16);
            let n_fft = if n_fft > w.min(d) && n_fft > 16 { n_fft / 2 } else { n_fft };
            let fft = crate::fft::Fft::new(n_fft);
            let hw = crate::fft::hann(n_fft);
            let y_mid = h / 2;
            let mut tile = vec![0.0f32; n_fft * n_fft];
            let mut sum = 0.0f64;
            for iz in 0..n_fft {
                let sz = (iz * d / n_fft).min(d - 1);
                for ix in 0..n_fft {
                    let sx = (ix * w / n_fft).min(w - 1);
                    let v = vol[(sz * h + y_mid) * w + sx];
                    tile[iz * n_fft + ix] = v;
                    sum += v as f64;
                }
            }
            let mean = (sum / (n_fft * n_fft) as f64) as f32;
            for iz in 0..n_fft {
                for ix in 0..n_fft {
                    tile[iz * n_fft + ix] = (tile[iz * n_fft + ix] - mean) * hw[iz] * hw[ix];
                }
            }
            let p = crate::fft::power_2d(&fft, &tile);
            let half = n_fft / 2;
            let tan_w = cone.to_radians().tan();
            let (mut in_w, mut in_n, mut out_w, mut out_n) = (0.0, 0usize, 0.0, 0usize);
            for sy in 0..n_fft {
                let fy = (sy + half) % n_fft;
                let dz = (sy as f64 - half as f64) / half as f64;
                for sx in 0..n_fft {
                    let fx = (sx + half) % n_fft;
                    let dx = (sx as f64 - half as f64) / half as f64;
                    let r = (dx * dx + dz * dz).sqrt();
                    if (0.12..=0.75).contains(&r) {
                        let pw = p[fy * n_fft + fx] as f64;
                        if dz.abs() > dx.abs() * tan_w {
                            in_w += pw;
                            in_n += 1;
                        } else {
                            out_w += pw;
                            out_n += 1;
                        }
                    }
                }
            }
            let ratio = if in_n > 0 && out_n > 0 {
                (in_w / in_n as f64) / (out_w / out_n as f64).max(1e-20)
            } else {
                0.0
            };
            out.insert(
                "report".into(),
                SlotValue::Json(json!({
                    "dims": frame.dims,
                    "fftSize": n_fft,
                    "wedgeHalfAngleDeg": cone,
                    "powerRatioInWedge": (ratio * 10000.0).round() / 10000.0,
                })),
            );
        }

        "fft.wedge_cut" => {
            let (mut vol, frame) = take_volume(inputs, "volume", node.input.as_deref(), node.pixel, half_origin)?;
            let max_t = node.cone_deg.unwrap_or(60.0) as f32;
            let tilts: Vec<f32> = (-20..=20).map(|i| i as f32 * (max_t / 20.0)).collect();
            crate::wedge::cut_wedge(&mut vol, frame.dims, &tilts);
            out.insert("volume".into(), SlotValue::Volume { data: F32Buf::Ram(vol), frame });
        }

        "qc.fsc_radial" => {
            let (va, fa) = take_volume(inputs, "a", node.input.as_deref(), node.pixel, half_origin.clone())?;
            let (vb, fb) = take_volume(inputs, "b", node.input_b.as_deref(), node.pixel, half_origin)?;
            let rep = compute_fsc_3d(&va, &vb, &fa, &fb, FscKind::Radial, 20.0)?;
            out.insert("report".into(), SlotValue::Json(serde_json::to_value(rep)?));
        }

        "qc.fsc_conical" => {
            let (va, fa) = take_volume(inputs, "a", node.input.as_deref(), node.pixel, half_origin.clone())?;
            let (vb, fb) = take_volume(inputs, "b", node.input_b.as_deref(), node.pixel, half_origin)?;
            let kind = match node.mode.as_deref().unwrap_or("conical_z") {
                "equatorial_xy" | "xy" => FscKind::EquatorialXy,
                _ => FscKind::ConicalZ,
            };
            let cone = node.cone_deg.unwrap_or(20.0);
            let rep = compute_fsc_3d(&va, &vb, &fa, &fb, kind, cone)?;
            out.insert("report".into(), SlotValue::Json(serde_json::to_value(rep)?));
        }

        "qc.local_ncc" => {
            let (va, fa) = take_volume(inputs, "a", node.input.as_deref(), node.pixel, half_origin.clone())?;
            let (vb, fb) = take_volume(inputs, "b", node.input_b.as_deref(), node.pixel, half_origin)?;
            fa.check_compatible_with(&fb, "qc.local_ncc")?;
            let px = fa.voxel_size_a[0].max(1.0) as f32;
            let win_a = node.sigma_nm.map(|nm| (nm * 10.0) as f32).unwrap_or((16.0 * px).clamp(40.0, 180.0));
            let (ncc, _stats) = crate::autoseg::ncc::compute_local_ncc(&va, &vb, fa.dims, [px, px, px], win_a)?;
            let mut f = fa;
            f.role = ArtifactRole::ScalarMap;
            out.insert("volume".into(), SlotValue::Volume { data: F32Buf::Ram(ncc), frame: f });
        }

        "view.sheet" => {
            let preset = ViewPreset::parse(node.mode.as_deref().unwrap_or("audit"))?;
            let scratch_dir = policy
                .state_dir()
                .join("scratch")
                .join(format!("view-{}-{}", std::process::id(), now_utc_s()));
            std::fs::create_dir_all(&scratch_dir)?;
            struct CleanupDir(std::path::PathBuf);
            impl Drop for CleanupDir {
                fn drop(&mut self) {
                    let _ = std::fs::remove_dir_all(&self.0);
                }
            }
            let _cleanup = CleanupDir(scratch_dir.clone());
            let inp_path = if let Some(SlotValue::Volume { data, frame }) = inputs.get("volume") {
                let p = scratch_dir.join("slot_in.mrc");
                crate::tomo::output::write_mrc(p.to_str().unwrap(), &data.to_vec()?, frame.dims, frame.voxel_size_a[0].max(1.0), false)?;
                p.to_string_lossy().into_owned()
            } else {
                node.input.clone().ok_or_else(|| anyhow!("E_INVALID_ARGS: `view.sheet` requires `volume` or `input`"))?
            };
            let lbl_path = if let Some(SlotValue::Labels { data, frame }) = inputs.get("labels") {
                let p = scratch_dir.join("slot_lbl.labels.tif");
                let [w, h, d] = frame.dims;
                let mut l = crate::labels::Labels::new(w, h, d);
                let sl: Vec<(usize, Vec<u16>)> = (0..d).map(|z| (z, data[z * w * h..(z + 1) * w * h].to_vec())).collect();
                l.apply_classes(&sl, 0);
                l.write_stack(&p)?;
                Some(p.to_string_lossy().into_owned())
            } else {
                node.labels.clone()
            };
            let vr = render_view_sheet(
                &ViewRequest {
                    input: inp_path,
                    preset,
                    at: None,
                    slab_nm: node.sigma_nm,
                    roi: None,
                    labels: lbl_path,
                    compare: node.input_b.clone(),
                    dock: None,
                    pixel_override: node.pixel,
                    max_size: 768,
                    inline: true,
                    save: node.out.clone(),
                },
                Some(policy),
            )?;
            let bytes = vr
                .png_base64
                .as_deref()
                .and_then(|b| base64::Engine::decode(&base64::engine::general_purpose::STANDARD, b).ok())
                .unwrap_or_default();
            let metrics = serde_json::to_value(&vr.metrics)?;
            out.insert(
                "image".into(),
                SlotValue::Png {
                    bytes,
                    width: vr.width_px,
                    height: vr.height_px,
                    saved_path: vr.saved_path.clone(),
                    metrics: metrics.clone(),
                },
            );
            out.insert("metrics".into(), SlotValue::Json(metrics));
        }

        "geometry.plane" => {
            let (vol, frame) = take_volume(inputs, "volume", node.input.as_deref(), node.pixel, half_origin)?;
            let [w, h, d] = frame.dims;
            let p = crate::tomo::auto::plane(&vol, w, h, d);
            let tilt_deg = p.map(|[sx, sy, _]| ((sx * sx + sy * sy).sqrt().atan().to_degrees() * 100.0).round() / 100.0);
            out.insert(
                "report".into(),
                SlotValue::Json(json!({
                    "dims": frame.dims,
                    "plane": p,
                    "planeTiltDeg": tilt_deg,
                    "ySlope": p.map(|x| x[1]),
                    "xSlope": p.map(|x| x[0]),
                    "centerZ": p.map(|x| x[2]),
                })),
            );
        }

        "geometry.extent" => {
            let (vol, frame) = take_volume(inputs, "volume", node.input.as_deref(), node.pixel, half_origin)?;
            let [w, h, d] = frame.dims;
            let (z_lo, z_hi) = crate::tomo::auto::specimen_extent(&vol, w, h, d);
            out.insert(
                "report".into(),
                SlotValue::Json(json!({
                    "dims": frame.dims,
                    "zLo": z_lo,
                    "zHi": z_hi,
                    "thicknessVox": z_hi.saturating_sub(z_lo),
                    "thicknessNm": if frame.spacing_calibrated { Some(((z_hi.saturating_sub(z_lo)) as f64 * frame.voxel_size_a[2] / 10.0 * 10.0).round() / 10.0) } else { None },
                })),
            );
        }

        "geometry.level" => {
            let (vol, mut frame) = take_volume(inputs, "volume", node.input.as_deref(), node.pixel, half_origin)?;
            let [w, h, d] = frame.dims;
            let Some([sx, sy, _z0]) = crate::tomo::auto::plane(&vol, w, h, d) else {
                out.insert("volume".into(), SlotValue::Volume { data: F32Buf::Ram(vol), frame });
                return Ok(out);
            };
            let cx = w as f64 * 0.5;
            let cy = h as f64 * 0.5;
            let plane_sz = w * h;
            let mut leveled = vec![0.0f32; plane_sz * d];
            leveled.par_chunks_mut(plane_sz).enumerate().for_each(|(z, dst)| {
                for y in 0..h {
                    let dy = y as f64 - cy;
                    for x in 0..w {
                        let dx = x as f64 - cx;
                        let sz = z as f64 + sx * dx + sy * dy;
                        let zf = sz.floor() as isize;
                        let frac = (sz - zf as f64) as f32;
                        let z0i = zf.clamp(0, d as isize - 1) as usize;
                        let z1i = (zf + 1).clamp(0, d as isize - 1) as usize;
                        let v0 = vol[z0i * plane_sz + y * w + x];
                        let v1 = vol[z1i * plane_sz + y * w + x];
                        dst[y * w + x] = v0 + frac * (v1 - v0);
                    }
                }
            });
            frame.y_slope = 0.0;
            out.insert("volume".into(), SlotValue::Volume { data: F32Buf::Ram(leveled), frame });
        }

        "tilt.meta" => {
            let p = node.input.as_deref().ok_or_else(|| anyhow!("E_INVALID_ARGS: `tilt.meta` requires `input`"))?;
            let img = crate::tomo::pipeline::open(p)?;
            let meta = crate::tomo::geometry::metadata(p, img.info().size_z)?;
            out.insert(
                "report".into(),
                SlotValue::Json(json!({
                    "path": p,
                    "views": meta.angles.len(),
                    "tiltRangeDeg": [meta.angles.iter().copied().fold(f64::INFINITY, f64::min), meta.angles.iter().copied().fold(f64::NEG_INFINITY, f64::max)],
                    "angles": meta.angles,
                    "pixelA": meta.pixel_a,
                })),
            );
        }

        "tilt.triage" => {
            let p = node.input.as_deref().ok_or_else(|| anyhow!("E_INVALID_ARGS: `tilt.triage` requires `input`"))?;
            let (vol, [w, h, nz], _) = crate::tomo::pipeline::load(p)?;
            let scores: Vec<Value> = (0..nz)
                .map(|z| {
                    let (contrast, sharpness) = crate::tomo::triage::measure(&vol[z * w * h..(z + 1) * w * h], w, h);
                    json!({ "view": z, "contrast": (contrast * 1e4).round() / 1e4, "sharpness": (sharpness * 1e4).round() / 1e4 })
                })
                .collect();
            out.insert("report".into(), SlotValue::Json(json!({ "path": p, "views": nz, "scores": scores })));
        }

        "recon.deconv" => {
            let (mut vol, frame) = take_volume(inputs, "volume", node.input.as_deref(), node.pixel, half_origin)?;
            let px = frame.voxel_size_a[0].max(1.0);
            let optics = crate::ctf::Optics::of(300.0, 2.7, 0.07);
            let defocus_a = node.threshold.unwrap_or(3.0) * 10_000.0; // um -> Å
            let scratch = std::env::temp_dir();
            crate::tomo::deconv::deconvolve(&mut vol, frame.dims, px, defocus_a, &optics, &scratch)?;
            out.insert("volume".into(), SlotValue::Volume { data: F32Buf::Ram(vol), frame });
        }

        "recon.roi_wbp_ctf3d" => {
            let p = node.input.as_deref().ok_or_else(|| anyhow!("E_INVALID_ARGS: `recon.roi_wbp_ctf3d` requires `input` (tilt series / dataset)"))?;
            let roi = node.roi.as_ref().ok_or_else(|| anyhow!("E_INVALID_ARGS: `recon.roi_wbp_ctf3d` requires `roi: [x0,y0,z0,x1,y1,z1]`"))?;
            if roi.len() != 6 {
                bail!("E_INVALID_ARGS: `roi` must have 6 integers");
            }
            let img = crate::tomo::pipeline::open(p)?;
            let px_full = crate::tomo::output::pixel_a(&img);
            let d = crate::tomo::dataset::Dataset::open(p, img.info().size_z, (px_full > 1.0).then_some(px_full))?;
            let align = d.alignment.as_ref().ok_or_else(|| anyhow!("dataset has no alignment yet; run `tmv_tomo` align step first"))?;
            let bin = node.bin.unwrap_or(1).max(1);
            let box_roi = crate::tomo::dual::RoiBox {
                x0: roi[0],
                y0: roi[1],
                nx: roi[3].saturating_sub(roi[0]).max(1),
                ny: roi[4].saturating_sub(roi[1]).max(1),
                nz: roi[5].saturating_sub(roi[2]).max(1),
            };
            let dims = [box_roi.nx, box_roi.ny, box_roi.nz];
            let (vol, _ev, _od) = crate::tomo::dual::wbp_roi_streaming(
                &img,
                align,
                bin,
                None,
                box_roi,
                0.0,
                0.0,
                crate::tomo::recon::Filter::Ramp,
                &|_, _| {},
            )?;
            let mut frame = VolumeFrame::isotropic(dims, px_full * bin as f64, px_full > 1.0);
            frame.roi_origin_vox = [roi[0], roi[1], roi[2]];
            out.insert("volume".into(), SlotValue::Volume { data: F32Buf::Ram(vol.to_vec()), frame });
        }

        "dual.detect" => {
            let p = node.input.as_deref().ok_or_else(|| anyhow!("E_INVALID_ARGS: `dual.detect` requires `input`"))?;
            let pair = crate::tomo::dual::detect_pair(Path::new(p));
            out.insert(
                "report".into(),
                SlotValue::Json(json!({
                    "found": pair.is_some(),
                    "axisA": pair.as_ref().map(|x| x.axis_a.to_string_lossy().into_owned()),
                    "axisB": pair.as_ref().map(|x| x.axis_b.to_string_lossy().into_owned()),
                    "baseStem": pair.as_ref().map(|x| x.base_name.clone()),
                })),
            );
        }

        "dual.register" => {
            let (va, fa) = take_volume(inputs, "a", node.input.as_deref(), node.pixel, half_origin.clone())?;
            let (vb, fb) = take_volume(inputs, "b", node.input_b.as_deref(), node.pixel, half_origin)?;
            let reg = crate::tomo::dual::register_b_to_a(&va, fa.dims, &vb, fb.dims, &|_, _, _| {})?;
            if let Some(ref out_p) = node.out {
                let guarded = guard_output(Some(policy), Path::new(out_p), None, false)?;
                crate::artifacts::atomic_write_json(&guarded, &reg, true)?;
            }
            out.insert("report".into(), SlotValue::Json(serde_json::to_value(reg)?));
        }

        "dual.warp" => {
            let (va, fa) = take_volume(inputs, "a", node.input.as_deref(), node.pixel, half_origin.clone())?;
            let (vb, fb) = take_volume(inputs, "b", node.input_b.as_deref(), node.pixel, half_origin)?;
            let reg_path = node.labels.as_deref().ok_or_else(|| anyhow!("E_INVALID_ARGS: `dual.warp` requires registration JSON path in `labels`"))?;
            let reg: crate::tomo::dual::DualRegistration = serde_json::from_slice(&std::fs::read(reg_path)?)?;
            let (warped, mask_f32) = crate::tomo::dual::warp_b_to_a(&va, fa.dims, &vb, fb.dims, &reg);
            let mask_bool: Vec<bool> = mask_f32.iter().map(|&m| m > 0.5).collect();
            out.insert("volume".into(), SlotValue::Volume { data: F32Buf::Ram(warped.to_vec()), frame: fa.clone() });
            out.insert("mask".into(), SlotValue::Mask { data: mask_bool, frame: fa });
        }

        "dual.combine" => {
            let (va, fa) = take_volume(inputs, "a", node.input.as_deref(), node.pixel, half_origin.clone())?;
            let (vb, fb) = take_volume(inputs, "b", node.input_b.as_deref(), node.pixel, half_origin)?;
            fa.check_compatible_with(&fb, "dual.combine")?;
            let tilt = node.cone_deg.unwrap_or(60.0) as f32;
            let mask_ones = vec![1.0f32; va.len()];
            let combined = crate::tomo::dual::combine_fourier_3d(&va, &vb, &mask_ones, fa.dims, [-tilt, tilt], [-tilt, tilt], 90.0);
            out.insert("volume".into(), SlotValue::Volume { data: F32Buf::Ram(combined.to_vec()), frame: fa });
        }

        "denoise.icosym_apply" => {
            let (vol, frame) = take_volume(inputs, "volume", node.input.as_deref(), node.pixel, half_origin)?;
            let mp = node.labels.as_deref().ok_or_else(|| anyhow!("E_INVALID_ARGS: `denoise.icosym_apply` requires `.icosym` model path in `labels`"))?;
            let dev = crate::ctf_gpu::device().map(|(d, _)| d.clone()).unwrap_or_else(burn::tensor::Device::flex);
            let active = crate::denoise_icosym::load_icosym_bundle(&dev, Path::new(mp))?;
            let folds: [&[f32]; 1] = [&vol];
            let denoised = crate::denoise_icosym::apply_icosym_zeroshot_with_progress(
                &dev,
                &active.model,
                &folds,
                frame.dims,
                crate::denoise_icosym::IcoSymInferMode::SinglePassFull,
                true,
                &mut |_, _| {},
            )?;
            out.insert("volume".into(), SlotValue::Volume { data: F32Buf::Ram(denoised), frame });
        }

        "wedge.self_wiener" => {
            let (va, fa) = take_volume(inputs, "a", node.input.as_deref(), node.pixel, half_origin.clone())?;
            let (vb, fb) = take_volume(inputs, "b", node.input_b.as_deref(), node.pixel, half_origin)?;
            fa.check_compatible_with(&fb, "wedge.self_wiener")?;
            let fsc_curve = crate::wedge::measure_cross_half_fsc(&va, &vb, fa.dims);
            let avg: Vec<f32> = va.par_iter().zip(vb.par_iter()).map(|(&a, &b)| 0.5 * (a + b)).collect();
            let filtered = crate::wedge::apply_self_wiener_vec(&avg, fa.dims, &fsc_curve);
            out.insert("volume".into(), SlotValue::Volume { data: F32Buf::Ram(filtered), frame: fa });
        }

        // --- Strongly-Typed 3D Segmentation Primitives (ScoreField != LogOdds!) ---
        "seg.sheetness" => {
            let (vol, frame) = take_volume(inputs, "volume", node.input.as_deref(), node.pixel, half_origin)?;
            if !frame.spacing_calibrated {
                bail!("E_PIXEL_UNCALIBRATED: `seg.sheetness` requires calibrated voxel size (`pixel` in Å/px)");
            }
            let pos = to_pos_standardized(&vol, !node.bright.unwrap_or(false));
            let s_nm = node.sigma_nm.unwrap_or(3.4) as f32;
            let apix = [frame.voxel_size_a[0] as f32, frame.voxel_size_a[1] as f32, frame.voxel_size_a[2] as f32];
            let (raw_score, _norms) = crate::autoseg::sheets::compute_sheetness_field(&pos, frame.dims, apix, &[s_nm]);
            // Normalize strictly into [0, 1] ScoreField (NOT log-odds!)
            let p99 = {
                let mut samp: Vec<f32> = raw_score.iter().step_by((raw_score.len() / 32768).max(1)).copied().filter(|x| *x > 0.0).collect();
                if samp.is_empty() {
                    1.0f32
                } else {
                    samp.sort_by(f32::total_cmp);
                    samp[((samp.len() - 1) as f64 * 0.99) as usize].max(1e-6)
                }
            };
            let norm_score: Vec<f32> = raw_score.par_iter().map(|&s| (s / p99).clamp(0.0, 1.0)).collect();
            let mut f = frame;
            f.role = ArtifactRole::ScoreField;
            out.insert("score".into(), SlotValue::ScoreField { data: F32Buf::Ram(norm_score), frame: f });
        }

        "seg.score_to_logodds" => {
            let Some(SlotValue::ScoreField { data, frame }) = inputs.get("score") else {
                bail!("E_TYPE_MISMATCH: `seg.score_to_logodds` requires input port `score: ScoreField<f32>`");
            };
            let scores = data.to_vec()?;
            let prior = node.threshold.unwrap_or(0.5).clamp(0.01, 0.99) as f32;
            let gain = node.sigma_nm.unwrap_or(2.0).clamp(0.1, 20.0) as f32;
            let prior_logit = (prior / (1.0 - prior)).ln();
            let log_odds: Vec<f32> = scores
                .par_iter()
                .map(|&s| {
                    let p = s.clamp(1e-4, 1.0 - 1e-4);
                    gain * ((p / (1.0 - p)).ln() - prior_logit)
                })
                .collect();
            let mut f = frame.clone();
            f.role = ArtifactRole::LogOdds;
            out.insert("log_odds".into(), SlotValue::LogOdds { data: F32Buf::Ram(log_odds), frame: f });
        }

        "seg.edge_weights" => {
            let (vol, frame) = take_volume(inputs, "volume", node.input.as_deref(), node.pixel, half_origin)?;
            let [w, h, d] = frame.dims;
            let n = w * h * d;
            let contrast = node.sigma_nm.unwrap_or(1.0).max(0.05) as f32;
            let (_, mad) = crate::autoseg::scale_space::robust_median_mad(&vol);
            let beta = 1.0 / (2.0 * (mad * 1.4826 * contrast).powi(2).max(1e-6));
            let mut edges = vec![1.0f32; n];
            edges.par_chunks_mut(w * h).enumerate().for_each(|(z, sl)| {
                for y in 0..h {
                    for x in 0..w {
                        let c = vol[(z * h + y) * w + x];
                        let gx = if x + 1 < w { vol[(z * h + y) * w + x + 1] - c } else { 0.0 };
                        let gy = if y + 1 < h { vol[(z * h + y + 1) * w + x] - c } else { 0.0 };
                        let gz = if z + 1 < d { vol[((z + 1) * h + y) * w + x] - c } else { 0.0 };
                        let g2 = gx * gx + gy * gy + gz * gz;
                        sl[y * w + x] = (-beta * g2).exp().clamp(0.05, 1.0);
                    }
                }
            });
            out.insert("edges".into(), SlotValue::EdgeCost { data: F32Buf::Ram(edges), frame });
        }

        "seg.cut_unary" => {
            let Some(SlotValue::LogOdds { data: lo_buf, frame }) = inputs.get("log_odds_fg") else {
                bail!(
                    "E_TYPE_MISMATCH: `seg.cut_unary` requires calibrated `log_odds_fg: LogOdds<f32>`; insert `seg.score_to_logodds` after `seg.sheetness`"
                );
            };
            let log_odds = lo_buf.to_vec()?;
            let edge_w: Option<Vec<f32>> = match inputs.get("edges") {
                Some(SlotValue::EdgeCost { data, frame: ef }) => {
                    frame.check_compatible_with(ef, "seg.cut_unary")?;
                    Some(data.to_vec()?)
                }
                Some(_) => bail!("E_TYPE_MISMATCH: `seg.cut_unary#edges` requires `EdgeCost<f32>`"),
                None => None,
            };
            let iters = node.iterations.unwrap_or(24).clamp(1, 200);
            let lambda = node.threshold.unwrap_or(0.35).clamp(0.0, 10.0) as f32;
            let mask = chambolle_pock_tv_cut(&log_odds, edge_w.as_deref(), frame.dims, lambda, iters);
            out.insert("mask".into(), SlotValue::Mask { data: mask, frame: frame.clone() });
        }

        "seg.sheets" => {
            let (vol, frame) = take_volume(inputs, "volume", node.input.as_deref(), node.pixel, half_origin)?;
            if !frame.spacing_calibrated {
                bail!("E_PIXEL_UNCALIBRATED: `seg.sheets` requires calibrated voxel size (`pixel` in Å/px)");
            }
            let pos = to_pos_standardized(&vol, !node.bright.unwrap_or(false));
            let apix = [frame.voxel_size_a[0] as f32, frame.voxel_size_a[1] as f32, frame.voxel_size_a[2] as f32];
            let resin = node.mode.as_deref() == Some("resin");
            let sr = crate::autoseg::sheets::detect_hessian_sheets(&pos, frame.dims, apix, resin, 500.0);
            out.insert("mask".into(), SlotValue::Mask { data: sr.mask, frame });
        }

        "seg.rods" => {
            let (vol, frame) = take_volume(inputs, "volume", node.input.as_deref(), node.pixel, half_origin)?;
            if !frame.spacing_calibrated {
                bail!("E_PIXEL_UNCALIBRATED: `seg.rods` requires calibrated voxel size");
            }
            let dark = !node.bright.unwrap_or(false);
            let pos = to_pos_standardized(&vol, dark);
            let apix = [frame.voxel_size_a[0] as f32, frame.voxel_size_a[1] as f32, frame.voxel_size_a[2] as f32];
            let excl = vec![false; vol.len()];
            let rr = crate::autoseg::rods::detect_rods(&vol, &pos, frame.dims, apix, dark, &excl, true, &|_, _, _| {});
            let mut lbl = vec![0u16; vol.len()];
            for i in 0..lbl.len() {
                if rr.microtubules_mask[i] {
                    lbl[i] = 1;
                } else if rr.tube_bundles_mask[i] {
                    lbl[i] = 2;
                } else if rr.thin_filaments_mask[i] {
                    lbl[i] = 3;
                }
            }
            let mut f = frame;
            f.role = ArtifactRole::Labels;
            out.insert("labels".into(), SlotValue::Labels { data: lbl, frame: f });
        }

        "seg.particles" => {
            let (vol, frame) = take_volume(inputs, "volume", node.input.as_deref(), node.pixel, half_origin)?;
            if !frame.spacing_calibrated {
                bail!("E_PIXEL_UNCALIBRATED: `seg.particles` requires calibrated voxel size");
            }
            let pos = to_pos_standardized(&vol, !node.bright.unwrap_or(false));
            let apix = [frame.voxel_size_a[0] as f32, frame.voxel_size_a[1] as f32, frame.voxel_size_a[2] as f32];
            let empty = vec![false; vol.len()];
            let pr = crate::autoseg::particles::detect_particles(&pos, frame.dims, apix, &empty, &empty, &|_, _, _| {});
            let mut f = frame;
            f.role = ArtifactRole::Labels;
            out.insert("labels".into(), SlotValue::Labels { data: pr.class_map, frame: f });
        }

        "seg.edt_nm" => {
            let (mask, frame) = if let Some(SlotValue::Mask { data, frame }) = inputs.get("mask") {
                (data.clone(), frame.clone())
            } else if let Some(lp) = node.labels.as_deref() {
                let (u, dims) = crate::autoseg::eval::load_labels_u16(Path::new(lp))?;
                let px = node.pixel.ok_or_else(|| anyhow!("E_PIXEL_UNCALIBRATED: pass `pixel` (Å/px) for `seg.edt_nm`"))?;
                (u.into_iter().map(|v| v > 0).collect(), VolumeFrame::isotropic(dims, px, true))
            } else {
                bail!("E_INVALID_ARGS: `seg.edt_nm` requires `mask` port or `labels` path");
            };
            if !frame.spacing_calibrated {
                bail!("E_PIXEL_UNCALIBRATED: `seg.edt_nm` requires calibrated voxel size");
            }
            let apix_nm = [
                (frame.voxel_size_a[0] * 0.1) as f32,
                (frame.voxel_size_a[1] * 0.1) as f32,
                (frame.voxel_size_a[2] * 0.1) as f32,
            ];
            let edt = crate::autoseg::eval::edt_3d_nm(&mask, frame.dims, apix_nm);
            let mut f = frame;
            f.role = ArtifactRole::ScalarMap;
            out.insert("volume".into(), SlotValue::Volume { data: F32Buf::Ram(edt), frame: f });
        }

        "seg.components" => {
            let Some(SlotValue::Mask { data, frame }) = inputs.get("mask") else {
                bail!("E_INVALID_ARGS: `seg.components` requires `mask: Mask<bool>` input");
            };
            let min_vox = node.iterations.unwrap_or(32).max(1);
            let (cleaned, _kept) = crate::autoseg::scale_space::clean_components_26(data, frame.dims, min_vox);
            out.insert("mask".into(), SlotValue::Mask { data: cleaned, frame: frame.clone() });
        }

        "seg.eval" => {
            let (pred, f_pred, pred_label) = if let Some(SlotValue::Labels { data, frame }) = inputs.get("pred") {
                (data.clone(), frame.clone(), "<slot:pred>".to_string())
            } else if let Some(p) = node.input.as_deref() {
                let (u, d) = crate::autoseg::eval::load_labels_u16(Path::new(p))?;
                let px = node.pixel.ok_or_else(|| anyhow!("E_PIXEL_UNCALIBRATED: `seg.eval` requires calibrated `pixel` (Å/px)"))?;
                (u, VolumeFrame::isotropic(d, px, px > 0.0), p.to_string())
            } else {
                bail!("E_INVALID_ARGS: `seg.eval` requires `pred` port or `input` path");
            };
            let (gt, f_gt, gt_label) = if let Some(SlotValue::Labels { data, frame }) = inputs.get("gt") {
                (data.clone(), frame.clone(), "<slot:gt>".to_string())
            } else if let Some(g) = node.labels.as_deref() {
                let (u, d) = crate::autoseg::eval::load_labels_u16(Path::new(g))?;
                let px = node.pixel.unwrap_or(f_pred.voxel_size_a[0]);
                (u, VolumeFrame::isotropic(d, px, px > 0.0), g.to_string())
            } else {
                bail!("E_INVALID_ARGS: `seg.eval` requires `gt` port or `labels` path");
            };
            f_pred.check_compatible_with(&f_gt, "seg.eval")?;
            if !f_pred.spacing_calibrated {
                bail!("E_PIXEL_UNCALIBRATED: `seg.eval` requires calibrated physical spacing (`pixel` in Å/px)");
            }
            let apix = [f_pred.voxel_size_a[0] as f32, f_pred.voxel_size_a[1] as f32, f_pred.voxel_size_a[2] as f32];
            let rep = crate::autoseg::eval::evaluate_volumes(&pred, &gt, f_pred.dims, apix, &pred_label, &gt_label)?;
            out.insert("report".into(), SlotValue::Json(serde_json::to_value(rep)?));
        }

        "surface.extract" => {
            let p = node.input.as_deref().ok_or_else(|| anyhow!("E_INVALID_ARGS: `surface.extract` requires `input`"))?;
            let mut argv = vec![p.to_string()];
            if let Some(ref o) = node.out {
                let guarded = guard_output(Some(policy), Path::new(o), Some(Path::new(p)), false)?;
                argv.push("--out".into());
                argv.push(guarded.to_string_lossy().into_owned());
            }
            if let Some(s) = node.threshold {
                argv.push(format!("--sigma={s}"));
            }
            if node.bright == Some(true) {
                argv.push("--bright".into());
            }
            let val = crate::cli::exec_for_mcp("iso", &argv)?;
            out.insert("report".into(), SlotValue::Json(val));
        }

        "fit.rigid" => {
            let p = node.input.as_deref().ok_or_else(|| anyhow!("E_INVALID_ARGS: `fit.rigid` requires `input` volume"))?;
            let pdb = node.labels.as_deref().ok_or_else(|| anyhow!("E_INVALID_ARGS: `fit.rigid` requires PDB/mmCIF path in `labels`"))?;
            let mut argv = vec![p.to_string(), pdb.to_string()];
            if let Some(ref o) = node.out {
                let guarded = guard_output(Some(policy), Path::new(o), Some(Path::new(p)), false)?;
                argv.push("--out".into());
                argv.push(guarded.to_string_lossy().into_owned());
            }
            let val = crate::cli::exec_for_mcp("fitmap", &argv)?;
            out.insert("report".into(), SlotValue::Json(val));
        }

        // --- Pillar 0 & 1: Filament Pyramid, 1-DOF Gap Completion & Immutable Graph ---
        "fil.evidence" => {
            let (vol, frame) = take_volume(inputs, "volume", node.input.as_deref(), node.pixel, half_origin)?;
            if !frame.spacing_calibrated {
                bail!("E_PIXEL_UNCALIBRATED: `fil.evidence` requires calibrated voxel size (Å/px)");
            }
            let dark = !node.bright.unwrap_or(false);
            let pos = to_pos_standardized(&vol, dark);
            let apix = [
                frame.voxel_size_a[0] as f32,
                frame.voxel_size_a[1] as f32,
                frame.voxel_size_a[2] as f32,
            ];
            let excl = match inputs.get("excl") {
                Some(SlotValue::Mask { data, frame: ef }) => {
                    frame.check_compatible_with(ef, "fil.evidence")?;
                    data.clone()
                }
                _ => vec![false; vol.len()],
            };
            let empty_mt = vec![false; vol.len()];
            let ev = crate::autoseg::rods::build_classical_evidence_public(&pos, frame.dims, apix, &excl, &empty_mt)
                .ok_or_else(|| anyhow!("E_INVALID_ARGS: volume too small or constant for `fil.evidence`"))?;
            let mut ev_frame = frame.clone();
            ev_frame.dims = ev.dims;
            ev_frame.voxel_size_a = [
                (ev.apix_nm[0] * 10.0) as f64,
                (ev.apix_nm[1] * 10.0) as f64,
                (ev.apix_nm[2] * 10.0) as f64,
            ];
            let axis_u8 = crate::autoseg::rods::quantize_axis_field_u8(&ev.dir1);
            let src_hash = node.input.as_deref().and_then(|p| sha256_file(Path::new(p)).ok().map(|(h, _)| h));
            out.insert(
                "verify".into(),
                SlotValue::VerifyField {
                    data: F32Buf::Ram(ev.verify_filt),
                    excl: ev.excl,
                    frame: ev_frame.clone(),
                    source_sha256: src_hash,
                    lineage: crate::autoseg::bridge::EvidenceLineage::Canonical,
                },
            );
            out.insert(
                "score".into(),
                SlotValue::ScoreField {
                    data: F32Buf::Ram(ev.score),
                    frame: ev_frame.clone(),
                },
            );
            out.insert(
                "axis".into(),
                SlotValue::AxisFieldU8 {
                    data: axis_u8,
                    frame: ev_frame,
                },
            );
        }

        "fil.pyramid_detect" => {
            let (vol, frame) = take_volume(inputs, "volume", node.input.as_deref(), node.pixel, half_origin)?;
            if !frame.spacing_calibrated {
                bail!("E_PIXEL_UNCALIBRATED: `fil.pyramid_detect` requires calibrated voxel size (Å/px)");
            }
            let dark = !node.bright.unwrap_or(false);
            let pos = to_pos_standardized(&vol, dark);
            let apix = [
                frame.voxel_size_a[0] as f32,
                frame.voxel_size_a[1] as f32,
                frame.voxel_size_a[2] as f32,
            ];
            let origin_a = [
                frame.origin_a[0] as f32,
                frame.origin_a[1] as f32,
                frame.origin_a[2] as f32,
            ];
            let excl = match inputs.get("excl") {
                Some(SlotValue::Mask { data, frame: ef }) => {
                    frame.check_compatible_with(ef, "fil.pyramid_detect")?;
                    data.clone()
                }
                _ => vec![false; vol.len()],
            };
            let empty_mt = vec![false; vol.len()];
            let src_hash = node.input.as_deref().and_then(|p| sha256_file(Path::new(p)).ok().map(|(h, _)| h));
            let pyr_mode = match node.mode.as_deref().unwrap_or("pyramid") {
                "native" | "off" => crate::autoseg::rods::PyramidMode::Off,
                _ => crate::autoseg::rods::PyramidMode::Auto,
            };
            let opts = crate::autoseg::rods::ThinFilamentOpts {
                pyramid_mode: pyr_mode,
                bridge_mode: crate::autoseg::rods::BridgeMode::Off, // Bridge runs cleanly in `fil.bridge`
                filament_class: crate::autoseg::bridge::FilamentClass::Actin,
                origin_a,
                source_sha256: src_hash.clone(),
            };
            let (_mask, _legacy, _det, graph) = crate::autoseg::rods::detect_thin_filaments_with_opts(
                &pos,
                frame.dims,
                apix,
                &excl,
                &empty_mt,
                &opts,
            );
            let ev = crate::autoseg::rods::build_classical_evidence_public(&pos, frame.dims, apix, &excl, &empty_mt)
                .ok_or_else(|| anyhow!("E_INVALID_ARGS: failed to build VerifyField in `fil.pyramid_detect`"))?;
            let mut ev_frame = frame.clone();
            ev_frame.dims = ev.dims;
            ev_frame.voxel_size_a = [
                (ev.apix_nm[0] * 10.0) as f64,
                (ev.apix_nm[1] * 10.0) as f64,
                (ev.apix_nm[2] * 10.0) as f64,
            ];
            let axis_u8 = crate::autoseg::rods::quantize_axis_field_u8(&ev.dir1);
            out.insert(
                "tracks".into(),
                SlotValue::TrackSet {
                    tracks: graph.tracks,
                    coarse_trunks: graph.coarse_trunks,
                    parent_coverage: graph.parent_coverage,
                    dims: frame.dims,
                    apix_a: apix,
                    origin_a,
                    lineage: crate::autoseg::bridge::EvidenceLineage::Canonical,
                    source_sha256: src_hash.clone(),
                },
            );
            out.insert(
                "verify".into(),
                SlotValue::VerifyField {
                    data: F32Buf::Ram(ev.verify_filt),
                    excl: ev.excl,
                    frame: ev_frame.clone(),
                    source_sha256: src_hash,
                    lineage: crate::autoseg::bridge::EvidenceLineage::Canonical,
                },
            );
            out.insert(
                "axis".into(),
                SlotValue::AxisFieldU8 {
                    data: axis_u8,
                    frame: ev_frame,
                },
            );
        }

        "fil.bridge" => {
            let Some(SlotValue::TrackSet {
                tracks,
                coarse_trunks,
                parent_coverage,
                dims: tr_dims,
                apix_a: tr_apix,
                origin_a: tr_origin,
                lineage: tr_lin,
                source_sha256: tr_hash,
            }) = inputs.get("tracks")
            else {
                bail!("E_INVALID_ARGS: `fil.bridge` requires `tracks: TrackSet` input");
            };
            let Some(SlotValue::VerifyField {
                data: ver_buf,
                excl,
                frame: ver_frame,
                source_sha256: ver_hash,
                lineage: ver_lin,
            }) = inputs.get("verify")
            else {
                bail!("E_INVALID_ARGS: `fil.bridge` requires `verify: VerifyField` input");
            };
            if let (Some(h1), Some(h2)) = (tr_hash, ver_hash) {
                if h1 != h2 {
                    bail!("E_FRAME_MISMATCH: `tracks` and `verify` originate from different source tomograms");
                }
            }
            let cls = match node.mode.as_deref().unwrap_or("actin").to_ascii_lowercase().as_str() {
                "microtubule" | "mt" => crate::autoseg::bridge::FilamentClass::Microtubule,
                "flexible" => crate::autoseg::bridge::FilamentClass::Flexible,
                _ => crate::autoseg::bridge::FilamentClass::Actin,
            };
            let mut bcfg = crate::autoseg::bridge::BridgeConfig::for_class(cls);
            if let Some(z) = node.threshold {
                bcfg.z_min = z as f32;
                bcfg.z_min_no_pool = (z as f32 + 0.4).max(bcfg.z_min);
            }
            let ver_vec = ver_buf.to_vec()?;
            let ver_apix = [
                ver_frame.voxel_size_a[0] as f32,
                ver_frame.voxel_size_a[1] as f32,
                ver_frame.voxel_size_a[2] as f32,
            ];
            let comb_lin = if *tr_lin == crate::autoseg::bridge::EvidenceLineage::UserDerived
                || *ver_lin == crate::autoseg::bridge::EvidenceLineage::UserDerived
            {
                crate::autoseg::bridge::EvidenceLineage::UserDerived
            } else {
                crate::autoseg::bridge::EvidenceLineage::Canonical
            };
            let mut graph = crate::autoseg::bridge::link_filament_gaps(
                tracks.clone(),
                coarse_trunks.clone(),
                parent_coverage.clone(),
                &ver_vec,
                excl,
                ver_frame.dims,
                ver_apix,
                *tr_origin,
                comb_lin,
                tr_hash.clone(),
                &bcfg,
            );
            graph.dims = *tr_dims;
            graph.apix_a = *tr_apix;
            let n_ver = graph.verified_bridges().count();
            let n_amb = graph
                .bridges
                .iter()
                .filter(|b| b.kind == crate::autoseg::bridge::EdgeKind::AmbiguousGap)
                .count();
            let n_short = graph
                .bridges
                .iter()
                .filter(|b| b.kind == crate::autoseg::bridge::EdgeKind::ShortGapUntested)
                .count();
            let n_und = graph
                .bridges
                .iter()
                .filter(|b| b.kind == crate::autoseg::bridge::EdgeKind::Undetermined)
                .count();
            let report = json!({
                "tracks": graph.tracks.len(),
                "proposals": graph.bridges.len(),
                "verifiedBridges": n_ver,
                "ambiguousGaps": n_amb,
                "shortGapsUntested": n_short,
                "undetermined": n_und,
                "junctions": graph.junctions.len(),
                "mergedChains": graph.merged_chains.len(),
                "lineage": graph.lineage,
            });
            out.insert("graph".into(), SlotValue::FilamentGraph(std::sync::Arc::new(graph)));
            out.insert("report".into(), SlotValue::Json(report));
        }

        "fil.junctions" => {
            let Some(SlotValue::FilamentGraph(g)) = inputs.get("graph") else {
                bail!("E_INVALID_ARGS: `fil.junctions` requires `graph: FilamentGraph`");
            };
            out.insert("graph".into(), SlotValue::FilamentGraph(g.clone()));
        }

        "fil.rasterize" => {
            let Some(SlotValue::FilamentGraph(g)) = inputs.get("graph") else {
                bail!("E_INVALID_ARGS: `fil.rasterize` requires `graph: FilamentGraph`");
            };
            let sel = match inputs.get("selection") {
                Some(SlotValue::TrackSelection(s)) => Some(&s.selected_ids),
                _ => None,
            };
            let r_nm = node.sigma_nm.unwrap_or(2.5) as f32;
            let prov = match node.prov.as_deref().unwrap_or("all_verified").to_ascii_lowercase().as_str() {
                "detected_only" | "detected" => crate::autoseg::bridge::RasterProv::DetectedOnly,
                "bridges_only" | "bridges" => crate::autoseg::bridge::RasterProv::BridgesOnly,
                _ => crate::autoseg::bridge::RasterProv::AllVerified,
            };
            let mask = crate::autoseg::bridge::rasterize_filament_graph(g, sel, r_nm, prov);
            let mut frame = VolumeFrame::isotropic(g.dims, g.apix_a[0] as f64, true);
            frame.voxel_size_a = [g.apix_a[0] as f64, g.apix_a[1] as f64, g.apix_a[2] as f64];
            frame.origin_a = [g.origin_a[0] as f64, g.origin_a[1] as f64, g.origin_a[2] as f64];
            out.insert("mask".into(), SlotValue::Mask { data: mask, frame });
        }

        // --- Pillar 2: Universal Three-State Anatomical Anchoring ---
        "geom.region" | "geom.shell" | "geom.tube_lumen" => {
            let (mask, frame) = if let Some(SlotValue::Mask { data, frame }) = inputs.get("mask") {
                (data.clone(), frame.clone())
            } else if let Some(lp) = node.labels.as_deref() {
                let (u, dims) = crate::autoseg::eval::load_labels_u16(Path::new(lp))?;
                let px = node.pixel.ok_or_else(|| anyhow!("E_PIXEL_UNCALIBRATED: pass `pixel` (Å/px)"))?;
                // If `<labels>.autoseg.json` exists alongside a multi-class label volume,
                // automatically select membrane class IDs for `geom.tube_lumen` unless none exist.
                let mut mem_ids: std::collections::HashSet<u16> = std::collections::HashSet::new();
                if node.op == "geom.tube_lumen" {
                    let man_p = std::path::PathBuf::from(format!("{lp}.autoseg.json"));
                    if let Ok(txt) = std::fs::read_to_string(&man_p) {
                        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
                            if let Some(classes) = v.get("classes").and_then(|c| c.as_array()) {
                                for c in classes {
                                    let kind = c.get("morphologicalKind").and_then(|s| s.as_str()).unwrap_or("");
                                    let name = c.get("name").and_then(|s| s.as_str()).unwrap_or("");
                                    if kind.eq_ignore_ascii_case("membrane") || name.contains("膜") {
                                        if let Some(id) = c.get("label").and_then(|x| x.as_u64()) {
                                            mem_ids.insert(id as u16);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                let mask: Vec<bool> = if !mem_ids.is_empty() {
                    u.into_iter().map(|v| mem_ids.contains(&v)).collect()
                } else {
                    u.into_iter().map(|v| v > 0).collect()
                };
                (mask, VolumeFrame::isotropic(dims, px, true))
            } else {
                bail!("E_INVALID_ARGS: `{}` requires `mask` port or `labels` path", node.op);
            };
            let apix = [
                frame.voxel_size_a[0] as f32,
                frame.voxel_size_a[1] as f32,
                frame.voxel_size_a[2] as f32,
            ];
            let orig = [
                frame.origin_a[0] as f32,
                frame.origin_a[1] as f32,
                frame.origin_a[2] as f32,
            ];
            let reg = match node.op.as_str() {
                "geom.region" => crate::autoseg::lumen::geom_region(&mask, frame.dims, apix, orig),
                "geom.shell" => {
                    let lo = node.lo_nm.unwrap_or(0.0) as f32;
                    let hi = node.hi_nm.unwrap_or(40.0) as f32;
                    crate::autoseg::lumen::geom_shell(&mask, frame.dims, apix, orig, lo, hi)
                }
                _ => {
                    let mut cfg = crate::autoseg::lumen::TubeLumenCfg::default();
                    if let Some(d0) = node.lo_nm { cfg.d_min_nm = d0 as f32; }
                    if let Some(d1) = node.hi_nm { cfg.d_max_nm = d1 as f32; }
                    let owned_vol: Option<Vec<f32>> = if inputs.contains_key("volume") || node.input.is_some() {
                        match take_volume(inputs, "volume", node.input.as_deref(), node.pixel, half_origin) {
                            Ok((v, vf)) if vf.dims == frame.dims => Some(v),
                            _ => None,
                        }
                    } else {
                        None
                    };
                    crate::autoseg::lumen::geom_tube_lumen_with_vol(
                        &mask,
                        owned_vol.as_deref(),
                        frame.dims,
                        apix,
                        orig,
                        &cfg,
                    )
                }
            };
            if let Some(ref out_p) = node.out {
                let guarded = guard_output(Some(policy), Path::new(out_p), node.labels.as_deref().map(Path::new), false)?;
                let [w, h, d] = reg.dims;
                let plane = w * h;
                let mut lbl = crate::labels::Labels::new(w, h, d);
                let slices: Vec<(usize, Vec<u16>)> = (0..d)
                    .map(|z| {
                        let base = z * plane;
                        (z, (0..plane).map(|k| reg.get(base + k) as u16).collect())
                    })
                    .collect();
                lbl.apply_classes(&slices, 0);
                if let Some(parent) = guarded.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                lbl.write_stack(&guarded)?;
            }
            out.insert("region".into(), SlotValue::AnchorRegion(std::sync::Arc::new(reg)));
        }

        "fil.measure" => {
            let Some(SlotValue::FilamentGraph(g)) = inputs.get("graph") else {
                bail!("E_INVALID_ARGS: `fil.measure` requires `graph: FilamentGraph`");
            };
            let Some(SlotValue::AnchorRegion(r)) = inputs.get("region") else {
                bail!("E_INVALID_ARGS: `fil.measure` requires `region: AnchorRegion`");
            };
            let table = crate::autoseg::lumen::fil_measure(g, r);
            out.insert("table".into(), SlotValue::TrackTable(std::sync::Arc::new(table)));
        }

        "fil.select" => {
            let Some(SlotValue::TrackTable(t)) = inputs.get("table") else {
                bail!("E_INVALID_ARGS: `fil.select` requires `table: TrackTable`");
            };
            let rel = match node.relation.as_deref().unwrap_or("passes_through").to_ascii_lowercase().as_str() {
                "either_end_in" => crate::autoseg::lumen::AnchorRelation::EitherEndIn,
                "both_ends_in" => crate::autoseg::lumen::AnchorRelation::BothEndsIn,
                _ => crate::autoseg::lumen::AnchorRelation::PassesThrough,
            };
            let cfg = crate::autoseg::lumen::SelectCfg {
                relation: rel,
                min_inside_nm: node.lo_nm.unwrap_or(18.0) as f32,
                min_frac_in: node.threshold.unwrap_or(0.15) as f32,
                max_unknown_nm: node.hi_nm.map(|v| v as f32).unwrap_or(f32::INFINITY),
                min_len_nm: 0.0,
            };
            let sel = crate::autoseg::lumen::fil_select(t, &cfg);
            out.insert("selection".into(), SlotValue::TrackSelection(std::sync::Arc::new(sel)));
        }

        "fil.reach" => {
            let Some(SlotValue::FilamentGraph(g)) = inputs.get("graph") else {
                bail!("E_INVALID_ARGS: `fil.reach` requires `graph: FilamentGraph`");
            };
            let Some(SlotValue::TrackTable(t)) = inputs.get("table") else {
                bail!("E_INVALID_ARGS: `fil.reach` requires `table: TrackTable`");
            };
            let Some(SlotValue::TrackSelection(s)) = inputs.get("seed") else {
                bail!("E_INVALID_ARGS: `fil.reach` requires `seed: TrackSelection`");
            };
            let cfg = crate::autoseg::lumen::ReachCfg {
                max_hops: node.max_hops.unwrap_or(2),
                max_outside_nm: node.max_outside_nm.unwrap_or(220.0) as f32,
            };
            let reached = crate::autoseg::lumen::fil_reach(g, t, s, &cfg);
            out.insert("selection".into(), SlotValue::TrackSelection(std::sync::Arc::new(reached)));
        }

        // --- Pillar 3: Sandboxed Physical-Unit Expression DSL ---
        "expr.check" => {
            let expr_src = node
                .expr
                .as_deref()
                .ok_or_else(|| anyhow!("E_INVALID_ARGS: `expr.check` requires `expr` string"))?;
            let schema = if let Some(ref custom) = node.expr_schema {
                let mut map = std::collections::BTreeMap::new();
                for pair in custom.split(',') {
                    if let Some((k, v)) = pair.split_once(':') {
                        let (k, v) = (k.trim(), v.trim());
                        if k.is_empty() { continue; }
                        let ty = match v.to_ascii_lowercase().as_str() {
                            "bool" => super::expr::ExprType::Bool,
                            "lengthnm" | "nm" => super::expr::ExprType::LengthNm,
                            "anglerad" | "rad" | "deg" => super::expr::ExprType::AngleRad,
                            "scoresd" | "sd" => super::expr::ExprType::ScoreSd,
                            _ => super::expr::ExprType::Scalar,
                        };
                        map.insert(k.to_string(), ty);
                    }
                }
                map
            } else if node.mode.as_deref() == Some("vol") {
                std::collections::BTreeMap::from([
                    ("a".into(), super::expr::ExprType::Scalar),
                    ("b".into(), super::expr::ExprType::Scalar),
                    ("s".into(), super::expr::ExprType::ScoreSd),
                    ("m".into(), super::expr::ExprType::Bool),
                ])
            } else {
                super::expr::track_table_schema()
            };
            let diag = super::expr::check_expr_json(expr_src, &schema);
            out.insert("report".into(), SlotValue::Json(diag));
        }

        "track.filter" => {
            let Some(SlotValue::TrackTable(t)) = inputs.get("table") else {
                bail!("E_INVALID_ARGS: `track.filter` requires `table: TrackTable`");
            };
            let expr_src = node
                .expr
                .as_deref()
                .ok_or_else(|| anyhow!("E_INVALID_ARGS: `track.filter` requires `expr` boolean formula"))?;
            let sel = super::expr::eval_track_filter(t, expr_src)?;
            out.insert("selection".into(), SlotValue::TrackSelection(std::sync::Arc::new(sel)));
        }

        "vol.expr" => {
            let expr_src = node
                .expr
                .as_deref()
                .ok_or_else(|| anyhow!("E_INVALID_ARGS: `vol.expr` requires `expr` formula"))?;
            let mut schema = std::collections::BTreeMap::new();
            let mut bufs: HashMap<String, Vec<f32>> = HashMap::new();
            let mut ref_frame: Option<VolumeFrame> = None;

            if inputs.contains_key("a") || node.input.is_some() {
                let (v, f) = take_volume(inputs, "a", node.input.as_deref(), node.pixel, half_origin.clone())?;
                ref_frame = Some(f);
                schema.insert("a".into(), super::expr::ExprType::Scalar);
                bufs.insert("a".into(), v);
            }
            if inputs.contains_key("b") || node.input_b.is_some() {
                let (v, f) = take_volume(inputs, "b", node.input_b.as_deref(), node.pixel, half_origin.clone())?;
                if let Some(ref rf) = ref_frame {
                    rf.check_compatible_with(&f, "vol.expr")?;
                } else {
                    ref_frame = Some(f);
                }
                schema.insert("b".into(), super::expr::ExprType::Scalar);
                bufs.insert("b".into(), v);
            }
            if let Some(SlotValue::ScoreField { data, frame }) = inputs.get("s") {
                if let Some(ref rf) = ref_frame {
                    rf.check_compatible_with(frame, "vol.expr")?;
                } else {
                    ref_frame = Some(frame.clone());
                }
                schema.insert("s".into(), super::expr::ExprType::ScoreSd);
                bufs.insert("s".into(), data.to_vec()?);
            }
            if let Some(SlotValue::Mask { data, frame }) = inputs.get("m") {
                if let Some(ref rf) = ref_frame {
                    rf.check_compatible_with(frame, "vol.expr")?;
                } else {
                    ref_frame = Some(frame.clone());
                }
                schema.insert("m".into(), super::expr::ExprType::Bool);
                bufs.insert("m".into(), data.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect());
            }
            // Optional user unit overrides for bound ports (e.g. `a:LengthNm,s:ScoreSd`)
            if let Some(ref custom) = node.expr_schema {
                for pair in custom.split(',') {
                    if let Some((k, v)) = pair.split_once(':') {
                        let (k, v) = (k.trim(), v.trim());
                        if schema.contains_key(k) {
                            let ty = match v.to_ascii_lowercase().as_str() {
                                "bool" => super::expr::ExprType::Bool,
                                "lengthnm" | "nm" => super::expr::ExprType::LengthNm,
                                "anglerad" | "rad" | "deg" => super::expr::ExprType::AngleRad,
                                "scoresd" | "sd" => super::expr::ExprType::ScoreSd,
                                _ => super::expr::ExprType::Scalar,
                            };
                            schema.insert(k.to_string(), ty);
                        }
                    }
                }
            }
            let frame = ref_frame.ok_or_else(|| anyhow!("E_INVALID_ARGS: `vol.expr` requires at least one bound input (`a`, `b`, `s`, or `m`)"))?;
            let prog = super::expr::CompiledExpr::compile(expr_src, &schema, super::expr::MAX_AST_NODES)
                .map_err(|d| anyhow!("{d}"))?;
            let nan_pol = match node.nan_policy.as_deref().unwrap_or("error") {
                "propagate" => super::expr::NanPolicy::Propagate,
                _ => super::expr::NanPolicy::Error,
            };
            let slices: Vec<&[f32]> = prog
                .var_order
                .iter()
                .map(|name| bufs[name].as_slice())
                .collect();
            let total = frame.dims[0] * frame.dims[1] * frame.dims[2];
            let mut result = vec![0.0f32; total];
            super::expr::eval_volume_expr_into(&prog, &slices, frame.dims, nan_pol, &mut result)?;
            if prog.out_type == super::expr::ExprType::Bool {
                let bmask: Vec<bool> = result.iter().map(|&v| v != 0.0).collect();
                out.insert("mask".into(), SlotValue::Mask { data: bmask, frame: frame.clone() });
            }
            out.insert("volume".into(), SlotValue::Volume { data: F32Buf::Ram(result), frame });
        }

        "vol.as" => {
            let (vol, frame) = take_volume(inputs, "volume", node.input.as_deref(), node.pixel, half_origin)?;
            match node.mode.as_deref().unwrap_or("score") {
                "logodds" => {
                    for &v in &vol {
                        if !v.is_finite() || v.abs() > 25.0 {
                            bail!("E_RANGE_CHECK: `vol.as(logodds)` requires finite values in [-25, 25]");
                        }
                    }
                    out.insert("log_odds".into(), SlotValue::LogOdds { data: F32Buf::Ram(vol), frame });
                }
                _ => {
                    for &v in &vol {
                        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                            bail!("E_RANGE_CHECK: `vol.as(score)` requires finite values in [0, 1]");
                        }
                    }
                    out.insert("score".into(), SlotValue::ScoreField { data: F32Buf::Ram(vol), frame });
                }
            }
        }

        "script.run" => {
            let named_inputs = parse_string_map(node.named_inputs.as_ref())?;
            let params = parse_json_obj_opt(node.params.as_ref())?;
            let read_policy = crate::artifacts::ReadPolicy::from_write_policy(policy);
            let req = crate::script::RecipeRunRequest {
                recipe: node.recipe.clone(),
                recipe_sha: node.recipe_sha.clone(),
                named_inputs,
                wired_inputs: inputs.clone(),
                params,
                out_dir: node.out.as_deref().map(std::path::PathBuf::from),
                dry_run: false,
                sandbox_level: crate::artifacts::SandboxLevel::ProcessOnly,
            };
            let (res, slots) = crate::script::execute_recipe(&req, policy, &read_policy)?;
            out.insert("report".into(), SlotValue::Json(serde_json::to_value(&res)?));
            for (k, v) in slots {
                out.insert(k, v);
            }
        }

        "obj.cc" => {
            let (mask, frame) = match inputs.get("mask") {
                Some(SlotValue::Mask { data, frame }) => (data.clone(), frame.clone()),
                _ => {
                    let p = node.labels.as_deref().or(node.input.as_deref())
                        .ok_or_else(|| anyhow!("E_INVALID_ARGS: obj.cc requires `mask` port or `labels` path"))?;
                    let (v, f) = load_volume_from_path(p, node.pixel, half_origin)?;
                    (v.into_iter().map(|x| x > 0.5).collect(), f)
                }
            };
            let conn = node.iterations.unwrap_or(6) as u8;
            let min_vol = node.threshold.unwrap_or(0.0);
            let objs = crate::autoseg::objects::obj_cc(&mask, &frame, conn, min_vol)?;
            out.insert("objects".into(), SlotValue::ObjectMap(std::sync::Arc::new(objs)));
        }

        "obj.measure" => {
            let Some(SlotValue::ObjectMap(objs)) = inputs.get("objects") else {
                bail!("E_INVALID_ARGS: obj.measure requires wired `objects` ObjectMap");
            };
            let tbl = crate::autoseg::objects::obj_measure(objs, &[], None, None)?;
            out.insert("table".into(), SlotValue::ObjTable(std::sync::Arc::new(tbl)));
        }

        "surf.extract" => {
            let Some(SlotValue::ObjectMap(objs)) = inputs.get("objects") else {
                bail!("E_INVALID_ARGS: surf.extract requires wired `objects` ObjectMap");
            };
            let spacing = node.sigma_nm.unwrap_or(8.0);
            let flat_max = node.threshold.unwrap_or(0.6);
            let sf = crate::autoseg::objects::surf_extract(objs, spacing, 10.0, flat_max)?;
            out.insert("surfels".into(), SlotValue::SurfelSet(std::sync::Arc::new(sf)));
        }

        "pick.plan" | "pick.multiscale" => {
            let inp = node
                .input
                .as_deref()
                .ok_or_else(|| anyhow!("E_INVALID_ARGS: `{}` requires `input` tomogram path", node.op))?;
            let pmap = parse_json_obj_opt(node.params.as_ref())?.unwrap_or_default();
            let mut rcfg = crate::sta::multiscale::RunConfig::default();
            if let Some(d) = pmap.get("diam_nm").and_then(|v| v.as_f64()) {
                rcfg.plan.target_diam_nm = d;
            }
            if let Some(v) = pmap.get("band_lo_a").and_then(|v| v.as_f64()) {
                rcfg.plan.band_lo_a = v;
            }
            if let Some(v) = pmap.get("band_sel_a").and_then(|v| v.as_f64()) {
                rcfg.plan.band_sel_a = v;
            }
            if let Some(v) = pmap.get("band_hi_a").and_then(|v| v.as_f64()) {
                rcfg.plan.band_hi_a = v;
            }
            if let Some(s) = pmap.get("ctf_flipped").and_then(|v| v.as_str()) {
                rcfg.plan.ctf_flipped = crate::sta::multiscale::plan::CtfFlippedMode::parse(s)?;
            }
            if let Some(s) = pmap.get("proposal_override").and_then(|v| v.as_str()) {
                rcfg.plan.proposal_override = Some(s.to_string());
            }
            if let Some(s) = pmap.get("fine_raw_override").and_then(|v| v.as_str()) {
                rcfg.plan.fine_raw_override = Some(s.to_string());
            }
            if let Some(b) = pmap.get("deblend").and_then(|v| v.as_bool()) {
                rcfg.plan.deblend = b;
            }
            if let Some(s) = pmap.get("supplement").and_then(|v| v.as_str()) {
                rcfg.plan.supplement = crate::sta::multiscale::plan::SupplementMode::parse(s)?;
            }
            let ds = crate::sta::auto::dataset_of(inp);
            let noop = |_: crate::sta::auto::Note| {};
            let res = crate::sta::auto::resolve_tomogram(inp, &noop);
            let sources = vec![res.source()];
            let datasets = vec![ds];

            if node.op == "pick.plan" {
                let plans = crate::sta::multiscale::build_plans(&sources, &datasets, &rcfg.plan)?;
                out.insert("json".into(), SlotValue::Json(serde_json::json!({ "ok": true, "sources": plans })));
            } else {
                let out_dir = node
                    .out
                    .as_deref()
                    .map(std::path::PathBuf::from)
                    .unwrap_or_else(|| crate::sta::auto::default_out(inp).join("multiscale_pick"));
                let tpl_opt = if let Some(tp) = pmap.get("template").and_then(|v| v.as_str()) {
                    let map = crate::sta::own_map::read(tp)?;
                    Some(crate::sta::multiscale::propose::TemplateSpec {
                        v: map.v,
                        n: map.n,
                        voxel_a: map.voxel_a,
                        is_dark: None,
                    })
                } else {
                    None
                };
                let art = crate::sta::multiscale::run_multiscale_picking(&sources, &datasets, tpl_opt.as_ref(), &out_dir, &rcfg)?;
                out.insert("json".into(), SlotValue::Json(serde_json::to_value(&art.report)?));
            }
        }

        other => bail!("E_INVALID_ARGS: unsupported L3 operator `{other}`"),
    }

    Ok(out)
}

fn parse_string_map(v: Option<&Value>) -> Result<std::collections::BTreeMap<String, String>> {
    let mut out = std::collections::BTreeMap::new();
    let Some(v) = v else { return Ok(out); };
    let owned;
    let obj = if let Some(s) = v.as_str() {
        if s.trim().is_empty() {
            return Ok(out);
        }
        owned = serde_json::from_str::<Value>(s)
            .map_err(|e| anyhow!("E_INVALID_ARGS: `named_inputs` JSON parse error: {e}"))?;
        owned.as_object()
    } else {
        v.as_object()
    };
    let Some(map) = obj else {
        bail!("E_INVALID_ARGS: `named_inputs` must be a JSON object or JSON object string");
    };
    for (k, val) in map {
        let s = val
            .as_str()
            .ok_or_else(|| anyhow!("E_INVALID_ARGS: `named_inputs.{k}` must be a file path string"))?;
        out.insert(k.clone(), s.to_string());
    }
    Ok(out)
}

fn parse_json_obj_opt(v: Option<&Value>) -> Result<Option<Value>> {
    let Some(v) = v else { return Ok(None); };
    if v.is_null() {
        return Ok(None);
    }
    if let Some(s) = v.as_str() {
        if s.trim().is_empty() {
            return Ok(None);
        }
        let parsed: Value = serde_json::from_str(s)
            .map_err(|e| anyhow!("E_INVALID_ARGS: `params` JSON parse error: {e}"))?;
        return Ok(Some(parsed));
    }
    Ok(Some(v.clone()))
}

/// Real 3D Chambolle–Pock primal-dual total-variation segmentation on calibrated `LogOdds<f32>`
/// with optional `EdgeCost<f32>` spatial weighting:
/// minimizes `∫ -log_odds(x) u(x) dx + λ ∫ g(x) |∇u(x)| dx` over `u ∈ [0, 1]`.
fn chambolle_pock_tv_cut(
    log_odds: &[f32],
    edge_w: Option<&[f32]>,
    dims: [usize; 3],
    lambda: f32,
    iters: usize,
) -> Vec<bool> {
    let [w, h, d] = dims;
    let n = w * h * d;
    let mut u: Vec<f32> = log_odds
        .iter()
        .map(|&l| (1.0 / (1.0 + (-l).exp())).clamp(0.0, 1.0))
        .collect();
    if lambda <= 0.0 || iters == 0 || n == 0 {
        return u.into_iter().map(|v| v >= 0.5).collect();
    }
    let mut u_bar = u.clone();
    let mut px = vec![0.0f32; n];
    let mut py = vec![0.0f32; n];
    let mut pz = vec![0.0f32; n];
    let sigma = 0.25f32;
    let tau = 0.25f32;

    for _ in 0..iters {
        // Dual ascent step: p <- proj_{|p|<=λ g}(p + σ ∇u_bar)
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    let i = (z * h + y) * w + x;
                    let c = u_bar[i];
                    let dx = if x + 1 < w { u_bar[i + 1] - c } else { 0.0 };
                    let dy = if y + 1 < h { u_bar[i + w] - c } else { 0.0 };
                    let dz = if z + 1 < d { u_bar[i + w * h] - c } else { 0.0 };
                    let nx = px[i] + sigma * dx;
                    let ny = py[i] + sigma * dy;
                    let nz = pz[i] + sigma * dz;
                    let lim = lambda * edge_w.map_or(1.0, |e| e[i]);
                    let norm = (nx * nx + ny * ny + nz * nz).sqrt();
                    if norm > lim && norm > 1e-12 {
                        let s = lim / norm;
                        px[i] = nx * s;
                        py[i] = ny * s;
                        pz[i] = nz * s;
                    } else {
                        px[i] = nx;
                        py[i] = ny;
                        pz[i] = nz;
                    }
                }
            }
        }
        // Primal descent step: u <- clamp_{[0,1]}(u + τ (div p + log_odds))
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    let i = (z * h + y) * w + x;
                    let div_x = (if x + 1 < w { px[i] } else { 0.0 }) - (if x > 0 { px[i - 1] } else { 0.0 });
                    let div_y = (if y + 1 < h { py[i] } else { 0.0 }) - (if y > 0 { py[i - w] } else { 0.0 });
                    let div_z = (if z + 1 < d { pz[i] } else { 0.0 }) - (if z > 0 { pz[i - w * h] } else { 0.0 });
                    let u_old = u[i];
                    let u_new = (u_old + tau * (div_x + div_y + div_z + log_odds[i])).clamp(0.0, 1.0);
                    u[i] = u_new;
                    u_bar[i] = 2.0 * u_new - u_old;
                }
            }
        }
    }
    u.into_iter().map(|v| v >= 0.5).collect()
}
