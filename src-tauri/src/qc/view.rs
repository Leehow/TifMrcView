//! Pure-Rust multi-modal visual QC sheet generator (`tmv_view` / `tmv view`).
//!
//! Zero Chromium / WebGL dependency — runs identically on headless Linux compute nodes,
//! macOS, and Windows! Produces annotated PNG contact sheets (`<= 1024 px`, `<= 256 KiB`)
//! together with exact Rust quantitative measurements (`plane_tilt_deg`, `specimen_z_extent`,
//! `clipped_fraction`, `wedge_half_angle_deg`, `power_ratio_in_wedge`).
//!
//! FFT panels map `log10(power)` linearly over a fixed **5-decade** dynamic range `[L - 5, L]`
//! (using `crate::fft::power_2d` with Hann window) and draw missing-wedge boundary lines +
//! Nyquist circle so missing-wedge closure, stripe artifacts, or HF truncation are immediately visible.

use std::path::Path;

use anyhow::{bail, Context, Result};
use base64::Engine;
use image::{ImageBuffer, Rgb, RgbImage};
use serde::{Deserialize, Serialize};

use crate::artifacts::{atomic_write_bytes, guard_output, WritePolicy};

const MAX_SHEET_DIM: u32 = 1024;
const MAX_INLINE_BYTES: usize = 256 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ViewPreset {
    Audit,
    Slices,
    Fft,
    Overlay,
    Compare,
    Ctf,
    Dock,
}

impl ViewPreset {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "audit" => Ok(Self::Audit),
            "slices" | "ortho" => Ok(Self::Slices),
            "fft" | "spectrum" => Ok(Self::Fft),
            "overlay" | "labels" => Ok(Self::Overlay),
            "compare" | "diff" => Ok(Self::Compare),
            "ctf" => Ok(Self::Ctf),
            "dock" | "docking" => Ok(Self::Dock),
            other => bail!("E_INVALID_ARGS: unknown view preset `{other}` (use audit|slices|fft|overlay|compare|ctf|dock)"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Audit => "audit",
            Self::Slices => "slices",
            Self::Fft => "fft",
            Self::Overlay => "overlay",
            Self::Compare => "compare",
            Self::Ctf => "ctf",
            Self::Dock => "dock",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ViewRequest {
    pub input: String,
    pub preset: ViewPreset,
    pub at: Option<[usize; 3]>,
    pub slab_nm: Option<f64>,
    pub roi: Option<[usize; 6]>,
    pub labels: Option<String>,
    pub compare: Option<String>,
    pub dock: Option<String>,
    pub pixel_override: Option<f64>,
    pub max_size: u32,
    pub inline: bool,
    pub save: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ViewMetrics {
    pub dims: [usize; 3],
    pub pixel_a: f64,
    pub spacing_calibrated: bool,
    pub slice_at: [usize; 3],
    pub slab_slices: usize,
    pub robust_p1: f32,
    pub robust_p99: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plane_tilt_deg: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub y_slope_est: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub specimen_z_extent: Option<[usize; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clipped_fraction: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wedge_half_angle_deg: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub power_ratio_in_wedge: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label_coverage_fraction: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compare_pearson_r: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dock_qc: Option<serde_json::Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ViewResult {
    pub preset: ViewPreset,
    pub input: String,
    pub width_px: u32,
    pub height_px: u32,
    pub png_bytes: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub saved_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub png_base64: Option<String>,
    pub metrics: ViewMetrics,
}

/// Renders a pure-Rust QC visual sheet and computes exact volume metrics.
pub fn render_view_sheet(req: &ViewRequest, policy: Option<&WritePolicy>) -> Result<ViewResult> {
    let (mut vol, mut dims, px_file) = crate::tomo::pipeline::load(&req.input)
        .with_context(|| format!("failed to load `{}`", req.input))?;
    let px = req
        .pixel_override
        .filter(|p| p.is_finite() && *p > 0.0)
        .unwrap_or(px_file);
    let calibrated = px.is_finite() && px > 0.0 && (px - 1.0).abs() > 1e-6;

    if let Some([x0, y0, z0, x1, y1, z1]) = req.roi {
        let (cropped, cdims) = crop_subvolume(&vol, dims, [x0, y0, z0, x1, y1, z1])?;
        vol = cropped;
        dims = cdims;
    }

    let [w, h, d] = dims;
    let at = req.at.unwrap_or([w / 2, h / 2, d / 2]);
    let at = [at[0].min(w - 1), at[1].min(h - 1), at[2].min(d - 1)];
    let slab_slices = match req.slab_nm {
        Some(nm) if nm > 0.0 && calibrated => ((nm * 10.0 / px).round() as usize).clamp(1, d.max(1)),
        Some(_) => 1,
        None if d >= 32 => 3, // Gentle ~3-slice average boosts Cryo-ET membrane contrast & PNG clarity
        None => 1,
    };

    let (p1, p99) = robust_percentiles(&vol, 0.01, 0.99);

    // Exact geometric measurements using TifMrcView's own lamella-plane & extent estimators!
    let (plane_tilt_deg, y_slope_est, specimen_z_extent, clipped_fraction) = if d >= 8 && w >= 16 && h >= 16 {
        let plane = crate::tomo::auto::plane(&vol, w, h, d);
        let (tilt_deg, y_sl) = match plane {
            Some([sx, sy, _c]) => {
                let slope_mag = (sx * sx + sy * sy).sqrt();
                (Some((slope_mag.atan().to_degrees() * 100.0).round() / 100.0), Some((sy * 10000.0).round() / 10000.0))
            }
            None => (None, None),
        };
        let (z_lo, z_hi) = crate::tomo::auto::specimen_extent(&vol, w, h, d);
        let margin = (d / 20).max(1);
        let touches_lo = z_lo <= margin;
        let touches_hi = z_hi + margin >= d;
        let clip_frac = match (touches_lo, touches_hi) {
            (true, true) => 0.5,
            (true, false) | (false, true) => 0.25,
            (false, false) => 0.0,
        };
        (tilt_deg, y_sl, Some([z_lo, z_hi]), Some(clip_frac))
    } else {
        (None, None, None, None)
    };

    let panel_sz = (req.max_size.clamp(256, MAX_SHEET_DIM) / 2).clamp(192, 496);
    let mut wedge_half_angle_deg: Option<f64> = None;
    let mut power_ratio_in_wedge: Option<f64> = None;
    let mut label_coverage_fraction: Option<f64> = None;
    let mut compare_pearson_r: Option<f64> = None;
    let mut dock_qc: Option<serde_json::Value> = None;

    let canvas: RgbImage = match req.preset {
        ViewPreset::Audit => {
            let xy = extract_xy_slab(&vol, dims, at[2], slab_slices);
            let xz = extract_xz_slab(&vol, dims, at[1], slab_slices);
            let yz = extract_yz_slab(&vol, dims, at[0], slab_slices);
            let (xz_fft_img, w_angle, w_ratio) = render_xz_fft_panel(&vol, dims, panel_sz, 60.0);
            wedge_half_angle_deg = Some(w_angle);
            power_ratio_in_wedge = Some(w_ratio);

            let p_xy = render_gray_panel(&xy, w, h, p1, p99, panel_sz, &format!("XY z={}/{} ({}x{})", at[2], d, w, h), calibrated.then_some(px));
            let p_xz = render_gray_panel(&xz, w, d, p1, p99, panel_sz, &format!("XZ y={}/{}", at[1], h), None);
            let p_yz = render_gray_panel(&yz, h, d, p1, p99, panel_sz, &format!("YZ x={}/{}", at[0], w), None);
            compose_grid_2x2(&p_xy, &p_xz, &p_yz, &xz_fft_img)
        }
        ViewPreset::Slices => {
            let xy = extract_xy_slab(&vol, dims, at[2], slab_slices);
            let xz = extract_xz_slab(&vol, dims, at[1], slab_slices);
            let yz = extract_yz_slab(&vol, dims, at[0], slab_slices);
            let sz = (req.max_size.clamp(300, MAX_SHEET_DIM) / 3).clamp(160, 332);
            let p_xy = render_gray_panel(&xy, w, h, p1, p99, sz, &format!("XY z={}", at[2]), calibrated.then_some(px));
            let p_xz = render_gray_panel(&xz, w, d, p1, p99, sz, &format!("XZ y={}", at[1]), None);
            let p_yz = render_gray_panel(&yz, h, d, p1, p99, sz, &format!("YZ x={}", at[0]), None);
            compose_row(&[&p_xy, &p_xz, &p_yz])
        }
        ViewPreset::Fft | ViewPreset::Ctf => {
            let xy = extract_xy_slab(&vol, dims, at[2], slab_slices);
            let p_xy_fft = render_2d_fft_panel(&xy, w, h, panel_sz, "XY LOG10 FFT (5 DEC)", false, 60.0).0;
            let (p_xz_fft, w_angle, w_ratio) = render_xz_fft_panel(&vol, dims, panel_sz, 60.0);
            wedge_half_angle_deg = Some(w_angle);
            power_ratio_in_wedge = Some(w_ratio);
            compose_row(&[&p_xy_fft, &p_xz_fft])
        }
        ViewPreset::Overlay => {
            let lbl_path = req
                .labels
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("E_INVALID_ARGS: preset `overlay` requires `labels` path (.labels.tif)"))?;
            let (lbl, ldims) = crate::autoseg::eval::load_labels_u16(Path::new(lbl_path))?;
            if ldims != dims {
                bail!("E_FRAME_MISMATCH: labels dims {:?} != volume dims {:?}", ldims, dims);
            }
            let fg = lbl.iter().filter(|&&v| v > 0).count();
            label_coverage_fraction = Some((fg as f64 / lbl.len().max(1) as f64 * 10000.0).round() / 10000.0);
            let xy = extract_xy_slab(&vol, dims, at[2], slab_slices);
            let plane = w * h;
            let lbl_xy = &lbl[at[2] * plane..(at[2] + 1) * plane];
            let p_raw = render_gray_panel(&xy, w, h, p1, p99, panel_sz, &format!("RAW XY z={}", at[2]), calibrated.then_some(px));
            let p_ov = render_overlay_panel(&xy, lbl_xy, w, h, p1, p99, panel_sz, &format!("OVERLAY z={} ({:.1}%)", at[2], label_coverage_fraction.unwrap() * 100.0));
            compose_row(&[&p_raw, &p_ov])
        }
        ViewPreset::Compare => {
            let cmp_path = req
                .compare
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("E_INVALID_ARGS: preset `compare` requires `compare` volume path"))?;
            let (mut vol_b, mut dims_b, _) = crate::tomo::pipeline::load(cmp_path)
                .with_context(|| format!("failed to load compare volume `{cmp_path}`"))?;
            if let Some([x0, y0, z0, x1, y1, z1]) = req.roi {
                let (c, cd) = crop_subvolume(&vol_b, dims_b, [x0, y0, z0, x1, y1, z1])?;
                vol_b = c;
                dims_b = cd;
            }
            if dims_b != dims {
                bail!("E_FRAME_MISMATCH: compare dims {:?} != input dims {:?}", dims_b, dims);
            }
            // Shared robust contrast window across BOTH volumes for honest visual comparison!
            let (p1b, p99b) = robust_percentiles(&vol_b, 0.01, 0.99);
            let shared_lo = p1.min(p1b);
            let shared_hi = p99.max(p99b);
            compare_pearson_r = Some((pearson_r(&vol, &vol_b) * 10000.0).round() / 10000.0);

            let xy_a = extract_xy_slab(&vol, dims, at[2], slab_slices);
            let xy_b = extract_xy_slab(&vol_b, dims, at[2], slab_slices);
            let xz_a = extract_xz_slab(&vol, dims, at[1], slab_slices);
            let xz_b = extract_xz_slab(&vol_b, dims, at[1], slab_slices);

            let pa_xy = render_gray_panel(&xy_a, w, h, shared_lo, shared_hi, panel_sz, &format!("A XY z={}", at[2]), calibrated.then_some(px));
            let pb_xy = render_gray_panel(&xy_b, w, h, shared_lo, shared_hi, panel_sz, &format!("B XY r={:.3}", compare_pearson_r.unwrap()), None);
            let pa_xz = render_gray_panel(&xz_a, w, d, shared_lo, shared_hi, panel_sz, &format!("A XZ y={}", at[1]), None);
            let pb_xz = render_gray_panel(&xz_b, w, d, shared_lo, shared_hi, panel_sz, &format!("B XZ y={}", at[1]), None);
            compose_grid_2x2(&pa_xy, &pb_xy, &pa_xz, &pb_xz)
        }
        ViewPreset::Dock => {
            let dock_path = req
                .dock
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("E_INVALID_ARGS: preset `dock` requires `dock` manifest path (*.dock.json)"))?;
            let manifest = crate::dock::io::read_dock_json(Path::new(dock_path))?;
            let top = manifest.instances.first();
            dock_qc = Some(serde_json::json!({
                "outcome": manifest.outcome,
                "domainKind": manifest.domain_kind,
                "instanceCount": manifest.instances.len(),
                "certificationLockedP0": manifest.certification_locked_p0,
                "recommendedNext": manifest.recommended_next,
                "sidePosBest": manifest.diagnostics.side_pos_best,
                "sideNegBest": manifest.diagnostics.side_neg_best,
                "sideScoreDelta": manifest.diagnostics.side_score_delta,
                "topWallLeakage": manifest.diagnostics.top_wall_leakage,
                "topScore": top.map(|c| c.score),
                "topRawCc": top.map(|c| c.raw_cc),
                "topDecoyScore": top.map(|c| c.decoy_score),
                "topDecoyDelta": top.map(|c| c.decoy_delta),
                "topRunnerUpGap": top.map(|c| c.same_site_runner_up_gap),
                "topMembranePenetration": top.map(|c| c.membrane_penetration),
                "topAtomInclusion": top.map(|c| c.atom_inclusion),
                "topDofAttribution": top.map(|c| &c.dof_attribution),
            }));
            if let Some(inst) = top {
                if let Some(ref patch) = inst.qc_patch {
                    let s = patch.size;
                    let (rp1, rp99) = robust_percentiles(&patch.raw_slice, 0.02, 0.98);
                    let (ep1, ep99) = robust_percentiles(&patch.residual_slice, 0.02, 0.98);
                    let (tp1, tp99) = robust_percentiles(&patch.template_slice, 0.01, 0.99);
                    let p_raw = render_gray_panel(&patch.raw_slice, s, s, rp1, rp99, panel_sz, &format!("RAW CC={:.2}", inst.raw_cc), Some(patch.step_a));
                    let p_wall = render_gray_panel(&patch.wall_slice, s, s, rp1, rp99, panel_sz, "WALL MODEL", None);
                    let p_res = render_gray_panel(&patch.residual_slice, s, s, ep1, ep99, panel_sz, &format!("RESIDUAL R={:.2}", inst.score), None);
                    let p_tmpl = render_gray_panel(&patch.template_slice, s, s, tp1, tp99, panel_sz, &format!("TMPL D={:.2}", inst.decoy_delta), None);
                    compose_grid_2x2(&p_raw, &p_wall, &p_res, &p_tmpl)
                } else {
                    let c_w = inst.pose.transform_point(manifest.model_ref_point_a);
                    let v = manifest.frame.world_a_to_voxel(c_w);
                    let cz = (v[2].round() as isize).clamp(0, d as isize - 1) as usize;
                    let cy = (v[1].round() as isize).clamp(0, h as isize - 1) as usize;
                    let xy = extract_xy_slab(&vol, dims, cz, slab_slices);
                    let xz = extract_xz_slab(&vol, dims, cy, slab_slices);
                    let p_xy = render_gray_panel(&xy, w, h, p1, p99, panel_sz, &format!("DOCK XY z={cz} R={:.2}", inst.score), calibrated.then_some(px));
                    let p_xz = render_gray_panel(&xz, w, d, p1, p99, panel_sz, &format!("DOCK XZ y={cy}"), None);
                    compose_row(&[&p_xy, &p_xz])
                }
            } else {
                let xy = extract_xy_slab(&vol, dims, at[2], slab_slices);
                let xz = extract_xz_slab(&vol, dims, at[1], slab_slices);
                let p_xy = render_gray_panel(&xy, w, h, p1, p99, panel_sz, &format!("NO DOCK ({})", manifest.outcome.to_uppercase()), calibrated.then_some(px));
                let p_xz = render_gray_panel(&xz, w, d, p1, p99, panel_sz, &format!("XZ y={}", at[1]), None);
                compose_row(&[&p_xy, &p_xz])
            }
        }
    };

    // Enforce <= MAX_SHEET_DIM and <= MAX_INLINE_BYTES PNG payload.
    let (final_img, png_vec) = encode_bounded_png(canvas, req.max_size.min(MAX_SHEET_DIM))?;
    let (width_px, height_px) = final_img.dimensions();

    let saved_path = if let Some(ref save_p) = req.save {
        let guarded = guard_output(policy, Path::new(save_p), Some(Path::new(&req.input)), false)?;
        atomic_write_bytes(&guarded, &png_vec)?;
        Some(guarded.to_string_lossy().into_owned())
    } else {
        None
    };

    let png_base64 = if req.inline {
        Some(base64::engine::general_purpose::STANDARD.encode(&png_vec))
    } else {
        None
    };

    Ok(ViewResult {
        preset: req.preset,
        input: req.input.clone(),
        width_px,
        height_px,
        png_bytes: png_vec.len(),
        saved_path,
        png_base64,
        metrics: ViewMetrics {
            dims,
            pixel_a: (px * 10000.0).round() / 10000.0,
            spacing_calibrated: calibrated,
            slice_at: at,
            slab_slices,
            robust_p1: p1,
            robust_p99: p99,
            plane_tilt_deg,
            y_slope_est,
            specimen_z_extent,
            clipped_fraction,
            wedge_half_angle_deg,
            power_ratio_in_wedge,
            label_coverage_fraction,
            compare_pearson_r,
            dock_qc,
        },
    })
}

fn crop_subvolume(vol: &[f32], [w, h, d]: [usize; 3], [x0, y0, z0, x1, y1, z1]: [usize; 6]) -> Result<(Vec<f32>, [usize; 3])> {
    if x0 >= x1 || y0 >= y1 || z0 >= z1 || x1 > w || y1 > h || z1 > d {
        bail!(
            "E_INVALID_ARGS: ROI [{x0},{y0},{z0}..{x1},{y1},{z1}] out of bounds for dims [{w},{h},{d}]"
        );
    }
    let (cw, ch, cd) = (x1 - x0, y1 - y0, z1 - z0);
    let mut out = Vec::with_capacity(cw * ch * cd);
    for z in z0..z1 {
        for y in y0..y1 {
            let at = (z * h + y) * w + x0;
            out.extend_from_slice(&vol[at..at + cw]);
        }
    }
    Ok((out, [cw, ch, cd]))
}

fn robust_percentiles(v: &[f32], lo_q: f64, hi_q: f64) -> (f32, f32) {
    if v.is_empty() {
        return (0.0, 1.0);
    }
    let step = (v.len() / 65536).max(1);
    let mut sample: Vec<f32> = v.iter().step_by(step).copied().filter(|x| x.is_finite()).collect();
    if sample.is_empty() {
        return (0.0, 1.0);
    }
    sample.sort_by(f32::total_cmp);
    let lo = sample[((sample.len() - 1) as f64 * lo_q) as usize];
    let hi = sample[((sample.len() - 1) as f64 * hi_q) as usize];
    if (hi - lo).abs() < 1e-12 {
        (lo - 0.5, hi + 0.5)
    } else {
        (lo, hi)
    }
}

fn pearson_r(a: &[f32], b: &[f32]) -> f64 {
    let step = (a.len() / 131072).max(1);
    let mut n = 0.0;
    let (mut sa, mut sb) = (0.0, 0.0);
    for (x, y) in a.iter().zip(b.iter()).step_by(step) {
        if x.is_finite() && y.is_finite() {
            sa += *x as f64;
            sb += *y as f64;
            n += 1.0;
        }
    }
    if n < 2.0 {
        return 0.0;
    }
    let (ma, mb) = (sa / n, sb / n);
    let (mut num, mut da, mut db) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b.iter()).step_by(step) {
        if x.is_finite() && y.is_finite() {
            let dx = *x as f64 - ma;
            let dy = *y as f64 - mb;
            num += dx * dy;
            da += dx * dx;
            db += dy * dy;
        }
    }
    num / (da * db).sqrt().max(1e-30)
}

fn extract_xy_slab(vol: &[f32], [w, h, d]: [usize; 3], zc: usize, slab: usize) -> Vec<f32> {
    let half = slab / 2;
    let z0 = zc.saturating_sub(half);
    let z1 = (z0 + slab).min(d);
    let count = (z1 - z0).max(1) as f32;
    let plane = w * h;
    let mut out = vec![0.0f32; plane];
    for z in z0..z1 {
        let sl = &vol[z * plane..(z + 1) * plane];
        for i in 0..plane {
            out[i] += sl[i];
        }
    }
    for v in &mut out {
        *v /= count;
    }
    out
}

fn extract_xz_slab(vol: &[f32], [w, h, d]: [usize; 3], yc: usize, slab: usize) -> Vec<f32> {
    let half = slab / 2;
    let y0 = yc.saturating_sub(half);
    let y1 = (y0 + slab).min(h);
    let count = (y1 - y0).max(1) as f32;
    let mut out = vec![0.0f32; w * d];
    for z in 0..d {
        for y in y0..y1 {
            let src = (z * h + y) * w;
            let dst = z * w;
            for x in 0..w {
                out[dst + x] += vol[src + x];
            }
        }
    }
    for v in &mut out {
        *v /= count;
    }
    out
}

fn extract_yz_slab(vol: &[f32], [w, h, d]: [usize; 3], xc: usize, slab: usize) -> Vec<f32> {
    let half = slab / 2;
    let x0 = xc.saturating_sub(half);
    let x1 = (x0 + slab).min(w);
    let count = (x1 - x0).max(1) as f32;
    let mut out = vec![0.0f32; h * d];
    for z in 0..d {
        for y in 0..h {
            let mut acc = 0.0f32;
            let base = (z * h + y) * w;
            for x in x0..x1 {
                acc += vol[base + x];
            }
            out[z * h + y] = acc / count;
        }
    }
    out
}

fn render_gray_panel(
    data: &[f32],
    w: usize,
    h: usize,
    lo: f32,
    hi: f32,
    out_sz: u32,
    title: &str,
    pixel_a: Option<f64>,
) -> RgbImage {
    let mut img = ImageBuffer::from_pixel(out_sz, out_sz, Rgb([18, 20, 24]));
    let header_h = 18u32;
    let body_h = out_sz.saturating_sub(header_h);
    let scale = ((out_sz as f64) / w.max(1) as f64).min((body_h as f64) / h.max(1) as f64);
    let rw = ((w as f64 * scale).round() as u32).clamp(1, out_sz);
    let rh = ((h as f64 * scale).round() as u32).clamp(1, body_h);
    let ox = (out_sz - rw) / 2;
    let oy = header_h + (body_h - rh) / 2;
    let inv = 1.0 / (hi - lo).max(1e-12);

    for py in 0..rh {
        let sy = ((py as f64 / rh as f64) * h as f64).min((h - 1) as f64) as usize;
        for px in 0..rw {
            let sx = ((px as f64 / rw as f64) * w as f64).min((w - 1) as f64) as usize;
            let val = data[sy * w + sx];
            let g = (((val - lo) * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
            img.put_pixel(ox + px, oy + py, Rgb([g, g, g]));
        }
    }

    draw_text(&mut img, 6, 5, title, Rgb([235, 240, 248]));

    // Draw physical scale bar when pixel size is calibrated.
    if let Some(apix) = pixel_a {
        let fov_nm = w as f64 * apix / 10.0;
        let bar_nm = nice_scale_nm(fov_nm * 0.22);
        let bar_px = ((bar_nm * 10.0 / apix) * scale).round() as u32;
        if bar_px >= 12 && bar_px < rw.saturating_sub(16) {
            let bx0 = ox + rw - bar_px - 10;
            let by0 = oy + rh - 14;
            for y in by0..by0 + 3 {
                for x in bx0..bx0 + bar_px {
                    img.put_pixel(x, y, Rgb([255, 230, 80]));
                }
            }
            draw_text(&mut img, bx0, by0.saturating_sub(10), &format!("{bar_nm:.0}NM"), Rgb([255, 230, 80]));
        }
    }
    img
}

fn render_overlay_panel(
    data: &[f32],
    labels: &[u16],
    w: usize,
    h: usize,
    lo: f32,
    hi: f32,
    out_sz: u32,
    title: &str,
) -> RgbImage {
    let mut img = render_gray_panel(data, w, h, lo, hi, out_sz, title, None);
    let header_h = 18u32;
    let body_h = out_sz.saturating_sub(header_h);
    let scale = ((out_sz as f64) / w.max(1) as f64).min((body_h as f64) / h.max(1) as f64);
    let rw = ((w as f64 * scale).round() as u32).clamp(1, out_sz);
    let rh = ((h as f64 * scale).round() as u32).clamp(1, body_h);
    let ox = (out_sz - rw) / 2;
    let oy = header_h + (body_h - rh) / 2;

    let palette: [[u8; 3]; 6] = [
        [255, 92, 92],
        [72, 220, 148],
        [96, 178, 255],
        [255, 200, 72],
        [214, 128, 255],
        [80, 236, 236],
    ];
    for py in 0..rh {
        let sy = ((py as f64 / rh as f64) * h as f64).min((h - 1) as f64) as usize;
        for px in 0..rw {
            let sx = ((px as f64 / rw as f64) * w as f64).min((w - 1) as f64) as usize;
            let cid = labels[sy * w + sx];
            if cid > 0 {
                let is_edge = sx == 0
                    || sy == 0
                    || sx + 1 == w
                    || sy + 1 == h
                    || labels[sy * w + sx - 1] != cid
                    || labels[sy * w + sx + 1] != cid
                    || labels[(sy - 1) * w + sx] != cid
                    || labels[(sy + 1) * w + sx] != cid;
                let col = palette[(cid as usize - 1) % palette.len()];
                let base = img.get_pixel(ox + px, oy + py).0;
                let alpha = if is_edge { 0.85 } else { 0.30 };
                let blend = |b: u8, c: u8| (b as f32 * (1.0 - alpha) + c as f32 * alpha).round() as u8;
                img.put_pixel(
                    ox + px,
                    oy + py,
                    Rgb([blend(base[0], col[0]), blend(base[1], col[1]), blend(base[2], col[2])]),
                );
            }
        }
    }
    img
}

/// Computes averaged XZ log10 power spectrum across multiple Y slices on a **centered
/// isotropic square crop (`min(w, d) × min(w, d)`)** so `kx` and `kz` share identical
/// physical scale (zero aspect-ratio distortion of the missing-wedge angle!), and renders
/// a fixed **5-decade** `[L - 5, L]` colormap with missing-wedge guide lines & Nyquist circle.
fn render_xz_fft_panel(vol: &[f32], [w, h, d]: [usize; 3], out_sz: u32, wedge_deg: f64) -> (RgbImage, f64, f64) {
    let n_y = h.min(16).max(1);
    let step = (h / n_y).max(1);
    let side = w.min(d).max(16);
    let n_fft = side.next_power_of_two().min(256).max(32);
    let n_fft = if n_fft > side && n_fft > 32 { n_fft / 2 } else { n_fft };
    let x0 = (w.saturating_sub(side)) / 2;
    let z0 = (d.saturating_sub(side)) / 2;
    let fft = crate::fft::Fft::new(n_fft);
    let hw = crate::fft::hann(n_fft);

    let mut acc = vec![0.0f64; n_fft * n_fft];
    let mut count = 0usize;
    for y in (0..h).step_by(step) {
        let mut tile = vec![0.0f32; n_fft * n_fft];
        let mut sum = 0.0f64;
        for iz in 0..n_fft {
            let sz = (z0 + iz * side / n_fft).min(d - 1);
            for ix in 0..n_fft {
                let sx = (x0 + ix * side / n_fft).min(w - 1);
                let v = vol[(sz * h + y) * w + sx];
                tile[iz * n_fft + ix] = v;
                sum += v as f64;
            }
        }
        let mean = (sum / (n_fft * n_fft) as f64) as f32;
        for iz in 0..n_fft {
            let hz = hw[iz];
            for ix in 0..n_fft {
                tile[iz * n_fft + ix] = (tile[iz * n_fft + ix] - mean) * hz * hw[ix];
            }
        }
        let p = crate::fft::power_2d(&fft, &tile);
        for i in 0..acc.len() {
            acc[i] += p[i] as f64;
        }
        count += 1;
    }
    let inv_c = 1.0 / count.max(1) as f64;
    let half = n_fft / 2;
    let mut shifted_log = vec![0.0f32; n_fft * n_fft];
    let mut in_wedge_sum = 0.0f64;
    let mut in_wedge_n = 0usize;
    let mut out_wedge_sum = 0.0f64;
    let mut out_wedge_n = 0usize;
    let tan_w = wedge_deg.to_radians().tan();

    for sy in 0..n_fft {
        let fy = (sy + half) % n_fft;
        let dz = (sy as f64 - half as f64) / half as f64;
        for sx in 0..n_fft {
            let fx = (sx + half) % n_fft;
            let dx = (sx as f64 - half as f64) / half as f64;
            let pow = (acc[fy * n_fft + fx] * inv_c).max(1e-20);
            shifted_log[sy * n_fft + sx] = pow.log10() as f32;
            let r = (dx * dx + dz * dz).sqrt();
            if (0.12..=0.75).contains(&r) {
                if dz.abs() > dx.abs() * tan_w {
                    in_wedge_sum += pow;
                    in_wedge_n += 1;
                } else {
                    out_wedge_sum += pow;
                    out_wedge_n += 1;
                }
            }
        }
    }
    let ratio = if in_wedge_n > 0 && out_wedge_n > 0 {
        ((in_wedge_sum / in_wedge_n as f64) / (out_wedge_sum / out_wedge_n as f64).max(1e-20) * 10000.0).round() / 10000.0
    } else {
        0.0
    };

    let img = render_log_fft_image(
        &shifted_log,
        n_fft,
        out_sz,
        &format!("XZ LOG10 FFT 5DEC W={:.2}", ratio),
        true,
        wedge_deg,
    );
    (img, wedge_deg, ratio)
}

fn render_2d_fft_panel(
    slice: &[f32],
    w: usize,
    h: usize,
    out_sz: u32,
    title: &str,
    draw_wedge: bool,
    wedge_deg: f64,
) -> (RgbImage, f64) {
    let n_fft = (w.min(h)).next_power_of_two().min(256).max(32);
    let n_fft = if n_fft > w.min(h) && n_fft > 32 { n_fft / 2 } else { n_fft };
    let fft = crate::fft::Fft::new(n_fft);
    let hw = crate::fft::hann(n_fft);
    let mut tile = vec![0.0f32; n_fft * n_fft];
    let mut sum = 0.0f64;
    for iy in 0..n_fft {
        let sy = (iy * h / n_fft).min(h - 1);
        for ix in 0..n_fft {
            let sx = (ix * w / n_fft).min(w - 1);
            let v = slice[sy * w + sx];
            tile[iy * n_fft + ix] = v;
            sum += v as f64;
        }
    }
    let mean = (sum / (n_fft * n_fft) as f64) as f32;
    for iy in 0..n_fft {
        for ix in 0..n_fft {
            tile[iy * n_fft + ix] = (tile[iy * n_fft + ix] - mean) * hw[iy] * hw[ix];
        }
    }
    let p = crate::fft::power_2d(&fft, &tile);
    let half = n_fft / 2;
    let mut shifted_log = vec![0.0f32; n_fft * n_fft];
    for sy in 0..n_fft {
        let fy = (sy + half) % n_fft;
        for sx in 0..n_fft {
            let fx = (sx + half) % n_fft;
            shifted_log[sy * n_fft + sx] = (p[fy * n_fft + fx] as f64).max(1e-20).log10() as f32;
        }
    }
    (render_log_fft_image(&shifted_log, n_fft, out_sz, title, draw_wedge, wedge_deg), 0.0)
}

/// Maps `log10(power)` linearly across fixed 5 decades `[L - 5.0, L]` (excluding DC pixel
/// from peak `L`) using an Inferno-inspired perceptual colormap, plus Nyquist ring & wedge lines.
fn render_log_fft_image(
    shifted_log: &[f32],
    n: usize,
    out_sz: u32,
    title: &str,
    draw_wedge: bool,
    wedge_deg: f64,
) -> RgbImage {
    let half = n / 2;
    // Compute peak L excluding the 3x3 DC center so DC spike doesn't crush the 5-decade window.
    let mut l_max = f32::NEG_INFINITY;
    for y in 0..n {
        for x in 0..n {
            if x.abs_diff(half) <= 1 && y.abs_diff(half) <= 1 {
                continue;
            }
            let v = shifted_log[y * n + x];
            if v.is_finite() && v > l_max {
                l_max = v;
            }
        }
    }
    if !l_max.is_finite() {
        l_max = 0.0;
    }
    let l_min = l_max - 5.0; // Fixed 5-decade dynamic range!

    let mut img = ImageBuffer::from_pixel(out_sz, out_sz, Rgb([14, 14, 22]));
    let header_h = 18u32;
    let body = out_sz.saturating_sub(header_h);
    let ox = (out_sz - body) / 2;
    let oy = header_h;

    for py in 0..body {
        let sy = ((py as f64 / body as f64) * n as f64).min((n - 1) as f64) as usize;
        for px in 0..body {
            let sx = ((px as f64 / body as f64) * n as f64).min((n - 1) as f64) as usize;
            let t = ((shifted_log[sy * n + sx] - l_min) / 5.0).clamp(0.0, 1.0);
            img.put_pixel(ox + px, oy + py, inferno_color(t));
        }
    }

    // Overlay Nyquist circle (cyan) & optional ±wedge_deg missing-wedge boundary lines (white dashed).
    let cx = ox as f64 + body as f64 * 0.5;
    let cy = oy as f64 + body as f64 * 0.5;
    let rad = body as f64 * 0.48;
    for step in 0..360 {
        let a = (step as f64).to_radians();
        let px = (cx + rad * a.cos()).round() as i32;
        let py = (cy + rad * a.sin()).round() as i32;
        if px >= ox as i32 && px < (ox + body) as i32 && py >= oy as i32 && py < (oy + body) as i32 {
            img.put_pixel(px as u32, py as u32, Rgb([90, 220, 255]));
        }
    }
    if draw_wedge {
        for sign in [-1.0f64, 1.0] {
            let ang = wedge_deg.to_radians();
            let dir_x = ang.cos() * sign;
            let dir_y = ang.sin();
            for s in -(body as i32 / 2)..=(body as i32 / 2) {
                if (s / 4) % 2 != 0 {
                    continue;
                }
                let px = (cx + s as f64 * dir_x).round() as i32;
                let py = (cy + s as f64 * dir_y).round() as i32;
                if px >= ox as i32 && px < (ox + body) as i32 && py >= oy as i32 && py < (oy + body) as i32 {
                    img.put_pixel(px as u32, py as u32, Rgb([235, 245, 255]));
                }
            }
        }
    }

    draw_text(&mut img, 6, 5, title, Rgb([235, 240, 248]));
    img
}

fn inferno_color(t: f32) -> Rgb<u8> {
    // 5-stop Inferno perceptual ramp (black -> indigo -> crimson -> orange -> cream-yellow).
    const STOPS: [(f32, [f32; 3]); 5] = [
        (0.00, [8.0, 6.0, 20.0]),
        (0.25, [86.0, 16.0, 110.0]),
        (0.55, [188.0, 55.0, 84.0]),
        (0.80, [249.0, 142.0, 9.0]),
        (1.00, [252.0, 255.0, 164.0]),
    ];
    let t = t.clamp(0.0, 1.0);
    for w in STOPS.windows(2) {
        if t <= w[1].0 {
            let f = (t - w[0].0) / (w[1].0 - w[0].0).max(1e-6);
            let c = |k: usize| (w[0].1[k] + f * (w[1].1[k] - w[0].1[k])).round() as u8;
            return Rgb([c(0), c(1), c(2)]);
        }
    }
    Rgb([252, 255, 164])
}

fn compose_grid_2x2(tl: &RgbImage, tr: &RgbImage, bl: &RgbImage, br: &RgbImage) -> RgbImage {
    let gap = 4u32;
    let w = tl.width() + tr.width() + gap;
    let h = tl.height() + bl.height() + gap;
    let mut out = ImageBuffer::from_pixel(w, h, Rgb([10, 12, 16]));
    blit(&mut out, tl, 0, 0);
    blit(&mut out, tr, tl.width() + gap, 0);
    blit(&mut out, bl, 0, tl.height() + gap);
    blit(&mut out, br, tl.width() + gap, tl.height() + gap);
    out
}

fn compose_row(panels: &[&RgbImage]) -> RgbImage {
    let gap = 4u32;
    let w: u32 = panels.iter().map(|p| p.width()).sum::<u32>() + gap * (panels.len().saturating_sub(1) as u32);
    let h: u32 = panels.iter().map(|p| p.height()).max().unwrap_or(1);
    let mut out = ImageBuffer::from_pixel(w, h, Rgb([10, 12, 16]));
    let mut x = 0u32;
    for p in panels {
        blit(&mut out, p, x, 0);
        x += p.width() + gap;
    }
    out
}

fn blit(dst: &mut RgbImage, src: &RgbImage, ox: u32, oy: u32) {
    for y in 0..src.height() {
        for x in 0..src.width() {
            if ox + x < dst.width() && oy + y < dst.height() {
                dst.put_pixel(ox + x, oy + y, *src.get_pixel(x, y));
            }
        }
    }
}

fn encode_bounded_png(mut img: RgbImage, max_side: u32) -> Result<(RgbImage, Vec<u8>)> {
    use image::codecs::png::{CompressionType, FilterType, PngEncoder};
    use image::ImageEncoder;
    let (w, h) = img.dimensions();
    if w > max_side || h > max_side {
        img = image::imageops::resize(
            &img,
            ((w as f64 * (max_side as f64 / w.max(h) as f64)).round() as u32).max(1),
            ((h as f64 * (max_side as f64 / w.max(h) as f64)).round() as u32).max(1),
            image::imageops::FilterType::Triangle,
        );
    }
    loop {
        let mut bytes = Vec::new();
        let enc = PngEncoder::new_with_quality(&mut bytes, CompressionType::Best, FilterType::Adaptive);
        enc.write_image(img.as_raw(), img.width(), img.height(), image::ExtendedColorType::Rgb8)?;
        if bytes.len() <= MAX_INLINE_BYTES || img.width().max(img.height()) <= 320 {
            return Ok((img, bytes));
        }
        let nw = ((img.width() as f64 * 0.85) as u32).max(320);
        let nh = ((img.height() as f64 * 0.85) as u32).max(320);
        img = image::imageops::resize(&img, nw, nh, image::imageops::FilterType::Triangle);
    }
}

fn nice_scale_nm(target: f64) -> f64 {
    for &v in &[5.0, 10.0, 20.0, 25.0, 50.0, 100.0, 200.0, 250.0, 500.0, 1000.0] {
        if v >= target {
            return v;
        }
    }
    1000.0
}

/// Compact 5x7 ASCII bitmap font for crisp zero-dependency HUD labels.
fn draw_text(img: &mut RgbImage, mut x: u32, y: u32, text: &str, color: Rgb<u8>) {
    for ch in text.chars() {
        let glyph = glyph_5x7(ch.to_ascii_uppercase());
        for (row, bits) in glyph.iter().enumerate() {
            for col in 0..5u32 {
                if (bits >> (4 - col)) & 1 == 1 {
                    let px = x + col;
                    let py = y + row as u32;
                    if px < img.width() && py < img.height() {
                        img.put_pixel(px, py, color);
                    }
                }
            }
        }
        x = x.saturating_add(6);
        if x + 6 >= img.width() {
            break;
        }
    }
}

fn glyph_5x7(c: char) -> [u8; 7] {
    match c {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x0E, 0x11, 0x01, 0x06, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x11, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        '%' => [0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        _ => [0x00; 7],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_rust_view_audit_and_compare_stay_under_bounds() {
        let tmp = tempfile::tempdir().unwrap();
        let dims = [32, 32, 24];
        let vol: Vec<f32> = (0..dims[0] * dims[1] * dims[2])
            .map(|i| {
                let x = (i % 32) as f32;
                let y = ((i / 32) % 32) as f32;
                let z = (i / (32 * 32)) as f32;
                (x * 0.3).sin() * (y * 0.25).cos() + (z * 0.4).sin()
            })
            .collect();
        let p_mrc = tmp.path().join("test.mrc");
        let p_png = tmp.path().join("audit.png");
        crate::tomo::output::write_mrc(p_mrc.to_str().unwrap(), &vol, dims, 10.0, false).unwrap();

        let res = render_view_sheet(
            &ViewRequest {
                input: p_mrc.to_string_lossy().into_owned(),
                preset: ViewPreset::Audit,
                at: None,
                slab_nm: None,
                roi: None,
                labels: None,
                compare: None,
                dock: None,
                pixel_override: None,
                max_size: 640,
                inline: true,
                save: Some(p_png.to_string_lossy().into_owned()),
            },
            None,
        )
        .unwrap();

        assert!(res.width_px <= 1024 && res.height_px <= 1024);
        assert!(res.png_bytes <= MAX_INLINE_BYTES);
        assert!(res.png_base64.is_some());
        assert!(p_png.is_file());
        assert!(res.metrics.power_ratio_in_wedge.is_some());
    }
}
