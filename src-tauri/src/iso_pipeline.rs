//! Shared orchestration pipeline for raw-density isosurface extraction,
//! Color-Zone / scalar recoloring, glTF/OBJ export, and atomic-model transforms
//! shared between the Tauri desktop IPC (`desktop.rs`) and headless CLI (`cli.rs`).

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use crate::color_zone::{
    color_by_atoms, color_by_labels, color_by_scalar, color_uniform, ColorResult, Colormap,
    ScalarField, ZoneStat, GOODSELL_PALETTE,
};
use crate::density_grid::DensityGrid;
use crate::geom3::{mat4_transform_point, Mat4d, MAT4_IDENTITY};
use crate::image::OpenImage;
use crate::isosurface::{extract, IsoOpts, MAX_ISO_TRIS_DEFAULT};
use crate::labels::Labels;
use crate::mesh_components::{analyze_and_reorder, visible_triangles, DustFilter};
use crate::mesh_export::{write_glb, write_obj, ExportMesh, ExportStats};
use crate::mesh_wire::{
    encode_tmvm, ComponentEntry, TmvmPayload, FLAG_CAPPED, FLAG_COL, FLAG_COMP, FLAG_NRM_I16,
    FLAG_PREVIEW, FLAG_SCAL, FLAG_ZONE, KIND_DENSITY_ISO,
};
use crate::pdb_mesh::Structure;

fn default_other_rgb() -> [u8; 3] {
    [214, 210, 202]
}

fn default_uniform_rgb() -> [u8; 3] {
    [168, 200, 224]
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum IsoColorSpec {
    Uniform {
        #[serde(default = "default_uniform_rgb")]
        rgb: [u8; 3],
    },
    Labels {
        #[serde(rename = "radiusA", alias = "radius_a")]
        radius_a: f32,
        #[serde(rename = "otherRgb", alias = "other_rgb", default = "default_other_rgb")]
        other_rgb: [u8; 3],
    },
    Pdb {
        path: String,
        #[serde(rename = "radiusA", alias = "radius_a")]
        radius_a: f32,
        #[serde(rename = "otherRgb", alias = "other_rgb", default = "default_other_rgb")]
        other_rgb: [u8; 3],
        #[serde(default)]
        transform: Option<Mat4d>,
    },
    Scalar {
        field: ScalarField,
        colormap: Colormap,
        #[serde(default)]
        range: Option<[f32; 2]>,
        #[serde(rename = "otherRgb", alias = "other_rgb", default = "default_other_rgb")]
        other_rgb: [u8; 3],
    },
    Volume {
        path: String,
        colormap: Colormap,
        #[serde(default)]
        range: Option<[f32; 2]>,
        #[serde(rename = "otherRgb", alias = "other_rgb", default = "default_other_rgb")]
        other_rgb: [u8; 3],
    },
}

impl Default for IsoColorSpec {
    fn default() -> Self {
        Self::Uniform { rgb: default_uniform_rgb() }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DensityIsoReq {
    pub token: u64,
    #[serde(default)]
    pub c: usize,
    #[serde(default)]
    pub t: usize,
    /// Absolute level in native grid units. If omitted, uses `raw_mean + sign * sigma * raw_std`.
    #[serde(default)]
    pub level: Option<f32>,
    /// Threshold in raw-density σ units (default 1.5).
    #[serde(default)]
    pub sigma: Option<f32>,
    /// Optional voxel-fraction threshold (0..1, foreground share on the smoothed grid).
    /// When provided (and `level` is None), solves the CDF quantile matching this foreground share.
    #[serde(default)]
    pub volume_frac: Option<f32>,
    /// `true` = dark cryo-ET density (`v <= level`), `false` = bright density (`v >= level`).
    #[serde(default = "default_true")]
    pub invert: bool,
    #[serde(default)]
    pub smooth_sigma: f32,
    #[serde(default = "default_stride")]
    pub stride: usize,
    #[serde(default)]
    pub cap: bool,
    #[serde(default)]
    pub roi: Option<[usize; 6]>,
    #[serde(default)]
    pub bin_override: Option<[usize; 2]>,
    #[serde(default)]
    pub max_tris: Option<usize>,
    #[serde(default)]
    pub apix_override: Option<[f32; 3]>,
    #[serde(default)]
    pub color: Option<IsoColorSpec>,
}

fn default_true() -> bool { true }
fn default_stride() -> usize { 1 }

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct IsoTmvmMeta {
    pub mesh_id: u32,
    pub dims: [u32; 3],
    pub apix_a: [f32; 3],
    pub mrc_origin_a: [f32; 3],
    pub roi: [usize; 6],
    pub bin: [usize; 2],
    pub stride: usize,
    pub smooth_sigma: f32,
    pub requested_level: f32,
    pub level: f32,
    pub sigma: f32,
    pub sign: f32,
    pub volume_frac: f32,
    pub raw_mean: f32,
    pub raw_std: f32,
    pub mean: f32,
    pub std: f32,
    pub cap: bool,
    pub verts: usize,
    pub tris: usize,
    pub components: usize,
    pub dust_max_size: f32,
    pub color_mode: String,
    pub other_rgb: [u8; 3],
    pub scalar_range: Option<[f32; 2]>,
    pub zones: Vec<ZoneStat>,
    pub elapsed_ms: u64,
}

/// Cached state of the most recently extracted raw-density isosurface for one open document.
pub struct CachedIsoMesh {
    pub mesh_id: u32,
    pub grid: Arc<DensityGrid>,
    pub pos: Vec<[f32; 3]>,
    pub nrm: Vec<[i16; 4]>,
    pub tri: Vec<[u32; 3]>,
    pub comp: Vec<u32>,
    pub ctab: Vec<ComponentEntry>,
    pub color: ColorResult,
    pub color_mode: String,
    pub other_rgb: [u8; 3],
    pub requested_level: f32,
    pub level: f32,
    pub sigma: f32,
    pub sign: f32,
    pub volume_frac: f32,
    pub stride: usize,
    pub cap: bool,
    pub smooth_sigma: f32,
    pub dust_max_size: f32,
    pub elapsed_ms: u64,
}

impl CachedIsoMesh {
    pub fn meta(&self) -> IsoTmvmMeta {
        let base_apix = [
            self.grid.spacing_a[0] / self.grid.step[0].max(1e-6),
            self.grid.spacing_a[1] / self.grid.step[1].max(1e-6),
            self.grid.spacing_a[2] / self.grid.step[2].max(1e-6),
        ];
        IsoTmvmMeta {
            mesh_id: self.mesh_id,
            dims: [
                self.grid.full_dims[0] as u32,
                self.grid.full_dims[1] as u32,
                self.grid.full_dims[2] as u32,
            ],
            apix_a: base_apix,
            mrc_origin_a: self.grid.mrc_origin_a,
            roi: self.grid.key.roi,
            bin: self.grid.key.bin,
            stride: self.stride,
            smooth_sigma: self.smooth_sigma,
            requested_level: self.requested_level,
            level: self.level,
            sigma: self.sigma,
            sign: self.sign,
            volume_frac: self.volume_frac,
            raw_mean: self.grid.raw_mean,
            raw_std: self.grid.raw_std,
            mean: self.grid.mean,
            std: self.grid.std,
            cap: self.cap,
            verts: self.pos.len(),
            tris: self.tri.len(),
            components: self.ctab.len(),
            dust_max_size: self.dust_max_size,
            color_mode: self.color_mode.clone(),
            other_rgb: self.other_rgb,
            scalar_range: self.color.scalar_range,
            zones: self.color.zones.clone(),
            elapsed_ms: self.elapsed_ms,
        }
    }

    pub fn encode_tmvm(&self) -> Result<Vec<u8>> {
        let meta = self.meta();
        let mut flags = FLAG_COL | FLAG_ZONE | FLAG_COMP | FLAG_NRM_I16;
        if self.cap {
            flags |= FLAG_CAPPED;
        }
        if self.stride > 1 {
            flags |= FLAG_PREVIEW;
        }
        if self.color.scal.is_some() {
            flags |= FLAG_SCAL;
        }
        encode_tmvm(&TmvmPayload {
            kind: KIND_DENSITY_ISO,
            flags,
            dims: meta.dims,
            mesh_id: self.mesh_id,
            meta: &meta,
            pos: Some(&self.pos),
            nrm: Some(&self.nrm),
            col: Some(&self.color.col),
            zone: Some(&self.color.zone),
            comp: Some(&self.comp),
            scal: self.color.scal.as_deref(),
            tri: Some(&self.tri),
            ctab: Some(&self.ctab),
            rng: None,
            sph: None,
        })
    }

    pub fn export_mesh_file(
        &self,
        path: &Path,
        filter: &DustFilter,
        scale: [f32; 3],
        unit: &str,
    ) -> Result<ExportStats> {
        let vis = visible_triangles(&self.ctab, self.tri.len(), filter);
        let part = ExportMesh {
            name: "density_iso",
            pos: &self.pos,
            nrm: &self.nrm,
            tri: &self.tri,
            col: Some(&self.color.col),
            zone: Some(&self.color.zone),
            comp: Some(&self.comp),
            zones: &self.color.zones,
            visible_tri: Some(&vis),
        };
        let prov = serde_json::json!({
            "generator": format!("TifMrcView Pro {}", env!("CARGO_PKG_VERSION")),
            "meta": self.meta(),
            "dustFilter": filter,
        });
        if path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("glb")) {
            write_glb(path, &[part], scale, unit, &prov)
        } else {
            write_obj(path, &[part], scale, unit)
        }
    }
}

/// Resolves palette entries from `Labels::materials` into a fast lookup map.
pub fn labels_palette_map(labels: &Labels) -> HashMap<u16, (String, [u8; 3])> {
    let mut map = HashMap::new();
    for m in &labels.materials {
        let rgb = m.color.unwrap_or_else(|| {
            GOODSELL_PALETTE[(m.label as usize).saturating_sub(1) % GOODSELL_PALETTE.len()]
        });
        let name = if m.name.trim().is_empty() {
            format!("Label {}", m.label)
        } else {
            m.name.clone()
        };
        map.insert(m.label, (name, rgb));
    }
    map
}

/// Computes `ColorResult` for a cached mesh's vertices according to `spec`.
pub fn apply_color_spec(
    pos: &[[f32; 3]],
    tri: &[[u32; 3]],
    grid: &DensityGrid,
    spec: &IsoColorSpec,
    labels: Option<&Labels>,
    structure: Option<&Structure>,
    aux_volume: Option<&DensityGrid>,
) -> Result<(ColorResult, String)> {
    let base_apix = [
        grid.spacing_a[0] / grid.step[0].max(1e-6),
        grid.spacing_a[1] / grid.step[1].max(1e-6),
        grid.spacing_a[2] / grid.step[2].max(1e-6),
    ];
    match spec {
        IsoColorSpec::Uniform { rgb } => Ok((color_uniform(pos.len(), *rgb), "uniform".to_string())),
        IsoColorSpec::Labels { radius_a, other_rgb } => {
            let Some(lab) = labels else {
                return Ok((color_uniform(pos.len(), *other_rgb), "uniform".to_string()));
            };
            let pal = labels_palette_map(lab);
            Ok((
                color_by_labels(pos, tri, lab, base_apix, *radius_a, *other_rgb, &pal),
                "labels".to_string(),
            ))
        }
        IsoColorSpec::Pdb { radius_a, other_rgb, transform, .. } => {
            let Some(st) = structure else {
                bail!("未找到用于 Color Zone 的分子结构");
            };
            let t = transform.unwrap_or(MAT4_IDENTITY);
            let mut atom_xyz = Vec::with_capacity(st.atoms.len());
            let mut atom_zone = Vec::with_capacity(st.atoms.len());
            let mut pal = HashMap::new();
            for (ci, ch) in st.chains.iter().enumerate() {
                let zid = (ci + 1).min(u16::MAX as usize) as u16;
                let rgb = GOODSELL_PALETTE[ci % GOODSELL_PALETTE.len()];
                pal.insert(zid, (format!("Chain {}", ch.id), rgb));
            }
            for a in &st.atoms {
                let p = mat4_transform_point(&t, [a.xyz[0] as f64, a.xyz[1] as f64, a.xyz[2] as f64]);
                atom_xyz.push([p[0] as f32, p[1] as f32, p[2] as f32]);
                let ci = st.residues[a.residue_idx as usize].chain_idx as usize;
                atom_zone.push((ci + 1).min(u16::MAX as usize) as u16);
            }
            Ok((
                color_by_atoms(
                    pos,
                    tri,
                    base_apix,
                    grid.mrc_origin_a,
                    &atom_xyz,
                    &atom_zone,
                    *radius_a,
                    *other_rgb,
                    &pal,
                ),
                "pdb".to_string(),
            ))
        }
        IsoColorSpec::Scalar { field, colormap, range, other_rgb } => Ok((
            color_by_scalar(
                pos,
                base_apix,
                grid.mrc_origin_a,
                Some(field),
                None,
                *range,
                *colormap,
                *other_rgb,
            ),
            "scalar".to_string(),
        )),
        IsoColorSpec::Volume { colormap, range, other_rgb, .. } => {
            let Some(vg) = aux_volume else {
                bail!("未加载用于标量着色的第二体数据");
            };
            Ok((
                color_by_scalar(
                    pos,
                    base_apix,
                    grid.mrc_origin_a,
                    None,
                    Some(vg),
                    *range,
                    *colormap,
                    *other_rgb,
                ),
                "volume".to_string(),
            ))
        }
    }
}

/// Solves the threshold level on `grid.data` such that roughly `target_frac` (in `0..1`)
/// of finite non-zero voxels satisfy `sign * (v - level) >= 0`.
pub fn solve_volume_frac_level(grid: &DensityGrid, sign: f32, target_frac: f32) -> f32 {
    let frac = target_frac.clamp(1e-5, 0.9999);
    let step = (grid.data.len() / 2_000_000).max(1);
    let mut vals: Vec<f32> = grid
        .data
        .iter()
        .step_by(step)
        .copied()
        .filter(|x| x.is_finite())
        .collect();
    if vals.is_empty() {
        return grid.raw_mean;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let idx = if sign < 0.0 {
        // Dark foreground: lowest `frac` of values
        ((vals.len() - 1) as f64 * frac as f64).round() as usize
    } else {
        // Bright foreground: highest `frac` of values
        ((vals.len() - 1) as f64 * (1.0 - frac as f64)).round() as usize
    };
    vals[idx.min(vals.len() - 1)]
}

/// Measures the achieved foreground voxel fraction on `grid.data` for `sign * (v - level) >= 0`.
pub fn achieved_volume_frac(grid: &DensityGrid, sign: f32, level: f32) -> f32 {
    let step = (grid.data.len() / 2_000_000).max(1);
    let mut fg = 0usize;
    let mut tot = 0usize;
    for &v in grid.data.iter().step_by(step) {
        if v.is_finite() {
            tot += 1;
            if sign * (v - level) >= 0.0 {
                fg += 1;
            }
        }
    }
    if tot == 0 { 0.0 } else { (fg as f64 / tot as f64) as f32 }
}

/// Full raw-density isosurface extraction + connected-component analysis + coloring + TMVM encoding.
#[allow(clippy::too_many_arguments)]
pub fn build_density_iso(
    grid: Arc<DensityGrid>,
    mesh_id: u32,
    req: &DensityIsoReq,
    labels: Option<&Labels>,
    structure: Option<&Structure>,
    aux_volume: Option<&DensityGrid>,
    cancel: &AtomicBool,
) -> Result<(CachedIsoMesh, Vec<u8>)> {
    let t0 = Instant::now();
    let sign = if req.invert { -1.0f32 } else { 1.0f32 };
    let sigma = req.sigma.unwrap_or(1.5);
    let requested_level = if let Some(l) = req.level {
        l
    } else if let Some(vf) = req.volume_frac {
        solve_volume_frac_level(&grid, sign, vf)
    } else {
        grid.raw_mean + sign * sigma * grid.raw_std.max(1e-6)
    };

    let opts = IsoOpts {
        level: requested_level,
        sign,
        stride: req.stride.max(1),
        cap: req.cap,
        max_tris: req.max_tris.unwrap_or(MAX_ISO_TRIS_DEFAULT),
    };
    let mut iso = extract(&grid, &opts, cancel)?;
    let applied_level = iso.applied_level;
    let eff_sigma = if grid.raw_std > 1e-6 {
        sign * (applied_level - grid.raw_mean) / grid.raw_std
    } else {
        sigma
    };
    let volume_frac = achieved_volume_frac(&grid, sign, applied_level);
    let base_apix = [
        grid.spacing_a[0] / grid.step[0].max(1e-6),
        grid.spacing_a[1] / grid.step[1].max(1e-6),
        grid.spacing_a[2] / grid.step[2].max(1e-6),
    ];

    let mut ca = analyze_and_reorder(
        &mut iso.pos,
        &mut iso.nrm,
        &mut iso.tri,
        &mut iso.touches_border,
        base_apix,
    );

    let spec = req.color.clone().unwrap_or_default();
    let other_rgb = match &spec {
        IsoColorSpec::Uniform { rgb } => *rgb,
        IsoColorSpec::Labels { other_rgb, .. }
        | IsoColorSpec::Pdb { other_rgb, .. }
        | IsoColorSpec::Scalar { other_rgb, .. }
        | IsoColorSpec::Volume { other_rgb, .. } => *other_rgb,
    };
    let (color, color_mode) =
        apply_color_spec(&iso.pos, &iso.tri, &grid, &spec, labels, structure, aux_volume)?;

    // Record each component's majority zone ID in `CTAB` for downstream filtering/export
    if !color.zone.is_empty() {
        for c in &mut ca.table {
            let v0 = c.first_vert as usize;
            let v1 = (v0 + c.verts as usize).min(color.zone.len());
            if v0 < v1 {
                let mut counts: HashMap<u16, u32> = HashMap::new();
                for &z in &color.zone[v0..v1] {
                    *counts.entry(z).or_insert(0) += 1;
                }
                if let Some((&best_z, _)) = counts.iter().max_by_key(|&(_, &cnt)| cnt) {
                    c.zone_major = best_z;
                }
            }
        }
    }

    let dust_max_size = ca.size_range_a[1];
    let cached = CachedIsoMesh {
        mesh_id,
        grid,
        pos: iso.pos,
        nrm: iso.nrm,
        tri: iso.tri,
        comp: ca.vert_comp,
        ctab: ca.table,
        color,
        color_mode,
        other_rgb,
        requested_level,
        level: applied_level,
        sigma: eff_sigma,
        sign,
        volume_frac,
        stride: iso.applied_stride,
        cap: req.cap,
        smooth_sigma: req.smooth_sigma.max(0.0),
        dust_max_size,
        elapsed_ms: t0.elapsed().as_millis() as u64,
    };
    let bytes = cached.encode_tmvm()?;
    Ok((cached, bytes))
}

/// Resolves image voxel spacing in Ångströms and MRC physical origin in Ångströms.
pub fn image_physical_frame(img: &OpenImage, apix_override: Option<[f32; 3]>) -> ([f32; 3], [f32; 3]) {
    let info = img.info();
    let unit_scale = match info.unit.trim() {
        "nm" => 10.0f64,
        "µm" | "μm" | "um" => 10_000.0f64,
        _ => 1.0f64,
    };
    let apix_a = match apix_override {
        Some(p) if p[0] > 0.0 && p[1] > 0.0 && p[2] > 0.0 => p,
        _ => match info.pixel_size {
            Some([x, y, z]) if x > 0.0 && y > 0.0 => [
                (x * unit_scale) as f32,
                (y * unit_scale) as f32,
                ((if z > 0.0 { z } else { x }) * unit_scale) as f32,
            ],
            _ => [1.0, 1.0, 1.0],
        },
    };
    let origin_a = crate::formats::mrc::read_mrc_origin(Path::new(&info.path));
    (apix_a, origin_a)
}

/// Computes column-major 4×4 WebGL matrix mapping PDB native Ångström coordinates
/// through rigid `transform` into full-image pixel coordinates (`p_px = (T*p_a - origin)/apix + 0.5`).
pub fn mol_to_pixel_mat4(apix_a: [f32; 3], mrc_origin_a: [f32; 3], t: &Mat4d) -> [f32; 16] {
    let s = [
        1.0 / apix_a[0].max(1e-6) as f64,
        1.0 / apix_a[1].max(1e-6) as f64,
        1.0 / apix_a[2].max(1e-6) as f64,
    ];
    let b = [
        0.5 - mrc_origin_a[0] as f64 * s[0],
        0.5 - mrc_origin_a[1] as f64 * s[1],
        0.5 - mrc_origin_a[2] as f64 * s[2],
    ];
    let mut m = [[0.0f64; 4]; 4];
    for r in 0..3 {
        for c in 0..3 {
            m[r][c] = s[r] * t[r][c];
        }
        m[r][3] = s[r] * t[r][3] + b[r];
    }
    m[3] = [0.0, 0.0, 0.0, 1.0];
    // Pack column-major for WebGL uniformMatrix4fv(..., false, ...)
    let mut out = [0.0f32; 16];
    for c in 0..4 {
        for r in 0..4 {
            out[c * 4 + r] = m[r][c] as f32;
        }
    }
    out
}

/// Computes column-major 3×3 WebGL covector normal matrix `(S * R)^{-T} = diag(apix) * R`
/// mapping Ångström unit normals into pixel-frame covector normals.
pub fn mol_normal_mat3(apix_a: [f32; 3], t: &Mat4d) -> [f32; 9] {
    let mut out = [0.0f32; 9];
    for c in 0..3 {
        for r in 0..3 {
            out[c * 3 + r] = (apix_a[r].max(1e-6) as f64 * t[r][c]) as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gui_camelcase_color_spec_and_legacy_snakecase_both_deserialize() {
        let gui_labels = r#"{"kind":"labels","radiusA":18.0,"otherRgb":[214,210,202]}"#;
        let parsed: IsoColorSpec = serde_json::from_str(gui_labels).unwrap();
        match parsed {
            IsoColorSpec::Labels { radius_a, other_rgb } => {
                assert!((radius_a - 18.0).abs() < 1e-6);
                assert_eq!(other_rgb, [214, 210, 202]);
            }
            _ => panic!("expected Labels variant"),
        }
        let legacy_labels = r#"{"kind":"labels","radius_a":12.5,"other_rgb":[10,20,30]}"#;
        let parsed2: IsoColorSpec = serde_json::from_str(legacy_labels).unwrap();
        match parsed2 {
            IsoColorSpec::Labels { radius_a, other_rgb } => {
                assert!((radius_a - 12.5).abs() < 1e-6);
                assert_eq!(other_rgb, [10, 20, 30]);
            }
            _ => panic!("expected Labels variant"),
        }
        let gui_scalar = r#"{"kind":"scalar","field":{"kind":"radial","centerPx":[10.0,20.0,30.0]},"colormap":"turbo","otherRgb":[1,2,3]}"#;
        let parsed3: IsoColorSpec = serde_json::from_str(gui_scalar).unwrap();
        assert!(matches!(parsed3, IsoColorSpec::Scalar { .. }));
    }
}
