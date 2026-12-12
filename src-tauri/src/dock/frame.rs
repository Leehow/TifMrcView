//! Authoritative physical coordinate frame (`GridFrame`), right-handed `SE(3)` pose algebra
//! (`RigidPose`), strict MRC2014 / IMOD header validation, complete-block binning, and
//! `.labels.tif` / `proposal_map` co-registration checks.
//!
//! Canonical physical contract (matching `DensityGrid::angstrom_to_grid` at `step = 1`):
//!   `x_W = origin_a + (roi_origin_vox + i) * apix_a`  (in Ångströms, zero-based voxel centers).
//! Display pixel coordinates (`i + 0.5`) belong STRICTLY inside WebGL adapters (`to_pixel_mat4`),
//! never in PDB/mmCIF world coordinates!

use std::fs::File;
use std::io::Read;
use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::artifacts::{meta::read_meta, VolumeFrame};
use crate::geom3::{mat4_mul, mat4_reorthonormalize, mat4_transform_point, Mat4d};

/// MRC2014 header geometry audit produced before any docking begins.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MrcFrameAudit {
    pub dims: [usize; 3],
    pub apix_a: [f64; 3],
    pub spacing_calibrated: bool,
    pub map_crs: [i32; 3],
    pub cell_angles_deg: [f64; 3],
    pub raw_origin_a: [f64; 3],
    pub raw_nstart: [i32; 3],
    pub imod_stamp: bool,
    pub imod_flags: i32,
    pub origin_source: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub origin_conflict: Option<String>,
}

/// Canonical physical 3D grid coordinate frame in Ångströms (`det > 0`, orthogonal P0).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GridFrame {
    pub frame_id: String,
    pub dims: [usize; 3],
    pub apix_a: [f64; 3],
    pub origin_a: [f64; 3],
    pub roi_origin_vox: [usize; 3],
    pub binning: [usize; 3],
    pub spacing_calibrated: bool,
    pub origin_source: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub origin_conflict: Option<String>,
}

impl GridFrame {
    /// Builds a validated `GridFrame` directly from a raw dimensions/spacing/origin tuple.
    pub fn new(
        dims: [usize; 3],
        apix_a: [f64; 3],
        origin_a: [f64; 3],
        spacing_calibrated: bool,
        origin_source: impl Into<String>,
    ) -> Result<Self> {
        for ax in 0..3 {
            if dims[ax] < 2 {
                bail!("E_FRAME_INVALID: dimension axis {ax} = {} < 2", dims[ax]);
            }
            if !apix_a[ax].is_finite() || apix_a[ax] <= 0.0 {
                bail!("E_FRAME_INVALID: invalid pixel spacing axis {ax} = {}", apix_a[ax]);
            }
            if !origin_a[ax].is_finite() {
                bail!("E_FRAME_INVALID: non-finite origin axis {ax}");
            }
        }
        let origin_source = origin_source.into();
        let mut f = Self {
            frame_id: String::new(),
            dims,
            apix_a,
            origin_a,
            roi_origin_vox: [0, 0, 0],
            binning: [1, 1, 1],
            spacing_calibrated,
            origin_source,
            origin_conflict: None,
        };
        f.frame_id = f.compute_id();
        Ok(f)
    }

    pub fn compute_id(&self) -> String {
        let mut h = Sha256::new();
        for d in self.dims {
            h.update((d as u64).to_le_bytes());
        }
        for a in self.apix_a {
            h.update(a.to_bits().to_le_bytes());
        }
        for o in self.origin_a {
            h.update(o.to_bits().to_le_bytes());
        }
        for r in self.roi_origin_vox {
            h.update((r as u64).to_le_bytes());
        }
        for b in self.binning {
            h.update((b as u64).to_le_bytes());
        }
        let digest = h.finalize();
        format!("frm-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}", digest[0], digest[1], digest[2], digest[3], digest[4], digest[5])
    }

    /// Reads and strictly validates an MRC2014 / IMOD header for P0 docking.
    ///
    /// Rejects non-`(1,2,3)` `MAPC/MAPR/MAPS` axis permutations and oblique `CELLB != 90°`
    /// explicitly so docking NEVER silently desynchronizes from `.labels.tif` or the viewer!
    pub fn from_mrc_header(path: &Path, pixel_override: Option<f64>) -> Result<(Self, MrcFrameAudit)> {
        let mut f = File::open(path).with_context(|| format!("failed to open MRC `{}`", path.display()))?;
        let mut h = [0u8; 256];
        f.read_exact(&mut h).with_context(|| format!("truncated MRC header `{}`", path.display()))?;

        let mut little = h[212] != 0x11;
        let rd = |off: usize, le: bool| -> i32 {
            let b: [u8; 4] = h[off..off + 4].try_into().unwrap();
            if le { i32::from_le_bytes(b) } else { i32::from_be_bytes(b) }
        };
        let plausible = |m: i32| matches!(m, 0 | 1 | 2 | 3 | 4 | 6 | 12 | 101);
        if !plausible(rd(12, little)) && plausible(rd(12, !little)) {
            little = !little;
        }
        let rf = |off: usize| -> f64 {
            let b: [u8; 4] = h[off..off + 4].try_into().unwrap();
            (if little { f32::from_le_bytes(b) } else { f32::from_be_bytes(b) }) as f64
        };

        let (nx, ny, nz) = (rd(0, little), rd(4, little), rd(8, little));
        if nx < 2 || ny < 2 || nz < 2 {
            bail!("E_FRAME_INVALID: MRC dims ({nx}x{ny}x{nz}) must be >= 2 on all axes");
        }
        let (nxs, nys, nzs) = (rd(16, little), rd(20, little), rd(24, little));
        let (mx, my, mz) = (rd(28, little), rd(32, little), rd(36, little));
        let (cx, cy, cz) = (rf(40), rf(44), rf(48));
        let (alpha, beta, gamma) = (rf(52), rf(56), rf(60));
        let (mapc, mapr, maps) = (rd(64, little), rd(68, little), rd(72, little));
        let imod_stamp = rd(152, little) == 1146047817;
        let imod_flags = rd(156, little);
        let (ox, oy, oz) = (rf(196), rf(200), rf(204));

        // P0 strict axis order check: MrcSource/viewer/labels assume (1,2,3) or unset (0,0,0).
        let map_unset = mapc == 0 && mapr == 0 && maps == 0;
        let map_canonical = mapc == 1 && mapr == 2 && maps == 3;
        if !map_unset && !map_canonical {
            bail!(
                "E_FRAME_UNSUPPORTED_AXIS_ORDER: MRC MAPC/MAPR/MAPS=({mapc},{mapr},{maps}) is not canonical (1,2,3); transpose volume to XYZ before docking (full reader-layer axis transposition planned for P1)"
            );
        }

        // Reject oblique unit cells (allow unset 0 or 90 ± 0.05 deg).
        for (idx, ang) in [alpha, beta, gamma].iter().enumerate() {
            if ang.is_finite() && *ang > 0.0 && (*ang - 90.0).abs() > 0.05 {
                bail!(
                    "E_FRAME_OBLIQUE_CELL: MRC CELLB angle[{idx}] = {ang:.3}° != 90°; oblique unit cells are not supported"
                );
            }
        }

        let calc_apix = |c: f64, m: i32| -> Option<f64> {
            if m > 0 && c.is_finite() && c > 0.0 {
                let a = c / m as f64;
                if a.is_finite() && a > 0.0 { Some(a) } else { None }
            } else {
                None
            }
        };
        let (apix_a, spacing_calibrated) = if let Some(ov) = pixel_override.filter(|p| p.is_finite() && *p > 0.0) {
            ([ov, ov, ov], true)
        } else if let (Some(ax), Some(ay), Some(az)) = (calc_apix(cx, mx), calc_apix(cy, my), calc_apix(cz, mz)) {
            ([ax, ay, az], true)
        } else {
            ([1.0, 1.0, 1.0], false)
        };

        // Origin resolution: MRC2014 physical ORIGIN vs NSTART * apix, with IMOD sign awareness & conflict flagging.
        let origin_nonzero = ox.is_finite() && oy.is_finite() && oz.is_finite() && (ox != 0.0 || oy != 0.0 || oz != 0.0);
        let nstart_nonzero = nxs != 0 || nys != 0 || nzs != 0;
        let nstart_origin = [nxs as f64 * apix_a[0], nys as f64 * apix_a[1], nzs as f64 * apix_a[2]];

        // Note: IMOD stores MRC origin with the standard MRC2014 physical translation when written by
        // modern IMOD (`newstack`/`tilt`), while legacy IMOD files with bit 3 (`0x08`) in `imodFlags`
        // indicate 4-byte float/inverted origin conventions in some pipelines; record stamp/flags explicitly.
        let (origin_a, origin_source, origin_conflict) = if origin_nonzero {
            let mut conflict = None;
            if nstart_nonzero {
                let max_diff = (0..3)
                    .map(|k| ( [ox, oy, oz][k] - nstart_origin[k] ).abs() / apix_a[k].max(1e-6))
                    .fold(0.0f64, f64::max);
                if max_diff > 0.25 {
                    conflict = Some(format!(
                        "MRC ORIGIN ({ox:.2},{oy:.2},{oz:.2}) Å disagrees with NSTART*apix ({:.2},{:.2},{:.2}) Å by {max_diff:.2} vox; using MRC2014 ORIGIN",
                        nstart_origin[0], nstart_origin[1], nstart_origin[2]
                    ));
                }
            }
            let src = if imod_stamp { "mrc_origin_imod" } else { "mrc_origin" };
            ([ox, oy, oz], src.to_string(), conflict)
        } else if nstart_nonzero {
            (nstart_origin, "mrc_nstart_fallback".to_string(), None)
        } else {
            ([0.0, 0.0, 0.0], "zero_origin".to_string(), None)
        };

        let mut frame = Self::new(
            [nx as usize, ny as usize, nz as usize],
            apix_a,
            origin_a,
            spacing_calibrated,
            origin_source.clone(),
        )?;
        frame.origin_conflict = origin_conflict.clone();
        frame.frame_id = frame.compute_id();

        let audit = MrcFrameAudit {
            dims: [nx as usize, ny as usize, nz as usize],
            apix_a,
            spacing_calibrated,
            map_crs: if map_unset { [1, 2, 3] } else { [mapc, mapr, maps] },
            cell_angles_deg: [
                if alpha > 0.0 { alpha } else { 90.0 },
                if beta > 0.0 { beta } else { 90.0 },
                if gamma > 0.0 { gamma } else { 90.0 },
            ],
            raw_origin_a: [ox, oy, oz],
            raw_nstart: [nxs, nys, nzs],
            imod_stamp,
            imod_flags,
            origin_source,
            origin_conflict,
        };
        Ok((frame, audit))
    }

    /// Converts zero-based voxel center index `i` (continuous) into world Ångströms.
    #[inline]
    pub fn voxel_to_world_a(&self, vox: [f64; 3]) -> [f64; 3] {
        [
            self.origin_a[0] + vox[0] * self.apix_a[0],
            self.origin_a[1] + vox[1] * self.apix_a[1],
            self.origin_a[2] + vox[2] * self.apix_a[2],
        ]
    }

    /// Converts world Ångströms into zero-based continuous voxel center index `i`.
    #[inline]
    pub fn world_a_to_voxel(&self, p_a: [f64; 3]) -> [f64; 3] {
        [
            (p_a[0] - self.origin_a[0]) / self.apix_a[0],
            (p_a[1] - self.origin_a[1]) / self.apix_a[1],
            (p_a[2] - self.origin_a[2]) / self.apix_a[2],
        ]
    }

    /// Converts world Ångströms into WebGL display pixel space (`p_px = i + 0.5`).
    #[inline]
    pub fn world_a_to_display_px(&self, p_a: [f64; 3]) -> [f64; 3] {
        let v = self.world_a_to_voxel(p_a);
        [v[0] + 0.5, v[1] + 0.5, v[2] + 0.5]
    }

    /// Mean isotropic pixel spacing (Å).
    #[inline]
    pub fn mean_apix_a(&self) -> f64 {
        (self.apix_a[0] + self.apix_a[1] + self.apix_a[2]) / 3.0
    }

    /// Checks compatibility of an auxiliary `.labels.tif` or `proposal_map` against this frame.
    /// Rejects dimension mismatches AND shifted `.tmv-meta.json` `VolumeFrame` origins!
    pub fn verify_co_registered(&self, aux_path: &Path, aux_dims: [usize; 3], label: &str) -> Result<()> {
        if aux_dims != self.dims {
            bail!(
                "E_FRAME_MISMATCH ({label}): dims {:?} != evidence dims {:?}",
                aux_dims,
                self.dims
            );
        }
        if let Ok(meta) = read_meta(aux_path) {
            if let Some(vf) = meta.frame {
                let ours = VolumeFrame {
                    dims: self.dims,
                    voxel_size_a: self.apix_a,
                    spacing_calibrated: self.spacing_calibrated,
                    origin_a: self.origin_a,
                    roi_origin_vox: self.roi_origin_vox,
                    y_slope: 0.0,
                    role: vf.role.clone(),
                    half_origin: vf.half_origin.clone(),
                };
                ours.check_compatible_with(&vf, label)?;
            }
        }
        Ok(())
    }

    /// Returns a cropped + complete-block-averaged sub-volume and its exact derived `GridFrame`.
    ///
    /// Strictly uses COMPLETE blocks (`floor((x1 - x0) / f)`) so odd ROIs NEVER read a single
    /// voxel outside `[x0, x1)` and edge centers satisfy the exact block-average centroid identity:
    ///   `i_native = b + f * j + (f - 1) / 2`  =>  `origin_new = origin + (b + (f - 1)/2) * apix`.
    pub fn extract_complete_binned_roi(
        &self,
        vol: &[f32],
        roi: [usize; 6],
        bin: [usize; 3],
    ) -> Result<(Vec<f32>, GridFrame)> {
        let [nx, ny, nz] = self.dims;
        if vol.len() != nx * ny * nz {
            bail!("E_FRAME_INVALID: volume buffer len {} != dims {:?}", vol.len(), self.dims);
        }
        let [x0, y0, z0, x1, y1, z1] = roi;
        if x0 >= x1 || y0 >= y1 || z0 >= z1 || x1 > nx || y1 > ny || z1 > nz {
            bail!("E_INVALID_ARGS: invalid ROI {:?} for dims {:?}", roi, self.dims);
        }
        let [bx, by, bz] = [bin[0].max(1), bin[1].max(1), bin[2].max(1)];
        let onx = (x1 - x0) / bx;
        let ony = (y1 - y0) / by;
        let onz = (z1 - z0) / bz;
        if onx < 2 || ony < 2 || onz < 2 {
            bail!(
                "E_FRAME_INVALID: complete-block binned ROI dims ({onx}x{ony}x{onz}) < 2 for roi={roi:?}, bin={bin:?}"
            );
        }

        let inv_n = 1.0 / (bx * by * bz) as f64;
        let mut out = vec![0.0f32; onx * ony * onz];
        for oz in 0..onz {
            let sz0 = z0 + oz * bz;
            for oy in 0..ony {
                let sy0 = y0 + oy * by;
                for ox in 0..onx {
                    let sx0 = x0 + ox * bx;
                    let mut sum = 0.0f64;
                    for dz in 0..bz {
                        let z_off = (sz0 + dz) * ny;
                        for dy in 0..by {
                            let row = (z_off + sy0 + dy) * nx + sx0;
                            for dx in 0..bx {
                                sum += vol[row + dx] as f64;
                            }
                        }
                    }
                    out[(oz * ony + oy) * onx + ox] = (sum * inv_n) as f32;
                }
            }
        }

        let new_apix = [
            self.apix_a[0] * bx as f64,
            self.apix_a[1] * by as f64,
            self.apix_a[2] * bz as f64,
        ];
        let new_origin = [
            self.origin_a[0] + (x0 as f64 + 0.5 * (bx as f64 - 1.0)) * self.apix_a[0],
            self.origin_a[1] + (y0 as f64 + 0.5 * (by as f64 - 1.0)) * self.apix_a[1],
            self.origin_a[2] + (z0 as f64 + 0.5 * (bz as f64 - 1.0)) * self.apix_a[2],
        ];
        let mut nf = GridFrame {
            frame_id: String::new(),
            dims: [onx, ony, onz],
            apix_a: new_apix,
            origin_a: new_origin,
            roi_origin_vox: [
                self.roi_origin_vox[0] + x0 * self.binning[0],
                self.roi_origin_vox[1] + y0 * self.binning[1],
                self.roi_origin_vox[2] + z0 * self.binning[2],
            ],
            binning: [self.binning[0] * bx, self.binning[1] * by, self.binning[2] * bz],
            spacing_calibrated: self.spacing_calibrated,
            origin_source: self.origin_source.clone(),
            origin_conflict: self.origin_conflict.clone(),
        };
        nf.frame_id = nf.compute_id();
        Ok((out, nf))
    }

    /// Trilinearly samples `vol` at continuous world Å coordinates. Returns `None` if outside valid bounds.
    #[inline]
    pub fn sample_trilinear_world(&self, vol: &[f32], p_a: [f64; 3]) -> Option<f64> {
        let g = self.world_a_to_voxel(p_a);
        self.sample_trilinear_voxel(vol, g)
    }

    /// Trilinearly samples `vol` at continuous zero-based voxel coordinates.
    #[inline]
    pub fn sample_trilinear_voxel(&self, vol: &[f32], g: [f64; 3]) -> Option<f64> {
        let [nx, ny, nz] = self.dims;
        if g[0] < 0.0
            || g[1] < 0.0
            || g[2] < 0.0
            || g[0] > (nx - 1) as f64
            || g[1] > (ny - 1) as f64
            || g[2] > (nz - 1) as f64
        {
            return None;
        }
        let x0 = (g[0].floor() as usize).min(nx - 2);
        let y0 = (g[1].floor() as usize).min(ny - 2);
        let z0 = (g[2].floor() as usize).min(nz - 2);
        let fx = g[0] - x0 as f64;
        let fy = g[1] - y0 as f64;
        let fz = g[2] - z0 as f64;
        let at = |x: usize, y: usize, z: usize| vol[(z * ny + y) * nx + x] as f64;
        let c00 = at(x0, y0, z0) * (1.0 - fx) + at(x0 + 1, y0, z0) * fx;
        let c10 = at(x0, y0 + 1, z0) * (1.0 - fx) + at(x0 + 1, y0 + 1, z0) * fx;
        let c01 = at(x0, y0, z0 + 1) * (1.0 - fx) + at(x0 + 1, y0, z0 + 1) * fx;
        let c11 = at(x0, y0 + 1, z0 + 1) * (1.0 - fx) + at(x0 + 1, y0 + 1, z0 + 1) * fx;
        let c0 = c00 * (1.0 - fy) + c10 * fy;
        let c1 = c01 * (1.0 - fy) + c11 * fy;
        let v = c0 * (1.0 - fz) + c1 * fz;
        if v.is_finite() { Some(v) } else { None }
    }
}

/// Active right-handed rigid-body pose `x_W = R * x_model + trans_a` (`det(R) = +1`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RigidPose {
    /// Canonical unit quaternion `[x, y, z, w]` (`w >= 0` when non-zero).
    pub quat_xyzw: [f64; 4],
    /// Active world translation in Ångströms (`x_W = R * x_model + trans_a`).
    pub trans_a: [f64; 3],
}

impl Default for RigidPose {
    fn default() -> Self {
        Self::identity()
    }
}

impl RigidPose {
    pub fn identity() -> Self {
        Self {
            quat_xyzw: [0.0, 0.0, 0.0, 1.0],
            trans_a: [0.0, 0.0, 0.0],
        }
    }

    /// Constructs a pose placing model anchor `c_ref` at world point `p_world` under rotation `r`.
    /// Exact formula: `t = p_world - R * c_ref`, so off-origin PDBs are NEVER displaced!
    pub fn from_rot_and_anchor(rot: [[f64; 3]; 3], c_ref: [f64; 3], p_world: [f64; 3]) -> Result<Self> {
        let mut m = [
            [rot[0][0], rot[0][1], rot[0][2], 0.0],
            [rot[1][0], rot[1][1], rot[1][2], 0.0],
            [rot[2][0], rot[2][1], rot[2][2], 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        mat4_reorthonormalize(&mut m);
        let r = [
            [m[0][0], m[0][1], m[0][2]],
            [m[1][0], m[1][1], m[1][2]],
            [m[2][0], m[2][1], m[2][2]],
        ];
        if det3(&r) <= 0.5 {
            bail!("E_POSE_REFLECTION: rotation matrix must be right-handed (det = +1)");
        }
        let rc = [
            r[0][0] * c_ref[0] + r[0][1] * c_ref[1] + r[0][2] * c_ref[2],
            r[1][0] * c_ref[0] + r[1][1] * c_ref[1] + r[1][2] * c_ref[2],
            r[2][0] * c_ref[0] + r[2][1] * c_ref[1] + r[2][2] * c_ref[2],
        ];
        let trans_a = [p_world[0] - rc[0], p_world[1] - rc[1], p_world[2] - rc[2]];
        Ok(Self {
            quat_xyzw: rot_to_quat_xyzw(&r),
            trans_a,
        })
    }

    pub fn from_mat4(m: &Mat4d) -> Result<Self> {
        let mut o = *m;
        mat4_reorthonormalize(&mut o);
        let r = [
            [o[0][0], o[0][1], o[0][2]],
            [o[1][0], o[1][1], o[1][2]],
            [o[2][0], o[2][1], o[2][2]],
        ];
        if det3(&r) <= 0.5 {
            bail!("E_POSE_REFLECTION: Mat4d upper 3x3 has det <= 0 (reflections forbidden)");
        }
        Ok(Self {
            quat_xyzw: rot_to_quat_xyzw(&r),
            trans_a: [o[0][3], o[1][3], o[2][3]],
        })
    }

    pub fn rot_mat3(&self) -> [[f64; 3]; 3] {
        quat_xyzw_to_rot(self.quat_xyzw)
    }

    pub fn to_mat4(&self) -> Mat4d {
        let r = self.rot_mat3();
        [
            [r[0][0], r[0][1], r[0][2], self.trans_a[0]],
            [r[1][0], r[1][1], r[1][2], self.trans_a[1]],
            [r[2][0], r[2][1], r[2][2], self.trans_a[2]],
            [0.0, 0.0, 0.0, 1.0],
        ]
    }

    #[inline]
    pub fn transform_point(&self, p: [f64; 3]) -> [f64; 3] {
        mat4_transform_point(&self.to_mat4(), p)
    }

    #[inline]
    pub fn rotate_vec(&self, v: [f64; 3]) -> [f64; 3] {
        let r = self.rot_mat3();
        [
            r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
            r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
            r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
        ]
    }

    pub fn compose(&self, rhs: &RigidPose) -> RigidPose {
        let m = mat4_mul(&self.to_mat4(), &rhs.to_mat4());
        Self::from_mat4(&m).unwrap_or_else(|_| Self::identity())
    }

    pub fn inverse(&self) -> RigidPose {
        let r = self.rot_mat3();
        let rt = [
            [r[0][0], r[1][0], r[2][0]],
            [r[0][1], r[1][1], r[2][1]],
            [r[0][2], r[1][2], r[2][2]],
        ];
        let t = self.trans_a;
        let inv_t = [
            -(rt[0][0] * t[0] + rt[0][1] * t[1] + rt[0][2] * t[2]),
            -(rt[1][0] * t[0] + rt[1][1] * t[1] + rt[1][2] * t[2]),
            -(rt[2][0] * t[0] + rt[2][1] * t[1] + rt[2][2] * t[2]),
        ];
        Self {
            quat_xyzw: rot_to_quat_xyzw(&rt),
            trans_a: inv_t,
        }
    }

    /// Returns column-major 4×4 WebGL `molToPixel` matrix mapping model Å -> display pixel space (`i + 0.5`).
    pub fn to_pixel_mat4_col_major(&self, frame: &GridFrame) -> [f32; 16] {
        let apix = [frame.apix_a[0] as f32, frame.apix_a[1] as f32, frame.apix_a[2] as f32];
        let orig = [frame.origin_a[0] as f32, frame.origin_a[1] as f32, frame.origin_a[2] as f32];
        crate::iso_pipeline::mol_to_pixel_mat4(apix, orig, &self.to_mat4())
    }

    /// Returns column-major 3×3 inverse-transpose normal matrix for anisotropic `apix`.
    pub fn to_normal_mat3_col_major(&self, frame: &GridFrame) -> [f32; 9] {
        let apix = [frame.apix_a[0] as f32, frame.apix_a[1] as f32, frame.apix_a[2] as f32];
        crate::iso_pipeline::mol_normal_mat3(apix, &self.to_mat4())
    }
}

#[inline]
pub fn det3(r: &[[f64; 3]; 3]) -> f64 {
    r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
}

/// Canonicalizes a unit quaternion `[x, y, z, w]` so `q` and `-q` map to one deterministic sign.
pub fn canonicalize_quat_xyzw(q: [f64; 4]) -> [f64; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n < 1e-15 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let mut u = [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
    // Canonical sign: w > 0, or if w ≈ 0, first non-zero of (z, y, x) > 0.
    let flip = if u[3].abs() > 1e-12 {
        u[3] < 0.0
    } else if u[2].abs() > 1e-12 {
        u[2] < 0.0
    } else if u[1].abs() > 1e-12 {
        u[1] < 0.0
    } else {
        u[0] < 0.0
    };
    if flip {
        u = [-u[0], -u[1], -u[2], -u[3]];
    }
    u
}

pub fn rot_to_quat_xyzw(r: &[[f64; 3]; 3]) -> [f64; 4] {
    let tr = r[0][0] + r[1][1] + r[2][2];
    let q = if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0;
        [
            (r[2][1] - r[1][2]) / s,
            (r[0][2] - r[2][0]) / s,
            (r[1][0] - r[0][1]) / s,
            0.25 * s,
        ]
    } else if r[0][0] > r[1][1] && r[0][0] > r[2][2] {
        let s = (1.0 + r[0][0] - r[1][1] - r[2][2]).sqrt() * 2.0;
        [
            0.25 * s,
            (r[0][1] + r[1][0]) / s,
            (r[0][2] + r[2][0]) / s,
            (r[2][1] - r[1][2]) / s,
        ]
    } else if r[1][1] > r[2][2] {
        let s = (1.0 + r[1][1] - r[0][0] - r[2][2]).sqrt() * 2.0;
        [
            (r[0][1] + r[1][0]) / s,
            0.25 * s,
            (r[1][2] + r[2][1]) / s,
            (r[0][2] - r[2][0]) / s,
        ]
    } else {
        let s = (1.0 + r[2][2] - r[0][0] - r[1][1]).sqrt() * 2.0;
        [
            (r[0][2] + r[2][0]) / s,
            (r[1][2] + r[2][1]) / s,
            0.25 * s,
            (r[1][0] - r[0][1]) / s,
        ]
    };
    canonicalize_quat_xyzw(q)
}

pub fn quat_xyzw_to_rot(q: [f64; 4]) -> [[f64; 3]; 3] {
    let [x, y, z, w] = canonicalize_quat_xyzw(q);
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]
}

/// Builds a proper right-handed 3×3 rotation matrix from axis-angle (`axis` normalized, `rad`).
pub fn rot_axis_angle(axis: [f64; 3], rad: f64) -> [[f64; 3]; 3] {
    let l = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    if l < 1e-12 || rad.abs() < 1e-15 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let (x, y, z) = (axis[0] / l, axis[1] / l, axis[2] / l);
    let (c, s) = (rad.cos(), rad.sin());
    let t = 1.0 - c;
    [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ]
}

/// Multiplies two 3×3 rotation matrices.
#[inline]
pub fn rot_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

/// Transpose of a 3×3 matrix.
#[inline]
pub fn rot_transpose(a: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

/// Builds an orthonormal right-handed local frame `[u, v, z_axis]` whose 3rd column is `z_axis`.
pub fn basis_from_z(z_axis: [f64; 3]) -> [[f64; 3]; 3] {
    let len = (z_axis[0] * z_axis[0] + z_axis[1] * z_axis[1] + z_axis[2] * z_axis[2]).sqrt();
    let z = if len > 1e-12 {
        [z_axis[0] / len, z_axis[1] / len, z_axis[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    };
    let ref_v = if z[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let u_raw = [
        ref_v[1] * z[2] - ref_v[2] * z[1],
        ref_v[2] * z[0] - ref_v[0] * z[2],
        ref_v[0] * z[1] - ref_v[1] * z[0],
    ];
    let ul = (u_raw[0] * u_raw[0] + u_raw[1] * u_raw[1] + u_raw[2] * u_raw[2]).sqrt().max(1e-12);
    let u = [u_raw[0] / ul, u_raw[1] / ul, u_raw[2] / ul];
    let v = [
        z[1] * u[2] - z[2] * u[1],
        z[2] * u[0] - z[0] * u[2],
        z[0] * u[1] - z[1] * u[0],
    ];
    [
        [u[0], v[0], z[0]],
        [u[1], v[1], z[1]],
        [u[2], v[2], z[2]],
    ]
}
