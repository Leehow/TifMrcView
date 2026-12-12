//! Physical voxel-to-world coordinate transforms, anisotropic spacing/origin
//! loading, never-upsample working-grid planning, and generation-safe `SegJob`
//! cancellation tokens for TmvSeg v2.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use crate::image::OpenImage;

static NEXT_JOB_ID: AtomicU64 = AtomicU64::new(1);

/// Request-scoped job handle carrying a unique ID, an isolated cancellation
/// flag, and an optional wall-clock deadline so stale/canceled desktop or CLI
/// jobs can never overwrite newer edits or stall on global `CANCEL` flags.
#[derive(Clone, Debug)]
pub struct SegJobToken {
    pub job_id: u64,
    pub cancel: Arc<AtomicBool>,
    pub started: Instant,
    pub deadline: Option<Instant>,
}

impl SegJobToken {
    pub fn new(timeout: Option<Duration>) -> Self {
        let now = Instant::now();
        Self {
            job_id: NEXT_JOB_ID.fetch_add(1, Ordering::Relaxed),
            cancel: Arc::new(AtomicBool::new(false)),
            started: now,
            deadline: timeout.map(|d| now + d),
        }
    }

    pub fn from_external(cancel: Arc<AtomicBool>, timeout: Option<Duration>) -> Self {
        let now = Instant::now();
        Self {
            job_id: NEXT_JOB_ID.fetch_add(1, Ordering::Relaxed),
            cancel,
            started: now,
            deadline: timeout.map(|d| now + d),
        }
    }

    pub fn request_cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
    }

    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::SeqCst)
    }

    #[inline]
    pub fn is_expired(&self) -> bool {
        self.deadline.is_some_and(|d| Instant::now() >= d)
    }

    pub fn check(&self) -> Result<()> {
        if self.is_cancelled() {
            bail!("已取消");
        }
        Ok(())
    }
}

/// Exact physical volume geometry in Angstroms using voxel-center conventions:
/// `world_a = origin_a + (voxel_index + 0.5) * spacing_a`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VolumeAffine {
    pub dims: [usize; 3],
    pub spacing_a: [f32; 3],
    pub origin_a: [f32; 3],
    /// Whether the physical spacing came from calibrated metadata or explicit user override.
    pub spacing_calibrated: bool,
}

impl VolumeAffine {
    pub fn new(dims: [usize; 3], spacing_a: [f32; 3], origin_a: [f32; 3], spacing_calibrated: bool) -> Result<Self> {
        if dims.iter().any(|&d| d == 0) {
            bail!("invalid volume dims {:?}", dims);
        }
        if spacing_a.iter().any(|&s| !s.is_finite() || s <= 0.0) {
            bail!("invalid physical spacing {:?}", spacing_a);
        }
        if origin_a.iter().any(|&o| !o.is_finite()) {
            bail!("invalid physical origin {:?}", origin_a);
        }
        Ok(Self { dims, spacing_a, origin_a, spacing_calibrated })
    }

    /// Reads anisotropic `[ax, ay, az]` spacing and MRC origin directly from `OpenImage`.
    /// Explicitly distinguishes missing spacing (`pixel_size == None` or uncalibrated default `1.0`)
    /// from an intentional user `pixel_override` (which is allowed to be `1.0 Å`).
    pub fn from_image(img: &Arc<OpenImage>, pixel_override: Option<f32>) -> Result<Self> {
        let info = img.info();
        let dims = [info.width, info.height, info.size_z];
        let origin_a = crate::formats::mrc::read_mrc_origin(Path::new(&info.path));

        if let Some(ov) = pixel_override {
            if !ov.is_finite() || ov <= 0.0 {
                bail!("invalid --pixel override {ov}");
            }
            return Self::new(dims, [ov, ov, ov], origin_a, true);
        }

        let unit_scale = match info.unit.trim() {
            "nm" => 10.0f64,
            "µm" | "μm" | "um" => 10_000.0f64,
            _ => 1.0f64,
        };
        if let Some([x, y, z]) = info.pixel_size {
            let ax = (x * unit_scale) as f32;
            let ay = (y * unit_scale) as f32;
            let az = ((if z > 0.0 { z } else { x }) * unit_scale) as f32;
            let calibrated = ax.is_finite()
                && ay.is_finite()
                && az.is_finite()
                && ax > 0.0
                && ay > 0.0
                && az > 0.0
                && !((ax - 1.0).abs() < 1e-6 && (ay - 1.0).abs() < 1e-6 && (az - 1.0).abs() < 1e-6);
            if calibrated {
                return Self::new(dims, [ax, ay, az], origin_a, true);
            }
        }
        if let Some(p) = crate::tomo::output::pixel_known(img) {
            let pf = p as f32;
            return Self::new(dims, [pf, pf, pf], origin_a, true);
        }
        Self::new(dims, [1.0, 1.0, 1.0], origin_a, false)
    }

    #[inline]
    pub fn mean_spacing_a(&self) -> f32 {
        (self.spacing_a[0] + self.spacing_a[1] + self.spacing_a[2]) / 3.0
    }

    #[inline]
    pub fn max_spacing_a(&self) -> f32 {
        self.spacing_a[0].max(self.spacing_a[1]).max(self.spacing_a[2])
    }

    /// Converts continuous voxel index `(vx, vy, vz)` (voxel-center convention) to world Å.
    #[inline]
    pub fn voxel_to_world_a(&self, v: [f64; 3]) -> [f64; 3] {
        [
            self.origin_a[0] as f64 + (v[0] + 0.5) * self.spacing_a[0] as f64,
            self.origin_a[1] as f64 + (v[1] + 0.5) * self.spacing_a[1] as f64,
            self.origin_a[2] as f64 + (v[2] + 0.5) * self.spacing_a[2] as f64,
        ]
    }

    /// Inverse of `voxel_to_world_a`: converts world Å back to continuous voxel index.
    #[inline]
    pub fn world_to_voxel(&self, w: [f64; 3]) -> [f64; 3] {
        [
            (w[0] - self.origin_a[0] as f64) / self.spacing_a[0] as f64 - 0.5,
            (w[1] - self.origin_a[1] as f64) / self.spacing_a[1] as f64 - 0.5,
            (w[2] - self.origin_a[2] as f64) / self.spacing_a[2] as f64 - 0.5,
        ]
    }

    /// Computes a cropped sub-ROI affine preserving exact world coordinates.
    pub fn sub_roi(&self, origin_vox: [usize; 3], roi_dims: [usize; 3]) -> Result<Self> {
        let origin_a = [
            self.origin_a[0] + origin_vox[0] as f32 * self.spacing_a[0],
            self.origin_a[1] + origin_vox[1] as f32 * self.spacing_a[1],
            self.origin_a[2] + origin_vox[2] as f32 * self.spacing_a[2],
        ];
        Self::new(roi_dims, self.spacing_a, origin_a, self.spacing_calibrated)
    }

    /// Plans a never-upsample working grid at target physical spacing `target_a`,
    /// preserving coarser native spacing per axis and bounding resident voxels to `max_voxels`.
    pub fn working_grid(&self, target_a: f32, max_voxels: usize) -> Self {
        let mut factor = [1.0f64; 3];
        for a in 0..3 {
            // Never upsample: factor is always >= 1.0
            factor[a] = (target_a as f64 / self.spacing_a[a] as f64).max(1.0);
        }
        let mut out_dims = [0usize; 3];
        for a in 0..3 {
            out_dims[a] = ((self.dims[a] as f64 / factor[a]).round() as usize).clamp(1, self.dims[a]);
        }
        let total = out_dims[0] * out_dims[1] * out_dims[2];
        if total > max_voxels && max_voxels > 0 {
            let s = (total as f64 / max_voxels as f64).cbrt();
            for a in 0..3 {
                out_dims[a] = ((out_dims[a] as f64 / s).floor() as usize).clamp(1, self.dims[a]);
            }
        }
        let spacing_a = [
            self.spacing_a[0] * (self.dims[0] as f32 / out_dims[0] as f32),
            self.spacing_a[1] * (self.dims[1] as f32 / out_dims[1] as f32),
            self.spacing_a[2] * (self.dims[2] as f32 / out_dims[2] as f32),
        ];
        Self {
            dims: out_dims,
            spacing_a,
            origin_a: self.origin_a,
            spacing_calibrated: self.spacing_calibrated,
        }
    }
}

/// Current process peak resident set size in MiB (Unix `getrusage`).
pub fn peak_rss_mib() -> Option<f64> {
    #[cfg(unix)]
    unsafe {
        let mut ru: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut ru) == 0 {
            #[cfg(target_os = "macos")]
            let bytes = ru.ru_maxrss as f64;
            #[cfg(not(target_os = "macos"))]
            let bytes = (ru.ru_maxrss as f64) * 1024.0;
            return Some(bytes / (1024.0 * 1024.0));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anisotropic_affine_and_roi_landmark_roundtrip() {
        let base = VolumeAffine::new([256, 192, 80], [3.813, 4.125, 7.626], [-120.5, 44.25, 18.0], true).unwrap();
        let landmark = [73.25, 91.5, 34.75];
        let world = base.voxel_to_world_a(landmark);
        let back = base.world_to_voxel(world);
        for a in 0..3 {
            assert!((back[a] - landmark[a]).abs() < 1e-5, "axis {a}: {} vs {}", back[a], landmark[a]);
        }

        // Sub-ROI transform must map the same physical point to exact shifted voxel coordinates
        let roi = base.sub_roi([40, 50, 10], [128, 96, 48]).unwrap();
        let roi_v = roi.world_to_voxel(world);
        assert!((roi_v[0] - (landmark[0] - 40.0)).abs() < 1e-4);
        assert!((roi_v[1] - (landmark[1] - 50.0)).abs() < 1e-4);
        assert!((roi_v[2] - (landmark[2] - 10.0)).abs() < 1e-4);

        // Coarse spacing (20.98 A) must NEVER be upsampled to 10 A
        let coarse = VolumeAffine::new([512, 512, 48], [20.98, 20.98, 20.98], [0.0; 3], true).unwrap();
        let wg = coarse.working_grid(10.0, 16_000_000);
        assert_eq!(wg.dims, [512, 512, 48]);
        assert!((wg.spacing_a[0] - 20.98).abs() < 1e-3);
    }

    #[test]
    fn seg_job_token_cancels_independently() {
        let j1 = SegJobToken::new(None);
        let j2 = SegJobToken::new(None);
        assert_ne!(j1.job_id, j2.job_id);
        j1.request_cancel();
        assert!(j1.is_cancelled());
        assert!(!j2.is_cancelled());
        assert!(j1.check().is_err());
        assert!(j2.check().is_ok());
    }
}
