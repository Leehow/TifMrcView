//! Unified half-voxel physical coordinate contract (`PhysNm`), exact `Look.offset`
//! center-to-corner adaptation, radix-2 FFT box sizing, and runtime `geometry_drift`
//! bootstrap self-audit (`04_final_design.md` §3.1).

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use crate::sta::project::LookSource;

/// Canonical right-handed physical world coordinate in nanometers (`nm`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PhysNm(pub [f64; 3]);

impl PhysNm {
    #[inline]
    pub fn to_angstrom(self) -> [f64; 3] {
        [self.0[0] * 10.0, self.0[1] * 10.0, self.0[2] * 10.0]
    }

    #[inline]
    pub fn to_angstrom_f32(self) -> [f32; 3] {
        [(self.0[0] * 10.0) as f32, (self.0[1] * 10.0) as f32, (self.0[2] * 10.0) as f32]
    }

    #[inline]
    pub fn from_angstrom(a: [f64; 3]) -> Self {
        Self([a[0] * 0.1, a[1] * 0.1, a[2] * 0.1])
    }

    #[inline]
    pub fn dist_nm(self, other: Self) -> f64 {
        let dx = self.0[0] - other.0[0];
        let dy = self.0[1] - other.0[1];
        let dz = self.0[2] - other.0[2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    }
}

/// Physical grid geometry for one pyramid level under the canonical corner-half convention:
/// `p_nm = origin_nm + (vox + 0.5) * apix_nm`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LevelGeom {
    pub dims: [usize; 3],
    pub apix_nm: [f64; 3],
    pub origin_nm: [f64; 3],
    pub bin: usize,
    /// Trailing odd-border voxels truncated by integer `box_bin` (origin never shifts).
    pub crop_end_vox: [usize; 3],
}

impl LevelGeom {
    pub fn from_apix_a(dims: [usize; 3], apix_a: [f64; 3], origin_a: [f64; 3], bin: usize) -> Result<Self> {
        if dims.iter().any(|&d| d == 0) {
            bail!("E_GEOM: zero volume dimension {:?}", dims);
        }
        if apix_a.iter().any(|&a| !a.is_finite() || a <= 0.0) {
            bail!("E_GEOM: invalid voxel spacing {:?}", apix_a);
        }
        Ok(Self {
            dims,
            apix_nm: [apix_a[0] * 0.1, apix_a[1] * 0.1, apix_a[2] * 0.1],
            origin_nm: [origin_a[0] * 0.1, origin_a[1] * 0.1, origin_a[2] * 0.1],
            bin: bin.max(1),
            crop_end_vox: [0, 0, 0],
        })
    }

    #[inline]
    pub fn mean_apix_a(&self) -> f64 {
        ((self.apix_nm[0] + self.apix_nm[1] + self.apix_nm[2]) / 3.0) * 10.0
    }

    #[inline]
    pub fn mean_apix_nm(&self) -> f64 {
        (self.apix_nm[0] + self.apix_nm[1] + self.apix_nm[2]) / 3.0
    }

    /// Maps fractional voxel center index `v` (where integer `0` is the center of voxel `0`)
    /// to canonical world coordinates `PhysNm`.
    #[inline]
    pub fn vox_to_nm(&self, v: [f64; 3]) -> PhysNm {
        PhysNm([
            self.origin_nm[0] + (v[0] + 0.5) * self.apix_nm[0],
            self.origin_nm[1] + (v[1] + 0.5) * self.apix_nm[1],
            self.origin_nm[2] + (v[2] + 0.5) * self.apix_nm[2],
        ])
    }

    /// Maps canonical world coordinates `PhysNm` to fractional voxel center index on this level.
    #[inline]
    pub fn nm_to_vox(&self, p: PhysNm) -> [f64; 3] {
        [
            (p.0[0] - self.origin_nm[0]) / self.apix_nm[0] - 0.5,
            (p.0[1] - self.origin_nm[1]) / self.apix_nm[1] - 0.5,
            (p.0[2] - self.origin_nm[2]) / self.apix_nm[2] - 0.5,
        ]
    }

    /// Exact integer `k×k×k` box-bin child geometry: origin is invariant, trailing odd
    /// border `n % k` is truncated at the high end and recorded in `crop_end_vox`.
    pub fn box_binned(&self, k: usize) -> Self {
        let k = k.max(1);
        if k == 1 {
            return *self;
        }
        Self {
            dims: [
                (self.dims[0] / k).max(1),
                (self.dims[1] / k).max(1),
                (self.dims[2] / k).max(1),
            ],
            apix_nm: [
                self.apix_nm[0] * k as f64,
                self.apix_nm[1] * k as f64,
                self.apix_nm[2] * k as f64,
            ],
            origin_nm: self.origin_nm,
            bin: self.bin.saturating_mul(k),
            crop_end_vox: [self.dims[0] % k, self.dims[1] % k, self.dims[2] % k],
        }
    }

    /// Adapts a companion `LookSource` whose `offset` is defined in `sta::project::to_raw`
    /// on **center indices** (`raw_voxel = scale * look_voxel + offset`) into an exact
    /// corner-origin `LevelGeom` aligned to `raw_geom`.
    ///
    /// Proof:
    ///   `raw_geom.vox_to_nm(s * v_look + offset_center)`
    ///   `= o_raw + (s * v_look + offset_center + 0.5) * a_raw`
    ///   `= [o_raw + (offset_center - (s - 1)/2) * a_raw] + (v_look + 0.5) * (s * a_raw)`.
    /// Therefore `offset_corner = Look.offset - (s - 1)/2` guarantees exact bit-level
    /// agreement with `sta::project::to_raw`!
    pub fn from_look_aligned_to_raw(
        look_dims: [usize; 3],
        raw_geom: &LevelGeom,
        look: &LookSource,
    ) -> Result<Self> {
        if !look.scale.is_finite() || look.scale <= 0.0 {
            bail!("E_GEOM: invalid LookSource scale {}", look.scale);
        }
        let s = look.scale;
        let offset_corner = [
            look.offset[0] - 0.5 * (s - 1.0),
            look.offset[1] - 0.5 * (s - 1.0),
            look.offset[2] - 0.5 * (s - 1.0),
        ];
        let origin_nm = [
            raw_geom.origin_nm[0] + offset_corner[0] * raw_geom.apix_nm[0],
            raw_geom.origin_nm[1] + offset_corner[1] * raw_geom.apix_nm[1],
            raw_geom.origin_nm[2] + offset_corner[2] * raw_geom.apix_nm[2],
        ];
        let apix_nm = [
            raw_geom.apix_nm[0] * s,
            raw_geom.apix_nm[1] * s,
            raw_geom.apix_nm[2] * s,
        ];
        Ok(Self {
            dims: look_dims,
            apix_nm,
            origin_nm,
            bin: ((raw_geom.bin as f64) * s).round().max(1.0) as usize,
            crop_end_vox: [0, 0, 0],
        })
    }

    #[inline]
    pub fn in_bounds(&self, v: [f64; 3], margin: f64) -> bool {
        v[0] >= margin
            && v[1] >= margin
            && v[2] >= margin
            && v[0] <= (self.dims[0] as f64 - 1.0 - margin)
            && v[1] <= (self.dims[1] as f64 - 1.0 - margin)
            && v[2] <= (self.dims[2] as f64 - 1.0 - margin)
    }

    /// Physical volume in cubic micrometers (`µm³`).
    #[inline]
    pub fn volume_um3(&self) -> f64 {
        let vx = self.dims[0] as f64 * self.apix_nm[0];
        let vy = self.dims[1] as f64 * self.apix_nm[1];
        let vz = self.dims[2] as f64 * self.apix_nm[2];
        (vx * vy * vz) * 1e-9
    }
}

/// Computes the smallest power-of-2 radix-2 FFT box side `n_eff ∈ {32, 64, 128}`
/// capable of holding the physical ROI field of view `L_phys = 1.35*D + 2*r_s`
/// at effective spacing `apix_eff_a`, returning `(n_eff, actual_apix_eff_a, search_r_nm)`.
///
/// Directly satisfies `C-B3` & `B-B1`: never clips a 28 nm ribosome into `96³`
/// and always aligns with `spa::fourier::ft3` radix-2 requirements.
pub fn compute_fft_box(diam_nm: f64, apix_fine_a: f64, d_hi_a: f64) -> (usize, f64, f64) {
    let r_s_nm = (0.2 * diam_nm).clamp(3.0, 5.5);
    let l_phys_a = (1.35 * diam_nm + 2.0 * r_s_nm) * 10.0;
    let target_apix_a = (d_hi_a / 2.5).max(apix_fine_a);
    let min_vox = (l_phys_a / target_apix_a).ceil().max(32.0) as usize;
    let n_eff = min_vox.next_power_of_two().clamp(32, 128);
    // If physical FOV requires slightly coarser spacing to fit `128³`, compute exact spacing
    // and expose it transparently rather than silently cropping!
    let actual_apix_a = (l_phys_a / n_eff as f64).max(apix_fine_a);
    (n_eff, actual_apix_a, r_s_nm)
}

/// Per-axis bootstrap residual shift audit detecting systematic half-voxel or offset drift
/// (`B-B6`: detects `0.25 * a_coarse` half-voxel drift that 8× CC cannot resolve).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AxisDrift {
    pub median_nm: f64,
    pub ci95_lo_nm: f64,
    pub ci95_hi_nm: f64,
    pub sign_agreement: f64,
    pub failed: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeometryDriftReport {
    pub n_samples: usize,
    pub coarse_apix_nm: f64,
    pub threshold_nm: f64,
    pub axes: [AxisDrift; 3],
    pub failed: bool,
}

fn sorted_median(vals: &mut [f64]) -> f64 {
    vals.sort_by(f64::total_cmp);
    let n = vals.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

/// Audits `Δt = p_fine - p_coarse` (in nm) across Stage 2A accepted particles.
/// Flags failure if `n_samples >= 12` and any axis has `|median| > 0.10 * coarse_apix_nm`
/// with its deterministic 400-draw bootstrap 95% CI strictly excluding `0.0`.
pub fn audit_geometry_drift(
    deltas_nm: &[[f64; 3]],
    coarse_apix_nm: f64,
    seed: u64,
) -> GeometryDriftReport {
    let n = deltas_nm.len();
    let threshold_nm = 0.10 * coarse_apix_nm.max(1e-6);
    if n < 12 {
        return GeometryDriftReport {
            n_samples: n,
            coarse_apix_nm,
            threshold_nm,
            axes: Default::default(),
            failed: false,
        };
    }

    let mut axes: [AxisDrift; 3] = Default::default();
    let mut any_failed = false;

    for ax in 0..3 {
        let mut col: Vec<f64> = deltas_nm.iter().map(|d| d[ax]).collect();
        let med = sorted_median(&mut col);
        let pos = deltas_nm.iter().filter(|d| d[ax] > 0.0).count();
        let neg = deltas_nm.iter().filter(|d| d[ax] < 0.0).count();
        let sign_agreement = pos.max(neg) as f64 / n as f64;

        // Deterministic xorshift64* bootstrap (400 resamples)
        let mut rng = seed ^ (0x9E37_79B9_7F4A_7C15u64.wrapping_mul((ax as u64) + 1));
        if rng == 0 {
            rng = 1;
        }
        let mut next_u64 = || {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            rng.wrapping_mul(0x2545_F491_4F6C_DD1Du64)
        };
        let n_boot = 400usize;
        let mut boot_meds = Vec::with_capacity(n_boot);
        let mut scratch = vec![0.0f64; n];
        for _ in 0..n_boot {
            for slot in &mut scratch {
                let idx = (next_u64() as usize) % n;
                *slot = deltas_nm[idx][ax];
            }
            boot_meds.push(sorted_median(&mut scratch));
        }
        boot_meds.sort_by(f64::total_cmp);
        let ci_lo = boot_meds[(0.025 * (n_boot - 1) as f64).round() as usize];
        let ci_hi = boot_meds[(0.975 * (n_boot - 1) as f64).round() as usize];
        let excludes_zero = ci_lo > 0.0 || ci_hi < 0.0;
        let failed = excludes_zero && med.abs() > threshold_nm;
        if failed {
            any_failed = true;
        }
        axes[ax] = AxisDrift {
            median_nm: med,
            ci95_lo_nm: ci_lo,
            ci95_hi_nm: ci_hi,
            sign_agreement,
            failed,
        };
    }

    GeometryDriftReport {
        n_samples: n,
        coarse_apix_nm,
        threshold_nm,
        axes,
        failed: any_failed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sta::project::to_raw;

    #[test]
    fn look_offset_corner_adaptation_matches_to_raw_exact() {
        // Test non-zero origin, scale=2 and scale=4, fractional center coordinates, odd dims!
        let raw_geom = LevelGeom::from_apix_a([101, 103, 67], [3.37; 3], [12.5, -4.0, 8.0], 1).unwrap();
        for (scale, offset) in [(2.0, [0.5, -1.25, 3.0]), (4.0, [1.5, 1.5, 2.5])] {
            let look = LookSource {
                path: "look.mrc".into(),
                scale,
                offset,
            };
            let look_geom = LevelGeom::from_look_aligned_to_raw([50, 51, 33], &raw_geom, &look).unwrap();
            for p in [[0.0, 0.0, 0.0], [12.34, 25.67, 11.2], [49.0, 50.0, 32.0]] {
                let via_to_raw = to_raw(p, 1, 1, &look);
                let via_phys = raw_geom.nm_to_vox(look_geom.vox_to_nm(p));
                for k in 0..3 {
                    assert!(
                        (via_to_raw[k] - via_phys[k]).abs() < 1e-11,
                        "mismatch scale={scale} k={k}: to_raw={} vs phys={}",
                        via_to_raw[k],
                        via_phys[k]
                    );
                }
            }
        }
    }

    #[test]
    fn box_bin_odd_dimensions_preserves_origin_and_roundtrips() {
        let g1 = LevelGeom::from_apix_a([101, 103, 67], [3.81; 3], [10.0, 20.0, 30.0], 1).unwrap();
        let g2 = g1.box_binned(2);
        assert_eq!(g2.dims, [50, 51, 33]);
        assert_eq!(g2.crop_end_vox, [1, 1, 1]);
        assert_eq!(g2.origin_nm, g1.origin_nm);
        // Center of bin2 voxel 0 is average of bin1 voxels 0 and 1 -> bin1 index 0.5!
        let v1 = g1.nm_to_vox(g2.vox_to_nm([0.0, 0.0, 0.0]));
        for k in 0..3 {
            assert!((v1[k] - 0.5).abs() < 1e-12, "got {}", v1[k]);
        }
        // Round-trip PhysNm -> vox -> PhysNm < 1e-12
        let p = PhysNm([123.456, 78.901, 45.678]);
        let rt = g2.vox_to_nm(g2.nm_to_vox(p));
        assert!(p.dist_nm(rt) < 1e-12);
    }

    #[test]
    fn geometry_drift_catches_injected_half_voxel_shift_and_passes_zero_mean() {
        let coarse_apix_nm = 0.763; // bin2 7.63 Å
        // Zero-mean noise -> PASS
        let clean: Vec<[f64; 3]> = (0..60)
            .map(|i| {
                let s = if i % 2 == 0 { 1.0 } else { -1.0 };
                [s * 0.04, -s * 0.03, s * 0.05]
            })
            .collect();
        let rep_ok = audit_geometry_drift(&clean, coarse_apix_nm, 42);
        assert!(!rep_ok.failed, "clean residuals should pass: {:?}", rep_ok);

        // Injected 0.5 fine voxel shift at s=2 = 0.25 * coarse_apix_nm -> MUST FAIL!
        let shifted: Vec<[f64; 3]> = clean
            .iter()
            .map(|d| [d[0] + 0.25 * coarse_apix_nm, d[1], d[2]])
            .collect();
        let rep_fail = audit_geometry_drift(&shifted, coarse_apix_nm, 42);
        assert!(rep_fail.failed && rep_fail.axes[0].failed, "0.5-fine-vox drift MUST trigger failure: {:?}", rep_fail);
    }

    #[test]
    fn compute_fft_box_respects_ribosome_fov_and_power_of_two() {
        // 80S ribosome D=28 nm @ 4.34 Å (10045 bin2), d_hi=14 Å -> FOV=48.8 nm -> 113 vox -> 128³!
        let (n_eff, apix_eff, r_s) = compute_fft_box(28.0, 4.34, 14.0);
        assert_eq!(n_eff, 128);
        assert!(n_eff.is_power_of_two());
        assert!((n_eff as f64 * apix_eff) >= (1.35 * 28.0 + 2.0 * r_s) * 10.0 - 1e-6);
    }
}
