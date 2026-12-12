//! Analytic missing-wedge mask `M(k)`, split frequency-band filters (`BandLo` / `BandHi`),
//! slab cross-half median noise PSD `P(k)` with Tikhonov regularization, and RELION-style
//! conjugate-symmetric high-resolution phase-substitution decoy generator
//! (`04_final_design.md` §3.3).

use crate::spa::fourier::freq;

/// Smooth cosine bandpass weight on spatial frequency `f_inv_a` (1/Å) for passband
/// `[1/d_lo_a .. 1/d_hi_a]` (where `d_lo_a > d_hi_a`).
#[inline]
pub fn cosine_band_weight(f_inv_a: f64, d_lo_a: f64, d_hi_a: f64) -> f32 {
    if f_inv_a <= 0.0 || d_lo_a <= d_hi_a {
        return 0.0;
    }
    let k_lo = 1.0 / d_lo_a;
    let k_hi = 1.0 / d_hi_a;
    let edge_lo = (0.15 * k_lo).max(1e-4);
    let edge_hi = (0.12 * k_hi).max(1e-4);

    let lo_w = if f_inv_a <= k_lo - edge_lo {
        0.0
    } else if f_inv_a >= k_lo + edge_lo {
        1.0
    } else {
        let t = (f_inv_a - (k_lo - edge_lo)) / (2.0 * edge_lo);
        0.5 - 0.5 * (std::f64::consts::PI * t).cos()
    };

    let hi_w = if f_inv_a >= k_hi + edge_hi {
        0.0
    } else if f_inv_a <= k_hi - edge_hi {
        1.0
    } else {
        let t = (f_inv_a - (k_hi - edge_hi)) / (2.0 * edge_hi);
        0.5 + 0.5 * (std::f64::consts::PI * t).cos()
    };

    (lo_w * hi_w) as f32
}

/// Analytic single-axis measured-wedge mask `M(k) ∈ {0.0, 1.0}` for a cubic `n³` FFT grid.
/// Tilt axis lies in XY rotated by `tilt_axis_deg` from Y (`0°` => standard Y tilt axis,
/// missing wedge in `(kx, kz)` plane where `|kz| > |kx| * tan(|tilt|)`).
pub fn analytic_wedge_mask(n: usize, tilts_deg: [f64; 2], tilt_axis_deg: f64) -> Vec<f32> {
    let t_min = tilts_deg[0].min(tilts_deg[1]).to_radians();
    let t_max = tilts_deg[0].max(tilts_deg[1]).to_radians();
    let (s_ax, c_ax) = tilt_axis_deg.to_radians().sin_cos();
    let mut mask = vec![0.0f32; n * n * n];
    for iz in 0..n {
        let kz = freq(iz, n) as f64;
        for iy in 0..n {
            let ky = freq(iy, n) as f64;
            for ix in 0..n {
                let kx = freq(ix, n) as f64;
                // Component perpendicular to tilt axis in XY plane
                let k_perp = kx * c_ax + ky * s_ax;
                let inside = if k_perp.abs() < 1e-9 && kz.abs() < 1e-9 {
                    true
                } else {
                    // Tilt angle θ satisfies kz / k_perp = tan(θ) (with sign preserved on both sides)
                    let ang = kz.atan2(k_perp.abs());
                    ang >= t_min - 1e-6 && ang <= t_max + 1e-6
                };
                mask[(iz * n + iy) * n + ix] = if inside { 1.0 } else { 0.0 };
            }
        }
    }
    mask
}

/// Slab noise power spectral density stratified by `(radial_shell, elev_bin 0..4)`
/// estimated via **median** over cross-half `NullSet` ROIs (resisting crowded-cell clutter!).
#[derive(Clone, Debug)]
pub struct SlabPsd {
    pub n: usize,
    pub apix_a: f64,
    pub shells: usize,
    /// `power[shell * 4 + elev_bin]`
    pub power: Vec<f64>,
    pub tikhonov_floor: f64,
}

impl SlabPsd {
    pub fn flat(n: usize, apix_a: f64) -> Self {
        let shells = n / 2 + 1;
        Self {
            n,
            apix_a,
            shells,
            power: vec![1.0; shells * 4],
            tikhonov_floor: 0.05,
        }
    }

    /// Estimates `SlabPsd` from the Fourier transforms `(re, im)` of `NullSet` ROIs.
    pub fn estimate_from_null_fts(
        n: usize,
        apix_a: f64,
        null_fts: &[(Vec<f32>, Vec<f32>)],
        wedge_mask: &[f32],
        d_lo_a: f64,
        d_hi_a: f64,
    ) -> Self {
        let shells = n / 2 + 1;
        if null_fts.is_empty() {
            return Self::flat(n, apix_a);
        }
        // Per-ROI average power in each (shell, elev_bin) cell, then take median across ROIs
        let mut cell_samples: Vec<Vec<f64>> = vec![Vec::with_capacity(null_fts.len()); shells * 4];
        for (re, im) in null_fts {
            let mut sum = vec![0.0f64; shells * 4];
            let mut cnt = vec![0usize; shells * 4];
            for iz in 0..n {
                let kz = freq(iz, n) as f64;
                for iy in 0..n {
                    let ky = freq(iy, n) as f64;
                    for ix in 0..n {
                        let idx = (iz * n + iy) * n + ix;
                        if wedge_mask[idx] <= 0.0 {
                            continue;
                        }
                        let kx = freq(ix, n) as f64;
                        let kr = (kx * kx + ky * ky + kz * kz).sqrt();
                        let sh = (kr.round() as usize).min(shells - 1);
                        let elev = if kr > 1e-9 { (kz.abs() / kr).clamp(0.0, 0.9999) } else { 0.0 };
                        let eb = ((elev * 4.0) as usize).min(3);
                        let p = (re[idx] as f64).powi(2) + (im[idx] as f64).powi(2);
                        let c = sh * 4 + eb;
                        sum[c] += p;
                        cnt[c] += 1;
                    }
                }
            }
            for c in 0..(shells * 4) {
                if cnt[c] > 0 {
                    cell_samples[c].push(sum[c] / cnt[c] as f64);
                }
            }
        }

        let mut power = vec![0.0f64; shells * 4];
        let mut in_band_vals = Vec::new();
        let k_lo = 1.0 / d_lo_a.max(1.0);
        let k_hi = 1.0 / d_hi_a.max(1.0);
        for sh in 0..shells {
            let f_inv_a = (sh as f64) / (n as f64 * apix_a);
            let mut shell_fallback = 0.0f64;
            let mut shell_cnt = 0usize;
            for eb in 0..4 {
                let c = sh * 4 + eb;
                let s = &mut cell_samples[c];
                if !s.is_empty() {
                    s.sort_by(f64::total_cmp);
                    let med = s[s.len() / 2];
                    power[c] = med;
                    shell_fallback += med;
                    shell_cnt += 1;
                }
            }
            let fb = if shell_cnt > 0 { shell_fallback / shell_cnt as f64 } else { 1.0 };
            for eb in 0..4 {
                let c = sh * 4 + eb;
                if power[c] <= 0.0 {
                    power[c] = fb;
                }
                if f_inv_a >= k_lo && f_inv_a <= k_hi && power[c].is_finite() && power[c] > 0.0 {
                    in_band_vals.push(power[c]);
                }
            }
        }
        in_band_vals.sort_by(f64::total_cmp);
        let p_mid = if in_band_vals.is_empty() {
            1.0
        } else {
            in_band_vals[in_band_vals.len() / 2].max(1e-12)
        };
        let tikhonov_floor = (0.05 * p_mid).max(1e-12);
        Self {
            n,
            apix_a,
            shells,
            power,
            tikhonov_floor,
        }
    }

    /// Builds whitening + bandpass + measured-wedge weight field `W(k) = B(k) * M(k) / sqrt(P(k) + λ)`.
    pub fn build_filter(&self, wedge_mask: &[f32], d_lo_a: f64, d_hi_a: f64) -> Vec<f32> {
        let n = self.n;
        let mut w = vec![0.0f32; n * n * n];
        for iz in 0..n {
            let kz = freq(iz, n) as f64;
            for iy in 0..n {
                let ky = freq(iy, n) as f64;
                for ix in 0..n {
                    let idx = (iz * n + iy) * n + ix;
                    let m = wedge_mask[idx];
                    if m <= 0.0 {
                        continue;
                    }
                    let kx = freq(ix, n) as f64;
                    let kr = (kx * kx + ky * ky + kz * kz).sqrt();
                    let f_inv_a = kr / (n as f64 * self.apix_a);
                    let b = cosine_band_weight(f_inv_a, d_lo_a, d_hi_a);
                    if b <= 0.0 {
                        continue;
                    }
                    let sh = (kr.round() as usize).min(self.shells - 1);
                    let elev = if kr > 1e-9 { (kz.abs() / kr).clamp(0.0, 0.9999) } else { 0.0 };
                    let eb = ((elev * 4.0) as usize).min(3);
                    let p = self.power[sh * 4 + eb];
                    w[idx] = (b as f64 * m as f64 / (p + self.tikhonov_floor).sqrt()) as f32;
                }
            }
        }
        w
    }
}

/// Generates `k_decoys` deterministic **RELION-style high-resolution phase-substitution**
/// decoy Fourier spectra `(re, im)` from a template FT:
/// - Preserves 100% of amplitudes AND phases for `|k| <= 1 / d_rand_a` (exact low-frequency
///   mass support & outer envelope so compact gold/membrane blobs score identically on target
///   and decoy, closing `B-B4`!);
/// - Applies conjugate-symmetric (`F(-k) = conj(F(k))`) uniform random phase shifts strictly
///   for `|k| > 1 / d_rand_a` so inverse FFT stays strictly real with identical radial power!
pub fn make_highres_phase_decoys(
    base_re: &[f32],
    base_im: &[f32],
    n: usize,
    apix_a: f64,
    d_rand_a: f64,
    k_decoys: usize,
    seed: u64,
) -> Vec<(Vec<f32>, Vec<f32>)> {
    let k_cut = 1.0 / d_rand_a.max(1.0);
    let mut out = Vec::with_capacity(k_decoys);

    for d_idx in 0..k_decoys {
        let mut re = base_re.to_vec();
        let mut im = base_im.to_vec();
        let mut rng = seed ^ (0xD1B5_4A32_D192_ED03u64.wrapping_mul((d_idx as u64) + 1));
        if rng == 0 {
            rng = 1;
        }
        let mut next_angle = || -> f64 {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            let u = (rng.wrapping_mul(0x2545_F491_4F6C_DD1Du64) >> 11) as f64 / ((1u64 << 53) as f64);
            u * std::f64::consts::TAU
        };

        for iz in 0..n {
            let cz = (n - iz) % n;
            let kz = freq(iz, n) as f64;
            for iy in 0..n {
                let cy = (n - iy) % n;
                let ky = freq(iy, n) as f64;
                for ix in 0..n {
                    let cx = (n - ix) % n;
                    let idx = (iz * n + iy) * n + ix;
                    let conj_idx = (cz * n + cy) * n + cx;
                    // Process each conjugate pair exactly once
                    if idx > conj_idx {
                        continue;
                    }
                    let kx = freq(ix, n) as f64;
                    let f_inv_a = (kx * kx + ky * ky + kz * kz).sqrt() / (n as f64 * apix_a);
                    if f_inv_a <= k_cut {
                        continue;
                    }
                    if idx == conj_idx {
                        // Self-conjugate Nyquist point must stay real: random ±1 sign flip
                        let sign = if next_angle() < std::f64::consts::PI { 1.0f32 } else { -1.0f32 };
                        re[idx] *= sign;
                        im[idx] = 0.0;
                    } else {
                        let phi = next_angle();
                        let (s, c) = (phi.sin() as f32, phi.cos() as f32);
                        let (a, b) = (base_re[idx], base_im[idx]);
                        let nr = a * c - b * s;
                        let ni = a * s + b * c;
                        re[idx] = nr;
                        im[idx] = ni;
                        // Conjugate partner: F(-k) = conj(F(k))
                        re[conj_idx] = nr;
                        im[conj_idx] = -ni;
                    }
                }
            }
        }
        out.push((re, im));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spa::fourier::{ft3, ift3};

    #[test]
    fn highres_phase_decoys_preserve_low_freq_and_radial_power_and_real_ift() {
        let n = 16;
        let apix_a = 5.0;
        let mut vol = vec![0.0f32; n * n * n];
        // Asymmetric structured object
        for z in 4..12 {
            for y in 4..12 {
                for x in 4..12 {
                    let dx = x as f32 - 8.0;
                    let dy = y as f32 - 7.5;
                    let dz = z as f32 - 8.2;
                    vol[(z * n + y) * n + x] = (-(dx * dx + dy * dy + dz * dz) / 8.0).exp()
                        + 0.4 * (dx * 0.9).sin() * (dy * 0.7).cos();
                }
            }
        }
        let (re, im) = ft3(n, &vol);
        let decoys = make_highres_phase_decoys(&re, &im, n, apix_a, 30.0, 4, 12345);
        assert_eq!(decoys.len(), 4);
        let k_cut = 1.0 / 30.0;
        for (dre, dim) in &decoys {
            for iz in 0..n {
                let kz = freq(iz, n) as f64;
                for iy in 0..n {
                    let ky = freq(iy, n) as f64;
                    for ix in 0..n {
                        let idx = (iz * n + iy) * n + ix;
                        let kx = freq(ix, n) as f64;
                        let f_inv = (kx * kx + ky * ky + kz * kz).sqrt() / (n as f64 * apix_a);
                        let p0 = re[idx] * re[idx] + im[idx] * im[idx];
                        let p1 = dre[idx] * dre[idx] + dim[idx] * dim[idx];
                        assert!((p0 - p1).abs() <= 1e-4 * p0.max(1.0), "power drift at idx {idx}");
                        if f_inv <= k_cut {
                            assert!((re[idx] - dre[idx]).abs() < 1e-6);
                            assert!((im[idx] - dim[idx]).abs() < 1e-6);
                        }
                    }
                }
            }
            // Verify inverse FFT is finite & energy-conserving
            let back = ift3(n, dre, dim);
            let e0: f64 = vol.iter().map(|&v| (v as f64).powi(2)).sum();
            let e1: f64 = back.iter().map(|&v| (v as f64).powi(2)).sum();
            assert!((e0 - e1).abs() / e0.max(1.0) < 1e-4);
        }
    }

    #[test]
    fn analytic_wedge_mask_zeros_missing_wedge_frequencies() {
        let n = 16;
        let m = analytic_wedge_mask(n, [-60.0, 60.0], 0.0);
        // Pure Z frequency (kx=0, ky=0, kz=4) is deep inside the missing wedge -> MUST be 0!
        assert_eq!(m[(4 * n + 0) * n + 0], 0.0);
        // Pure X frequency (kx=4, ky=0, kz=0) is 0° tilt -> MUST be 1!
        assert_eq!(m[(0 * n + 0) * n + 4], 1.0);
    }
}
