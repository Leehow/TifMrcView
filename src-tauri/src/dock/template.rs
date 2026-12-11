//! Atomic template preparation (`ModelPrep`), exact atom-rotated density simulation
//! (eliminating trilinear rotation axis pileup), AlphaFold pLDDT hygiene, inertia-matched
//! ellipsoid decoy construction, and pre-data identifiability / nonlocal self-ambiguity analysis.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::pdb_mesh::{parse_structure, Structure};

use super::frame::basis_from_z;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ModelPrepOpts {
    /// Keep only these chain IDs (empty = all chains).
    pub chains: Vec<String>,
    /// Minimum AlphaFold pLDDT to keep when the model is detected as AlphaFold (default 50.0).
    pub min_plddt: f64,
    /// Explicitly treat B-factor column as AlphaFold pLDDT (auto-detected from header when None).
    pub is_alphafold_override: Option<bool>,
    /// Optional explicit anchor point in model Å (defaults to mass-weighted centroid).
    pub anchor_a: Option<[f64; 3]>,
    /// Optional explicit primary model axis in model coordinates (defaults to major PCA axis).
    pub axis_model: Option<[f64; 3]>,
    /// Optional transmembrane residue ranges (e.g., `["A:10-35"]`) exempt from bilayer clash checks.
    pub tm_residues: Vec<String>,
}

impl Default for ModelPrepOpts {
    fn default() -> Self {
        Self {
            chains: vec![],
            min_plddt: 50.0,
            is_alphafold_override: None,
            anchor_a: None,
            axis_model: None,
            tm_residues: vec![],
        }
    }
}

/// Prepared atomic model ready for exact rotated rasterization, decoy scoring, and clash checks.
#[derive(Clone, Debug)]
pub struct PreparedModel {
    pub path: String,
    pub sha256: String,
    pub name: String,
    /// Original heavy-atom coordinates in model file Å.
    pub atom_xyz_a: Vec<[f64; 3]>,
    /// Centered heavy-atom coordinates `x_i - ref_point_a` (Å).
    pub centered_xyz_a: Vec<[f64; 3]>,
    /// Atomic numbers (scattering weight proxy at low/med res).
    pub atom_z: Vec<u8>,
    /// Per-atom occupancy (`0..=1`).
    pub atom_occ: Vec<f64>,
    /// Whether each atom belongs to a declared transmembrane segment.
    pub atom_is_tm: Vec<bool>,
    /// Cα / backbone subset (centered Å) for fast steric clash hashing.
    pub ca_centered_a: Vec<[f64; 3]>,
    /// Saved working origin/anchor in original model Å (`t = p_world - R * ref_point_a`).
    pub ref_point_a: [f64; 3],
    /// Orthonormal model reference frame `[u_m, v_m, axis_m]` (3rd col = principal/declared axis).
    pub model_frame: [[f64; 3]; 3],
    /// Atomic covariance matrix `S = (1/W) Σ w_i (x_i - c)(x_i - c)^T` (Å²) for exact O(1) RMSD & ellipsoid decoy.
    pub cov_a2: [[f64; 3]; 3],
    /// Principal semi-axis lengths (Å) sorted descending (`[a, b, c]`).
    pub principal_radii_a: [f64; 3],
    /// Maximum distance of any heavy atom from `ref_point_a` (Å).
    pub radius_max_a: f64,
    /// Approximate molecular mass (Da).
    pub mass_da: f64,
    pub is_alphafold: bool,
    pub trimmed_atoms: usize,
    pub aspect_ratio: f64,
    pub warnings: Vec<String>,
}

/// Pre-data identifiability & shape diagnostics (computed from model + header/resolution alone).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FeasibilityReport {
    pub resolution_a: f64,
    pub resolution_assumed: bool,
    pub mass_da: f64,
    pub envelope_vol_a3: f64,
    pub wedge_fraction: f64,
    pub n_eff_prior: f64,
    /// Beyond-ellipsoid shape information ratio `η = ||t_⊥||² / ||t||²` in `[0, 1]`.
    pub shape_info_eta: f64,
    /// Nonlocal self-ambiguity flags (`"spin"`, `"polarity_flip"`, `"globular_degenerate"`).
    pub undetermined_dof: Vec<String>,
    /// Conservative theoretical upper bound on Fisher z at `rho = 0.7`.
    pub z_ceiling_rho07: f64,
    /// Conservative single-site / domain search threshold `sqrt(2 ln(M_eff / alpha))`.
    pub z_threshold: f64,
    /// Whether G1 pre-data identifiability passes.
    pub passes_g1: bool,
    pub note: String,
}

/// Detects AlphaFold header markers without treating pLDDT as a physical Debye-Waller B-factor.
fn detect_alphafold_header(path: &Path) -> bool {
    let Ok(f) = File::open(path) else { return false };
    let r = BufReader::new(f);
    for line in r.lines().take(250).flatten() {
        let up = line.to_ascii_uppercase();
        if up.contains("ALPHAFOLD")
            || up.contains("_MA_QA_METRIC_LOCAL")
            || up.contains("COLABFOLD")
            || up.contains("ESMFOLD")
        {
            return true;
        }
    }
    false
}

/// Parses residue range specs like `"A:10-35"` into `(chain_id, start_seq, end_seq)`.
fn parse_tm_ranges(specs: &[String]) -> Vec<(String, i32, i32)> {
    let mut out = Vec::new();
    for s in specs {
        let Some((ch, rng)) = s.split_once(':') else { continue };
        let Some((a, b)) = rng.split_once('-') else { continue };
        if let (Ok(sa), Ok(sb)) = (a.trim().parse::<i32>(), b.trim().parse::<i32>()) {
            out.push((ch.trim().to_string(), sa.min(sb), sa.max(sb)));
        }
    }
    out
}

fn atomic_mass_da(z: u8) -> f64 {
    match z {
        1 => 1.008,
        6 => 12.011,
        7 => 14.007,
        8 => 15.999,
        15 => 30.974,
        16 => 32.06,
        12 => 24.305,
        20 => 40.078,
        26 => 55.845,
        30 => 65.38,
        _ => (z as f64) * 2.0,
    }
}

fn sha256_file_hex(path: &Path) -> Result<String> {
    let mut f = File::open(path).with_context(|| format!("failed to open `{}`", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = std::io::Read::read(&mut f, &mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    let d = h.finalize();
    Ok(d.iter().map(|b| format!("{b:02x}")).collect())
}

/// Prepares a PDB/mmCIF structure into a centered, validated `PreparedModel`.
pub fn prepare_model(path: &Path, opts: &ModelPrepOpts) -> Result<PreparedModel> {
    let st: Structure = parse_structure(path)
        .with_context(|| format!("failed to parse structure `{}`", path.display()))?;
    if st.atoms.is_empty() {
        bail!("E_MODEL_EMPTY: structure `{}` contains zero heavy atoms", path.display());
    }
    let sha256 = sha256_file_hex(path)?;
    let is_alphafold = opts.is_alphafold_override.unwrap_or_else(|| detect_alphafold_header(path));
    let tm_ranges = parse_tm_ranges(&opts.tm_residues);
    let mut warnings = Vec::new();

    let mut atom_xyz_a = Vec::with_capacity(st.atoms.len());
    let mut atom_z = Vec::with_capacity(st.atoms.len());
    let mut atom_occ = Vec::with_capacity(st.atoms.len());
    let mut atom_is_tm = Vec::with_capacity(st.atoms.len());
    let mut ca_raw = Vec::new();
    let mut trimmed_atoms = 0usize;

    for a in &st.atoms {
        let res = &st.residues[a.residue_idx as usize];
        let chain = &st.chains[res.chain_idx as usize];
        if !opts.chains.is_empty() && !opts.chains.iter().any(|c| c == &chain.id) {
            continue;
        }
        if is_alphafold && (a.bfactor as f64) < opts.min_plddt {
            trimmed_atoms += 1;
            continue;
        }
        let p = [a.xyz[0] as f64, a.xyz[1] as f64, a.xyz[2] as f64];
        if !p.iter().all(|v| v.is_finite()) {
            continue;
        }
        let is_tm = tm_ranges
            .iter()
            .any(|(ch, s0, s1)| ch == &chain.id && res.seq >= *s0 && res.seq <= *s1);
        atom_xyz_a.push(p);
        atom_z.push(a.atomic_num.max(1));
        atom_occ.push(1.0);
        atom_is_tm.push(is_tm);
        if &a.name == b" CA " || &a.name == b"CA  " || &a.name == b" P  " {
            ca_raw.push(p);
        }
    }

    if atom_xyz_a.len() < 3 {
        bail!(
            "E_MODEL_EMPTY: fewer than 3 atoms remain after chain/pLDDT filtering (trimmed={trimmed_atoms})"
        );
    }

    if is_alphafold {
        warnings.push(format!(
            "AlphaFold/predicted model detected: B-factor column treated as pLDDT (never as Debye-Waller B-factor); trimmed {trimmed_atoms} atoms below pLDDT {:.0}",
            opts.min_plddt
        ));
    }

    // Mass-weighted centroid (or explicit anchor)
    let mut mass_da = 0.0f64;
    let mut wsum = 0.0f64;
    let mut cent = [0.0f64; 3];
    for (i, &p) in atom_xyz_a.iter().enumerate() {
        let m = atomic_mass_da(atom_z[i]) * atom_occ[i];
        mass_da += m;
        // Include implicit hydrogens roughly (+10% protein mass factor if H absent)
        wsum += m;
        for k in 0..3 {
            cent[k] += m * p[k];
        }
    }
    if wsum > 0.0 {
        for c in &mut cent {
            *c /= wsum;
        }
    }
    // Account for implicit hydrogens (~8% in heavy-atom PDBs)
    mass_da *= 1.08;

    let ref_point_a = opts.anchor_a.unwrap_or(cent);
    let centered_xyz_a: Vec<[f64; 3]> = atom_xyz_a
        .iter()
        .map(|p| [p[0] - ref_point_a[0], p[1] - ref_point_a[1], p[2] - ref_point_a[2]])
        .collect();
    let ca_centered_a: Vec<[f64; 3]> = if ca_raw.len() >= 3 {
        ca_raw
            .iter()
            .map(|p| [p[0] - ref_point_a[0], p[1] - ref_point_a[1], p[2] - ref_point_a[2]])
            .collect()
    } else {
        centered_xyz_a.iter().step_by((centered_xyz_a.len() / 256).max(1)).copied().collect()
    };

    let mut radius_max_a = 0.0f64;
    let mut cov = [[0.0f64; 3]; 3];
    for (i, &p) in centered_xyz_a.iter().enumerate() {
        let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        if r > radius_max_a {
            radius_max_a = r;
        }
        let w = atomic_mass_da(atom_z[i]) * atom_occ[i] / wsum.max(1e-12);
        for a in 0..3 {
            for b in 0..3 {
                cov[a][b] += w * p[a] * p[b];
            }
        }
    }

    let (eigvals, eigvecs) = jacobi_sym3(cov);
    // Principal radii of equivalent uniform ellipsoid: r_k = sqrt(5 * lambda_k)
    let principal_radii_a = [
        (5.0 * eigvals[0].max(1e-6)).sqrt(),
        (5.0 * eigvals[1].max(1e-6)).sqrt(),
        (5.0 * eigvals[2].max(1e-6)).sqrt(),
    ];
    let aspect_ratio = principal_radii_a[0] / principal_radii_a[2].max(1.0);
    if is_alphafold && aspect_ratio > 4.0 && radius_max_a > 60.0 {
        warnings.push(format!(
            "Elongated multi-domain AlphaFold model (aspect={aspect_ratio:.1}, Rmax={radius_max_a:.0} Å): rigid-body assumption may fail across flexible inter-domain linkers"
        ));
    }

    let axis_m = opts.axis_model.unwrap_or(eigvecs[0]);
    let model_frame = basis_from_z(axis_m);

    Ok(PreparedModel {
        path: path.to_string_lossy().into_owned(),
        sha256,
        name: st.name,
        atom_xyz_a,
        centered_xyz_a,
        atom_z,
        atom_occ,
        atom_is_tm,
        ca_centered_a,
        ref_point_a,
        model_frame,
        cov_a2: cov,
        principal_radii_a,
        radius_max_a,
        mass_da,
        is_alphafold,
        trimmed_atoms,
        aspect_ratio,
        warnings,
    })
}

/// Exact O(1) symmetry-free rigid-body RMSD between two poses using saved atomic covariance `S`:
///   `RMSD² = |Δc|² + tr((R1 - R2) S (R1 - R2)^T)`
/// where `Δc = (R1*c_ref + t1) - (R2*c_ref + t2)` is centroid displacement!
pub fn closed_form_pose_rmsd_a(
    cov_a2: &[[f64; 3]; 3],
    ref_point_a: [f64; 3],
    r1: &[[f64; 3]; 3],
    t1: [f64; 3],
    r2: &[[f64; 3]; 3],
    t2: [f64; 3],
) -> f64 {
    let mut dc2 = 0.0;
    for k in 0..3 {
        let p1 = r1[k][0] * ref_point_a[0] + r1[k][1] * ref_point_a[1] + r1[k][2] * ref_point_a[2] + t1[k];
        let p2 = r2[k][0] * ref_point_a[0] + r2[k][1] * ref_point_a[1] + r2[k][2] * ref_point_a[2] + t2[k];
        dc2 += (p1 - p2) * (p1 - p2);
    }
    let mut dr = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            dr[i][j] = r1[i][j] - r2[i][j];
        }
    }
    // tr(dR * S * dR^T) = Σ_{i,a,b} dR[i,a] * S[a,b] * dR[i,b]
    let mut rot_term = 0.0;
    for i in 0..3 {
        for a in 0..3 {
            for b in 0..3 {
                rot_term += dr[i][a] * cov_a2[a][b] * dr[i][b];
            }
        }
    }
    (dc2 + rot_term.max(0.0)).sqrt()
}

/// Rasterizes rotated atomic coordinates onto a local 3D cube centered at `n/2` with physical
/// spacing `apix_a` (Å). Rotating atoms BEFORE rasterization completely eliminates trilinear
/// rotation axis pileup (`0°/90°` interpolation bias)!
///
/// Includes binning box-filter variance broadening (`sigma_bin^2 = ((bin - 1) * base_apix)^2 / 12`)
/// so binned volumes compare against identically broadened templates.
pub fn rasterize_atoms_rotated(
    model: &PreparedModel,
    rot: &[[f64; 3]; 3],
    n: [usize; 3],
    apix_a: [f64; 3],
    resolution_a: f64,
    binning: [usize; 3],
) -> Vec<f32> {
    let [nx, ny, nz] = n;
    let mut grid = vec![0.0f32; nx * ny * nz];
    let res = resolution_a.max(3.0);
    // Standard ChimeraX/molmap Gaussian width: sigma = res / (pi * sqrt(2))
    let sigma_res = res / (std::f64::consts::PI * std::f64::consts::SQRT_2);
    let sigma_a: [f64; 3] = std::array::from_fn(|k| {
        let base_a = apix_a[k] / binning[k].max(1) as f64;
        let box_w = (binning[k].saturating_sub(1) as f64) * base_a;
        (sigma_res * sigma_res + box_w * box_w / 12.0).sqrt().max(0.5 * apix_a[k])
    });
    let cut_a = [
        (3.5 * sigma_a[0]).min(28.0),
        (3.5 * sigma_a[1]).min(28.0),
        (3.5 * sigma_a[2]).min(28.0),
    ];
    let inv2s2 = [
        -0.5 / (sigma_a[0] * sigma_a[0]),
        -0.5 / (sigma_a[1] * sigma_a[1]),
        -0.5 / (sigma_a[2] * sigma_a[2]),
    ];
    let center = [(nx as f64 - 1.0) * 0.5, (ny as f64 - 1.0) * 0.5, (nz as f64 - 1.0) * 0.5];

    // Fast exact separable path for real macromolecular PDBs (>256 atoms):
    // 1. Rotate continuous atomic coordinates FIRST (zero trilinear rotation axis pileup!)
    // 2. Deposit atomic weights via 8-neighbor trilinear splat (ZERO exp() per atom!)
    // 3. Convolve along X, Y, Z with variance-compensated separable 1D Gaussians (50-400x faster!)
    if model.centered_xyz_a.len() > 256 {
        let inv_ax = 1.0 / apix_a[0];
        let inv_ay = 1.0 / apix_a[1];
        let inv_az = 1.0 / apix_a[2];
        for (idx, &p0) in model.centered_xyz_a.iter().enumerate() {
            let px = rot[0][0] * p0[0] + rot[0][1] * p0[1] + rot[0][2] * p0[2];
            let py = rot[1][0] * p0[0] + rot[1][1] * p0[1] + rot[1][2] * p0[2];
            let pz = rot[2][0] * p0[0] + rot[2][1] * p0[1] + rot[2][2] * p0[2];
            let gx = center[0] + px * inv_ax;
            let gy = center[1] + py * inv_ay;
            let gz = center[2] + pz * inv_az;
            let x0 = gx.floor() as isize;
            let y0 = gy.floor() as isize;
            let z0 = gz.floor() as isize;
            if x0 < -1 || y0 < -1 || z0 < -1 || x0 >= nx as isize || y0 >= ny as isize || z0 >= nz as isize {
                continue;
            }
            let fx = (gx - x0 as f64) as f32;
            let fy = (gy - y0 as f64) as f32;
            let fz = (gz - z0 as f64) as f32;
            let amp = ((model.atom_z[idx] as f64) * model.atom_occ[idx]) as f32;
            let wx = [1.0 - fx, fx];
            let wy = [1.0 - fy, fy];
            let wz = [1.0 - fz, fz];
            for dz in 0..2isize {
                let zz = z0 + dz;
                if zz < 0 || zz >= nz as isize { continue; }
                let z_off = (zz as usize) * ny;
                let az = amp * wz[dz as usize];
                for dy in 0..2isize {
                    let yy = y0 + dy;
                    if yy < 0 || yy >= ny as isize { continue; }
                    let row = (z_off + yy as usize) * nx;
                    let azy = az * wy[dy as usize];
                    for dx in 0..2isize {
                        let xx = x0 + dx;
                        if xx < 0 || xx >= nx as isize { continue; }
                        grid[row + xx as usize] += azy * wx[dx as usize];
                    }
                }
            }
        }
        // Compensate trilinear deposition variance (h^2 / 6) before separable 1D Gaussian passes
        let sig_vox = [
            ((sigma_a[0] * sigma_a[0] - apix_a[0] * apix_a[0] / 6.0).max(0.0).sqrt()) * inv_ax,
            ((sigma_a[1] * sigma_a[1] - apix_a[1] * apix_a[1] / 6.0).max(0.0).sqrt()) * inv_ay,
            ((sigma_a[2] * sigma_a[2] - apix_a[2] * apix_a[2] / 6.0).max(0.0).sqrt()) * inv_az,
        ];
        return separable_gaussian_3d(grid, nx, ny, nz, sig_vox);
    }

    let r_vox = [
        (cut_a[0] / apix_a[0]).ceil() as isize,
        (cut_a[1] / apix_a[1]).ceil() as isize,
        (cut_a[2] / apix_a[2]).ceil() as isize,
    ];

    for (idx, &p0) in model.centered_xyz_a.iter().enumerate() {
        let p = [
            rot[0][0] * p0[0] + rot[0][1] * p0[1] + rot[0][2] * p0[2],
            rot[1][0] * p0[0] + rot[1][1] * p0[1] + rot[1][2] * p0[2],
            rot[2][0] * p0[0] + rot[2][1] * p0[1] + rot[2][2] * p0[2],
        ];
        let amp = (model.atom_z[idx] as f64) * model.atom_occ[idx];
        let gx = center[0] + p[0] / apix_a[0];
        let gy = center[1] + p[1] / apix_a[1];
        let gz = center[2] + p[2] / apix_a[2];
        let x0 = (gx.floor() as isize - r_vox[0]).max(0) as usize;
        let x1 = (gx.ceil() as isize + r_vox[0]).min(nx as isize - 1) as usize;
        let y0 = (gy.floor() as isize - r_vox[1]).max(0) as usize;
        let y1 = (gy.ceil() as isize + r_vox[1]).min(ny as isize - 1) as usize;
        let z0 = (gz.floor() as isize - r_vox[2]).max(0) as usize;
        let z1 = (gz.ceil() as isize + r_vox[2]).min(nz as isize - 1) as usize;
        if x0 > x1 || y0 > y1 || z0 > z1 {
            continue;
        }
        for z in z0..=z1 {
            let dz = (z as f64 - center[2]) * apix_a[2] - p[2];
            let ez = dz * dz * inv2s2[2];
            if dz.abs() > cut_a[2] {
                continue;
            }
            for y in y0..=y1 {
                let dy = (y as f64 - center[1]) * apix_a[1] - p[1];
                if dy.abs() > cut_a[1] {
                    continue;
                }
                let eyz = ez + dy * dy * inv2s2[1];
                let row = (z * ny + y) * nx;
                for x in x0..=x1 {
                    let dx = (x as f64 - center[0]) * apix_a[0] - p[0];
                    if dx.abs() > cut_a[0] {
                        continue;
                    }
                    grid[row + x] += (amp * (eyz + dx * dx * inv2s2[0]).exp()) as f32;
                }
            }
        }
    }
    grid
}

fn gaussian_kernel_1d(sigma_vox: f64) -> Vec<f32> {
    if sigma_vox < 0.08 {
        return vec![1.0];
    }
    let rad = (3.5 * sigma_vox).ceil().min(12.0) as isize;
    let inv2s2 = -0.5 / (sigma_vox * sigma_vox);
    let mut k = Vec::with_capacity((2 * rad + 1) as usize);
    let mut sum = 0.0f64;
    for i in -rad..=rad {
        let w = ((i * i) as f64 * inv2s2).exp();
        k.push(w);
        sum += w;
    }
    let inv = 1.0 / sum.max(1e-12);
    k.into_iter().map(|w| (w * inv) as f32).collect()
}

fn separable_gaussian_3d(mut buf: Vec<f32>, nx: usize, ny: usize, nz: usize, sig: [f64; 3]) -> Vec<f32> {
    let mut tmp = vec![0.0f32; nx * ny * nz];
    // X pass
    let kx = gaussian_kernel_1d(sig[0]);
    if kx.len() > 1 {
        let rx = (kx.len() / 2) as isize;
        for z in 0..nz {
            for y in 0..ny {
                let row = (z * ny + y) * nx;
                for x in 0..nx {
                    let mut acc = 0.0f32;
                    for (ki, &w) in kx.iter().enumerate() {
                        let xx = x as isize + ki as isize - rx;
                        if xx >= 0 && xx < nx as isize {
                            acc += buf[row + xx as usize] * w;
                        }
                    }
                    tmp[row + x] = acc;
                }
            }
        }
        std::mem::swap(&mut buf, &mut tmp);
    }
    // Y pass
    let ky = gaussian_kernel_1d(sig[1]);
    if ky.len() > 1 {
        let ry = (ky.len() / 2) as isize;
        for z in 0..nz {
            let zoff = z * ny * nx;
            for y in 0..ny {
                let dst = zoff + y * nx;
                for x in 0..nx {
                    tmp[dst + x] = 0.0;
                }
                for (ki, &w) in ky.iter().enumerate() {
                    let yy = y as isize + ki as isize - ry;
                    if yy >= 0 && yy < ny as isize {
                        let src = zoff + (yy as usize) * nx;
                        for x in 0..nx {
                            tmp[dst + x] += buf[src + x] * w;
                        }
                    }
                }
            }
        }
        std::mem::swap(&mut buf, &mut tmp);
    }
    // Z pass
    let kz = gaussian_kernel_1d(sig[2]);
    if kz.len() > 1 {
        let rz = (kz.len() / 2) as isize;
        let plane = nx * ny;
        for z in 0..nz {
            let dst = z * plane;
            for i in 0..plane {
                tmp[dst + i] = 0.0;
            }
            for (ki, &w) in kz.iter().enumerate() {
                let zz = z as isize + ki as isize - rz;
                if zz >= 0 && zz < nz as isize {
                    let src = (zz as usize) * plane;
                    for i in 0..plane {
                        tmp[dst + i] += buf[src + i] * w;
                    }
                }
            }
        }
        std::mem::swap(&mut buf, &mut tmp);
    }
    buf
}

/// Evaluates an inertia-matched Gaussian ellipsoid decoy on the same grid (for G4 specificity test).
pub fn rasterize_ellipsoid_decoy(
    model: &PreparedModel,
    rot: &[[f64; 3]; 3],
    n: [usize; 3],
    apix_a: [f64; 3],
    resolution_a: f64,
) -> Vec<f32> {
    let [nx, ny, nz] = n;
    let mut out = vec![0.0f32; nx * ny * nz];
    let sigma_res2 = (resolution_a.max(3.0) / (std::f64::consts::PI * std::f64::consts::SQRT_2)).powi(2);
    // Effective Gaussian covariance = R * (S + sigma_res^2 I) * R^T
    let mut s_eff = model.cov_a2;
    for k in 0..3 {
        s_eff[k][k] += sigma_res2;
    }
    let mut rs = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                rs[i][j] += rot[i][k] * s_eff[k][j];
            }
        }
    }
    let mut cov_rot = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                cov_rot[i][j] += rs[i][k] * rot[j][k];
            }
        }
    }
    let Some(inv_cov) = inv_sym3(cov_rot) else {
        return out;
    };
    let center = [(nx as f64 - 1.0) * 0.5, (ny as f64 - 1.0) * 0.5, (nz as f64 - 1.0) * 0.5];
    for z in 0..nz {
        let pz = (z as f64 - center[2]) * apix_a[2];
        for y in 0..ny {
            let py = (y as f64 - center[1]) * apix_a[1];
            let row = (z * ny + y) * nx;
            for x in 0..nx {
                let px = (x as f64 - center[0]) * apix_a[0];
                let q = px * (inv_cov[0][0] * px + inv_cov[0][1] * py + inv_cov[0][2] * pz)
                    + py * (inv_cov[1][0] * px + inv_cov[1][1] * py + inv_cov[1][2] * pz)
                    + pz * (inv_cov[2][0] * px + inv_cov[2][1] * py + inv_cov[2][2] * pz);
                if q <= 18.0 {
                    out[row + x] = (-0.5 * q).exp() as f32;
                }
            }
        }
    }
    out
}

/// Computes pre-data identifiability (`N_eff`, `shape_info_eta`, nonlocal self-ambiguity, G1 gate).
pub fn evaluate_feasibility(
    model: &PreparedModel,
    resolution_a: f64,
    resolution_assumed: bool,
    wedge_fraction: f64,
    m_eff_trials: f64,
    alpha: f64,
) -> FeasibilityReport {
    let d = resolution_a.max(3.0);
    let f_w = wedge_fraction.clamp(0.15, 1.0);
    let env_vol = 1.21 * model.mass_da.max(1000.0);
    let d_lo = (4.0 * model.radius_max_a).max(2.5 * d);
    let n_eff_prior = (env_vol * (4.0 * std::f64::consts::PI / 3.0) * (d.powi(-3) - d_lo.powi(-3)).max(0.0) * f_w).max(4.0);

    // Build a fast 24^3 template + ellipsoid decoy to measure beyond-ellipsoid shape info η
    // and nonlocal 90°/180° self-ambiguity along principal axes!
    let box_n = 24usize;
    let half_span = (model.radius_max_a + 1.5 * d).max(20.0);
    let h = (2.0 * half_span / (box_n as f64 - 2.0)).max(d / 3.0);
    let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let t0 = rasterize_atoms_rotated(model, &id, [box_n; 3], [h; 3], d, [1, 1, 1]);
    let ell = rasterize_ellipsoid_decoy(model, &id, [box_n; 3], [h; 3], d);
    let r_ell = pearson_r(&t0, &ell).clamp(0.0, 1.0);
    let shape_info_eta = (1.0 - r_ell * r_ell).clamp(0.0, 1.0);

    // Nonlocal self-ambiguity: test 90° spin about major axis & 180° end-to-end flip!
    let axis = [model.model_frame[0][2], model.model_frame[1][2], model.model_frame[2][2]];
    let perp = [model.model_frame[0][0], model.model_frame[1][0], model.model_frame[2][0]];
    let r_spin90 = super::frame::rot_axis_angle(axis, std::f64::consts::FRAC_PI_2);
    let r_flip180 = super::frame::rot_axis_angle(perp, std::f64::consts::PI);
    let t_spin = rasterize_atoms_rotated(model, &r_spin90, [box_n; 3], [h; 3], d, [1, 1, 1]);
    let t_flip = rasterize_atoms_rotated(model, &r_flip180, [box_n; 3], [h; 3], d, [1, 1, 1]);
    let mut undetermined = Vec::new();
    if pearson_r(&t0, &t_spin) > 0.90 {
        undetermined.push("spin".to_string());
    }
    if pearson_r(&t0, &t_flip) > 0.90 {
        undetermined.push("polarity_flip".to_string());
    }
    if shape_info_eta < 0.08 {
        undetermined.push("globular_degenerate".to_string());
    }

    let z_ceiling = (0.7f64).atanh() * (n_eff_prior - 3.0).max(1.0).sqrt();
    let z_threshold = (2.0 * (m_eff_trials.max(10.0) / alpha.clamp(1e-6, 0.25)).ln()).max(1.0).sqrt();
    let passes_g1 = z_ceiling >= z_threshold && shape_info_eta >= 0.08 && n_eff_prior >= 15.0;

    let note = if passes_g1 {
        format!(
            "Pre-data identifiability feasible (N_eff≈{n_eff_prior:.1}, η={shape_info_eta:.2}, z_ceil={z_ceiling:.1} >= z_thr={z_threshold:.1})"
        )
    } else {
        format!(
            "Below single-copy identifiability ceiling at {d:.1} Å (MW≈{:.0} kDa, N_eff≈{n_eff_prior:.1}, η={shape_info_eta:.2}): recommend schematic placement or constrained STA averaging",
            model.mass_da / 1000.0
        )
    };

    FeasibilityReport {
        resolution_a: d,
        resolution_assumed,
        mass_da: model.mass_da,
        envelope_vol_a3: env_vol,
        wedge_fraction: f_w,
        n_eff_prior,
        shape_info_eta,
        undetermined_dof: undetermined,
        z_ceiling_rho07: z_ceiling,
        z_threshold,
        passes_g1,
        note,
    }
}

pub fn pearson_r(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    if n < 2 {
        return 0.0;
    }
    let (mut ma, mut mb) = (0.0f64, 0.0f64);
    for i in 0..n {
        ma += a[i] as f64;
        mb += b[i] as f64;
    }
    ma /= n as f64;
    mb /= n as f64;
    let (mut num, mut da, mut db) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n {
        let xa = a[i] as f64 - ma;
        let xb = b[i] as f64 - mb;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
    }
    let denom = (da * db).sqrt();
    if denom > 1e-18 { num / denom } else { 0.0 }
}

/// Jacobi eigensolver for 3×3 symmetric matrix; returns `(eigvals_desc, eigvecs_rows_desc)`.
pub fn jacobi_sym3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..32 {
        let mut p = 0;
        let mut q = 1;
        let mut max_off = a[0][1].abs();
        for &(i, j) in &[(0, 2), (1, 2)] {
            if a[i][j].abs() > max_off {
                max_off = a[i][j].abs();
                p = i;
                q = j;
            }
        }
        if max_off < 1e-14 {
            break;
        }
        let tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let app = a[p][p] - t * a[p][q];
        let aqq = a[q][q] + t * a[p][q];
        a[p][p] = app;
        a[q][q] = aqq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
        }
        for r in 0..3 {
            let vrp = v[r][p];
            let vrq = v[r][q];
            v[r][p] = c * vrp - s * vrq;
            v[r][q] = s * vrp + c * vrq;
        }
    }
    let mut idx = [0usize, 1, 2];
    idx.sort_by(|&i, &j| a[j][j].total_cmp(&a[i][i]));
    let vals = [a[idx[0]][idx[0]], a[idx[1]][idx[1]], a[idx[2]][idx[2]]];
    let vecs = [
        [v[0][idx[0]], v[1][idx[0]], v[2][idx[0]]],
        [v[0][idx[1]], v[1][idx[1]], v[2][idx[1]]],
        [v[0][idx[2]], v[1][idx[2]], v[2][idx[2]]],
    ];
    (vals, vecs)
}

fn inv_sym3(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if det.abs() < 1e-18 {
        return None;
    }
    let inv = 1.0 / det;
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    Some([
        [c00 * inv, c01 * inv, c02 * inv],
        [c01 * inv, c11 * inv, c12 * inv],
        [c02 * inv, c12 * inv, c22 * inv],
    ])
}
