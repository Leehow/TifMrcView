//! Shared 3D geometry, rigid-transform, spline, normal-packing, and sRGB helpers
//! used across the publication 3D engine (`density_grid`, `isosurface`, `color_zone`,
//! `pdb_mesh`, `fitmap`, `mesh_export`, `surfaces`).

/// Piece-wise IEC 61966-2-1 sRGB byte to linear float `[0, 1]`.
/// Matches `surfaces.rs::write_glb` and the WebGL2 vertex/fragment shaders.
#[inline]
pub fn srgb_u8_to_linear(c: u8) -> f32 {
    let x = c as f32 / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

/// Linear float `[0, 1]` to IEC 61966-2-1 sRGB byte.
#[inline]
pub fn linear_to_srgb_u8(v: f32) -> u8 {
    let x = v.clamp(0.0, 1.0);
    let s = if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

#[inline]
pub fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn norm3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}

#[inline]
pub fn normalize3(a: [f32; 3]) -> [f32; 3] {
    let l = norm3(a);
    if l > 1e-12 {
        scale3(a, 1.0 / l)
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Packs a unit vector as rounded signed 16-bit SNORM (`[-32767, 32767]`), `w = flags`.
/// Avoids anisotropic quantization banding that `i8` exhibits at high Z/XY ratios.
#[inline]
pub fn pack_normal_i16(n: [f32; 3], w: i16) -> [i16; 4] {
    let u = normalize3(n);
    [
        (u[0].clamp(-1.0, 1.0) * 32767.0).round() as i16,
        (u[1].clamp(-1.0, 1.0) * 32767.0).round() as i16,
        (u[2].clamp(-1.0, 1.0) * 32767.0).round() as i16,
        w,
    ]
}

/// Packs a unit vector as rounded signed 8-bit SNORM (`[-127, 127]`).
#[inline]
pub fn pack_normal_i8(n: [f32; 3]) -> [i8; 4] {
    let u = normalize3(n);
    [
        (u[0].clamp(-1.0, 1.0) * 127.0).round() as i8,
        (u[1].clamp(-1.0, 1.0) * 127.0).round() as i8,
        (u[2].clamp(-1.0, 1.0) * 127.0).round() as i8,
        0,
    ]
}

/// Signed dihedral angle (radians, `[-pi, pi]`) of four 3D points `p0..p3`.
/// An ideal right-handed protein alpha-helix has Cα dihedral ≈ +50° (+0.87 rad).
pub fn dihedral_rad(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3]) -> f32 {
    let b0 = sub3(p0, p1);
    let b1 = normalize3(sub3(p2, p1));
    let b2 = sub3(p3, p2);
    let v = sub3(b0, scale3(b1, dot3(b0, b1)));
    let w = sub3(b2, scale3(b1, dot3(b2, b1)));
    let x = dot3(v, w);
    let y = dot3(cross3(b1, v), w);
    y.atan2(x)
}

/// Bond angle `∠(a, b, c)` in radians (`[0, pi]`).
pub fn angle_rad(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    let u = normalize3(sub3(a, b));
    let v = normalize3(sub3(c, b));
    dot3(u, v).clamp(-1.0, 1.0).acos()
}

// --- 4x4 row-major rigid-body transforms in f64 (for fitmap & molecule placement) ---

pub type Mat4d = [[f64; 4]; 4];

pub const MAT4_IDENTITY: Mat4d = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

pub fn mat4_mul(a: &Mat4d, b: &Mat4d) -> Mat4d {
    let mut c = [[0.0f64; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            c[i][j] = a[i][0] * b[0][j]
                + a[i][1] * b[1][j]
                + a[i][2] * b[2][j]
                + a[i][3] * b[3][j];
        }
    }
    c
}

#[inline]
pub fn mat4_transform_point(m: &Mat4d, p: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    ]
}

#[inline]
pub fn mat4_transform_vec(m: &Mat4d, v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

pub fn mat4_translation(t: [f64; 3]) -> Mat4d {
    [
        [1.0, 0.0, 0.0, t[0]],
        [0.0, 1.0, 0.0, t[1]],
        [0.0, 0.0, 1.0, t[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// Rodrigues rotation of `angle_rad` around unit `axis` passing through `center`.
pub fn mat4_rotation_about(axis: [f64; 3], angle_rad: f64, center: [f64; 3]) -> Mat4d {
    let l = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    if l < 1e-12 || angle_rad.abs() < 1e-15 {
        return MAT4_IDENTITY;
    }
    let (kx, ky, kz) = (axis[0] / l, axis[1] / l, axis[2] / l);
    let (s, c) = angle_rad.sin_cos();
    let v = 1.0 - c;
    let r = [
        [kx * kx * v + c, kx * ky * v - kz * s, kx * kz * v + ky * s],
        [ky * kx * v + kz * s, ky * ky * v + c, ky * kz * v - kx * s],
        [kz * kx * v - ky * s, kz * ky * v + kx * s, kz * kz * v + c],
    ];
    let rc = [
        r[0][0] * center[0] + r[0][1] * center[1] + r[0][2] * center[2],
        r[1][0] * center[0] + r[1][1] * center[1] + r[1][2] * center[2],
        r[2][0] * center[0] + r[2][1] * center[1] + r[2][2] * center[2],
    ];
    [
        [r[0][0], r[0][1], r[0][2], center[0] - rc[0]],
        [r[1][0], r[1][1], r[1][2], center[1] - rc[1]],
        [r[2][0], r[2][1], r[2][2], center[2] - rc[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// Inverse of a rigid-body 4×4 matrix (`[R | t]` → `[Rᵀ | -Rᵀ t]`).
pub fn mat4_rigid_inverse(m: &Mat4d) -> Mat4d {
    let rt = [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ];
    let t = [m[0][3], m[1][3], m[2][3]];
    [
        [rt[0][0], rt[0][1], rt[0][2], -(rt[0][0] * t[0] + rt[0][1] * t[1] + rt[0][2] * t[2])],
        [rt[1][0], rt[1][1], rt[1][2], -(rt[1][0] * t[0] + rt[1][1] * t[1] + rt[1][2] * t[2])],
        [rt[2][0], rt[2][1], rt[2][2], -(rt[2][0] * t[0] + rt[2][1] * t[1] + rt[2][2] * t[2])],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// Re-orthonormalizes the upper-left 3×3 rotation submatrix via Gram-Schmidt (preserving det +1).
pub fn mat4_reorthonormalize(m: &mut Mat4d) {
    let mut c0 = [m[0][0], m[1][0], m[2][0]];
    let l0 = (c0[0] * c0[0] + c0[1] * c0[1] + c0[2] * c0[2]).sqrt().max(1e-12);
    for v in &mut c0 {
        *v /= l0;
    }
    let mut c1 = [m[0][1], m[1][1], m[2][1]];
    let d01 = c0[0] * c1[0] + c0[1] * c1[1] + c0[2] * c1[2];
    for k in 0..3 {
        c1[k] -= d01 * c0[k];
    }
    let l1 = (c1[0] * c1[0] + c1[1] * c1[1] + c1[2] * c1[2]).sqrt().max(1e-12);
    for v in &mut c1 {
        *v /= l1;
    }
    let c2 = [
        c0[1] * c1[2] - c0[2] * c1[1],
        c0[2] * c1[0] - c0[0] * c1[2],
        c0[0] * c1[1] - c0[1] * c1[0],
    ];
    for k in 0..3 {
        m[k][0] = c0[k];
        m[k][1] = c1[k];
        m[k][2] = c2[k];
    }
    m[3] = [0.0, 0.0, 0.0, 1.0];
}

/// Extracts `(angle_rad, unit_axis)` from the rotation part of a rigid 4×4 matrix.
pub fn mat4_rotation_angle_axis(m: &Mat4d) -> (f64, [f64; 3]) {
    let tr = m[0][0] + m[1][1] + m[2][2];
    let cos_a = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0);
    let ang = cos_a.acos();
    if ang < 1e-9 {
        return (0.0, [0.0, 0.0, 1.0]);
    }
    let ax = [m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1]];
    let l = (ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]).sqrt();
    if l > 1e-9 {
        (ang, [ax[0] / l, ax[1] / l, ax[2] / l])
    } else {
        // Near 180° fallback: pick largest diagonal column
        let mut best = 0;
        if m[1][1] > m[best][best] { best = 1; }
        if m[2][2] > m[best][best] { best = 2; }
        let mut v = [m[0][best], m[1][best], m[2][best]];
        v[best] += 1.0;
        let lv = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
        (ang, [v[0] / lv, v[1] / lv, v[2] / lv])
    }
}

/// Evaluates a 3D natural cubic spline through `pts` at `divisions` intervals per segment.
/// Returns `(positions, tangents, second_derivatives)` of length `(n - 1) * divisions + 1`.
pub fn eval_natural_cubic_spline(
    pts: &[[f32; 3]],
    divisions: usize,
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 3]>) {
    let n = pts.len();
    let div = divisions.max(1);
    if n == 0 {
        return (vec![], vec![], vec![]);
    }
    if n == 1 {
        return (vec![pts[0]], vec![[0.0, 0.0, 1.0]], vec![[0.0; 3]]);
    }
    if n == 2 {
        let mut pos = Vec::with_capacity(div + 1);
        let mut tan = Vec::with_capacity(div + 1);
        let mut acc = Vec::with_capacity(div + 1);
        let d = sub3(pts[1], pts[0]);
        let t = normalize3(d);
        for k in 0..=div {
            let u = k as f32 / div as f32;
            pos.push(add3(pts[0], scale3(d, u)));
            tan.push(t);
            acc.push([0.0; 3]);
        }
        return (pos, tan, acc);
    }

    // Solve tridiagonal system for natural cubic spline 2nd derivatives M[0..n] (M[0] = M[n-1] = 0)
    // For uniform unit knots: M[i-1] + 4 M[i] + M[i+1] = 6 (p[i-1] - 2 p[i] + p[i+1])
    let m_cnt = n - 2;
    let mut m_sec = vec![[0.0f64; 3]; n];
    let mut cp = vec![0.0f64; m_cnt];
    let mut dp = vec![[0.0f64; 3]; m_cnt];
    for i in 0..m_cnt {
        let b = 4.0f64;
        let rhs = [
            6.0 * (pts[i][0] as f64 - 2.0 * pts[i + 1][0] as f64 + pts[i + 2][0] as f64),
            6.0 * (pts[i][1] as f64 - 2.0 * pts[i + 1][1] as f64 + pts[i + 2][1] as f64),
            6.0 * (pts[i][2] as f64 - 2.0 * pts[i + 1][2] as f64 + pts[i + 2][2] as f64),
        ];
        if i == 0 {
            cp[0] = 1.0 / b;
            for k in 0..3 {
                dp[0][k] = rhs[k] / b;
            }
        } else {
            let denom = b - cp[i - 1];
            cp[i] = if i + 1 < m_cnt { 1.0 / denom } else { 0.0 };
            for k in 0..3 {
                dp[i][k] = (rhs[k] - dp[i - 1][k]) / denom;
            }
        }
    }
    for i in (0..m_cnt).rev() {
        for k in 0..3 {
            m_sec[i + 1][k] = if i + 1 == m_cnt {
                dp[i][k]
            } else {
                dp[i][k] - cp[i] * m_sec[i + 2][k]
            };
        }
    }

    let total = (n - 1) * div + 1;
    let mut pos = Vec::with_capacity(total);
    let mut tan = Vec::with_capacity(total);
    let mut acc = Vec::with_capacity(total);
    for seg in 0..(n - 1) {
        let p0 = pts[seg];
        let p1 = pts[seg + 1];
        let m0 = m_sec[seg];
        let m1 = m_sec[seg + 1];
        let last = if seg + 1 == n - 1 { div } else { div - 1 };
        for s in 0..=last {
            let u = s as f64 / div as f64;
            let v = 1.0 - u;
            let mut p = [0.0f32; 3];
            let mut t = [0.0f32; 3];
            let mut a = [0.0f32; 3];
            for k in 0..3 {
                let y0 = p0[k] as f64;
                let y1 = p1[k] as f64;
                p[k] = (v * y0 + u * y1 + ((v * v * v - v) * m0[k] + (u * u * u - u) * m1[k]) / 6.0) as f32;
                t[k] = ((y1 - y0) + (-(3.0 * v * v - 1.0) * m0[k] + (3.0 * u * u - 1.0) * m1[k]) / 6.0) as f32;
                a[k] = (v * m0[k] + u * m1[k]) as f32;
            }
            pos.push(p);
            tan.push(normalize3(t));
            acc.push(a);
        }
    }
    (pos, tan, acc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_linear_roundtrip_exact() {
        for b in 0..=255u8 {
            let lin = srgb_u8_to_linear(b);
            let back = linear_to_srgb_u8(lin);
            assert_eq!(back, b, "byte {b} -> {lin} -> {back}");
        }
    }

    #[test]
    fn right_handed_alpha_helix_dihedral_is_positive() {
        // Ideal right-handed alpha-helix: 3.6 res/turn (100 deg/res), radius 2.3 A, rise 1.5 A/res
        let pts: Vec<[f32; 3]> = (0..4)
            .map(|i| {
                let th = (i as f32) * 100.0f32.to_radians();
                [2.3 * th.cos(), 2.3 * th.sin(), 1.5 * i as f32]
            })
            .collect();
        let d_deg = dihedral_rad(pts[0], pts[1], pts[2], pts[3]).to_degrees();
        assert!((d_deg - 50.0).abs() < 6.0, "expected ~+50 deg, got {d_deg}");
        // Verify det=+1 world map R=(1,-1,-1) preserves chirality sign
        let mapped: Vec<[f32; 3]> = pts.iter().map(|p| [p[0], -p[1], -p[2]]).collect();
        let d_world = dihedral_rad(mapped[0], mapped[1], mapped[2], mapped[3]).to_degrees();
        assert!((d_world - d_deg).abs() < 1e-4, "det=+1 map changed chirality: {d_deg} vs {d_world}");
        // Contrast: old det=-1 map R=(1,-1,+1) inverted chirality!
        let old_mirrored: Vec<[f32; 3]> = pts.iter().map(|p| [p[0], -p[1], p[2]]).collect();
        let d_old = dihedral_rad(old_mirrored[0], old_mirrored[1], old_mirrored[2], old_mirrored[3]).to_degrees();
        assert!((d_old + d_deg).abs() < 1e-4);
    }

    #[test]
    fn rigid_transform_inverse_and_angle_axis() {
        let m = mat4_mul(
            &mat4_translation([3.5, -2.1, 4.2]),
            &mat4_rotation_about([1.0, 2.0, -1.0], 27.5f64.to_radians(), [10.0, 5.0, -3.0]),
        );
        let inv = mat4_rigid_inverse(&m);
        let id = mat4_mul(&m, &inv);
        for i in 0..4 {
            for j in 0..4 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((id[i][j] - want).abs() < 1e-11);
            }
        }
        let (ang, _) = mat4_rotation_angle_axis(&m);
        assert!((ang.to_degrees() - 27.5).abs() < 1e-9);
    }
}
