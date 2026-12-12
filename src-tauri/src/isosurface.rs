//! Clean-room parallel bit-packed Flying Edges / Marching Cubes scalar-field
//! isosurface extractor with runtime-generated crack-free 256-case table,
//! continuous edge-interpolated node-gradient normals (`i16×4`), and exact
//! boundary-plane cap faces.
//!
//! Zero external lookup tables are copied: `build_case_table()` constructs all
//! 256 cases algebraically at startup (`OnceLock`) using a symmetric diagonal-
//! separating face disambiguation rule so every shared cell face agrees.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use anyhow::{bail, Result};
use rayon::prelude::*;

use crate::density_grid::DensityGrid;
use crate::geom3::{cross3, norm3, normalize3, pack_normal_i16, sub3};

/// Interactive triangle cap before auto-striding or returning an error.
pub const MAX_ISO_TRIS_DEFAULT: usize = 8 << 20;

/// Normal `w` flag value marking a vertex on a planar clip/ROI cap face.
pub const NRM_FLAG_CAP: i16 = 1;

/// Corner coordinates in `[0, 1]³` for bit index `b = x | (y << 1) | (z << 2)`.
const CORNERS: [[usize; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [1, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [0, 1, 1],
    [1, 1, 1],
];

/// Twelve cube edges `(c0, c1, owner_dx, owner_dy, owner_dz, axis)` where
/// `axis ∈ {0=X, 1=Y, 2=Z}` and `(owner_dx, owner_dy, owner_dz)` is the low corner.
const EDGES: [(usize, usize, usize, usize, usize, usize); 12] = [
    // X edges (0..4)
    (0, 1, 0, 0, 0, 0),
    (2, 3, 0, 1, 0, 0),
    (4, 5, 0, 0, 1, 0),
    (6, 7, 0, 1, 1, 0),
    // Y edges (4..8)
    (0, 2, 0, 0, 0, 1),
    (1, 3, 1, 0, 0, 1),
    (4, 6, 0, 0, 1, 1),
    (5, 7, 1, 0, 1, 1),
    // Z edges (8..12)
    (0, 4, 0, 0, 0, 2),
    (1, 5, 1, 0, 0, 2),
    (2, 6, 0, 1, 0, 2),
    (3, 7, 1, 1, 0, 2),
];

/// Six cube faces listed in CCW order when viewed from OUTSIDE the cube:
/// `(corners[4], edges[4])` where `edges[k]` connects `corners[k]` to `corners[(k+1)%4]`.
const FACES: [([usize; 4], [usize; 4]); 6] = [
    ([0, 2, 3, 1], [4, 1, 5, 0]),   // -Z (z=0)
    ([4, 5, 7, 6], [2, 7, 3, 6]),   // +Z (z=1)
    ([0, 1, 5, 4], [0, 9, 2, 8]),   // -Y (y=0)
    ([2, 6, 7, 3], [10, 3, 11, 1]), // +Y (y=1)
    ([0, 4, 6, 2], [8, 6, 10, 4]),  // -X (x=0)
    ([1, 3, 7, 5], [5, 11, 7, 9]),  // +X (x=1)
];

struct CaseTable {
    tri_start: [u16; 257],
    tri_edges: Vec<[u8; 3]>,
}

fn case_table() -> &'static CaseTable {
    static TABLE: OnceLock<CaseTable> = OnceLock::new();
    TABLE.get_or_init(build_case_table)
}

/// Algebraically generates a guaranteed crack-free, outward-CCW 256-case table.
///
/// On each face (viewed CCW from outside), trace oriented boundary segments from an
/// edge where the inside is on the LEFT (corner `k` inside, `k+1` outside) to an edge
/// where the inside is on the RIGHT (corner `m` outside, `m+1` inside).
/// Because we always turn immediately to the next clockwise crossing around an inside
/// corner (separating diagonally opposite inside corners), opposite faces of adjacent
/// cubes ALWAYS pair identical edges — guaranteeing a watertight mesh!
fn build_case_table() -> CaseTable {
    let mut tri_start = [0u16; 257];
    let mut tri_edges = Vec::with_capacity(640);

    let edge_mid = |e: usize| -> [f32; 3] {
        let (a, b, _, _, _, _) = EDGES[e];
        let ca = CORNERS[a];
        let cb = CORNERS[b];
        [
            0.5 * (ca[0] + cb[0]) as f32,
            0.5 * (ca[1] + cb[1]) as f32,
            0.5 * (ca[2] + cb[2]) as f32,
        ]
    };

    for case in 0..256usize {
        tri_start[case] = tri_edges.len() as u16;
        if case == 0 || case == 255 {
            continue;
        }
        // Directed edge transitions around the inside boundary: next_edge[e_in] = e_out
        let mut next_edge = [255u8; 12];
        for &(fc, fe) in &FACES {
            let ins = |k: usize| ((case >> fc[k]) & 1) == 1;
            // Around the face CCW from outside, an edge transitions:
            //   OUT -> IN  (ins[k]==false, ins[k+1]==true): entering inside region across fe[k]
            //   IN  -> OUT (ins[k]==true, ins[k+1]==false): leaving inside region across fe[k]
            // Walking the boundary of the INSIDE region on this face (with inside on the left
            // when looking from outside the cube, which gives OUTWARD normal for the cube's surface
            // loop when traced in reverse? Let's orient directly with geometric normal check below!).
            // Specifically: pair each IN->OUT edge with the immediately preceding OUT->IN edge
            // around the inside corner(s) — separating diagonal inside corners consistently!
            for k in 0..4 {
                if !ins(k) && ins((k + 1) % 4) {
                    // Start at edge fe[k] (corner k+1 is inside). Walk forward along inside corners
                    // until we exit across the first IN->OUT edge.
                    let mut m = (k + 1) % 4;
                    while ins((m + 1) % 4) {
                        m = (m + 1) % 4;
                    }
                    // Edge fe[m] is IN->OUT (ins[m]==true, ins[m+1]==false).
                    // Because corner k+1..m is a single contiguous inside arc on this face,
                    // connecting fe[k] -> fe[m] ALWAYS separates diagonal inside corners!
                    next_edge[fe[k]] = fe[m] as u8;
                }
            }
        }

        // Extract closed directed loops of cube edges and fan-triangulate each loop.
        let mut visited = [false; 12];
        for start in 0..12usize {
            if visited[start] || next_edge[start] == 255 {
                continue;
            }
            let mut loop_e = Vec::with_capacity(8);
            let mut cur = start;
            while !visited[cur] && cur < 12 {
                visited[cur] = true;
                loop_e.push(cur as u8);
                let nxt = next_edge[cur] as usize;
                if nxt == 255 {
                    break;
                }
                cur = nxt;
            }
            if loop_e.len() < 3 {
                continue;
            }
            // Verify loop orientation points OUTWARD (from inside corners toward outside corners).
            // Compute Newell polygon normal of loop midpoints and compare against vector from
            // mean inside corner to mean outside corner of the crossed edges!
            let mut n_poly = [0.0f32; 3];
            let mut out_dir = [0.0f32; 3];
            let m = loop_e.len();
            for i in 0..m {
                let p0 = edge_mid(loop_e[i] as usize);
                let p1 = edge_mid(loop_e[(i + 1) % m] as usize);
                n_poly[0] += (p0[1] - p1[1]) * (p0[2] + p1[2]);
                n_poly[1] += (p0[2] - p1[2]) * (p0[0] + p1[0]);
                n_poly[2] += (p0[0] - p1[0]) * (p0[1] + p1[1]);

                let (ca, cb, _, _, _, _) = EDGES[loop_e[i] as usize];
                let a_in = ((case >> ca) & 1) == 1;
                let (cin, cout) = if a_in { (CORNERS[ca], CORNERS[cb]) } else { (CORNERS[cb], CORNERS[ca]) };
                out_dir[0] += (cout[0] as f32) - (cin[0] as f32);
                out_dir[1] += (cout[1] as f32) - (cin[1] as f32);
                out_dir[2] += (cout[2] as f32) - (cin[2] as f32);
            }
            let dot = n_poly[0] * out_dir[0] + n_poly[1] * out_dir[1] + n_poly[2] * out_dir[2];
            if dot < 0.0 {
                loop_e.reverse();
            }
            // Fan-triangulate the loop (guaranteed planar/convex for 3..6 edges; ear/fan shares only internal chords)
            for i in 1..(loop_e.len() - 1) {
                tri_edges.push([loop_e[0], loop_e[i], loop_e[i + 1]]);
            }
        }
    }
    tri_start[256] = tri_edges.len() as u16;
    CaseTable { tri_start, tri_edges }
}

#[derive(Debug, Clone)]
pub struct IsoOpts {
    /// Absolute density threshold in native grid units.
    pub level: f32,
    /// Polarity: `-1.0` for dark cryo-ET density (`v <= level` is inside), `+1.0` for bright density (`v >= level`).
    pub sign: f32,
    /// `1` = full grid, `2` = prefiltered level-1 preview, `4` = coarse preview.
    pub stride: usize,
    /// Close solid cross-sections on the 6 ROI boundary faces with flat outward face normals.
    pub cap: bool,
    /// Maximum allowed triangle count before refusing or auto-striding.
    pub max_tris: usize,
}

impl Default for IsoOpts {
    fn default() -> Self {
        Self {
            level: 0.0,
            sign: -1.0,
            stride: 1,
            cap: false,
            max_tris: MAX_ISO_TRIS_DEFAULT,
        }
    }
}

pub struct IsoMesh {
    /// Vertex positions in full-image pixel coordinates (centers at `+0.5`).
    pub pos: Vec<[f32; 3]>,
    /// Rounded `i16×4` SNORM pixel-frame covector normals (`w = NRM_FLAG_CAP` on cap faces).
    pub nrm: Vec<[i16; 4]>,
    /// Outward CCW triangle indices.
    pub tri: Vec<[u32; 3]>,
    /// True if vertex lies on the ROI boundary (tracks `touches_border` even when `cap = true`!).
    pub touches_border: Vec<bool>,
    /// Actual stride used (may exceed requested stride if auto-strided under `max_tris`).
    pub applied_stride: usize,
    /// Actual threshold applied (snapped to half-integer if integer unsmoothed).
    pub applied_level: f32,
}

/// Extracts a scalar-field isosurface from `grid` using 3-pass lock-free parallel Flying Edges.
pub fn extract(grid: &DensityGrid, opts: &IsoOpts, cancel: &AtomicBool) -> Result<IsoMesh> {
    let mut level = opts.level;
    if grid.integer_unsmoothed && opts.stride <= 1 && (level - level.round()).abs() < 1e-4 {
        level = level.floor() + 0.5;
    }
    let sign = if opts.sign >= 0.0 { 1.0f32 } else { -1.0f32 };
    let stride = opts.stride.max(1);

    // Choose source buffer: stride=2 uses prefiltered level-1 pyramid when available!
    let (src, sn, grid_scale, grid_off): (&[f32], [usize; 3], [f32; 3], [f32; 3]) =
        if stride == 2 && !grid.level1.is_empty() {
            (
                &grid.level1,
                grid.level1_n,
                [grid.step[0] * 2.0, grid.step[1] * 2.0, grid.step[2] * 2.0],
                [grid.origin_px[0], grid.origin_px[1], grid.origin_px[2]],
            )
        } else if stride == 1 {
            (&grid.data, grid.n, grid.step, grid.origin_px)
        } else {
            // General strided subsample (e.g. stride=4 preview)
            return extract_strided(grid, level, sign, stride, opts.cap, opts.max_tris, cancel);
        };

    extract_from_slice(
        src,
        sn,
        grid_off,
        grid_scale,
        level,
        sign,
        opts.cap,
        opts.max_tris,
        stride,
        cancel,
    )
}

fn extract_strided(
    grid: &DensityGrid,
    level: f32,
    sign: f32,
    stride: usize,
    cap: bool,
    max_tris: usize,
    cancel: &AtomicBool,
) -> Result<IsoMesh> {
    let [nx, ny, nz] = grid.n;
    let sn = [nx.div_ceil(stride), ny.div_ceil(stride), nz.div_ceil(stride)];
    if sn[0] < 2 || sn[1] < 2 || sn[2] < 2 {
        return Ok(IsoMesh {
            pos: vec![],
            nrm: vec![],
            tri: vec![],
            touches_border: vec![],
            applied_stride: stride,
            applied_level: level,
        });
    }
    let mut sub = vec![0.0f32; sn[0] * sn[1] * sn[2]];
    sub.par_chunks_mut(sn[0] * sn[1]).enumerate().for_each(|(oz, slab)| {
        let z0 = oz * stride;
        let z1 = (z0 + stride).min(nz);
        for oy in 0..sn[1] {
            let y0 = oy * stride;
            let y1 = (y0 + stride).min(ny);
            for ox in 0..sn[0] {
                let x0 = ox * stride;
                let x1 = (x0 + stride).min(nx);
                let mut acc = 0.0f32;
                let mut cnt = 0u32;
                for z in z0..z1 {
                    for y in y0..y1 {
                        for x in x0..x1 {
                            let v = grid.data[(z * ny + y) * nx + x];
                            if v.is_finite() {
                                acc += v;
                                cnt += 1;
                            }
                        }
                    }
                }
                slab[oy * sn[0] + ox] = if cnt > 0 { acc / cnt as f32 } else { f32::NAN };
            }
        }
    });
    let step = [
        grid.step[0] * stride as f32,
        grid.step[1] * stride as f32,
        grid.step[2] * stride as f32,
    ];
    extract_from_slice(
        &sub,
        sn,
        grid.origin_px,
        step,
        level,
        sign,
        cap,
        max_tris,
        stride,
        cancel,
    )
}

#[allow(clippy::too_many_arguments)]
fn extract_from_slice(
    data: &[f32],
    n: [usize; 3],
    origin_px: [f32; 3],
    step: [f32; 3],
    level: f32,
    sign: f32,
    cap: bool,
    max_tris: usize,
    applied_stride: usize,
    cancel: &AtomicBool,
) -> Result<IsoMesh> {
    let [nx, ny, nz] = n;
    if nx < 2 || ny < 2 || nz < 2 {
        return Ok(IsoMesh {
            pos: vec![],
            nrm: vec![],
            tri: vec![],
            touches_border: vec![],
            applied_stride,
            applied_level: level,
        });
    }

    let tbl = case_table();
    let words = nx.div_ceil(64);
    let signed_lvl = sign * level;

    // --- Pass A: bitmask of inside samples (1 bit per voxel; NaN -> outside) ---
    let mut mask = vec![0u64; words * ny * nz];
    mask.par_chunks_mut(words * ny)
        .enumerate()
        .try_for_each(|(z, z_mask)| -> Result<()> {
            if cancel.load(Ordering::Relaxed) {
                bail!("cancelled");
            }
            for y in 0..ny {
                let row_d = &data[(z * ny + y) * nx..(z * ny + y + 1) * nx];
                let row_m = &mut z_mask[y * words..(y + 1) * words];
                for x in 0..nx {
                    let v = row_d[x];
                    if v.is_finite() && sign * v >= signed_lvl {
                        row_m[x >> 6] |= 1u64 << (x & 63);
                    }
                }
            }
            Ok(())
        })?;

    let bit_at = |x: usize, y: usize, z: usize| -> bool {
        ((mask[(z * ny + y) * words + (x >> 6)] >> (x & 63)) & 1) == 1
    };

    // --- Pass B: row-parallel edge & triangle counting ---
    // Row `(z, y)` owns:
    //   - X edges `(x, y, z) -> (x+1, y, z)` for `x in 0..nx-1`
    //   - Y edges `(x, y, z) -> (x, y+1, z)` for `x in 0..nx` (when `y < ny-1`)
    //   - Z edges `(x, y, z) -> (x, y, z+1)` for `x in 0..nx` (when `z < nz-1`)
    //   - Cells   `(x, y, z)`                for `x in 0..nx-1` (when `y < ny-1 && z < nz-1`)
    let n_rows = ny * nz;
    let mut row_counts = vec![[0u32; 4]; n_rows]; // [cx, cy, cz, ctri]
    row_counts
        .par_chunks_mut(ny)
        .enumerate()
        .try_for_each(|(z, z_counts)| -> Result<()> {
            if cancel.load(Ordering::Relaxed) {
                bail!("cancelled");
            }
            let has_z1 = z + 1 < nz;
            for y in 0..ny {
                let has_y1 = y + 1 < ny;
                let m00 = &mask[(z * ny + y) * words..(z * ny + y + 1) * words];
                let m01 = if has_y1 {
                    Some(&mask[(z * ny + y + 1) * words..(z * ny + y + 2) * words])
                } else {
                    None
                };
                let m10 = if has_z1 {
                    Some(&mask[((z + 1) * ny + y) * words..((z + 1) * ny + y + 1) * words])
                } else {
                    None
                };
                let m11 = if has_y1 && has_z1 {
                    Some(&mask[((z + 1) * ny + y + 1) * words..((z + 1) * ny + y + 2) * words])
                } else {
                    None
                };

                let mut cx = 0u32;
                let mut cy = 0u32;
                let mut cz = 0u32;
                let mut ctri = 0u32;

                for w in 0..words {
                    let x_start = w * 64;
                    let valid_bits = (nx - x_start).min(64);
                    let valid_mask = if valid_bits == 64 { u64::MAX } else { (1u64 << valid_bits) - 1 };
                    let edge_bits = (nx.saturating_sub(1).saturating_sub(x_start)).min(64);
                    let edge_mask = if edge_bits == 64 {
                        u64::MAX
                    } else if edge_bits == 0 {
                        0
                    } else {
                        (1u64 << edge_bits) - 1
                    };

                    let a00 = m00[w] & valid_mask;
                    let next_bit = if w + 1 < words { (m00[w + 1] & 1) << 63 } else { 0 };
                    let a00_sh = ((a00 >> 1) | next_bit) & edge_mask;
                    let x_cross = (a00 ^ a00_sh) & edge_mask;
                    cx += x_cross.count_ones();

                    if let Some(r01) = m01 {
                        let y_cross = (a00 ^ (r01[w] & valid_mask)) & valid_mask;
                        cy += y_cross.count_ones();
                    }
                    if let Some(r10) = m10 {
                        let z_cross = (a00 ^ (r10[w] & valid_mask)) & valid_mask;
                        cz += z_cross.count_ones();
                    }

                    if let (Some(r01), Some(r10), Some(r11)) = (m01, m10, m11) {
                        let b01 = r01[w] & valid_mask;
                        let b10 = r10[w] & valid_mask;
                        let b11 = r11[w] & valid_mask;
                        let nb01 = if w + 1 < words { (r01[w + 1] & 1) << 63 } else { 0 };
                        let nb10 = if w + 1 < words { (r10[w + 1] & 1) << 63 } else { 0 };
                        let nb11 = if w + 1 < words { (r11[w + 1] & 1) << 63 } else { 0 };

                        // Any cell where not all 8 corners agree has at least one crossing among its 4 rows
                        let any_diff = ((a00 ^ b01)
                            | (a00 ^ b10)
                            | (a00 ^ b11)
                            | (a00 ^ ((a00 >> 1) | next_bit))
                            | (b01 ^ ((b01 >> 1) | nb01))
                            | (b10 ^ ((b10 >> 1) | nb10))
                            | (b11 ^ ((b11 >> 1) | nb11)))
                            & edge_mask;

                        let mut bits = any_diff;
                        while bits != 0 {
                            let b = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let x = x_start + b;
                            let case = ((a00 >> b) & 1)
                                | (if bit_at(x + 1, y, z) { 2 } else { 0 })
                                | (((b01 >> b) & 1) << 2)
                                | (if bit_at(x + 1, y + 1, z) { 8 } else { 0 })
                                | (((b10 >> b) & 1) << 4)
                                | (if bit_at(x + 1, y, z + 1) { 32 } else { 0 })
                                | (((b11 >> b) & 1) << 6)
                                | (if bit_at(x + 1, y + 1, z + 1) { 128 } else { 0 });
                            let c = case as usize;
                            ctri += (tbl.tri_start[c + 1] - tbl.tri_start[c]) as u32;
                        }
                    }
                }
                z_counts[y] = [cx, cy, cz, ctri];
            }
            Ok(())
        })?;

    // Prefix sums over rows -> exact vertex & triangle offsets per row and per slab!
    let mut row_base = vec![[0u32; 4]; n_rows + 1]; // [bx, by, bz, btri]
    let mut v_cursor = 0usize;
    let mut t_cursor = 0usize;
    for r in 0..n_rows {
        let [cx, cy, cz, ctri] = row_counts[r];
        row_base[r] = [
            v_cursor as u32,
            (v_cursor + cx as usize) as u32,
            (v_cursor + cx as usize + cy as usize) as u32,
            t_cursor as u32,
        ];
        v_cursor += (cx + cy + cz) as usize;
        t_cursor += ctri as usize;
    }
    row_base[n_rows] = [v_cursor as u32, v_cursor as u32, v_cursor as u32, t_cursor as u32];

    if t_cursor > max_tris {
        bail!(
            "当前阈值生成了 {} 个三角形，超过上限 {}（请提高阈值或增大 stride）",
            t_cursor,
            max_tris
        );
    }
    if v_cursor == 0 || t_cursor == 0 {
        return Ok(IsoMesh {
            pos: vec![],
            nrm: vec![],
            tri: vec![],
            touches_border: vec![],
            applied_stride,
            applied_level: level,
        });
    }

    // Per-row edge-crossing bit prefix table for O(1) vertex lookup in Pass C.
    // We store for each row `(z, y)` and axis `0..3` a bitset of crossed edges + word prefix sums.
    // To keep memory tiny we compute per-word popcounts on the fly per slab (only 8 words at nx=512!).
    let node_grad = |x: usize, y: usize, z: usize| -> [f32; 3] {
        let at = |ix: usize, iy: usize, iz: usize| -> f32 {
            let v = data[(iz * ny + iy) * nx + ix];
            if v.is_finite() { v } else { level }
        };
        let gx = if x == 0 {
            2.0 * (at(1, y, z) - at(0, y, z))
        } else if x + 1 == nx {
            2.0 * (at(nx - 1, y, z) - at(nx - 2, y, z))
        } else {
            at(x + 1, y, z) - at(x - 1, y, z)
        };
        let gy = if y == 0 {
            2.0 * (at(x, 1, z) - at(x, 0, z))
        } else if y + 1 == ny {
            2.0 * (at(x, ny - 1, z) - at(x, ny - 2, z))
        } else {
            at(x, y + 1, z) - at(x, y - 1, z)
        };
        let gz = if z == 0 {
            2.0 * (at(x, y, 1) - at(x, y, 0))
        } else if z + 1 == nz {
            2.0 * (at(x, y, nz - 1) - at(x, y, nz - 2))
        } else {
            at(x, y, z + 1) - at(x, y, z - 1)
        };
        [gx, gy, gz]
    };

    // --- Pass C1: fill vertices & smooth node-gradient normals in parallel per Z-slab ---
    let mut pos = vec![[0.0f32; 3]; v_cursor];
    let mut nrm = vec![[0i16; 4]; v_cursor];
    let mut touches_border = vec![false; v_cursor];

    let mut slab_pos: Vec<(usize, &mut [[f32; 3]], &mut [[i16; 4]], &mut [bool])> = Vec::with_capacity(nz);
    let (mut rem_p, mut rem_n, mut rem_b) = (pos.as_mut_slice(), nrm.as_mut_slice(), touches_border.as_mut_slice());
    for z in 0..nz {
        let v0 = row_base[z * ny][0] as usize;
        let v1 = row_base[(z + 1) * ny][0] as usize;
        let len = v1 - v0;
        let (sp, rp) = rem_p.split_at_mut(len);
        let (sn, rn) = rem_n.split_at_mut(len);
        let (sb, rb) = rem_b.split_at_mut(len);
        slab_pos.push((z, sp, sn, sb));
        rem_p = rp;
        rem_n = rn;
        rem_b = rb;
    }

    slab_pos.into_par_iter().try_for_each(|(z, sp, sn, sb)| -> Result<()> {
        if cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }
        let slab_v0 = row_base[z * ny][0] as usize;
        let inv_step = [1.0 / step[0], 1.0 / step[1], 1.0 / step[2]];

        let emit = |out_idx: usize,
                    a: [usize; 3],
                    b: [usize; 3],
                    sp: &mut [[f32; 3]],
                    sn: &mut [[i16; 4]],
                    sb: &mut [bool]| {
            let va = data[(a[2] * ny + a[1]) * nx + a[0]];
            let vb = data[(b[2] * ny + b[1]) * nx + b[0]];
            let denom = vb - va;
            let t = if denom.is_finite() && denom.abs() > 1e-12 {
                ((level - va) / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let gx = a[0] as f32 + t * (b[0] as f32 - a[0] as f32);
            let gy = a[1] as f32 + t * (b[1] as f32 - a[1] as f32);
            let gz = a[2] as f32 + t * (b[2] as f32 - a[2] as f32);
            sp[out_idx] = [
                origin_px[0] + (gx + 0.5) * step[0],
                origin_px[1] + (gy + 0.5) * step[1],
                origin_px[2] + (gz + 0.5) * step[2],
            ];
            let ga = node_grad(a[0], a[1], a[2]);
            let gb = node_grad(b[0], b[1], b[2]);
            // Outward normal points from inside (sign*v >= sign*level) to outside: -sign * grad / step
            let g_px = [
                -sign * ((1.0 - t) * ga[0] + t * gb[0]) * inv_step[0],
                -sign * ((1.0 - t) * ga[1] + t * gb[1]) * inv_step[1],
                -sign * ((1.0 - t) * ga[2] + t * gb[2]) * inv_step[2],
            ];
            sn[out_idx] = if norm3(g_px) > 1e-12 {
                pack_normal_i16(g_px, 0)
            } else {
                [0, 0, 0, 0] // fixed up from triangle normal below
            };
            let on_b = (a[0] == 0 && b[0] == 0)
                || (a[0] + 1 == nx && b[0] + 1 == nx)
                || (a[1] == 0 && b[1] == 0)
                || (a[1] + 1 == ny && b[1] + 1 == ny)
                || (a[2] == 0 && b[2] == 0)
                || (a[2] + 1 == nz && b[2] + 1 == nz);
            sb[out_idx] = on_b;
        };

        for y in 0..ny {
            let [bx, by, bz, _] = row_base[z * ny + y];
            let mut ix = bx as usize - slab_v0;
            for x in 0..nx - 1 {
                if bit_at(x, y, z) != bit_at(x + 1, y, z) {
                    emit(ix, [x, y, z], [x + 1, y, z], sp, sn, sb);
                    ix += 1;
                }
            }
            if y + 1 < ny {
                let mut iy = by as usize - slab_v0;
                for x in 0..nx {
                    if bit_at(x, y, z) != bit_at(x, y + 1, z) {
                        emit(iy, [x, y, z], [x, y + 1, z], sp, sn, sb);
                        iy += 1;
                    }
                }
            }
            if z + 1 < nz {
                let mut iz = bz as usize - slab_v0;
                for x in 0..nx {
                    if bit_at(x, y, z) != bit_at(x, y, z + 1) {
                        emit(iz, [x, y, z], [x, y, z + 1], sp, sn, sb);
                        iz += 1;
                    }
                }
            }
        }
        Ok(())
    })?;

    // --- Pass C2: fill triangles in parallel per Z-slab ---
    let mut tri = vec![[0u32; 3]; t_cursor];
    let mut slab_tri: Vec<(usize, &mut [[u32; 3]])> = Vec::with_capacity(nz.saturating_sub(1));
    let mut rem_t = tri.as_mut_slice();
    for z in 0..nz - 1 {
        let t0 = row_base[z * ny][3] as usize;
        let t1 = row_base[(z + 1) * ny][3] as usize;
        let (st, rt) = rem_t.split_at_mut(t1 - t0);
        slab_tri.push((z, st));
        rem_t = rt;
    }

    // Helper: rank of crossed edge at x within row (z, y) for axis 0/1/2
    let edge_vid = |x: usize, y: usize, z: usize, axis: usize| -> u32 {
        let row = z * ny + y;
        let base = row_base[row][axis];
        let m0 = &mask[row * words..(row + 1) * words];
        let w_end = x >> 6;
        let b_end = x & 63;
        let mut rank = 0u32;
        match axis {
            0 => {
                for w in 0..=w_end {
                    let next_bit = if w + 1 < words { (m0[w + 1] & 1) << 63 } else { 0 };
                    let cross = m0[w] ^ ((m0[w] >> 1) | next_bit);
                    let m = if w < w_end { u64::MAX } else if b_end == 0 { 0 } else { (1u64 << b_end) - 1 };
                    rank += (cross & m).count_ones();
                }
            }
            1 => {
                let m1 = &mask[(row + 1) * words..(row + 2) * words];
                for w in 0..=w_end {
                    let cross = m0[w] ^ m1[w];
                    let m = if w < w_end { u64::MAX } else if b_end == 0 { 0 } else { (1u64 << b_end) - 1 };
                    rank += (cross & m).count_ones();
                }
            }
            _ => {
                let m1 = &mask[(row + ny) * words..(row + ny + 1) * words];
                for w in 0..=w_end {
                    let cross = m0[w] ^ m1[w];
                    let m = if w < w_end { u64::MAX } else if b_end == 0 { 0 } else { (1u64 << b_end) - 1 };
                    rank += (cross & m).count_ones();
                }
            }
        }
        base + rank
    };

    slab_tri.into_par_iter().try_for_each(|(z, st)| -> Result<()> {
        if cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }
        let slab_t0 = row_base[z * ny][3] as usize;
        for y in 0..ny - 1 {
            let mut ti = row_base[z * ny + y][3] as usize - slab_t0;
            let m00 = &mask[(z * ny + y) * words..(z * ny + y + 1) * words];
            let m01 = &mask[(z * ny + y + 1) * words..(z * ny + y + 2) * words];
            let m10 = &mask[((z + 1) * ny + y) * words..((z + 1) * ny + y + 1) * words];
            let m11 = &mask[((z + 1) * ny + y + 1) * words..((z + 1) * ny + y + 2) * words];
            for w in 0..words {
                let x_start = w * 64;
                let edge_bits = (nx.saturating_sub(1).saturating_sub(x_start)).min(64);
                if edge_bits == 0 {
                    break;
                }
                let edge_mask = if edge_bits == 64 { u64::MAX } else { (1u64 << edge_bits) - 1 };
                let a00 = m00[w];
                let b01 = m01[w];
                let b10 = m10[w];
                let b11 = m11[w];
                let n00 = if w + 1 < words { (m00[w + 1] & 1) << 63 } else { 0 };
                let n01 = if w + 1 < words { (m01[w + 1] & 1) << 63 } else { 0 };
                let n10 = if w + 1 < words { (m10[w + 1] & 1) << 63 } else { 0 };
                let n11 = if w + 1 < words { (m11[w + 1] & 1) << 63 } else { 0 };
                let mut bits = ((a00 ^ b01)
                    | (a00 ^ b10)
                    | (a00 ^ b11)
                    | (a00 ^ ((a00 >> 1) | n00))
                    | (b01 ^ ((b01 >> 1) | n01))
                    | (b10 ^ ((b10 >> 1) | n10))
                    | (b11 ^ ((b11 >> 1) | n11)))
                    & edge_mask;
                while bits != 0 {
                    let b = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let x = x_start + b;
                    let case = ((a00 >> b) & 1)
                        | (if bit_at(x + 1, y, z) { 2 } else { 0 })
                        | (((b01 >> b) & 1) << 2)
                        | (if bit_at(x + 1, y + 1, z) { 8 } else { 0 })
                        | (((b10 >> b) & 1) << 4)
                        | (if bit_at(x + 1, y, z + 1) { 32 } else { 0 })
                        | (((b11 >> b) & 1) << 6)
                        | (if bit_at(x + 1, y + 1, z + 1) { 128 } else { 0 });
                    let c = case as usize;
                    let s0 = tbl.tri_start[c] as usize;
                    let s1 = tbl.tri_start[c + 1] as usize;
                    for &[e0, e1, e2] in &tbl.tri_edges[s0..s1] {
                        let vid = |e: u8| {
                            let (_, _, dx, dy, dz, ax) = EDGES[e as usize];
                            edge_vid(x + dx, y + dy, z + dz, ax)
                        };
                        st[ti] = [vid(e0), vid(e1), vid(e2)];
                        ti += 1;
                    }
                }
            }
        }
        Ok(())
    })?;

    // Fix up any degenerate zero normals using incident triangle face normals.
    let mut need_fix = false;
    for n4 in &nrm {
        if n4[0] == 0 && n4[1] == 0 && n4[2] == 0 {
            need_fix = true;
            break;
        }
    }
    if need_fix {
        let mut acc = vec![[0.0f32; 3]; pos.len()];
        for &[a, b, c] in &tri {
            let fnrm = cross3(sub3(pos[b as usize], pos[a as usize]), sub3(pos[c as usize], pos[a as usize]));
            for &i in &[a, b, c] {
                let u = i as usize;
                if nrm[u][0] == 0 && nrm[u][1] == 0 && nrm[u][2] == 0 {
                    acc[u][0] += fnrm[0];
                    acc[u][1] += fnrm[1];
                    acc[u][2] += fnrm[2];
                }
            }
        }
        for (i, n4) in nrm.iter_mut().enumerate() {
            if n4[0] == 0 && n4[1] == 0 && n4[2] == 0 {
                *n4 = pack_normal_i16(normalize3(acc[i]), 0);
            }
        }
    }

    // --- Optional exact planar boundary caps (6 ROI faces) ---
    // Construct inside polygons on each boundary face using exact shared edge crossings,
    // duplicated vertices with outward planar normals and `w = NRM_FLAG_CAP`, keeping
    // `touches_border = true` so component metrics know the mesh was truncated by the ROI!
    if cap {
        append_boundary_caps(
            data,
            n,
            origin_px,
            step,
            level,
            sign,
            &bit_at,
            &mut pos,
            &mut nrm,
            &mut tri,
            &mut touches_border,
        );
    }

    Ok(IsoMesh {
        pos,
        nrm,
        tri,
        touches_border,
        applied_stride,
        applied_level: level,
    })
}

/// Emits exact planar cap triangles on all 6 boundary faces of the `n` grid using
/// consistent Marching Squares (separating diagonally opposite inside corners to match
/// the 3D cell face disambiguation!) with duplicated flat-normal vertices (`w = NRM_FLAG_CAP`).
#[allow(clippy::too_many_arguments)]
fn append_boundary_caps<F: Fn(usize, usize, usize) -> bool>(
    data: &[f32],
    n: [usize; 3],
    origin_px: [f32; 3],
    step: [f32; 3],
    level: f32,
    sign: f32,
    bit_at: &F,
    pos: &mut Vec<[f32; 3]>,
    nrm: &mut Vec<[i16; 4]>,
    tri: &mut Vec<[u32; 3]>,
    touches_border: &mut Vec<bool>,
) {
    let [nx, ny, nz] = n;
    let val_at = |x: usize, y: usize, z: usize| data[(z * ny + y) * nx + x];
    let to_px = |gx: f32, gy: f32, gz: f32| -> [f32; 3] {
        [
            origin_px[0] + (gx + 0.5) * step[0],
            origin_px[1] + (gy + 0.5) * step[1],
            origin_px[2] + (gz + 0.5) * step[2],
        ]
    };

    // Each boundary face is parameterized by (u_axis, v_axis, fixed_axis, fixed_val, outward_normal)
    // such that `u × v == outward_normal` (so CCW in `(u, v)` is outward CCW in 3D!).
    let faces: [(usize, usize, usize, usize, [f32; 3]); 6] = [
        (1, 0, 2, 0, [0.0, 0.0, -1.0]),      // z = 0 (-Z): Y × X = -Z
        (0, 1, 2, nz - 1, [0.0, 0.0, 1.0]),  // z = nz-1 (+Z): X × Y = +Z
        (0, 2, 1, 0, [0.0, -1.0, 0.0]),      // y = 0 (-Y): X × Z = -Y
        (2, 0, 1, ny - 1, [0.0, 1.0, 0.0]),  // y = ny-1 (+Y): Z × X = +Y
        (2, 1, 0, 0, [-1.0, 0.0, 0.0]),      // x = 0 (-X): Z × Y = -X
        (1, 2, 0, nx - 1, [1.0, 0.0, 0.0]),  // x = nx-1 (+X): Y × Z = +X
    ];

    for (ua, va, fa, fval, out_n) in faces {
        let nu = n[ua];
        let nv = n[va];
        // Normal as pixel-space covector: out_n / step (though axis-aligned unit stays unit!)
        let cap_n = pack_normal_i16(out_n, NRM_FLAG_CAP);

        let coord3 = |u: usize, v: usize| -> [usize; 3] {
            let mut c = [0usize; 3];
            c[ua] = u;
            c[va] = v;
            c[fa] = fval;
            c
        };
        let coord3f = |u: f32, v: f32| -> [f32; 3] {
            let mut c = [0.0f32; 3];
            c[ua] = u;
            c[va] = v;
            c[fa] = fval as f32;
            to_px(c[0], c[1], c[2])
        };

        // Allocate shared cap vertices on this face: corners (nu*nv), u-edges ((nu-1)*nv), v-edges (nu*(nv-1))
        let mut c_vid = vec![u32::MAX; nu * nv];
        let mut ue_vid = vec![u32::MAX; (nu - 1) * nv];
        let mut ve_vid = vec![u32::MAX; nu * (nv - 1)];

        let mut get_corner = |u: usize, v: usize, pos: &mut Vec<[f32; 3]>, nrm: &mut Vec<[i16; 4]>, tb: &mut Vec<bool>| -> u32 {
            let idx = v * nu + u;
            if c_vid[idx] == u32::MAX {
                c_vid[idx] = pos.len() as u32;
                pos.push(coord3f(u as f32, v as f32));
                nrm.push(cap_n);
                tb.push(true);
            }
            c_vid[idx]
        };
        let mut get_ue = |u: usize, v: usize, pos: &mut Vec<[f32; 3]>, nrm: &mut Vec<[i16; 4]>, tb: &mut Vec<bool>| -> u32 {
            let idx = v * (nu - 1) + u;
            if ue_vid[idx] == u32::MAX {
                let a = coord3(u, v);
                let b = coord3(u + 1, v);
                let va0 = val_at(a[0], a[1], a[2]);
                let vb0 = val_at(b[0], b[1], b[2]);
                let t = if (vb0 - va0).abs() > 1e-12 {
                    ((level - va0) / (vb0 - va0)).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                ue_vid[idx] = pos.len() as u32;
                pos.push(coord3f(u as f32 + t, v as f32));
                nrm.push(cap_n);
                tb.push(true);
            }
            ue_vid[idx]
        };
        let mut get_ve = |u: usize, v: usize, pos: &mut Vec<[f32; 3]>, nrm: &mut Vec<[i16; 4]>, tb: &mut Vec<bool>| -> u32 {
            let idx = v * nu + u;
            if ve_vid[idx] == u32::MAX {
                let a = coord3(u, v);
                let b = coord3(u, v + 1);
                let va0 = val_at(a[0], a[1], a[2]);
                let vb0 = val_at(b[0], b[1], b[2]);
                let t = if (vb0 - va0).abs() > 1e-12 {
                    ((level - va0) / (vb0 - va0)).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                ve_vid[idx] = pos.len() as u32;
                pos.push(coord3f(u as f32, v as f32 + t));
                nrm.push(cap_n);
                tb.push(true);
            }
            ve_vid[idx]
        };

        let _ = sign;
        for v in 0..nv - 1 {
            for u in 0..nu - 1 {
                let c0 = coord3(u, v);
                let c1 = coord3(u + 1, v);
                let c2 = coord3(u + 1, v + 1);
                let c3 = coord3(u, v + 1);
                let b0 = bit_at(c0[0], c0[1], c0[2]);
                let b1 = bit_at(c1[0], c1[1], c1[2]);
                let b2 = bit_at(c2[0], c2[1], c2[2]);
                let b3 = bit_at(c3[0], c3[1], c3[2]);
                let m = (b0 as u8) | ((b1 as u8) << 1) | ((b2 as u8) << 2) | ((b3 as u8) << 3);
                if m == 0 {
                    continue;
                }
                if m == 15 {
                    let v0 = get_corner(u, v, pos, nrm, touches_border);
                    let v1 = get_corner(u + 1, v, pos, nrm, touches_border);
                    let v2 = get_corner(u + 1, v + 1, pos, nrm, touches_border);
                    let v3 = get_corner(u, v + 1, pos, nrm, touches_border);
                    tri.push([v0, v1, v2]);
                    tri.push([v0, v2, v3]);
                    continue;
                }
                // Build CCW boundary polygon(s) of the inside region on quad [c0, c1, c2, c3]
                // Separating diagonal inside corners (m == 5 or m == 10) into two separate triangles
                // to match the 3D volume's face disambiguation rule!
                if m == 5 {
                    // c0 and c2 inside, separated
                    let p0 = get_corner(u, v, pos, nrm, touches_border);
                    let e0 = get_ue(u, v, pos, nrm, touches_border);
                    let e3 = get_ve(u, v, pos, nrm, touches_border);
                    tri.push([p0, e0, e3]);
                    let p2 = get_corner(u + 1, v + 1, pos, nrm, touches_border);
                    let e1 = get_ve(u + 1, v, pos, nrm, touches_border);
                    let e2 = get_ue(u, v + 1, pos, nrm, touches_border);
                    tri.push([p2, e2, e1]);
                    continue;
                }
                if m == 10 {
                    // c1 and c3 inside, separated
                    let p1 = get_corner(u + 1, v, pos, nrm, touches_border);
                    let e0 = get_ue(u, v, pos, nrm, touches_border);
                    let e1 = get_ve(u + 1, v, pos, nrm, touches_border);
                    tri.push([p1, e1, e0]);
                    let p3 = get_corner(u, v + 1, pos, nrm, touches_border);
                    let e2 = get_ue(u, v + 1, pos, nrm, touches_border);
                    let e3 = get_ve(u, v, pos, nrm, touches_border);
                    tri.push([p3, e3, e2]);
                    continue;
                }
                // Single contiguous inside polygon: walk CCW around the 4 corners & 4 edges
                let mut poly = [0u32; 6];
                let mut len = 0usize;
                let bs = [b0, b1, b2, b3];
                for k in 0..4 {
                    if bs[k] {
                        let (cu, cv) = match k {
                            0 => (u, v),
                            1 => (u + 1, v),
                            2 => (u + 1, v + 1),
                            _ => (u, v + 1),
                        };
                        poly[len] = get_corner(cu, cv, pos, nrm, touches_border);
                        len += 1;
                    }
                    if bs[k] != bs[(k + 1) % 4] {
                        poly[len] = match k {
                            0 => get_ue(u, v, pos, nrm, touches_border),
                            1 => get_ve(u + 1, v, pos, nrm, touches_border),
                            2 => get_ue(u, v + 1, pos, nrm, touches_border),
                            _ => get_ve(u, v, pos, nrm, touches_border),
                        };
                        len += 1;
                    }
                }
                for i in 1..len.saturating_sub(1) {
                    tri.push([poly[0], poly[i], poly[i + 1]]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn case_table_is_watertight_on_random_fields() {
        let cancel = AtomicBool::new(false);
        let mut rng = 0x9E3779B97F4A7C15u64;
        let mut next_f = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 40) as f32) / ((1u32 << 24) as f32) - 0.5
        };
        for trial in 0..200 {
            let n = [8, 8, 8];
            let mut data = vec![-1.0f32; 512];
            for z in 1..7 {
                for y in 1..7 {
                    for x in 1..7 {
                        data[(z * 8 + y) * 8 + x] = next_f();
                    }
                }
            }
            let g = DensityGrid::from_raw_f32(n, [1.0; 3], [0.0; 3], data, 0.0).unwrap();
            let mesh = extract(
                &g,
                &IsoOpts { level: 0.0, sign: 1.0, stride: 1, cap: false, max_tris: 1_000_000 },
                &cancel,
            )
            .unwrap();
            let mut dir_edges: HashMap<(u32, u32), i32> = HashMap::new();
            for &[a, b, c] in &mesh.tri {
                for &(u, v) in &[(a, b), (b, c), (c, a)] {
                    *dir_edges.entry((u.min(v), u.max(v))).or_insert(0) += if u < v { 1 } else { -1 };
                }
            }
            assert!(
                dir_edges.values().all(|&c| c == 0),
                "trial {trial}: non-watertight or flipped edge found!"
            );
        }
    }

    #[test]
    fn analytic_sphere_area_volume_normals_and_polarity() {
        let n = [64, 64, 64];
        let r = 18.0f32;
        let c = 31.5f32;
        let spacing = [2.0f32, 2.0, 2.0];
        let mut data = vec![0.0f32; 64 * 64 * 64];
        for z in 0..64 {
            for y in 0..64 {
                for x in 0..64 {
                    let dist = ((x as f32 - c).powi(2) + (y as f32 - c).powi(2) + (z as f32 - c).powi(2)).sqrt();
                    // Cryo-ET dark polarity: negative inside sphere
                    data[(z * 64 + y) * 64 + x] = dist - r;
                }
            }
        }
        let g = DensityGrid::from_raw_f32(n, spacing, [0.0; 3], data, 0.0).unwrap();
        let cancel = AtomicBool::new(false);
        let mesh = extract(
            &g,
            &IsoOpts { level: 0.0, sign: -1.0, stride: 1, cap: false, max_tris: 1_000_000 },
            &cancel,
        )
        .unwrap();
        assert!(!mesh.tri.is_empty());

        // Signed volume & surface area in Angstroms
        let c_px = [c + 0.5, c + 0.5, c + 0.5];
        let mut vol = 0.0f64;
        let mut area = 0.0f64;
        for &[ia, ib, ic] in &mesh.tri {
            let to_a = |p: [f32; 3]| [
                (p[0] - c_px[0]) as f64 * spacing[0] as f64,
                (p[1] - c_px[1]) as f64 * spacing[1] as f64,
                (p[2] - c_px[2]) as f64 * spacing[2] as f64,
            ];
            let a = to_a(mesh.pos[ia as usize]);
            let b = to_a(mesh.pos[ib as usize]);
            let d = to_a(mesh.pos[ic as usize]);
            vol += (a[0] * (b[1] * d[2] - b[2] * d[1])
                - a[1] * (b[0] * d[2] - b[2] * d[0])
                + a[2] * (b[0] * d[1] - b[1] * d[0]))
                / 6.0;
            let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let v = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
            let cr = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
            area += 0.5 * (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
        }
        let r_a = (r * spacing[0]) as f64;
        let want_vol = 4.0 / 3.0 * std::f64::consts::PI * r_a.powi(3);
        let want_area = 4.0 * std::f64::consts::PI * r_a.powi(2);
        assert!(vol > 0.0, "sphere volume negative ({vol}) — winding inverted!");
        assert!((vol / want_vol - 1.0).abs() < 0.01, "vol {vol} vs {want_vol}");
        assert!((area / want_area - 1.0).abs() < 0.01, "area {area} vs {want_area}");

        // Outward normal accuracy
        for (p, n4) in mesh.pos.iter().zip(&mesh.nrm) {
            let rad = normalize3([p[0] - c_px[0], p[1] - c_px[1], p[2] - c_px[2]]);
            let nv = normalize3([n4[0] as f32, n4[1] as f32, n4[2] as f32]);
            let dot = rad[0] * nv[0] + rad[1] * nv[1] + rad[2] * nv[2];
            assert!(dot > 0.995, "normal error dot={dot}");
        }
    }
}
