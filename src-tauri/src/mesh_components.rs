//! Exact O(V + T·α) connected-component analysis & Hide Dust filtering for
//! triangle meshes (raw-density isosurfaces, label surfaces, molecular surfaces).
//!
//! Components are sorted by physical `size` (largest AABB extent in Å) descending
//! so rank `0` is the largest component (ascending rank order). Vertices and
//! triangles are permuted in-place so the default `size` / `size rank` Hide Dust
//! slider in WebGL2 is a single O(1) prefix `drawElements` call with zero re-meshing.

use serde::{Deserialize, Serialize};

use crate::mesh_wire::{ComponentEntry, COMP_FLAG_CAVITY, COMP_FLAG_TOUCHES_BORDER};

/// Maximum distinct component rows kept in `CTAB`; tiny trailing dust below
/// `min_tail_tris` is coalesced into the final tail bucket so noisy 512³ fields
/// never explode `CTAB` memory.
const MAX_CTAB_ENTRIES: usize = 65_535;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum DustMetric {
    Size,
    Area,
    Volume,
    Tris,
    SizeRank,
    AreaRank,
    VolumeRank,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DustFilter {
    pub metric: DustMetric,
    pub limit: f32,
    #[serde(default)]
    pub hidden: Vec<u32>,
}

pub struct ComponentAnalysis {
    /// Per-vertex component rank (0 = largest by physical size).
    pub vert_comp: Vec<u32>,
    /// Component table ordered by rank ascending (rank 0 = largest).
    pub table: Vec<ComponentEntry>,
    /// Permutation mapping `new_v -> old_v` so any auxiliary arrays stay aligned.
    pub vert_perm: Vec<u32>,
    /// Log-binned component size histogram (`[min_size_a, max_size_a, bins[16]]`) for UI slider.
    pub size_range_a: [f32; 2],
}

/// Computes connected components, physical metrics (`apix_a` = Å per full-image pixel),
/// and permutes `pos`, `nrm`, `tri`, and `touches_border` in-place into contiguous
/// largest-first component ranges.
pub fn analyze_and_reorder(
    pos: &mut Vec<[f32; 3]>,
    nrm: &mut Vec<[i16; 4]>,
    tri: &mut Vec<[u32; 3]>,
    touches_border: &mut Vec<bool>,
    apix_a: [f32; 3],
) -> ComponentAnalysis {
    let nv = pos.len();
    let nt = tri.len();
    if nv == 0 || nt == 0 {
        return ComponentAnalysis {
            vert_comp: Vec::new(),
            table: Vec::new(),
            vert_perm: Vec::new(),
            size_range_a: [0.0, 0.0],
        };
    }

    // 1. Disjoint-set union over vertices (path halving, union to smaller root)
    let mut parent: Vec<u32> = (0..nv as u32).collect();
    #[inline]
    fn find(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            let gp = parent[parent[x as usize] as usize];
            parent[x as usize] = gp;
            x = gp;
        }
        x
    }
    #[inline]
    fn union(parent: &mut [u32], a: u32, b: u32) {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra != rb {
            if ra < rb {
                parent[rb as usize] = ra;
            } else {
                parent[ra as usize] = rb;
            }
        }
    }
    for &[a, b, c] in tri.iter() {
        union(&mut parent, a, b);
        union(&mut parent, a, c);
    }

    // Assign dense raw component ids 0..n_raw
    let mut root_to_id = vec![u32::MAX; nv];
    let mut n_raw = 0u32;
    let mut v_raw = vec![0u32; nv];
    for v in 0..nv {
        let r = find(&mut parent, v as u32) as usize;
        let id = if root_to_id[r] == u32::MAX {
            let id = n_raw;
            n_raw += 1;
            root_to_id[r] = id;
            id
        } else {
            root_to_id[r]
        };
        v_raw[v] = id;
    }

    // 2. Accumulate physical bounds, area, signed volume (about mesh centroid for stability), and border flags
    let mut mesh_center = [0.0f64; 3];
    for p in pos.iter() {
        mesh_center[0] += p[0] as f64;
        mesh_center[1] += p[1] as f64;
        mesh_center[2] += p[2] as f64;
    }
    for c in &mut mesh_center {
        *c /= nv as f64;
    }

    let nr = n_raw as usize;
    let mut lo = vec![[f32::INFINITY; 3]; nr];
    let mut hi = vec![[f32::NEG_INFINITY; 3]; nr];
    let mut cent = vec![[0.0f64; 3]; nr];
    let mut v_cnt = vec![0u32; nr];
    let mut t_cnt = vec![0u32; nr];
    let mut area = vec![0.0f64; nr];
    let mut vol = vec![0.0f64; nr];
    let mut border = vec![false; nr];

    for v in 0..nv {
        let c = v_raw[v] as usize;
        let p = pos[v];
        v_cnt[c] += 1;
        for k in 0..3 {
            lo[c][k] = lo[c][k].min(p[k]);
            hi[c][k] = hi[c][k].max(p[k]);
            cent[c][k] += p[k] as f64;
        }
        if v < touches_border.len() && touches_border[v] {
            border[c] = true;
        }
    }

    let ax = apix_a[0].max(1e-6) as f64;
    let ay = apix_a[1].max(1e-6) as f64;
    let az = apix_a[2].max(1e-6) as f64;
    for &[ia, ib, ic] in tri.iter() {
        let c = v_raw[ia as usize] as usize;
        t_cnt[c] += 1;
        let pa = pos[ia as usize];
        let pb = pos[ib as usize];
        let pc = pos[ic as usize];
        let a = [(pa[0] as f64 - mesh_center[0]) * ax, (pa[1] as f64 - mesh_center[1]) * ay, (pa[2] as f64 - mesh_center[2]) * az];
        let b = [(pb[0] as f64 - mesh_center[0]) * ax, (pb[1] as f64 - mesh_center[1]) * ay, (pb[2] as f64 - mesh_center[2]) * az];
        let d = [(pc[0] as f64 - mesh_center[0]) * ax, (pc[1] as f64 - mesh_center[1]) * ay, (pc[2] as f64 - mesh_center[2]) * az];
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
        let cr = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        area[c] += 0.5 * (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
        vol[c] += (a[0] * (b[1] * d[2] - b[2] * d[1])
            - a[1] * (b[0] * d[2] - b[2] * d[0])
            + a[2] * (b[0] * d[1] - b[1] * d[0]))
            / 6.0;
    }

    // 3. Compute physical size and sort raw components by size DESCENDING (tie-break by area, then id)
    let mut size_a = vec![0.0f32; nr];
    for c in 0..nr {
        if v_cnt[c] > 0 {
            let dx = (hi[c][0] - lo[c][0]) * apix_a[0];
            let dy = (hi[c][1] - lo[c][1]) * apix_a[1];
            let dz = (hi[c][2] - lo[c][2]) * apix_a[2];
            size_a[c] = dx.max(dy).max(dz);
        }
    }
    let mut order: Vec<usize> = (0..nr).filter(|&c| t_cnt[c] > 0).collect();
    order.sort_by(|&a, &b| {
        size_a[b]
            .total_cmp(&size_a[a])
            .then_with(|| area[b].total_cmp(&area[a]))
            .then_with(|| a.cmp(&b))
    });

    // Map raw component -> final rank (0 = largest; coalesce tiny tail past MAX_CTAB_ENTRIES - 1)
    let n_comp = order.len().min(MAX_CTAB_ENTRIES);
    let mut raw_to_rank = vec![(n_comp.saturating_sub(1)) as u32; nr];
    for (rank, &raw_id) in order.iter().enumerate() {
        raw_to_rank[raw_id] = rank.min(MAX_CTAB_ENTRIES - 1) as u32;
    }

    // 4. Stable counting-sort permutation of vertices and triangles by rank ascending
    let mut rank_vcnt = vec![0u32; n_comp];
    let mut rank_tcnt = vec![0u32; n_comp];
    for &raw in &v_raw {
        rank_vcnt[raw_to_rank[raw as usize] as usize] += 1;
    }
    for &[ia, _, _] in tri.iter() {
        rank_tcnt[raw_to_rank[v_raw[ia as usize] as usize] as usize] += 1;
    }

    let mut v_off = vec![0u32; n_comp + 1];
    let mut t_off = vec![0u32; n_comp + 1];
    for r in 0..n_comp {
        v_off[r + 1] = v_off[r] + rank_vcnt[r];
        t_off[r + 1] = t_off[r] + rank_tcnt[r];
    }

    let mut v_cur = v_off[..n_comp].to_vec();
    let mut old_to_new = vec![0u32; nv];
    let mut vert_perm = vec![0u32; nv];
    let mut new_pos = vec![[0.0f32; 3]; nv];
    let mut new_nrm = vec![[0i16; 4]; nv];
    let mut new_tb = vec![false; nv];
    let mut vert_comp = vec![0u32; nv];

    for old_v in 0..nv {
        let r = raw_to_rank[v_raw[old_v] as usize];
        let dst = v_cur[r as usize] as usize;
        v_cur[r as usize] += 1;
        old_to_new[old_v] = dst as u32;
        vert_perm[dst] = old_v as u32;
        new_pos[dst] = pos[old_v];
        new_nrm[dst] = nrm[old_v];
        new_tb[dst] = old_v < touches_border.len() && touches_border[old_v];
        vert_comp[dst] = r;
    }

    let mut t_cur = t_off[..n_comp].to_vec();
    let mut new_tri = vec![[0u32; 3]; nt];
    for &[ia, ib, ic] in tri.iter() {
        let r = raw_to_rank[v_raw[ia as usize] as usize] as usize;
        let dst = t_cur[r] as usize;
        t_cur[r] += 1;
        new_tri[dst] = [old_to_new[ia as usize], old_to_new[ib as usize], old_to_new[ic as usize]];
    }

    *pos = new_pos;
    *nrm = new_nrm;
    *tri = new_tri;
    *touches_border = new_tb;

    // 5. Build CTAB entries (merging coalesced tail metrics cleanly if order.len() > MAX_CTAB_ENTRIES)
    let mut table = Vec::with_capacity(n_comp);
    for r in 0..n_comp {
        let mut flags = 0u32;
        let (sz, ar, vl, c3) = if r + 1 < n_comp || order.len() <= MAX_CTAB_ENTRIES {
            let raw = order[r];
            if border[raw] {
                flags |= COMP_FLAG_TOUCHES_BORDER;
            }
            if !border[raw] && vol[raw] < 0.0 {
                flags |= COMP_FLAG_CAVITY;
            }
            let inv = 1.0 / (v_cnt[raw].max(1) as f64);
            (
                size_a[raw],
                area[raw] as f32,
                vol[raw] as f32,
                [(cent[raw][0] * inv) as f32, (cent[raw][1] * inv) as f32, (cent[raw][2] * inv) as f32],
            )
        } else {
            // Tail bucket: aggregate all trailing dust components
            let mut max_s = 0.0f32;
            let mut sum_a = 0.0f64;
            let mut sum_v = 0.0f64;
            let mut sum_c = [0.0f64; 3];
            let mut sum_n = 0u64;
            for &raw in &order[r..] {
                max_s = max_s.max(size_a[raw]);
                sum_a += area[raw];
                sum_v += vol[raw];
                if border[raw] {
                    flags |= COMP_FLAG_TOUCHES_BORDER;
                }
                for k in 0..3 {
                    sum_c[k] += cent[raw][k];
                }
                sum_n += v_cnt[raw] as u64;
            }
            let inv = 1.0 / (sum_n.max(1) as f64);
            (
                max_s,
                sum_a as f32,
                sum_v as f32,
                [(sum_c[0] * inv) as f32, (sum_c[1] * inv) as f32, (sum_c[2] * inv) as f32],
            )
        };
        table.push(ComponentEntry {
            first_tri: t_off[r],
            tris: rank_tcnt[r],
            first_vert: v_off[r],
            verts: rank_vcnt[r],
            size: sz,
            area: ar,
            volume: vl,
            flags,
            centroid: c3,
            zone_major: 0,
            pad: 0,
        });
    }

    let size_range_a = if table.is_empty() {
        [0.0, 0.0]
    } else {
        [table.last().unwrap().size, table.first().unwrap().size]
    };

    ComponentAnalysis {
        vert_comp,
        table,
        vert_perm,
        size_range_a,
    }
}

/// Evaluates the exact Hide Dust visibility predicate (shared between screen & export!).
/// Open/border-truncated components (`COMP_FLAG_TOUCHES_BORDER`) are NEVER hidden by
/// `Volume` or `VolumeRank` metrics so large cut membranes are never mistaken for dust.
pub fn visible_components(table: &[ComponentEntry], filter: &DustFilter) -> Vec<bool> {
    let n = table.len();
    let mut vis = vec![true; n];
    if n == 0 {
        return vis;
    }

    let metric_val = |c: &ComponentEntry| -> f32 {
        match filter.metric {
            DustMetric::Size | DustMetric::SizeRank => c.size,
            DustMetric::Area | DustMetric::AreaRank => c.area,
            DustMetric::Volume | DustMetric::VolumeRank => c.volume.abs(),
            DustMetric::Tris => c.tris as f32,
        }
    };
    let is_volume = matches!(filter.metric, DustMetric::Volume | DustMetric::VolumeRank);
    let is_rank = matches!(
        filter.metric,
        DustMetric::SizeRank | DustMetric::AreaRank | DustMetric::VolumeRank
    );

    if is_rank {
        let keep = (filter.limit.max(0.0) as usize).min(n);
        let mut ord: Vec<usize> = (0..n).collect();
        ord.sort_by(|&a, &b| metric_val(&table[b]).total_cmp(&metric_val(&table[a])).then(a.cmp(&b)));
        vis.fill(false);
        for &idx in ord.iter().take(keep) {
            vis[idx] = true;
        }
        if is_volume {
            for (i, c) in table.iter().enumerate() {
                if (c.flags & COMP_FLAG_TOUCHES_BORDER) != 0 {
                    vis[i] = true;
                }
            }
        }
    } else {
        for (i, c) in table.iter().enumerate() {
            if is_volume && (c.flags & COMP_FLAG_TOUCHES_BORDER) != 0 {
                vis[i] = true;
            } else {
                vis[i] = metric_val(c) >= filter.limit;
            }
        }
    }

    for &h in &filter.hidden {
        if (h as usize) < n {
            vis[h as usize] = false;
        }
    }
    vis
}

/// Expands component visibility into a per-triangle visibility mask for export cross-checking.
pub fn visible_triangles(table: &[ComponentEntry], n_tri: usize, filter: &DustFilter) -> Vec<bool> {
    let cv = visible_components(table, filter);
    let mut tv = vec![false; n_tri];
    for (c, &show) in table.iter().zip(&cv) {
        if show {
            let a = c.first_tri as usize;
            let b = (a + c.tris as usize).min(n_tri);
            tv[a..b].fill(true);
        }
    }
    tv
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::density_grid::DensityGrid;
    use crate::isosurface::{extract, IsoOpts};
    use std::sync::atomic::AtomicBool;

    #[test]
    fn disjoint_spheres_ranked_largest_first_and_border_protected() {
        let n = [48, 48, 48];
        let mut data = vec![10.0f32; 48 * 48 * 48];
        // Sphere A: radius 9 at (16, 24, 24)
        // Sphere B: radius 4 at (36, 24, 24)
        for z in 0..48 {
            for y in 0..48 {
                for x in 0..48 {
                    let da = ((x as f32 - 16.0).powi(2) + (y as f32 - 24.0).powi(2) + (z as f32 - 24.0).powi(2)).sqrt() - 9.0;
                    let db = ((x as f32 - 36.0).powi(2) + (y as f32 - 24.0).powi(2) + (z as f32 - 24.0).powi(2)).sqrt() - 4.0;
                    data[(z * 48 + y) * 48 + x] = da.min(db);
                }
            }
        }
        let g = DensityGrid::from_raw_f32(n, [2.0, 2.0, 2.0], [0.0; 3], data, 0.0).unwrap();
        let mut m = extract(&g, &IsoOpts { level: 0.0, sign: -1.0, stride: 1, cap: false, max_tris: 500_000 }, &AtomicBool::new(false)).unwrap();
        let res = analyze_and_reorder(&mut m.pos, &mut m.nrm, &mut m.tri, &mut m.touches_border, [2.0, 2.0, 2.0]);
        assert_eq!(res.table.len(), 2);
        // Rank 0 = larger sphere (~36 Å diameter), Rank 1 = smaller sphere (~16 Å diameter)
        assert!(res.table[0].size > 34.0 && res.table[0].size < 38.0);
        assert!(res.table[1].size > 14.0 && res.table[1].size < 18.0);
        assert_eq!(res.table[0].first_tri, 0);
        assert_eq!(res.table[1].first_tri, res.table[0].tris);

        // Hide dust below 25 Å hides only the smaller sphere
        let vis = visible_components(&res.table, &DustFilter { metric: DustMetric::Size, limit: 25.0, hidden: vec![] });
        assert_eq!(vis, vec![true, false]);
    }
}
