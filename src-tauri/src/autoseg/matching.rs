//! Exact deterministic general-graph maximum-weight matching, anti-daisy-chain pruning,
//! and same-constraint ambiguity backoff for 3D filament gap completion (`Pillar 1`).
//!
//! Guarantees:
//! - Connected components with `<= 16` edges: exact branch-and-bound / bitmask DP.
//! - Connected components with `17..=64` edges: exact primal-dual Edmonds Blossom
//!   maximum-weight matching on integer-quantized (`i64`) weights with deterministic
//!   edge-ID tie-breaking (zero greedy heuristics, so `W >= W_{-e}` holds mathematically!).
//! - Connected components with `> 64` edges: fail-closed (`ComponentOverflow`) so pathological
//!   ultra-dense ambiguity clusters never fabricate topology.
//! - Chain-level anti-daisy-chain constraints (`bridged_nm / total_nm <= max_bridge_frac`,
//!   minimum detected segment `>= max(min_between_nm, adj_bridge_nm)` between adjacent bridges,
//!   and acyclicity) are enforced deterministically both during primary solving and inside
//!   every `W_{-e}` ambiguity recomputation.

use std::collections::{HashMap, HashSet};

/// Endpoint identity `(track_id, end_idx)` where `end_idx` is `0 = Start, 1 = End`.
pub type EndpointKey = (u32, u8);

/// Compact weighted candidate bridge edge fed into the matching engine.
#[derive(Clone, Debug)]
pub struct MatchEdge {
    pub id: u32,
    pub u: EndpointKey,
    pub v: EndpointKey,
    pub weight: f64,
    pub z_gap: f32,
    pub gap_nm: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatchDecision {
    Accepted,
    Ambiguous,
    PrunedByChainConstraint,
    NotSelected,
    ComponentOverflow,
}

#[derive(Clone, Copy, Debug)]
pub struct ChainConstraintCfg {
    /// Maximum bridged fraction of any merged chain (`bridged_nm / (detected_nm + bridged_nm)`).
    pub max_bridge_frac: f32,
    /// Minimum detected segment length required between two bridges on the same chain (nm).
    pub min_detected_between_nm: f32,
    /// Minimum absolute weight margin for ambiguity guard.
    pub min_ambiguity_margin: f64,
    /// Relative margin multiplier on `z_gap` (`max(min_ambiguity_margin, rel * z_gap)`).
    pub rel_ambiguity_z: f64,
    /// Maximum edge count in a single connected component before fail-closed overflow.
    pub max_component_edges: usize,
}

impl Default for ChainConstraintCfg {
    fn default() -> Self {
        Self {
            max_bridge_frac: 0.30,
            min_detected_between_nm: 24.0,
            min_ambiguity_margin: 0.75,
            rel_ambiguity_z: 0.20,
            max_component_edges: 64,
        }
    }
}

/// Summary of a merged filament chain (composed of immutable `Detected` tracks + `Accepted` bridges).
#[derive(Clone, Debug)]
pub struct SolvedChain {
    /// Ordered track IDs along the chain.
    pub track_ids: Vec<u32>,
    /// Bridge edge IDs connecting consecutive tracks (`len == track_ids.len() - 1`).
    pub bridge_ids: Vec<u32>,
    pub detected_nm: f32,
    pub bridged_nm: f32,
}

/// Output of `solve_bridge_matching`.
#[derive(Clone, Debug)]
pub struct MatchingOutcome {
    pub decisions: HashMap<u32, MatchDecision>,
    pub chains: Vec<SolvedChain>,
}

/// Quantize positive floating-point weight into deterministic `i64` with edge-ID tie-breaker.
/// Larger original weight wins; on exact ties, smaller `edge.id` wins!
#[inline]
fn quantize_weight(w: f64, id: u32) -> i64 {
    let base = (w.max(1e-6) * 100_000.0).round() as i64;
    // Reserve low 16 bits for deterministic tie-break favoring smaller edge ID
    let tie = (65535u32.saturating_sub(id & 65535)) as i64;
    (base << 16) + tie
}

/// Solves global endpoint degree-1 maximum-weight matching + anti-daisy-chain pruning
/// + same-constraint `W - W_{-e}` ambiguity backoff across all candidate bridge edges.
pub fn solve_bridge_matching(
    edges: &[MatchEdge],
    track_lengths_nm: &HashMap<u32, f32>,
    cfg: &ChainConstraintCfg,
) -> MatchingOutcome {
    let mut decisions: HashMap<u32, MatchDecision> =
        edges.iter().map(|e| (e.id, MatchDecision::NotSelected)).collect();
    if edges.is_empty() {
        return MatchingOutcome {
            decisions,
            chains: Vec::new(),
        };
    }

    // Group edges into connected components by *track* connectivity (stronger than endpoint
    // connectivity because chain-level constraints couple the two ends of the same track!).
    let mut track_to_edges: HashMap<u32, Vec<usize>> = HashMap::new();
    for (idx, e) in edges.iter().enumerate() {
        track_to_edges.entry(e.u.0).or_default().push(idx);
        track_to_edges.entry(e.v.0).or_default().push(idx);
    }

    let mut visited = vec![false; edges.len()];
    let mut all_accepted_ids: HashSet<u32> = HashSet::new();

    // Deterministic component traversal order (ascending edge index / edge id)
    let mut order: Vec<usize> = (0..edges.len()).collect();
    order.sort_by_key(|&i| edges[i].id);

    for start_i in order {
        if visited[start_i] {
            continue;
        }
        let mut comp_idx = Vec::new();
        let mut stack = vec![start_i];
        visited[start_i] = true;
        while let Some(ei) = stack.pop() {
            comp_idx.push(ei);
            for &tid in &[edges[ei].u.0, edges[ei].v.0] {
                if let Some(adj) = track_to_edges.get(&tid) {
                    for &ni in adj {
                        if !visited[ni] {
                            visited[ni] = true;
                            stack.push(ni);
                        }
                    }
                }
            }
        }
        comp_idx.sort_by_key(|&i| edges[i].id);

        if comp_idx.len() > cfg.max_component_edges {
            for &ei in &comp_idx {
                decisions.insert(edges[ei].id, MatchDecision::ComponentOverflow);
            }
            continue;
        }

        let comp_edges: Vec<MatchEdge> = comp_idx.iter().map(|&i| edges[i].clone()).collect();
        let (primary_sel, primary_pruned, primary_w) =
            solve_component_constrained(&comp_edges, track_lengths_nm, cfg);

        for &pid in &primary_pruned {
            decisions.insert(pid, MatchDecision::PrunedByChainConstraint);
        }

        // Endpoint degree in the candidate component (only test ambiguity when an endpoint has alternatives)
        let mut ep_deg: HashMap<EndpointKey, usize> = HashMap::new();
        for e in &comp_edges {
            *ep_deg.entry(e.u).or_insert(0) += 1;
            *ep_deg.entry(e.v).or_insert(0) += 1;
        }

        let mut accepted_in_comp: Vec<u32> = Vec::new();
        for &eid in &primary_sel {
            let edge = comp_edges.iter().find(|e| e.id == eid).unwrap();
            let has_alt = ep_deg.get(&edge.u).copied().unwrap_or(0) > 1
                || ep_deg.get(&edge.v).copied().unwrap_or(0) > 1;
            let mut is_ambiguous = false;
            if has_alt {
                let without_e: Vec<MatchEdge> =
                    comp_edges.iter().filter(|e| e.id != eid).cloned().collect();
                let (_alt_sel, _alt_pruned, alt_w) =
                    solve_component_constrained(&without_e, track_lengths_nm, cfg);
                let margin = cfg
                    .min_ambiguity_margin
                    .max(cfg.rel_ambiguity_z * (edge.z_gap as f64));
                if (primary_w - alt_w) < margin {
                    is_ambiguous = true;
                }
            }
            if is_ambiguous {
                decisions.insert(eid, MatchDecision::Ambiguous);
            } else {
                decisions.insert(eid, MatchDecision::Accepted);
                accepted_in_comp.push(eid);
            }
        }
        for eid in accepted_in_comp {
            all_accepted_ids.insert(eid);
        }
    }

    let accepted_edges: Vec<MatchEdge> = edges
        .iter()
        .filter(|e| all_accepted_ids.contains(&e.id))
        .cloned()
        .collect();
    let chains = build_chains(&accepted_edges, track_lengths_nm);

    MatchingOutcome { decisions, chains }
}

/// Runs exact MW matching + deterministic anti-daisy-chain pruning on one component.
/// Returns `(surviving_edge_ids, pruned_edge_ids, total_weight)`.
fn solve_component_constrained(
    comp_edges: &[MatchEdge],
    track_lengths_nm: &HashMap<u32, f32>,
    cfg: &ChainConstraintCfg,
) -> (Vec<u32>, Vec<u32>, f64) {
    if comp_edges.is_empty() {
        return (Vec::new(), Vec::new(), 0.0);
    }

    // Map distinct endpoints to compact vertex IDs 0..V in deterministic order
    let mut eps: Vec<EndpointKey> = Vec::with_capacity(comp_edges.len() * 2);
    for e in comp_edges {
        eps.push(e.u);
        eps.push(e.v);
    }
    eps.sort_unstable();
    eps.dedup();
    let v_count = eps.len();
    let ep_id: HashMap<EndpointKey, usize> =
        eps.iter().enumerate().map(|(i, &k)| (k, i)).collect();

    let compact_edges: Vec<(usize, usize, i64, usize)> = comp_edges
        .iter()
        .enumerate()
        .map(|(i, e)| (ep_id[&e.u], ep_id[&e.v], quantize_weight(e.weight, e.id), i))
        .collect();

    let matched_local_indices = if comp_edges.len() <= 16 {
        exact_branch_and_bound_mw_matching(v_count, &compact_edges)
    } else {
        edmonds_blossom_mw_matching(v_count, &compact_edges)
    };

    let mut active: Vec<MatchEdge> = matched_local_indices
        .into_iter()
        .map(|i| comp_edges[i].clone())
        .collect();
    active.sort_by_key(|e| e.id);

    // Deterministic chain-constraint pruning loop (cycles, bridge fraction, between-bridge length)
    let mut pruned_ids = Vec::new();
    loop {
        if let Some(drop_id) = find_violating_bridge_to_prune(&active, track_lengths_nm, cfg) {
            pruned_ids.push(drop_id);
            active.retain(|e| e.id != drop_id);
        } else {
            break;
        }
    }

    let total_w: f64 = active.iter().map(|e| e.weight).sum();
    let surviving_ids: Vec<u32> = active.into_iter().map(|e| e.id).collect();
    (surviving_ids, pruned_ids, total_w)
}

/// Checks all chains formed by `active` bridges for cycles, `bridged_nm / total_nm > max_bridge_frac`,
/// or adjacent bridges separated by `< max(min_detected_between_nm, max(b1, b2))`.
/// Returns the ID of the lowest-weight bridge in the first violating chain/cycle, or `None`.
fn find_violating_bridge_to_prune(
    active: &[MatchEdge],
    track_lengths_nm: &HashMap<u32, f32>,
    cfg: &ChainConstraintCfg,
) -> Option<u32> {
    if active.is_empty() {
        return None;
    }
    // Build track-level adjacency: track_id -> Vec<(bridge_idx, other_track_id)>
    let mut adj: HashMap<u32, Vec<(usize, u32)>> = HashMap::new();
    let mut tracks_in_graph: Vec<u32> = Vec::new();
    for (bi, e) in active.iter().enumerate() {
        adj.entry(e.u.0).or_default().push((bi, e.v.0));
        adj.entry(e.v.0).or_default().push((bi, e.u.0));
        tracks_in_graph.push(e.u.0);
        tracks_in_graph.push(e.v.0);
    }
    tracks_in_graph.sort_unstable();
    tracks_in_graph.dedup();

    // Since each track has only 2 endpoints and each endpoint has degree <= 1 in matching,
    // every track in `adj` has degree 1 or 2! Hence every connected component is either
    // a simple path or a simple cycle.
    let mut visited_t: HashSet<u32> = HashSet::new();

    // 1. Check all simple paths (start from degree-1 tracks)
    for &t0 in &tracks_in_graph {
        if visited_t.contains(&t0) || adj[&t0].len() != 1 {
            continue;
        }
        let mut path_tracks = vec![t0];
        let mut path_bridges: Vec<usize> = Vec::new();
        visited_t.insert(t0);
        let mut cur = t0;
        let mut prev_bi: Option<usize> = None;
        loop {
            let next = adj[&cur]
                .iter()
                .find(|&&(bi, _)| Some(bi) != prev_bi)
                .copied();
            let Some((bi, nt)) = next else {
                break;
            };
            path_bridges.push(bi);
            path_tracks.push(nt);
            visited_t.insert(nt);
            prev_bi = Some(bi);
            cur = nt;
        }

        // Check chain invariants on this path
        let mut violated = false;
        let det_sum: f32 = path_tracks
            .iter()
            .map(|tid| track_lengths_nm.get(tid).copied().unwrap_or(0.0))
            .sum();
        let br_sum: f32 = path_bridges.iter().map(|&bi| active[bi].gap_nm).sum();
        let tot = (det_sum + br_sum).max(1e-6);
        if br_sum / tot > cfg.max_bridge_frac {
            violated = true;
        }
        // Check intermediate detected segment between consecutive bridges
        if !violated && path_bridges.len() >= 2 {
            for k in 0..(path_bridges.len() - 1) {
                let mid_tid = path_tracks[k + 1];
                let mid_len = track_lengths_nm.get(&mid_tid).copied().unwrap_or(0.0);
                let req = cfg
                    .min_detected_between_nm
                    .max(active[path_bridges[k]].gap_nm)
                    .max(active[path_bridges[k + 1]].gap_nm);
                if mid_len < req {
                    violated = true;
                    break;
                }
            }
        }
        if violated {
            // Drop lowest-weight bridge (tie-break: largest edge ID)
            let drop_bi = path_bridges
                .into_iter()
                .min_by(|&a, &b| {
                    active[a]
                        .weight
                        .total_cmp(&active[b].weight)
                        .then_with(|| active[b].id.cmp(&active[a].id))
                })
                .unwrap();
            return Some(active[drop_bi].id);
        }
    }

    // 2. Any unvisited track belongs to a closed cycle -> break cycle by dropping lowest-weight bridge!
    for &t0 in &tracks_in_graph {
        if visited_t.contains(&t0) {
            continue;
        }
        let mut cyc_bridges = Vec::new();
        let mut cur = t0;
        let mut prev_bi: Option<usize> = None;
        loop {
            visited_t.insert(cur);
            let next = adj[&cur]
                .iter()
                .find(|&&(bi, _)| Some(bi) != prev_bi)
                .copied();
            let Some((bi, nt)) = next else {
                break;
            };
            cyc_bridges.push(bi);
            prev_bi = Some(bi);
            cur = nt;
            if cur == t0 {
                break;
            }
        }
        if !cyc_bridges.is_empty() {
            let drop_bi = cyc_bridges
                .into_iter()
                .min_by(|&a, &b| {
                    active[a]
                        .weight
                        .total_cmp(&active[b].weight)
                        .then_with(|| active[b].id.cmp(&active[a].id))
                })
                .unwrap();
            return Some(active[drop_bi].id);
        }
    }

    None
}

fn build_chains(accepted: &[MatchEdge], track_lengths_nm: &HashMap<u32, f32>) -> Vec<SolvedChain> {
    let mut adj: HashMap<u32, Vec<(usize, u32)>> = HashMap::new();
    let mut tracks_in_graph: Vec<u32> = Vec::new();
    for (bi, e) in accepted.iter().enumerate() {
        adj.entry(e.u.0).or_default().push((bi, e.v.0));
        adj.entry(e.v.0).or_default().push((bi, e.u.0));
        tracks_in_graph.push(e.u.0);
        tracks_in_graph.push(e.v.0);
    }
    tracks_in_graph.sort_unstable();
    tracks_in_graph.dedup();

    let mut visited: HashSet<u32> = HashSet::new();
    let mut chains = Vec::new();
    for &t0 in &tracks_in_graph {
        if visited.contains(&t0) || adj[&t0].len() != 1 {
            continue;
        }
        let mut tids = vec![t0];
        let mut bids = Vec::new();
        visited.insert(t0);
        let mut cur = t0;
        let mut prev_bi: Option<usize> = None;
        loop {
            let next = adj[&cur]
                .iter()
                .find(|&&(bi, _)| Some(bi) != prev_bi)
                .copied();
            let Some((bi, nt)) = next else {
                break;
            };
            bids.push(accepted[bi].id);
            tids.push(nt);
            visited.insert(nt);
            prev_bi = Some(bi);
            cur = nt;
        }
        let detected_nm: f32 = tids
            .iter()
            .map(|id| track_lengths_nm.get(id).copied().unwrap_or(0.0))
            .sum();
        let bridged_nm: f32 = bids
            .iter()
            .filter_map(|bid| accepted.iter().find(|e| e.id == *bid).map(|e| e.gap_nm))
            .sum();
        chains.push(SolvedChain {
            track_ids: tids,
            bridge_ids: bids,
            detected_nm,
            bridged_nm,
        });
    }
    chains
}

/// Exact branch-and-bound general-graph maximum-weight matching for small components (`<= 16` edges).
fn exact_branch_and_bound_mw_matching(
    v_count: usize,
    edges: &[(usize, usize, i64, usize)],
) -> Vec<usize> {
    let mut sorted = edges.to_vec();
    sorted.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.3.cmp(&b.3)));
    let m = sorted.len();
    let mut suffix_sum = vec![0i64; m + 1];
    for i in (0..m).rev() {
        suffix_sum[i] = suffix_sum[i + 1].saturating_add(sorted[i].2.max(0));
    }

    let mut best_w = 0i64;
    let mut best_pick: Vec<usize> = Vec::new();
    let mut cur_pick: Vec<usize> = Vec::with_capacity(v_count / 2 + 1);
    let mut used = vec![false; v_count];

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        idx: usize,
        cur_w: i64,
        sorted: &[(usize, usize, i64, usize)],
        suffix_sum: &[i64],
        used: &mut [bool],
        cur_pick: &mut Vec<usize>,
        best_w: &mut i64,
        best_pick: &mut Vec<usize>,
    ) {
        if cur_w > *best_w {
            *best_w = cur_w;
            *best_pick = cur_pick.clone();
        }
        if idx >= sorted.len() || cur_w + suffix_sum[idx] <= *best_w {
            return;
        }
        let (u, v, w, orig_i) = sorted[idx];
        if w > 0 && !used[u] && !used[v] {
            used[u] = true;
            used[v] = true;
            cur_pick.push(orig_i);
            dfs(
                idx + 1,
                cur_w + w,
                sorted,
                suffix_sum,
                used,
                cur_pick,
                best_w,
                best_pick,
            );
            cur_pick.pop();
            used[u] = false;
            used[v] = false;
        }
        dfs(
            idx + 1,
            cur_w,
            sorted,
            suffix_sum,
            used,
            cur_pick,
            best_w,
            best_pick,
        );
    }

    dfs(
        0,
        0,
        &sorted,
        &suffix_sum,
        &mut used,
        &mut cur_pick,
        &mut best_w,
        &mut best_pick,
    );
    best_pick
}

/// Exact Primal-Dual Edmonds Blossom Maximum-Weight Matching on general graphs (`O(V^3)`).
/// Standard Galil / van Rantwijk / Joris implementation with integer `i64` dual variables
/// (scaled by 2 internally to avoid half-integers), deterministic for arbitrary odd cycles
/// and nested blossoms.
fn edmonds_blossom_mw_matching(
    n: usize,
    edges: &[(usize, usize, i64, usize)],
) -> Vec<usize> {
    if n < 2 || edges.is_empty() {
        return Vec::new();
    }
    // Deduplicate parallel edges (keep max weight per unordered pair)
    let mut pair_best: HashMap<(usize, usize), (i64, usize)> = HashMap::new();
    for &(u, v, w, orig_i) in edges {
        if u == v || w <= 0 {
            continue;
        }
        let key = if u < v { (u, v) } else { (v, u) };
        let entry = pair_best.entry(key).or_insert((w, orig_i));
        if w > entry.0 {
            *entry = (w, orig_i);
        }
    }
    if pair_best.is_empty() {
        return Vec::new();
    }

    // 1-indexed vertices 1..=n, blossoms n+1..=2n
    let mut g = vec![vec![(0usize, 0usize, 0i64); n + 1]; n + 1];
    let mut max_w = 0i64;
    let mut orig_map = vec![vec![usize::MAX; n + 1]; n + 1];
    for (&(u0, v0), &(w, orig_i)) in &pair_best {
        let u = u0 + 1;
        let v = v0 + 1;
        g[u][v] = (u, v, w);
        g[v][u] = (v, u, w);
        orig_map[u][v] = orig_i;
        orig_map[v][u] = orig_i;
        if w > max_w {
            max_w = w;
        }
    }

    let n_max = 2 * n + 2;
    let n_x = n;
    let mut lab = vec![0i64; n_max];
    for u in 1..=n {
        lab[u] = max_w;
    }
    let match_v = vec![0usize; n_max];
    let slack = vec![0usize; n_max];
    let mut st = vec![0usize; n_max];
    let pa = vec![0usize; n_max];
    let mut flower_from = vec![vec![0usize; n + 1]; n_max];
    let s_lbl = vec![0i32; n_max];
    let vis = vec![0usize; n_max];
    let mut flower: Vec<Vec<usize>> = vec![Vec::new(); n_max];
    let queue: std::collections::VecDeque<usize> = std::collections::VecDeque::new();
    let vis_timer = 0usize;

    for u in 1..=n {
        st[u] = u;
        flower[u].clear();
        for v in 1..=n {
            flower_from[u][v] = if u == v { u } else { 0 };
        }
    }

    // Helper closures via struct so recursive blossom expansion stays crisp and borrow-safe
    struct BlossomState {
        n: usize,
        n_x: usize,
        g: Vec<Vec<(usize, usize, i64)>>,
        lab: Vec<i64>,
        match_v: Vec<usize>,
        slack: Vec<usize>,
        st: Vec<usize>,
        pa: Vec<usize>,
        flower_from: Vec<Vec<usize>>,
        s_lbl: Vec<i32>,
        vis: Vec<usize>,
        flower: Vec<Vec<usize>>,
        queue: std::collections::VecDeque<usize>,
        vis_timer: usize,
    }

    impl BlossomState {
        #[inline]
        fn e_delta(&self, e: (usize, usize, i64)) -> i64 {
            self.lab[e.0] + self.lab[e.1] - self.g[e.0][e.1].2 * 2
        }

        fn update_slack(&mut self, u: usize, x: usize) {
            if self.slack[x] == 0
                || self.e_delta(self.g[u][x]) < self.e_delta(self.g[self.slack[x]][x])
            {
                self.slack[x] = u;
            }
        }

        fn set_slack(&mut self, x: usize) {
            self.slack[x] = 0;
            for u in 1..=self.n {
                if self.g[u][x].2 > 0 && self.st[u] != x && self.s_lbl[self.st[u]] == 0 {
                    self.update_slack(u, x);
                }
            }
        }

        fn q_push(&mut self, x: usize) {
            if x <= self.n {
                self.queue.push_back(x);
            } else {
                let members = self.flower[x].clone();
                for m in members {
                    self.q_push(m);
                }
            }
        }

        fn set_st(&mut self, x: usize, b: usize) {
            self.st[x] = b;
            if x > self.n {
                let members = self.flower[x].clone();
                for m in members {
                    self.set_st(m, b);
                }
            }
        }

        fn set_match(&mut self, u: usize, v: usize) {
            self.match_v[u] = self.g[u][v].1;
            if u > self.n {
                let e = self.g[u][v];
                let xr = self.flower_from[u][e.0];
                let fl_len = self.flower[u].len();
                let mut pr = self.flower[u].iter().position(|&x| x == xr).unwrap();
                if pr % 2 == 1 {
                    self.flower[u][1..].reverse();
                    pr = fl_len - pr;
                }
                let mut i = 0usize;
                while i < pr {
                    let a = self.flower[u][i];
                    let b = self.flower[u][i + 1];
                    self.set_match(a, b);
                    self.set_match(b, a);
                    i += 2;
                }
                self.set_match(xr, v);
                self.flower[u].rotate_left(pr);
            }
        }

        fn augment(&mut self, u: usize, v: usize) {
            let mut u = u;
            let mut v = v;
            loop {
                let xnv = self.st[self.match_v[u]];
                self.set_match(u, v);
                if xnv == 0 {
                    return;
                }
                let p = self.st[self.pa[xnv]];
                self.set_match(xnv, p);
                u = p;
                v = xnv;
            }
        }

        fn get_lca(&mut self, mut u: usize, mut v: usize) -> usize {
            self.vis_timer += 1;
            let t = self.vis_timer;
            while u != 0 || v != 0 {
                if u != 0 {
                    if self.vis[u] == t {
                        return u;
                    }
                    self.vis[u] = t;
                    u = self.st[self.match_v[u]];
                    if u != 0 {
                        u = self.st[self.pa[u]];
                    }
                }
                std::mem::swap(&mut u, &mut v);
            }
            0
        }

        fn add_blossom(&mut self, u: usize, lca: usize, v: usize) {
            let mut b = self.n + 1;
            while b <= self.n_x && self.st[b] != 0 {
                b += 1;
            }
            if b > self.n_x {
                self.n_x += 1;
            }
            self.lab[b] = 0;
            self.s_lbl[b] = 0;
            self.pa[b] = self.pa[lca];
            self.match_v[b] = self.match_v[lca];
            self.flower[b].clear();
            self.flower[b].push(lca);
            let mut x = u;
            while x != lca {
                self.flower[b].push(x);
                let y = self.st[self.match_v[x]];
                self.flower[b].push(y);
                self.q_push(y);
                x = self.st[self.pa[y]];
            }
            self.flower[b][1..].reverse();
            let mut x = v;
            while x != lca {
                self.flower[b].push(x);
                let y = self.st[self.match_v[x]];
                self.flower[b].push(y);
                self.q_push(y);
                x = self.st[self.pa[y]];
            }
            self.set_st(b, b);
            for x in 1..=self.n_x {
                self.g[b][x].2 = 0;
                self.g[x][b].2 = 0;
            }
            for x in 1..=self.n {
                self.flower_from[b][x] = 0;
            }
            let members = self.flower[b].clone();
            for &xs in &members {
                for x in 1..=self.n_x {
                    if self.g[xs][x].2 > 0
                        && (self.g[b][x].2 == 0
                            || self.e_delta(self.g[xs][x]) < self.e_delta(self.g[b][x]))
                    {
                        self.g[b][x] = self.g[xs][x];
                        self.g[x][b] = self.g[x][xs];
                    }
                }
                for x in 1..=self.n {
                    if self.flower_from[xs][x] != 0 {
                        self.flower_from[b][x] = xs;
                    }
                }
            }
            for x in 1..=self.n_x {
                if self.st[x] == x && self.s_lbl[x] == -1 {
                    self.set_slack(x);
                }
            }
            self.set_slack(b);
        }

        fn expand_blossom(&mut self, b: usize) {
            let members = self.flower[b].clone();
            for &m in &members {
                self.set_st(m, m);
            }
            let xr = self.flower_from[b][self.g[b][self.pa[b]].0];
            let mut pr = self.flower[b].iter().position(|&x| x == xr).unwrap();
            if pr % 2 == 1 {
                self.flower[b][1..].reverse();
                pr = self.flower[b].len() - pr;
            }
            let mut i = 0usize;
            while i < pr {
                let xs = self.flower[b][i];
                let xns = self.flower[b][i + 1];
                self.pa[xs] = self.g[xns][xs].0;
                self.s_lbl[xs] = 1;
                self.s_lbl[xns] = 0;
                self.slack[xs] = 0;
                self.set_slack(xns);
                self.q_push(xns);
                i += 2;
            }
            self.s_lbl[xr] = 1;
            self.pa[xr] = self.pa[b];
            for i in (pr + 1)..self.flower[b].len() {
                let xs = self.flower[b][i];
                self.s_lbl[xs] = -1;
                self.set_slack(xs);
            }
            self.st[b] = 0;
        }

        fn on_found_edge(&mut self, e: (usize, usize, i64)) -> bool {
            let u = self.st[e.0];
            let v = self.st[e.1];
            if self.s_lbl[v] == -1 {
                self.pa[v] = e.0;
                self.s_lbl[v] = 1;
                let nu = self.st[self.match_v[v]];
                self.slack[v] = 0;
                self.slack[nu] = 0;
                self.s_lbl[nu] = 0;
                self.q_push(nu);
            } else if self.s_lbl[v] == 0 {
                let lca = self.get_lca(u, v);
                if lca == 0 {
                    self.augment(u, v);
                    self.augment(v, u);
                    return true;
                } else {
                    self.add_blossom(u, lca, v);
                }
            }
            false
        }

        fn matching_step(&mut self) -> bool {
            for x in 1..=self.n_x {
                self.s_lbl[x] = -1;
                self.slack[x] = 0;
            }
            self.queue.clear();
            for x in 1..=self.n_x {
                if self.st[x] == x && self.match_v[x] == 0 {
                    self.pa[x] = 0;
                    self.s_lbl[x] = 0;
                    self.q_push(x);
                }
            }
            if self.queue.is_empty() {
                return false;
            }
            loop {
                while let Some(u) = self.queue.pop_front() {
                    if self.s_lbl[self.st[u]] == 1 {
                        continue;
                    }
                    for v in 1..=self.n {
                        if self.g[u][v].2 > 0 && self.st[u] != self.st[v] {
                            let d = self.e_delta(self.g[u][v]);
                            if d == 0 {
                                if self.on_found_edge(self.g[u][v]) {
                                    return true;
                                }
                            } else {
                                let sv = self.st[v];
                                self.update_slack(u, sv);
                            }
                        }
                    }
                }
                let mut d = i64::MAX / 4;
                for u in 1..=self.n {
                    if self.s_lbl[self.st[u]] == 0 {
                        d = d.min(self.lab[u]);
                    }
                }
                for b in (self.n + 1)..=self.n_x {
                    if self.st[b] == b && self.s_lbl[b] == 1 {
                        d = d.min(self.lab[b] / 2);
                    }
                }
                for x in 1..=self.n_x {
                    if self.st[x] == x && self.slack[x] != 0 {
                        if self.s_lbl[x] == -1 {
                            d = d.min(self.e_delta(self.g[self.slack[x]][x]));
                        } else if self.s_lbl[x] == 0 {
                            d = d.min(self.e_delta(self.g[self.slack[x]][x]) / 2);
                        }
                    }
                }
                if d == i64::MAX / 4 {
                    return false;
                }
                for u in 1..=self.n {
                    if self.s_lbl[self.st[u]] == 0 {
                        self.lab[u] -= d;
                    } else if self.s_lbl[self.st[u]] == 1 {
                        self.lab[u] += d;
                    }
                }
                for b in (self.n + 1)..=self.n_x {
                    if self.st[b] == b {
                        if self.s_lbl[b] == 0 {
                            self.lab[b] += d * 2;
                        } else if self.s_lbl[b] == 1 {
                            self.lab[b] -= d * 2;
                        }
                    }
                }
                // Check if any S-vertex dual reached 0 -> maximum weight matching achieved!
                for u in 1..=self.n {
                    if self.s_lbl[self.st[u]] == 0 && self.lab[u] == 0 {
                        return false;
                    }
                }
                self.queue.clear();
                for x in 1..=self.n_x {
                    if self.st[x] == x
                        && self.slack[x] != 0
                        && self.st[self.slack[x]] != x
                        && self.e_delta(self.g[self.slack[x]][x]) == 0
                    {
                        let e = self.g[self.slack[x]][x];
                        if self.on_found_edge(e) {
                            return true;
                        }
                    }
                }
                for b in (self.n + 1)..=self.n_x {
                    if self.st[b] == b && self.s_lbl[b] == 1 && self.lab[b] == 0 {
                        self.expand_blossom(b);
                    }
                }
            }
        }
    }

    // Resize g to n_max x n_max for blossom super-nodes
    let mut g_full = vec![vec![(0usize, 0usize, 0i64); n_max]; n_max];
    for u in 1..=n {
        for v in 1..=n {
            g_full[u][v] = g[u][v];
        }
    }

    let mut state = BlossomState {
        n,
        n_x,
        g: g_full,
        lab,
        match_v,
        slack,
        st,
        pa,
        flower_from,
        s_lbl,
        vis,
        flower,
        queue,
        vis_timer,
    };

    while state.matching_step() {}

    let mut out = Vec::new();
    for u in 1..=n {
        let v = state.match_v[u];
        if v > u && state.g[u][v].2 > 0 {
            let orig_i = orig_map[u][v];
            if orig_i != usize::MAX {
                out.push(orig_i);
            }
        }
    }
    out.sort_unstable();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(st: &mut u64) -> u64 {
        *st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *st >> 33
    }

    #[test]
    fn edmonds_blossom_matches_exact_branch_and_bound_on_100_random_general_graphs() {
        let mut st = 0xCAFE_BABEu64;
        for trial in 0..100 {
            let v_count = 5 + (lcg(&mut st) % 6) as usize; // 5..10 vertices (has odd 3/5/7/9 cycles!)
            let mut edges = Vec::new();
            let mut idx = 0usize;
            for u in 0..v_count {
                for v in (u + 1)..v_count {
                    if (lcg(&mut st) % 100) < 55 {
                        let w = 10 + (lcg(&mut st) % 1000) as i64;
                        edges.push((u, v, w, idx));
                        idx += 1;
                    }
                }
            }
            if edges.len() > 22 {
                edges.truncate(22);
            }
            let exact = exact_branch_and_bound_mw_matching(v_count, &edges);
            let blossom = edmonds_blossom_mw_matching(v_count, &edges);

            let w_exact: i64 = exact.iter().map(|&i| edges[i].2).sum();
            let w_blossom: i64 = blossom.iter().map(|&i| edges[i].2).sum();
            assert_eq!(
                w_blossom, w_exact,
                "trial {trial}: Blossom weight {w_blossom} != exact {w_exact} (V={v_count}, E={})",
                edges.len()
            );

            // Verify Blossom solution is a valid matching (degree <= 1 per vertex)
            let mut used = vec![false; v_count];
            for &i in &blossom {
                let (u, v, _, _) = edges[i];
                assert!(!used[u] && !used[v], "invalid matching in trial {trial}");
                used[u] = true;
                used[v] = true;
            }
        }
    }

    #[test]
    fn enforces_chain_pruning_and_ambiguity_backoff() {
        // 1. Ambiguous parallel swap: track 1 End can link to track 2 Start (w=5.0) OR track 3 Start (w=4.7)
        //    Delta W = 0.3 < max(0.75, 0.2*5.0=1.0) -> MUST mark Ambiguous and leave unbridged!
        let mut lens = HashMap::new();
        lens.insert(1, 100.0);
        lens.insert(2, 100.0);
        lens.insert(3, 100.0);
        let edges = vec![
            MatchEdge { id: 10, u: (1, 1), v: (2, 0), weight: 5.0, z_gap: 5.0, gap_nm: 15.0 },
            MatchEdge { id: 11, u: (1, 1), v: (3, 0), weight: 4.7, z_gap: 4.8, gap_nm: 15.0 },
        ];
        let out = solve_bridge_matching(&edges, &lens, &ChainConstraintCfg::default());
        assert_eq!(out.decisions[&10], MatchDecision::Ambiguous);
        assert!(out.chains.is_empty());

        // 2. Daisy-chain violation: Track 1 (80 nm) --25nm--> Track 2 (15 nm, too short!) --25nm--> Track 3 (80 nm)
        //    Lower-weight bridge must be pruned cleanly!
        let mut lens2 = HashMap::new();
        lens2.insert(1, 80.0);
        lens2.insert(2, 15.0);
        lens2.insert(3, 80.0);
        let edges2 = vec![
            MatchEdge { id: 20, u: (1, 1), v: (2, 0), weight: 6.0, z_gap: 6.0, gap_nm: 25.0 },
            MatchEdge { id: 21, u: (2, 1), v: (3, 0), weight: 4.0, z_gap: 4.0, gap_nm: 25.0 },
        ];
        let out2 = solve_bridge_matching(&edges2, &lens2, &ChainConstraintCfg::default());
        assert_eq!(out2.decisions[&20], MatchDecision::Accepted);
        assert_eq!(out2.decisions[&21], MatchDecision::PrunedByChainConstraint);
        assert_eq!(out2.chains.len(), 1);
        assert_eq!(out2.chains[0].track_ids, vec![1, 2]);
    }
}
