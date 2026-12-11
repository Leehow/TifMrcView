"use strict";
// Pure Canvas 2D Okabe-Ito 3-Path2D overlay renderer & binary TMVSCOR1 ScoreTable decoder
// for the minimalist Desktop STA selection & review workflow.
//
// Zero-IPC guarantees (Tri-Party Stage 4 `sta-desktop-selection-ux/tri-party/04_final_design.md`):
// - `decodeScoreTable(buf)` decodes Tauri 2 binary `TMVSCOR1` (`counts_by_q[101]` + per-patch
//   exact integer notches `enterAutoQ`/`enterAskQ` + `selectionDigest`) in < 10 ms.
// - Dragging the strictness slider reads `countsByQ[tQ]` in O(1) and updates the 3 Path2Ds
//   with ZERO IPC and ZERO duplicated threshold drift.
// - State-agnostic 16-slice Z-chunk LRU cache keeps Z-scrolling at ZERO IPC once loaded.
// - Hold-keys `H` (hide overlay) and `V` (raw peek) ALWAYS reset on `blur` & `visibilitychange`.
(() => {
  const ROOT = (typeof window !== "undefined" ? window : globalThis);
  const Pro = (ROOT.TifMrcViewPro = ROOT.TifMrcViewPro || {});
  const W = (Pro.sta = Pro.sta || {});

  // Okabe-Ito colorblind-safe palette
  const COLORS = {
    auto: "#009E73",     // bluish green (solid)
    ask: "#E69F00",      // amber/orange (dashed)
    out: "#758395",      // slate grey-blue (dotted)
    focus: "#0072B2",    // bright blue highlight for active review unit
    side1: "#009E73",    // direction 1
    side2: "#D55E00",    // direction 2 (vermilion)
  };

  // Patch bitflags matching `src-tauri/src/sta/selection/mod.rs`
  const PFLAG_INVALID = 1 << 0;
  const PFLAG_EDGE = 1 << 1;
  const PFLAG_WEDGE = 1 << 2;
  const PFLAG_USER_CONFIRM = 1 << 3;
  const PFLAG_USER_EXCLUDE = 1 << 4;
  const PFLAG_STALE_CONFIRMED = 1 << 5;
  const PFLAG_NEG_DEMOTED = 1 << 6;

  // Compact display states: 0 = Out/Invalid, 1 = Ask, 2 = Auto/Confirmed
  const ST_OUT = 0;
  const ST_ASK = 1;
  const ST_AUTO = 2;

  /**
   * Decodes a binary `TMVSCOR1` buffer returned by `invoke("sta_pick_score_table")`.
   * Exact binary layout:
   * - [0..8]   magic "TMVSCOR1"
   * - [8..10]  version u16 LE (1)
   * - [10]     endian u8 (0 = LE)
   * - [11..19] rev u64 LE
   * - [19..21] record_size u16 LE (22)
   * - [21..25] n_patches u32 LE
   * - [25..1641] counts_by_q[101] x 4 u32 LE (autoUnits, autoSeeds, askUnits, outUnits)
   * - [1641..1641 + n*22] patch records (22 bytes each)
   * - [last 32 bytes] selection_digest SHA-256
   */
  function decodeScoreTable(input) {
    const bytes = input instanceof Uint8Array
      ? input
      : input instanceof ArrayBuffer
        ? new Uint8Array(input)
        : Array.isArray(input)
          ? new Uint8Array(input)
          : null;
    if (!bytes || bytes.byteLength < 25 + 101 * 16 + 32) {
      throw new Error("E_SCORE_FORMAT: truncated TMVSCOR1 buffer");
    }
    const magic = String.fromCharCode(...bytes.subarray(0, 8));
    if (magic !== "TMVSCOR1") {
      throw new Error(`E_SCORE_FORMAT: bad magic ${magic}`);
    }
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const version = dv.getUint16(8, true);
    const endian = dv.getUint8(10);
    if (version !== 1 || endian !== 0) {
      throw new Error(`E_SCORE_FORMAT: unsupported version=${version} endian=${endian}`);
    }
    const rev = Number(dv.getBigUint64(11, true));
    const recSize = dv.getUint16(19, true);
    const n = dv.getUint32(21, true);
    const headerEnd = 25;
    const countsBytes = 101 * 16;
    const expected = headerEnd + countsBytes + n * recSize + 32;
    if (bytes.byteLength !== expected) {
      throw new Error(`E_SCORE_FORMAT: byte length ${bytes.byteLength} != expected ${expected}`);
    }

    const countsByQ = new Array(101);
    let off = headerEnd;
    for (let q = 0; q <= 100; q++) {
      countsByQ[q] = {
        autoUnits: dv.getUint32(off, true),
        autoSeeds: dv.getUint32(off + 4, true),
        askUnits: dv.getUint32(off + 8, true),
        outUnits: dv.getUint32(off + 12, true),
      };
      off += 16;
    }

    const patchIds = new Uint32Array(n);
    const unitIds = new Uint32Array(n);
    const tomoIdx = new Uint16Array(n);
    const enterAutoQ = new Uint8Array(n);
    const enterAskQ = new Uint8Array(n);
    const flags = new Uint8Array(n);
    const polOk = new Uint8Array(n);
    const finalSign = new Int8Array(n);
    const reason = new Uint8Array(n);
    const nSeeds = new Uint16Array(n);
    const bestZ = new Uint16Array(n);
    const patchIndex = new Map();

    for (let i = 0; i < n; i++) {
      const pid = dv.getUint32(off, true);
      patchIds[i] = pid;
      unitIds[i] = dv.getUint32(off + 4, true);
      tomoIdx[i] = dv.getUint16(off + 8, true);
      enterAutoQ[i] = dv.getUint8(off + 10);
      enterAskQ[i] = dv.getUint8(off + 11);
      flags[i] = dv.getUint8(off + 12);
      polOk[i] = dv.getUint8(off + 13);
      finalSign[i] = dv.getInt8(off + 14);
      reason[i] = dv.getUint8(off + 15);
      nSeeds[i] = dv.getUint16(off + 16, true);
      bestZ[i] = dv.getUint16(off + 18, true);
      patchIndex.set(pid, i);
      off += recSize;
    }

    let digestHex = "";
    for (let i = 0; i < 32; i++) {
      digestHex += bytes[off + i].toString(16).padStart(2, "0");
    }

    return {
      rev,
      n,
      countsByQ,
      patchIds,
      unitIds,
      tomoIdx,
      enterAutoQ,
      enterAskQ,
      flags,
      polOk,
      finalSign,
      reason,
      nSeeds,
      bestZ,
      patchIndex,
      selectionDigest: digestHex,
    };
  }

  /**
   * Mirrors the unique Rust 8-priority `evaluate_patch` transition table using precomputed
   * integer notches — zero heuristic drift, O(1) per patch!
   */
  function evalPatchDisplayState(tbl, idx, tQ) {
    const fl = tbl.flags[idx];
    if (fl & (PFLAG_INVALID | PFLAG_EDGE | PFLAG_WEDGE)) return ST_OUT;
    if (fl & PFLAG_USER_EXCLUDE) return ST_OUT;
    if (fl & PFLAG_USER_CONFIRM) return ST_AUTO;
    if (tbl.polOk[idx] === 0) return ST_ASK;
    if (fl & (PFLAG_STALE_CONFIRMED | PFLAG_NEG_DEMOTED)) return ST_ASK;
    const ea = tbl.enterAutoQ[idx];
    if (ea <= 100 && tQ >= ea) return ST_AUTO;
    const ek = tbl.enterAskQ[idx];
    if (ek <= 100 && tQ >= ek) return ST_ASK;
    return ST_OUT;
  }

  /**
   * Computes a compact `Uint8Array(n)` display state vector for all patches at notch `tQ` (0 IPC!).
   */
  function computeStatesAtQ(tbl, tQ, outBuf) {
    const buf = outBuf && outBuf.length === tbl.n ? outBuf : new Uint8Array(tbl.n);
    for (let i = 0; i < tbl.n; i++) {
      buf[i] = evalPatchDisplayState(tbl, i, tQ);
    }
    return buf;
  }

  // Orthogonal slice projection helper supporting XY, XZ, and YZ views (matches found.js)
  function onAxis(p, axis) {
    if (axis === "xz") return [p[0], p[2], p[1]];
    if (axis === "yz") return [p[1], p[2], p[0]];
    return [p[0], p[1], p[2]];
  }
  function normalOnAxis(n, axis) {
    if (axis === "xz") return [n[0], n[2], n[1]];
    if (axis === "yz") return [n[1], n[2], n[0]];
    return [n[0], n[1], n[2]];
  }

  /**
   * Clusters dense `?` markers within `radiusPx` screen pixels into `{ x, y, count, unitIds }` badges
   * so `?` indicators never clutter or obscure membranes (`?xN`).
   */
  function clusterQuestionBadges(points, radiusPx = 28) {
    const clusters = [];
    const r2 = radiusPx * radiusPx;
    for (const pt of points) {
      let hit = null;
      for (const c of clusters) {
        const dx = c.x - pt.x, dy = c.y - pt.y;
        if (dx * dx + dy * dy <= r2) { hit = c; break; }
      }
      if (hit) {
        const k = hit.count;
        hit.x = (hit.x * k + pt.x) / (k + 1);
        hit.y = (hit.y * k + pt.y) / (k + 1);
        hit.count = k + 1;
        hit.unitIds.add(pt.unitId);
      } else {
        clusters.push({ x: pt.x, y: pt.y, count: 1, unitIds: new Set([pt.unitId]) });
      }
    }
    return clusters;
  }

  // State-agnostic Z-chunk LRU cache (max 48 chunks -> 0 IPC Z-scroll!)
  const MAX_CHUNKS = 48;
  const Z_CHUNK_SIZE = 16;

  class ChunkCache {
    constructor() {
      this.map = new Map();
      this.inflight = new Set();
    }
    clear() {
      this.map.clear();
      this.inflight.clear();
    }
    key(sessionId, tomoIdx, zChunk) {
      return `${sessionId}|${tomoIdx}|${zChunk}`;
    }
    get(sessionId, tomoIdx, zChunk) {
      const k = this.key(sessionId, tomoIdx, zChunk);
      const v = this.map.get(k);
      if (!v) return null;
      // LRU refresh
      this.map.delete(k);
      this.map.set(k, v);
      return v;
    }
    set(sessionId, tomoIdx, zChunk, chunk) {
      const k = this.key(sessionId, tomoIdx, zChunk);
      if (this.map.has(k)) this.map.delete(k);
      this.map.set(k, chunk);
      if (this.map.size > MAX_CHUNKS) {
        const oldest = this.map.keys().next().value;
        this.map.delete(oldest);
      }
    }
  }

  const O = W.overlay = {
    COLORS,
    ST_OUT,
    ST_ASK,
    ST_AUTO,
    Z_CHUNK_SIZE,
    decodeScoreTable,
    evalPatchDisplayState,
    computeStatesAtQ,
    clusterQuestionBadges,
    cache: new ChunkCache(),
    sessionId: "",
    tomoIdx: 0,
    scoreTable: null,
    states: null,
    tQ: 50,
    focusUnitId: null,
    showOut: false,
    hideOverlayHold: false, // Hold `H`
    rawPeekHold: false,     // Hold `V`
    pendingHit: null,       // Step 1 probed hit waiting for side click
  };

  function resetHoldKeys() {
    let changed = false;
    if (O.hideOverlayHold) { O.hideOverlayHold = false; changed = true; }
    if (O.rawPeekHold) { O.rawPeekHold = false; changed = true; }
    if (changed && typeof ROOT.draw === "function") ROOT.draw();
  }

  if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
    window.addEventListener("blur", resetHoldKeys);
    if (typeof document !== "undefined" && typeof document.addEventListener === "function") {
      document.addEventListener("visibilitychange", () => {
        if (document.hidden) resetHoldKeys();
      });
    }
  }

  async function ensureChunk(sessionId, tomoIdx, zChunk) {
    if (!sessionId || zChunk < 0 || typeof ROOT.invoke !== "function") return;
    if (O.cache.get(sessionId, tomoIdx, zChunk)) return;
    const k = O.cache.key(sessionId, tomoIdx, zChunk);
    if (O.cache.inflight.has(k)) return;
    O.cache.inflight.add(k);
    try {
      const chunk = await ROOT.invoke("sta_pick_overlay_chunk", { sessionId, tomoIdx, zChunk });
      if (chunk && O.sessionId === sessionId) {
        O.cache.set(sessionId, tomoIdx, zChunk, chunk);
        if (typeof ROOT.draw === "function") ROOT.draw();
      }
    } catch (_) { /* ignore demo/stale */ } finally {
      O.cache.inflight.delete(k);
    }
  }
  O.ensureChunk = ensureChunk;

  O.setScoreTable = (buf, tQ) => {
    O.scoreTable = decodeScoreTable(buf);
    O.tQ = tQ != null ? tQ : O.tQ;
    O.states = computeStatesAtQ(O.scoreTable, O.tQ, O.states);
    if (typeof ROOT.draw === "function") ROOT.draw();
    return O.scoreTable;
  };

  O.setStrictnessLocal = (tQ) => {
    O.tQ = Math.max(0, Math.min(100, Math.round(tQ)));
    if (O.scoreTable) {
      O.states = computeStatesAtQ(O.scoreTable, O.tQ, O.states);
    }
    if (typeof ROOT.draw === "function") ROOT.draw();
    return O.scoreTable ? O.scoreTable.countsByQ[O.tQ] : null;
  };

  // Register 3-Path2D Canvas 2D overlay hook in `app.js` (`ext.overlays`)
  if (typeof ROOT.ext !== "undefined" && Array.isArray(ROOT.ext.overlays)) {
    ROOT.ext.overlays.push((ctx) => {
      if (O.hideOverlayHold || !O.scoreTable || !O.states || !ROOT.S?.info) return;
      if (W.panel?.hidden) return;
      const S = ROOT.S;
      const axis = S.axis || "xy";
      if (axis !== "xy" && axis !== "xz" && axis !== "yz") return;
      const zChunk = Math.floor((S.z || 0) / Z_CHUNK_SIZE);
      const chunk = O.cache.get(O.sessionId, O.tomoIdx, zChunk);
      if (!chunk) {
        ensureChunk(O.sessionId, O.tomoIdx, zChunk);
        // Prefetch adjacent chunks for zero-stutter Z scroll
        ensureChunk(O.sessionId, O.tomoIdx, zChunk + 1);
        if (zChunk > 0) ensureChunk(O.sessionId, O.tomoIdx, zChunk - 1);
        return;
      }

      const toScreen = ROOT.toScreen;
      const tbl = O.scoreTable;
      const states = O.states;
      const pAuto = new Path2D();
      const pAsk = new Path2D();
      const pOut = new Path2D();
      const pFocus = new Path2D();
      const outOfPlane = []; // {x, y, out: bool, col}
      const qMarks = [];     // {x, y, unitId}
      const focusConflictArrows = [];

      const nearZ = 2.5;
      for (const s of chunk.seeds || []) {
        const pidx = tbl.patchIndex.get(s.p);
        if (pidx == null) continue;
        const st = states[pidx];
        if (st === ST_OUT && !O.showOut) continue;

        const proj = onAxis([s.x, s.y, s.z], axis);
        if (Math.abs(proj[2] - S.z) > nearZ) continue;
        const [sx, sy] = toScreen(proj[0] + 0.5, proj[1] + 0.5);
        const sgn = tbl.finalSign[pidx] < 0 ? -1 : 1;
        const nProj = normalOnAxis([s.nx * sgn, s.ny * sgn, s.nz * sgn], axis);
        const isFocus = O.focusUnitId != null && s.u === O.focusUnitId;
        const isConflict = st === ST_ASK && tbl.polOk[pidx] === 0;

        // Out-of-plane normal (`|n_depth| > 0.85`): draw `⊙` / `⊗` symbol instead of zero-length stub
        if (Math.abs(nProj[2]) > 0.85) {
          outOfPlane.push({
            x: sx,
            y: sy,
            out: nProj[2] > 0,
            col: isFocus ? COLORS.focus : st === ST_AUTO ? COLORS.auto : st === ST_ASK ? COLORS.ask : COLORS.out,
          });
        } else if (isFocus && isConflict) {
          // Expanded bidirectional numbered arrows (1 / 2) on focused conflict card!
          focusConflictArrows.push({ x: sx, y: sy, nx: nProj[0], ny: nProj[1] });
        } else {
          const target = isFocus ? pFocus : st === ST_AUTO ? pAuto : st === ST_ASK ? pAsk : pOut;
          const len = isFocus ? 18 : 13;
          const tx = sx + nProj[0] * len;
          const ty = sy + nProj[1] * len;
          target.moveTo(sx, sy);
          target.lineTo(tx, ty);
          target.moveTo(tx + 2.2, ty);
          target.arc(tx, ty, 2.2, 0, Math.PI * 2);
        }

        if (isConflict && !isFocus) {
          qMarks.push({ x: sx, y: sy, unitId: s.u });
        }
      }

      ctx.save();
      ctx.lineCap = "round";
      ctx.lineJoin = "round";

      // 1. Out (grey dotted, only if toggled with `E`)
      if (O.showOut) {
        ctx.strokeStyle = COLORS.out;
        ctx.lineWidth = 1.1;
        ctx.globalAlpha = 0.55;
        ctx.setLineDash([2, 3]);
        ctx.stroke(pOut);
      }
      // 2. Ask (amber dashed)
      ctx.strokeStyle = COLORS.ask;
      ctx.lineWidth = 1.6;
      ctx.globalAlpha = 0.92;
      ctx.setLineDash([5, 3]);
      ctx.stroke(pAsk);
      // 3. Auto / UserConfirmed (Okabe-Ito bluish green solid)
      ctx.strokeStyle = COLORS.auto;
      ctx.lineWidth = 1.7;
      ctx.globalAlpha = 0.95;
      ctx.setLineDash([]);
      ctx.stroke(pAuto);
      // Focused unit highlight (1:1 with review card!)
      ctx.strokeStyle = COLORS.focus;
      ctx.lineWidth = 2.6;
      ctx.globalAlpha = 1.0;
      ctx.stroke(pFocus);

      // Bidirectional 1/2 arrows on focused polarity-conflict card
      if (focusConflictArrows.length) {
        const step = Math.max(1, Math.floor(focusConflictArrows.length / 24));
        for (let i = 0; i < focusConflictArrows.length; i += step) {
          const a = focusConflictArrows[i];
          ctx.lineWidth = 2.4;
          ctx.strokeStyle = COLORS.side1;
          ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(a.x + a.nx * 18, a.y + a.ny * 18); ctx.stroke();
          ctx.strokeStyle = COLORS.side2;
          ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(a.x - a.nx * 18, a.y - a.ny * 18); ctx.stroke();
          if (i === 0) {
            ctx.font = "bold 12px sans-serif";
            ctx.fillStyle = COLORS.side1;
            ctx.fillText("1", a.x + a.nx * 24, a.y + a.ny * 24);
            ctx.fillStyle = COLORS.side2;
            ctx.fillText("2", a.x - a.nx * 24, a.y - a.ny * 24);
          }
        }
      }

      // Out-of-plane `⊙` (toward viewer) / `⊗` (away from viewer) markers
      for (const m of outOfPlane) {
        ctx.strokeStyle = m.col;
        ctx.fillStyle = m.col;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(m.x, m.y, 4.5, 0, Math.PI * 2);
        ctx.stroke();
        if (m.out) {
          ctx.beginPath(); ctx.arc(m.x, m.y, 1.6, 0, Math.PI * 2); ctx.fill();
        } else {
          ctx.beginPath();
          ctx.moveTo(m.x - 2.8, m.y - 2.8); ctx.lineTo(m.x + 2.8, m.y + 2.8);
          ctx.moveTo(m.x + 2.8, m.y - 2.8); ctx.lineTo(m.x - 2.8, m.y + 2.8);
          ctx.stroke();
        }
      }

      // Clustered `?` / `?xN` conflict badges
      const clusters = clusterQuestionBadges(qMarks, 30);
      ctx.font = "bold 11px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      for (const c of clusters) {
        const label = c.count > 1 ? `?×${c.count}` : "?";
        const w = c.count > 1 ? 30 : 18;
        ctx.fillStyle = "rgba(230, 159, 0, 0.92)";
        ctx.beginPath();
        ctx.roundRect ? ctx.roundRect(c.x - w / 2, c.y - 9, w, 18, 9) : ctx.rect(c.x - w / 2, c.y - 9, w, 18);
        ctx.fill();
        ctx.fillStyle = "#111";
        ctx.fillText(label, c.x, c.y);
      }

      // Pending Step-1 probed hit pulsing ring waiting for side click
      if (O.pendingHit) {
        const proj = onAxis(O.pendingHit.centerVox, axis);
        const [hx, hy] = toScreen(proj[0] + 0.5, proj[1] + 0.5);
        ctx.strokeStyle = COLORS.focus;
        ctx.lineWidth = 2.4;
        ctx.beginPath(); ctx.arc(hx, hy, 10, 0, Math.PI * 2); ctx.stroke();
      }

      ctx.restore();
    });
  }
})();
