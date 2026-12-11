"use strict";
// Pro 3D publication renderer (WebGL2 GLSL ES 3.00):
//   - Right-handed world frame R = (1, -1, -1) (det = +1) preserving PDB alpha-helix chirality
//   - Self-describing TMVM v2 binary parser (raw-density isosurfaces, Cartoon/Tube/Spheres molecules)
//   - 64-direction Directional-AABB Multishadow Global AO Atlas (ChimeraX `lighting soft`)
//     with startup 1-frame D24 self-test (hardware sampler2DShadow PCF vs 4-tap manualPCF)
//   - Lean 12-byte Core MRT (C0: SRGB8_ALPHA8, C2: R32UI region keys, D24) + depth prepass
//   - Zero-blend categorical Color Zone & continuous scalar LUT in fragment shader
//   - Instanced icosphere renderer (SPH) with inscribed 20-tri shadow casters
//   - Hybrid Contours (ChimeraX depth jump + perspective-exact hardware-depth Jacobian curvature veto
//     + David Goodsell C2 ID-boundary ink, suppressing slice self-ink) + linear depth-cue fog
//   - Fullscreen Single-Layer Fresnel Glass pass (translucent envelope over opaque Cartoon PDB)
//   - 3-Panel Orthogonal Panorama layout math (XY + XZ top + YZ right, all det = +1)
//   - Full backward compatibility with legacy `labels_surfaces` and v1 `pdb_overlay_mesh`
(() => {
  // ---------- Pure math & wire helpers (also exported for Node unit tests) ----------

  const TMVM_MAGIC = 0x4d564d54; // "TMVM" little-endian
  const KIND_DENSITY_ISO = 1;
  const KIND_MOLECULE = 2;
  const KIND_RECOLOR_DELTA = 3;

  const COMP_FLAG_TOUCHES_BORDER = 1 << 0;
  const COMP_FLAG_CAVITY = 1 << 1;

  // Publication lighting & contour presets matching ChimeraX + Goodsell + IsoNet2 figures.
  const LIGHTING_PRESETS = {
    soft: {
      key: "soft",
      name: "柔光 AO",
      tip: "ChimeraX lighting soft 风格：64 方向全局柔和阴影 + 精细轮廓线，最适合白底论文主图",
      fig: {
        bg: [1, 1, 1, 1],
        ao: 0.94,
        keyLight: 0.16,
        fillLight: 0.04,
        ambient: 1.24,
        gloss: 0.12,
        outline: 0.90,
        idOutline: 0.45,
        width: 1.15,
        line: [0.04, 0.04, 0.06],
        cue: 0.16,
        slice: false,
        glassOpacity: 0,
      },
    },
    goodsell: {
      key: "goodsell",
      name: "Goodsell 插画",
      tip: "David Goodsell / IsoNet2 Fig. 3a 细胞全景插画风格：黑底 + 纯柔和全局 AO + 锐利亚基描边",
      fig: {
        bg: [0.03, 0.03, 0.04, 1],
        ao: 0.96,
        keyLight: 0.02,
        fillLight: 0.0,
        ambient: 1.32,
        gloss: 0.0,
        outline: 0.94,
        idOutline: 0.85,
        width: 1.25,
        line: [0.02, 0.02, 0.03],
        cue: 0.26,
        slice: false,
        glassOpacity: 0,
      },
    },
    studio: {
      key: "studio",
      name: "影棚高光",
      tip: "ChimeraX lighting full 风格：定向主光 + 镜面高光 + 64 方向 AO，立体质感更强",
      fig: {
        bg: [1, 1, 1, 1],
        ao: 0.72,
        keyLight: 0.72,
        fillLight: 0.22,
        ambient: 0.56,
        gloss: 0.42,
        outline: 0.35,
        idOutline: 0.2,
        width: 1.0,
        line: [0.08, 0.08, 0.1],
        cue: 0.14,
        slice: false,
        glassOpacity: 0,
      },
    },
    glass: {
      key: "glass",
      name: "透明密度 + 分子",
      tip: "IsoNet2 Fig. 2d–h / 3b–d 风格：单层菲涅耳玻璃半透明密度包膜包裹不透明卡通分子模型",
      fig: {
        bg: [1, 1, 1, 1],
        ao: 0.82,
        keyLight: 0.22,
        fillLight: 0.12,
        ambient: 1.12,
        gloss: 0.28,
        outline: 0.55,
        idOutline: 0.45,
        width: 1.05,
        line: [0.08, 0.08, 0.1],
        cue: 0.1,
        slice: false,
        glassOpacity: 0.28,
      },
    },
    classic: {
      key: "classic",
      name: "白底切片",
      tip: "传统冷冻电镜断层论文图样式：白色背景 + 柔和 AO + 一张正交断层切片",
      fig: {
        bg: [1, 1, 1, 1],
        ao: 0.82,
        keyLight: 0.44,
        fillLight: 0.2,
        ambient: 0.72,
        gloss: 0.18,
        outline: 0.28,
        idOutline: 0.0,
        width: 1.0,
        line: [0.08, 0.08, 0.1],
        cue: 0.2,
        slice: true,
        glassOpacity: 0,
      },
    },
  };

  /// Generates 64 unit light directions where `0..15` form an exact balanced 16-dir Fibonacci sphere
  /// (used during fast interactive drag) and `16..63` form a complementary 48-dir Fibonacci sphere
  /// rotated by half a golden turn so `0..63` cover the full sphere uniformly with near-zero bias!
  function generateFibonacciDirs(n = 64) {
    const dirs = [];
    const ga = Math.PI * (3 - Math.sqrt(5));
    const pushFib = (count, phaseOffset) => {
      for (let i = 0; i < count; i++) {
        const y = 1 - (2 * (i + 0.5)) / count;
        const r = Math.sqrt(Math.max(0, 1 - y * y));
        const theta = ga * i + phaseOffset;
        dirs.push([Math.cos(theta) * r, y, Math.sin(theta) * r]);
      }
    };
    if (n === 64) {
      pushFib(16, 0.0);
      pushFib(48, ga * 0.5);
    } else {
      pushFib(n, 0.0);
    }
    return dirs;
  }

  /// Clean-room subdivided unit icosahedron generator (`subdiv=0` -> 20 tri, `1` -> 80 tri, `2` -> 320 tri).
  function buildIcosphere(subdiv = 1, radiusScale = 1.0) {
    const t = (1 + Math.sqrt(5)) / 2;
    let verts = [
      [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
      [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
      [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
    ].map((v) => {
      const l = Math.hypot(v[0], v[1], v[2]);
      return [v[0] / l, v[1] / l, v[2] / l];
    });
    let tris = [
      [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
      [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
      [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
      [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];
    for (let s = 0; s < subdiv; s++) {
      const cache = new Map();
      const mid = (a, b) => {
        const k = a < b ? `${a}_${b}` : `${b}_${a}`;
        if (cache.has(k)) return cache.get(k);
        const va = verts[a], vb = verts[b];
        const m = [va[0] + vb[0], va[1] + vb[1], va[2] + vb[2]];
        const l = Math.hypot(m[0], m[1], m[2]) || 1;
        const idx = verts.length;
        verts.push([m[0] / l, m[1] / l, m[2] / l]);
        cache.set(k, idx);
        return idx;
      };
      const next = [];
      for (const [a, b, c] of tris) {
        const ab = mid(a, b), bc = mid(b, c), ca = mid(c, a);
        next.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
      }
      tris = next;
    }
    const pos = new Float32Array(verts.length * 3);
    for (let i = 0; i < verts.length; i++) {
      pos[i * 3] = verts[i][0] * radiusScale;
      pos[i * 3 + 1] = verts[i][1] * radiusScale;
      pos[i * 3 + 2] = verts[i][2] * radiusScale;
    }
    const idx = new Uint16Array(tris.length * 3);
    for (let i = 0; i < tris.length; i++) {
      idx[i * 3] = tris[i][0];
      idx[i * 3 + 1] = tris[i][1];
      idx[i * 3 + 2] = tris[i][2];
    }
    return { pos, idx, nTris: tris.length };
  }

  /// Parses self-describing `TMVM` v2 binary payloads (raw-density iso, molecule, recolor delta).
  function parseTmvm(buf) {
    const ab = buf instanceof ArrayBuffer ? buf : buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
    if (ab.byteLength < 64) throw new Error("TMVM payload truncated (< 64 bytes)");
    const dv = new DataView(ab);
    const magic = dv.getUint32(0, true);
    if (magic !== TMVM_MAGIC) throw new Error(`Invalid TMVM magic: 0x${magic.toString(16)}`);
    const version = dv.getUint16(4, true);
    if (version !== 2) throw new Error(`Unsupported TMVM version: ${version}`);
    const kind = dv.getUint16(6, true);
    const flags = dv.getUint32(8, true);
    const dims = [dv.getUint32(12, true), dv.getUint32(16, true), dv.getUint32(20, true)];
    const nVert = dv.getUint32(24, true);
    const nTri = dv.getUint32(28, true);
    const nComp = dv.getUint32(32, true);
    const nSphere = dv.getUint32(36, true);
    const metaLen = dv.getUint32(40, true);
    const meshId = dv.getUint32(44, true);
    const nSections = dv.getUint32(48, true);

    const dirEnd = 64 + nSections * 12;
    if (dirEnd > ab.byteLength) throw new Error("TMVM section directory exceeds buffer");
    const sections = new Map();
    const td = new TextDecoder();
    for (let i = 0; i < nSections; i++) {
      const o = 64 + i * 12;
      const tag = String.fromCharCode(dv.getUint8(o), dv.getUint8(o + 1), dv.getUint8(o + 2), dv.getUint8(o + 3));
      const offset = dv.getUint32(o + 4, true);
      const len = dv.getUint32(o + 8, true);
      if (offset + len > ab.byteLength) throw new Error(`TMVM section ${tag} out of bounds`);
      sections.set(tag, { offset, len });
    }

    let meta = {};
    const secMeta = sections.get("META");
    if (secMeta && metaLen > 0) {
      meta = JSON.parse(td.decode(new Uint8Array(ab, secMeta.offset, Math.min(metaLen, secMeta.len))));
    }

    const viewF32 = (tag) => {
      const s = sections.get(tag);
      return s ? new Float32Array(ab, s.offset, s.len >>> 2) : null;
    };
    const viewI16 = (tag) => {
      const s = sections.get(tag);
      return s ? new Int16Array(ab, s.offset, s.len >>> 1) : null;
    };
    const viewU8 = (tag) => {
      const s = sections.get(tag);
      return s ? new Uint8Array(ab, s.offset, s.len) : null;
    };
    const viewU16 = (tag) => {
      const s = sections.get(tag);
      return s ? new Uint16Array(ab, s.offset, s.len >>> 1) : null;
    };
    const viewU32 = (tag) => {
      const s = sections.get(tag);
      return s ? new Uint32Array(ab, s.offset, s.len >>> 2) : null;
    };

    const pos = viewF32("POS ");
    const nrm = viewI16("NRM ");
    const col = viewU8("COL ");
    const zoneRaw = viewU16("ZONE");
    const zone = zoneRaw ? zoneRaw.subarray(0, nVert) : null;
    const comp = viewU32("COMP");
    const scal = viewF32("SCAL");
    const tri = viewU32("TRI ");

    const ctab = [];
    const secCtab = sections.get("CTAB");
    if (secCtab) {
      const cnt = Math.floor(secCtab.len / 48);
      for (let i = 0; i < cnt; i++) {
        const o = secCtab.offset + i * 48;
        ctab.push({
          firstTri: dv.getUint32(o + 0, true),
          tris: dv.getUint32(o + 4, true),
          firstVert: dv.getUint32(o + 8, true),
          verts: dv.getUint32(o + 12, true),
          size: dv.getFloat32(o + 16, true),
          area: dv.getFloat32(o + 20, true),
          volume: dv.getFloat32(o + 24, true),
          flags: dv.getUint32(o + 28, true),
          centroid: [dv.getFloat32(o + 32, true), dv.getFloat32(o + 36, true), dv.getFloat32(o + 40, true)],
          zoneMajor: dv.getUint16(o + 44, true),
        });
      }
    }

    const rng = [];
    const secRng = sections.get("RNG ");
    if (secRng) {
      const cnt = Math.floor(secRng.len / 16);
      for (let i = 0; i < cnt; i++) {
        const o = secRng.offset + i * 16;
        rng.push({
          firstTri: dv.getUint32(o + 0, true),
          tris: dv.getUint32(o + 4, true),
          key: dv.getUint32(o + 8, true),
          material: dv.getUint32(o + 12, true),
        });
      }
    }

    let sph = null;
    const secSph = sections.get("SPH ");
    if (secSph && nSphere > 0) {
      const posRad = new Float32Array(nSphere * 4);
      const rgba = new Uint8Array(nSphere * 4);
      const szone = new Uint16Array(nSphere);
      for (let i = 0; i < nSphere; i++) {
        const o = secSph.offset + i * 24;
        posRad[i * 4 + 0] = dv.getFloat32(o + 0, true);
        posRad[i * 4 + 1] = dv.getFloat32(o + 4, true);
        posRad[i * 4 + 2] = dv.getFloat32(o + 8, true);
        posRad[i * 4 + 3] = dv.getFloat32(o + 12, true);
        rgba[i * 4 + 0] = dv.getUint8(o + 16);
        rgba[i * 4 + 1] = dv.getUint8(o + 17);
        rgba[i * 4 + 2] = dv.getUint8(o + 18);
        rgba[i * 4 + 3] = dv.getUint8(o + 19);
        szone[i] = dv.getUint16(o + 20, true);
      }
      sph = { count: nSphere, posRad, rgba, zone: szone };
    }

    const out = {
      isTmvm: true,
      version, kind, flags, dims, nVert, nTri, nComp, nSphere, meshId, meta,
      pos, nrm, col, zone, comp, scal, tri, ctab, rng, sph,
    };
    if (kind === KIND_MOLECULE) {
      out.molToPixel = meta.molToPixel ? new Float32Array(meta.molToPixel) : new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
      out.molNormalMat = meta.molNormalMat ? new Float32Array(meta.molNormalMat) : new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
      out.apix = meta.apixA || [1, 1, 1];
      out.name = meta.name || "molecule.pdb";
      out.nResidues = meta.nResidues || 0;
      out.nAtoms = meta.nAtoms || 0;
      out.chains = meta.chains || [];
    }
    return out;
  }

  /// Exact JS parity with Rust `mesh_components::visible_components`.
  /// Returns coalesced `{ firstTri, tris }` draw ranges and hidden component count.
  function visibleDrawRanges(ctab, nTriTotal, filter) {
    if (!ctab || !ctab.length) {
      return { ranges: nTriTotal > 0 ? [{ firstTri: 0, tris: nTriTotal }] : [], hidden: 0, shown: 0 };
    }
    const metric = (filter && filter.metric) || "size";
    const limit = (filter && Number.isFinite(filter.limit)) ? filter.limit : 0;
    const hiddenSet = new Set((filter && filter.hidden) || []);

    // O(1) prefix fast path when metric === "size" and no manual hidden components!
    if (metric === "size" && hiddenSet.size === 0) {
      if (limit <= 0) {
        return { ranges: nTriTotal > 0 ? [{ firstTri: 0, tris: nTriTotal }] : [], hidden: 0, shown: ctab.length };
      }
      // CTAB is sorted descending by `size` (rank 0 = largest), binary search cutoff!
      let lo = 0, hi = ctab.length;
      while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (ctab[mid].size >= limit) lo = mid + 1;
        else hi = mid;
      }
      const tris = lo > 0 ? ctab[lo - 1].firstTri + ctab[lo - 1].tris : 0;
      return {
        ranges: tris > 0 ? [{ firstTri: 0, tris }] : [],
        hidden: ctab.length - lo,
        shown: lo,
      };
    }

    // General metrics (`size`, `area`, `volume`, `sizeRank`, `areaRank`, `volumeRank`)
    const n = ctab.length;
    const vis = new Uint8Array(n);
    vis.fill(1);
    for (const h of hiddenSet) if (h >= 0 && h < n) vis[h] = 0;

    if (limit > 0) {
      if (metric === "size") {
        for (let i = 0; i < n; i++) if (ctab[i].size < limit) vis[i] = 0;
      } else if (metric === "area") {
        for (let i = 0; i < n; i++) if (ctab[i].area < limit) vis[i] = 0;
      } else if (metric === "volume") {
        // Border-touching membranes (open/truncated) are NEVER hidden under Volume!
        for (let i = 0; i < n; i++) {
          const border = (ctab[i].flags & COMP_FLAG_TOUCHES_BORDER) !== 0;
          if (!border && Math.abs(ctab[i].volume) < limit) vis[i] = 0;
        }
      } else if (metric === "sizeRank" || metric === "areaRank" || metric === "volumeRank") {
        const k = Math.max(0, Math.round(limit));
        const idxs = [];
        for (let i = 0; i < n; i++) {
          const border = (ctab[i].flags & COMP_FLAG_TOUCHES_BORDER) !== 0;
          if (metric === "volumeRank" && border) continue;
          idxs.push(i);
        }
        const val = (i) => metric === "sizeRank" ? ctab[i].size : metric === "areaRank" ? ctab[i].area : Math.abs(ctab[i].volume);
        idxs.sort((a, b) => val(b) - val(a));
        const keep = new Set(idxs.slice(0, k));
        for (let i = 0; i < n; i++) {
          const border = (ctab[i].flags & COMP_FLAG_TOUCHES_BORDER) !== 0;
          if (!(metric === "volumeRank" && border) && !keep.has(i)) vis[i] = 0;
        }
      }
    }

    const ranges = [];
    let hidden = 0, shown = 0;
    for (let i = 0; i < n; i++) {
      if (!vis[i]) { hidden++; continue; }
      shown++;
      const c = ctab[i];
      if (!c.tris) continue;
      const last = ranges[ranges.length - 1];
      if (last && last.firstTri + last.tris === c.firstTri) last.tris += c.tris;
      else ranges.push({ firstTri: c.firstTri, tris: c.tris });
    }
    return { ranges, hidden, shown };
  }

  /// Exact 3-panel orthogonal panorama layout (XY main + XZ top + YZ right) with det=+1 world bases
  /// and ONE shared physical world-to-pixel scale `s` across all three views (zScale forced to 1!).
  function computePanoramaLayout(extent, longSidePx = 3600, gapPx = 18, padPx = 28) {
    const ex = Math.max(1e-4, extent[0]);
    const ey = Math.max(1e-4, extent[1]);
    const ez = Math.max(1e-4, extent[2]);
    // World spans: XY = (2*ex, 2*ey), XZ = (2*ex, 2*ez), YZ = (2*ez, 2*ey)
    const spanW = 2 * ex + 2 * ez;
    const spanH = 2 * ey + 2 * ez;
    const usable = Math.max(256, longSidePx - 2 * padPx - gapPx);
    const pxPerWorld = usable / Math.max(spanW, spanH);

    const wXY = Math.max(64, Math.round(2 * ex * pxPerWorld));
    const hXY = Math.max(64, Math.round(2 * ey * pxPerWorld));
    const hXZ = Math.max(32, Math.round(2 * ez * pxPerWorld));
    const wYZ = hXZ;

    const totalW = 2 * padPx + wXY + gapPx + wYZ;
    const totalH = 2 * padPx + hXZ + gapPx + hXY;

    // Derive each panel's frustum from its allocated pixel size at ONE shared pxPerWorld
    // so clamping a very thin Z slab to >=32 px pads whitespace instead of stretching aspect!
    const halfW_XY = wXY / (2 * pxPerWorld);
    const halfH_XY = hXY / (2 * pxPerWorld);
    const halfH_XZ = hXZ / (2 * pxPerWorld);
    const halfW_YZ = wYZ / (2 * pxPerWorld);

    // Under right-handed world frame R = (1, -1, -1), det([right, up, back]) === +1 for all 3 panels!
    // XY: right=+X, up=+Y, back=+Z -> right x up = +Z (det = +1)
    // XZ: right=+X, up=-Z (pixel +z up), back=+Y -> right x up = +Y (det = +1)
    // YZ: right=-Z (pixel +z right), up=+Y, back=+X -> right x up = +X (det = +1)
    return {
      totalW,
      totalH,
      pxPerWorld,
      padPx,
      gapPx,
      panels: {
        xz: {
          name: "XZ",
          x: padPx,
          y: padPx,
          w: wXY,
          h: hXZ,
          halfW: halfW_XY,
          halfH: halfH_XZ,
          right: [1, 0, 0],
          up: [0, 0, -1],
          back: [0, 1, 0],
          axes: ["x", "z"],
        },
        xy: {
          name: "XY",
          x: padPx,
          y: padPx + hXZ + gapPx,
          w: wXY,
          h: hXY,
          halfW: halfW_XY,
          halfH: halfH_XY,
          right: [1, 0, 0],
          up: [0, 1, 0],
          back: [0, 0, 1],
          axes: ["x", "y"],
        },
        yz: {
          name: "YZ",
          x: padPx + wXY + gapPx,
          y: padPx + hXZ + gapPx,
          w: wYZ,
          h: hXY,
          halfW: halfW_YZ,
          halfH: halfH_XY,
          right: [0, 0, -1],
          up: [0, 1, 0],
          back: [1, 0, 0],
          axes: ["z", "y"],
        },
      },
    };
  }

  /// Generates a 256×1 RGBA8 sRGB colormap texture table matching Rust `color_zone::Colormap`.
  function buildColormapLut(name = "viridis") {
    const stops = {
      viridis: [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]],
      magma: [[0, 0, 4], [81, 18, 124], [183, 55, 121], [252, 137, 97], [252, 253, 191]],
      turbo: [[48, 18, 59], [65, 114, 232], [35, 205, 142], [234, 188, 43], [122, 4, 3]],
      bwr: [[38, 86, 214], [136, 178, 245], [244, 244, 244], [242, 142, 126], [198, 32, 42]],
      locres: [[24, 116, 224], [48, 204, 186], [246, 220, 74], [238, 112, 54], [182, 34, 48]],
    }[name] || [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
    const out = new Uint8Array(256 * 4);
    const n = stops.length - 1;
    for (let i = 0; i < 256; i++) {
      const f = (i / 255) * n;
      const k = Math.min(n - 1, Math.floor(f));
      const a = f - k;
      for (let c = 0; c < 3; c++) {
        out[i * 4 + c] = Math.round(stops[k][c] * (1 - a) + stops[k + 1][c] * a);
      }
      out[i * 4 + 3] = 255;
    }
    return out;
  }

  // Export pure helpers cleanly if loaded under Node (`node --test`).
  if (typeof window === "undefined") {
    if (typeof module !== "undefined" && module.exports) {
      module.exports = {
        TMVM_MAGIC, KIND_DENSITY_ISO, KIND_MOLECULE, KIND_RECOLOR_DELTA,
        COMP_FLAG_TOUCHES_BORDER, COMP_FLAG_CAVITY,
        LIGHTING_PRESETS, generateFibonacciDirs, buildIcosphere,
        parseTmvm, visibleDrawRanges, computePanoramaLayout, buildColormapLut,
      };
    }
    return;
  }

  // ---------- Matrix helpers (column-major WebGL) ----------

  function mulMat4(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        o[c * 4 + r] =
          a[0 * 4 + r] * b[c * 4 + 0] +
          a[1 * 4 + r] * b[c * 4 + 1] +
          a[2 * 4 + r] * b[c * 4 + 2] +
          a[3 * 4 + r] * b[c * 4 + 3];
      }
    }
    return o;
  }

  function orthoBounds(l, r, b, t, n, f) {
    const rl = 1 / Math.max(1e-6, r - l);
    const tb = 1 / Math.max(1e-6, t - b);
    const fn = 1 / Math.max(1e-6, f - n);
    return new Float32Array([
      2 * rl, 0, 0, 0,
      0, 2 * tb, 0, 0,
      0, 0, -2 * fn, 0,
      -(r + l) * rl, -(t + b) * tb, -(f + n) * fn, 1,
    ]);
  }

  function srgbToLinearScalar(c) {
    return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
  }
  function srgbToLinear3(rgb) {
    return [srgbToLinearScalar(rgb[0]), srgbToLinearScalar(rgb[1]), srgbToLinearScalar(rgb[2])];
  }

  const IDENTITY_MAT4 = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  const IDENTITY_MAT3 = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  const ZERO_U32 = new Uint32Array([0, 0, 0, 0]);
  const ZERO_F32 = new Float32Array([0, 0, 0, 0]);
  const ONE_F32 = new Float32Array([1.0]);
  const GLASS_NRM_CLEAR = new Float32Array([0.5, 0.5, 1.0, 0.0]);
  const FIB64 = generateFibonacciDirs(64);

  // ---------- GLSL ES 3.00 Shaders ----------

  const GLSL_SRGB_HELPERS = `
vec3 srgbToLin(vec3 c) {
  vec3 lo = c / 12.92;
  vec3 hi = pow((c + 0.055) / 1.055, vec3(2.4));
  return mix(hi, lo, lessThanEqual(c, vec3(0.04045)));
}
vec3 linToSrgb(vec3 c) {
  c = max(c, vec3(0.0));
  vec3 lo = c * 12.92;
  vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
  return clamp(mix(hi, lo, lessThanEqual(c, vec3(0.0031308))), 0.0, 1.0);
}
`;

  // Shared right-handed R = (1, -1, -1) (det = +1) vertex transform for both meshes and molecules!
  const MESH_VERT = `#version 300 es
precision highp float;
invariant gl_Position;
layout(location = 0) in vec3 pos;
layout(location = 1) in vec4 nrm;
layout(location = 2) in vec4 col;
layout(location = 3) in uint zone;
layout(location = 4) in float scal;

uniform mat4 viewProj;
uniform vec3 dims;
uniform vec3 extent;
uniform int isMol;
uniform mat4 molToPixel;
uniform mat3 molNormalMat;
uniform int useVertCol;

out vec3 vWorld;
out vec3 vNrm;
out vec3 vTc;
out vec3 vNpx;
out vec4 vColLin;
flat out uint vZone;
out float vScal;
out float vScalValid;
flat out int vCap;

${GLSL_SRGB_HELPERS}

void main() {
  vec3 pxPos = (isMol == 1) ? (molToPixel * vec4(pos, 1.0)).xyz : pos;
  vec3 pxNrm = (isMol == 1) ? (molNormalMat * nrm.xyz) : nrm.xyz;
  vec3 t = pxPos / max(dims, vec3(1.0));
  vTc = t;
  vNpx = pxNrm;
  // Right-handed world box R = (1, -1, -1), det = +1 (alpha-helices stay right-handed!)
  vWorld = vec3(
    (t.x - 0.5) * 2.0 * extent.x,
    (0.5 - t.y) * 2.0 * extent.y,
    (0.5 - t.z) * 2.0 * extent.z
  );
  vec3 s = 2.0 * extent / max(dims, vec3(1.0));
  vNrm = vec3(pxNrm.x / s.x, -pxNrm.y / s.y, -pxNrm.z / s.z);
  vColLin = (useVertCol == 1) ? vec4(srgbToLin(col.rgb), col.a) : vec4(1.0);
  vZone = zone;
  vScal = scal;
  vScalValid = (zone > 0u) ? 1.0 : 0.0;
  vCap = (abs(nrm.w) > 0.5) ? 1 : 0;
  gl_Position = viewProj * vec4(vWorld, 1.0);
}`;

  // Shadow & depth-prepass vertex/fragment shaders (clip-box aware, ultra-fast).
  const DEPTH_VERT = `#version 300 es
precision highp float;
invariant gl_Position;
layout(location = 0) in vec3 pos;
uniform mat4 viewProj;
uniform vec3 dims;
uniform vec3 extent;
uniform int isMol;
uniform mat4 molToPixel;
out vec3 vTc;
void main() {
  vec3 pxPos = (isMol == 1) ? (molToPixel * vec4(pos, 1.0)).xyz : pos;
  vec3 t = pxPos / max(dims, vec3(1.0));
  vTc = t;
  vec3 world = vec3(
    (t.x - 0.5) * 2.0 * extent.x,
    (0.5 - t.y) * 2.0 * extent.y,
    (0.5 - t.z) * 2.0 * extent.z
  );
  gl_Position = viewProj * vec4(world, 1.0);
}`;

  const DEPTH_FRAG = `#version 300 es
precision highp float;
in vec3 vTc;
uniform vec3 clipMin;
uniform vec3 clipMax;
void main() {
  if (any(lessThan(vTc, clipMin)) || any(greaterThan(vTc, clipMax))) discard;
}`;

  // Instanced icosphere shaders (for Goodsell/vdW `SPH` atomic spheres).
  const SPHERE_VERT = `#version 300 es
precision highp float;
invariant gl_Position;
layout(location = 0) in vec3 aUnit;
layout(location = 1) in vec4 iPosRad;  // xyz in Angstroms, w = radius_a
layout(location = 2) in vec4 iCol;     // sRGB RGBA8 norm
layout(location = 3) in uint iZone;

uniform mat4 viewProj;
uniform vec3 dims;
uniform vec3 extent;
uniform mat4 molToPixel;
uniform vec3 apix;

out vec3 vWorld;
out vec3 vNrm;
out vec3 vTc;
out vec3 vNpx;
out vec4 vColLin;
flat out uint vZone;
out float vScal;
out float vScalValid;
flat out int vCap;

${GLSL_SRGB_HELPERS}

void main() {
  vec3 centerPx = (molToPixel * vec4(iPosRad.xyz, 1.0)).xyz;
  vec3 radPx = vec3(iPosRad.w) / max(apix, vec3(1e-4));
  vec3 pxPos = centerPx + aUnit * radPx;
  vec3 t = pxPos / max(dims, vec3(1.0));
  vTc = t;
  vNpx = aUnit * apix;
  vWorld = vec3(
    (t.x - 0.5) * 2.0 * extent.x,
    (0.5 - t.y) * 2.0 * extent.y,
    (0.5 - t.z) * 2.0 * extent.z
  );
  // Sphere world normal (preserving right-handed R = (1, -1, -1))
  vec3 s = 2.0 * extent / max(dims, vec3(1.0));
  vNrm = vec3(vNpx.x / s.x, -vNpx.y / s.y, -vNpx.z / s.z);
  vColLin = vec4(srgbToLin(iCol.rgb), iCol.a);
  vZone = iZone;
  vScal = 0.0;
  vScalValid = 1.0;
  vCap = 0;
  gl_Position = viewProj * vec4(vWorld, 1.0);
}`;

  const SPHERE_DEPTH_VERT = `#version 300 es
precision highp float;
invariant gl_Position;
layout(location = 0) in vec3 aUnit;
layout(location = 1) in vec4 iPosRad;
uniform mat4 viewProj;
uniform vec3 dims;
uniform vec3 extent;
uniform mat4 molToPixel;
uniform vec3 apix;
out vec3 vTc;
void main() {
  vec3 centerPx = (molToPixel * vec4(iPosRad.xyz, 1.0)).xyz;
  vec3 radPx = vec3(iPosRad.w) / max(apix, vec3(1e-4));
  vec3 pxPos = centerPx + aUnit * radPx;
  vec3 t = pxPos / max(dims, vec3(1.0));
  vTc = t;
  vec3 world = vec3(
    (t.x - 0.5) * 2.0 * extent.x,
    (0.5 - t.y) * 2.0 * extent.y,
    (0.5 - t.z) * 2.0 * extent.z
  );
  gl_Position = viewProj * vec4(world, 1.0);
}`;

  function buildMeshFrag(useMrt, hwShadowPcf) {
    return `#version 300 es
precision highp float;
precision highp int;
precision highp usampler3D;

in vec3 vWorld;
in vec3 vNrm;
in vec3 vTc;
in vec3 vNpx;
in vec4 vColLin;
flat in uint vZone;
in float vScal;
in float vScalValid;
flat in int vCap;

layout(std140) uniform ShadowBlock {
  mat4 uLightVP[64];
  vec4 uLightDir[64]; // xyz = unit dir towards sky, w = normalBias
};

uniform vec3 color;          // uniform linear color (colorMode == 0)
uniform int colorMode;       // 0 = uniform, 1 = vertex linear, 2 = zero-blend zone LUT, 3 = scalar LUT
uniform sampler2D zoneLut;   // 256x256 SRGB8_ALPHA8 categorical palette (zone -> linear RGB)
uniform sampler2D scalLut;   // 256x1 SRGB8_ALPHA8 continuous scalar colormap
uniform vec2 scalRange;      // [min, max] for scalar LUT
uniform vec3 clipMin;
uniform vec3 clipMax;

uniform vec3 eye;
uniform int ortho;
uniform float glow;
uniform int pickPass;
uniform vec3 pickColor;
uniform int linearOut;       // 1 when drawing to SRGB8_ALPHA8 FBO, 0 when drawing to RGBA8 canvas

uniform float ao;            // 0..1 global multishadow AO strength
uniform int aoMode;          // 0 = off, 1 = 64-dir shadow atlas, 2 = legacy label-volume rays
uniform int aoDirs;          // 64 (still) or 16 (fast drag)
uniform float atlasTilePx;   // 128.0 or 256.0
uniform float keyLight;      // ChimeraX key weight
uniform float fillLight;     // ChimeraX fill weight
uniform float ambient;       // ChimeraX ambient weight (1.3..1.5 for soft/Goodsell!)
uniform float gloss;         // specular highlight strength
uniform float depthBias;     // shadow depth bias in NDC

${hwShadowPcf
  ? "uniform highp sampler2DShadow shadowAtlas;"
  : "uniform highp sampler2D shadowAtlas;"}

// Legacy label-volume AO uniforms (used only if aoMode == 2)
uniform usampler3D labels;
uniform sampler2D lut;
uniform vec3 labDims;
uniform vec3 dims;

uniform uint regionKind;     // 1=seg, 2=iso, 3=mol
uniform uint regionBase;     // scene-unique key base

${useMrt
  ? "layout(location = 0) out vec4 outColor;\nlayout(location = 1) out uint outId;"
  : "layout(location = 0) out vec4 outColor;"}

${GLSL_SRGB_HELPERS}

float sampleShadowTile(int idx, vec3 ndc) {
  if (ndc.z <= 0.0 || ndc.z >= 1.0) return 1.0;
  float tx = float(idx & 7);
  float ty = float(idx >> 3);
  float pad = 0.75 / atlasTilePx;
  vec2 localUv = clamp(ndc.xy, vec2(pad), vec2(1.0 - pad));
  float refZ = ndc.z - depthBias;
${hwShadowPcf ? `
  vec2 atlasUv = (vec2(tx, ty) + localUv) / 8.0;
  return texture(shadowAtlas, vec3(atlasUv, refZ));
` : `
  // 4-tap bilinear manual PCF strictly clamped inside tile [tx*tilePx, (tx+1)*tilePx-1]
  vec2 tc = localUv * atlasTilePx - 0.5;
  ivec2 i0 = ivec2(floor(tc));
  vec2 f = fract(tc);
  int xMin = int(tx * atlasTilePx);
  int yMin = int(ty * atlasTilePx);
  int xMax = xMin + int(atlasTilePx) - 1;
  int yMax = yMin + int(atlasTilePx) - 1;
  ivec2 p00 = clamp(ivec2(xMin, yMin) + i0, ivec2(xMin, yMin), ivec2(xMax, yMax));
  ivec2 p10 = clamp(p00 + ivec2(1, 0), ivec2(xMin, yMin), ivec2(xMax, yMax));
  ivec2 p01 = clamp(p00 + ivec2(0, 1), ivec2(xMin, yMin), ivec2(xMax, yMax));
  ivec2 p11 = clamp(p00 + ivec2(1, 1), ivec2(xMin, yMin), ivec2(xMax, yMax));
  float s00 = step(refZ, texelFetch(shadowAtlas, p00, 0).r);
  float s10 = step(refZ, texelFetch(shadowAtlas, p10, 0).r);
  float s01 = step(refZ, texelFetch(shadowAtlas, p01, 0).r);
  float s11 = step(refZ, texelFetch(shadowAtlas, p11, 0).r);
  return mix(mix(s00, s10, f.x), mix(s01, s11, f.x), f.y);
`}
}

float multishadowVisibility(vec3 worldPos, vec3 nn) {
  float acc = 0.0;
  float wsum = 0.0;
  for (int i = 0; i < 64; i++) {
    if (i >= aoDirs) break;
    vec4 ld = uLightDir[i];
    float ndl = dot(nn, ld.xyz);
    if (ndl <= 0.005) continue;
    vec4 clip = uLightVP[i] * vec4(worldPos + nn * ld.w, 1.0);
    vec3 ndc = clip.xyz * 0.5 + 0.5;
    float vis = sampleShadowTile(i, ndc);
    acc += ndl * vis;
    wsum += ndl;
  }
  return wsum > 1e-5 ? (acc / wsum) : 1.0;
}

bool solidLabel(vec3 p) {
  if (any(lessThan(p, vec3(0.0))) || any(greaterThan(p, vec3(1.0)))) return false;
  uint l = texture(labels, p).r;
  return l != 0u && texelFetch(lut, ivec2(int(l), 0), 0).a > 0.5;
}

float legacyLabelAo() {
  vec3 nt = normalize(vNpx * dims / max(labDims, vec3(1.0)));
  const vec3 D[14] = vec3[14](
    vec3(1, 0, 0), vec3(-1, 0, 0), vec3(0, 1, 0), vec3(0, -1, 0), vec3(0, 0, 1), vec3(0, 0, -1),
    vec3(0.577, 0.577, 0.577), vec3(-0.577, 0.577, 0.577), vec3(0.577, -0.577, 0.577), vec3(0.577, 0.577, -0.577),
    vec3(-0.577, -0.577, 0.577), vec3(-0.577, 0.577, -0.577), vec3(0.577, -0.577, -0.577), vec3(-0.577, -0.577, -0.577));
  float r0 = max(labDims.x, max(labDims.y, labDims.z)) / 48.0;
  float hit = 0.0, sum = 0.0;
  for (int i = 0; i < 14; i++) {
    float c = dot(D[i], nt);
    if (c < 0.15) continue;
    sum += c;
    for (int k = 1; k <= 6; k++) {
      float r = 1.5 + r0 * float(k * k) / 36.0;
      if (solidLabel(vTc + D[i] * r / labDims)) { hit += c * (1.0 - 0.5 * float(k - 1) / 5.0); break; }
    }
  }
  return sum > 0.0 ? (1.0 - hit / sum) : 1.0;
}

void main() {
  if (any(lessThan(vTc, clipMin)) || any(greaterThan(vTc, clipMax))) discard;
  if (pickPass == 1) {
    outColor = vec4(pickColor, 1.0);
    return;
  }

  vec3 baseLin;
  if (colorMode == 2) {
    int zi = int(vZone);
    baseLin = texelFetch(zoneLut, ivec2(zi & 255, (zi >> 8) & 255), 0).rgb;
  } else if (colorMode == 3) {
    if (vScalValid < 0.999) {
      baseLin = texelFetch(zoneLut, ivec2(0, 0), 0).rgb;
    } else {
      float span = max(scalRange.y - scalRange.x, 1e-6);
      float u = clamp((vScal - scalRange.x) / span, 0.0, 1.0);
      baseLin = texture(scalLut, vec2(u, 0.5)).rgb;
    }
  } else if (colorMode == 1) {
    baseLin = vColLin.rgb;
  } else {
    baseLin = color;
  }

  vec3 v = (ortho == 1) ? normalize(eye) : normalize(eye - vWorld);
  vec3 nn = normalize(vNrm);
  if (dot(nn, v) < 0.0) nn = -nn;

  vec3 up = abs(v.y) > 0.99 ? vec3(0, 0, 1) : vec3(0, 1, 0);
  vec3 side = normalize(cross(up, v));
  vec3 lKey = normalize(v + 0.55 * normalize(cross(v, side)) - 0.38 * side);
  float diff = max(dot(nn, lKey), 0.0);
  float fill = max(dot(nn, v), 0.0);
  float spec = pow(max(dot(nn, normalize(lKey + v)), 0.0), 48.0);

  float vis = 1.0;
  if (ao > 0.0 && aoMode == 1) {
    vis = multishadowVisibility(vWorld, nn);
  } else if (ao > 0.0 && aoMode == 2) {
    vis = legacyLabelAo();
  }
  // Sculptural linear-space crevice AO curve: deepens deep pockets cleanly while keeping exposed surfaces luminous!
  float occ = mix(1.0, pow(clamp(vis, 0.0, 1.0), 1.35), ao);
  // Subtle cap-face distinction so cut cross-sections stay cleanly readable
  if (vCap == 1) baseLin *= 0.92;

  vec3 lit = baseLin * (ambient * occ + (keyLight * diff + fillLight * fill) * mix(1.0, occ, 0.45))
           + vec3(gloss * spec * mix(0.25, 1.0, occ));
  lit = mix(lit, vec3(1.0), glow);
  // Soft highlight compression to preserve detail on bright surfaces (matches ChimeraX gentle roll-off)
  lit = lit / (1.0 + 0.14 * max(lit - 0.85, vec3(0.0)));

  outColor = vec4(linearOut == 1 ? lit : linToSrgb(lit), 1.0);
${useMrt ? "  outId = (regionKind << 28) | ((regionBase + uint(vZone)) & 0x0FFFFFFFu);" : ""}
}`;
  }

  // Nearest-layer glass G-buffer shader (single-layer Fresnel envelope over opaque PDB).
  const GLASS_GBUF_FRAG = `#version 300 es
precision highp float;
in vec3 vWorld;
in vec3 vNrm;
in vec3 vTc;
in vec4 vColLin;
flat in uint vZone;
in float vScal;
in float vScalValid;

uniform vec3 color;
uniform int colorMode;
uniform sampler2D zoneLut;
uniform sampler2D scalLut;
uniform vec2 scalRange;
uniform vec3 clipMin;
uniform vec3 clipMax;
uniform vec3 eye;
uniform int ortho;

layout(location = 0) out vec4 outGlassCol; // linear base RGB + alpha=1 mask
layout(location = 1) out vec4 outGlassNrm; // packed normal.xy, |N.V|, spec

void main() {
  if (any(lessThan(vTc, clipMin)) || any(greaterThan(vTc, clipMax))) discard;
  vec3 baseLin;
  if (colorMode == 2) {
    int zi = int(vZone);
    baseLin = texelFetch(zoneLut, ivec2(zi & 255, (zi >> 8) & 255), 0).rgb;
  } else if (colorMode == 3) {
    if (vScalValid < 0.999) {
      baseLin = texelFetch(zoneLut, ivec2(0, 0), 0).rgb;
    } else {
      float u = clamp((vScal - scalRange.x) / max(scalRange.y - scalRange.x, 1e-6), 0.0, 1.0);
      baseLin = texture(scalLut, vec2(u, 0.5)).rgb;
    }
  } else if (colorMode == 1) {
    baseLin = vColLin.rgb;
  } else {
    baseLin = color;
  }
  vec3 v = (ortho == 1) ? normalize(eye) : normalize(eye - vWorld);
  vec3 nn = normalize(vNrm);
  if (dot(nn, v) < 0.0) nn = -nn;
  float ndv = clamp(abs(dot(nn, v)), 0.0, 1.0);
  vec3 up = abs(v.y) > 0.99 ? vec3(0, 0, 1) : vec3(0, 1, 0);
  vec3 side = normalize(cross(up, v));
  vec3 lKey = normalize(v + 0.55 * normalize(cross(v, side)) - 0.38 * side);
  float diff = max(dot(nn, lKey), 0.0);
  float spec = pow(max(dot(nn, normalize(lKey + v)), 0.0), 64.0);
  vec3 shaded = baseLin * (0.62 + 0.38 * diff);
  outGlassCol = vec4(shaded, 1.0);
  outGlassNrm = vec4(nn.x * 0.5 + 0.5, nn.y * 0.5 + 0.5, ndv, spec);
}`;

  // Right-handed XY slice shader (unlit, half-voxel aligned, region key = 1u).
  const SLICE_VERT = `#version 300 es
precision highp float;
uniform mat4 viewProj;
uniform vec3 extent;
uniform float z;
out vec3 tc;
void main() {
  int i = gl_VertexID;
  vec2 c = vec2(i == 1 || i == 2 || i == 4 ? 1.0 : -1.0, i == 2 || i == 4 || i == 5 ? 1.0 : -1.0);
  vec3 p = vec3(c * extent.xy, z);
  // Matches right-handed world R = (1, -1, -1): zWorld = E.z * (1 - 2*u) => u = 0.5 - z / (2*E.z)
  tc = vec3(p.xy / extent.xy * 0.5 + 0.5, 0.5 - p.z / max(extent.z, 1e-6) * 0.5);
  tc.y = 1.0 - tc.y;
  gl_Position = viewProj * vec4(p, 1.0);
}`;

  function buildSliceFrag(useMrt) {
    return `#version 300 es
precision highp float;
precision highp sampler3D;
in vec3 tc;
uniform sampler3D vol;
uniform vec2 remap;
uniform vec2 window;
uniform int pickPass;
uniform int linearOut;
${useMrt
  ? "layout(location = 0) out vec4 outColor;\nlayout(location = 1) out uint outId;"
  : "layout(location = 0) out vec4 outColor;"}
${GLSL_SRGB_HELPERS}
void main() {
  if (pickPass == 1) { outColor = vec4(0.0); return; }
  float v = clamp((texture(vol, tc).r - remap.x) * remap.y, 0.0, 1.0);
  float g = clamp((v - window.x) / max(window.y - window.x, 1e-3), 0.0, 1.0);
  vec3 rgb = linearOut == 1 ? srgbToLin(vec3(g)) : vec3(g);
  outColor = vec4(rgb, 1.0);
${useMrt ? "  outId = 1u;" : ""}
}`;
  }

  // Fullscreen triangle vertex shader
  const FULL_VERT = `#version 300 es
out vec2 uv;
void main() {
  vec2 p = vec2(float((gl_VertexID & 1) * 4 - 1), float((gl_VertexID >> 1) * 4 - 1));
  uv = p * 0.5 + 0.5;
  gl_Position = vec4(p, 0.0, 1.0);
}`;

  // Hybrid Contour + Depth-Cue + Single-Layer Fresnel Glass + Straight-Alpha Compose Shader!
  const COMPOSE_FRAG = `#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;

in vec2 uv;
uniform sampler2D col;         // SRGB8_ALPHA8 (hardware-decoded to linear RGB!)
uniform usampler2D idTex;      // R32UI region key (0=bg, 1=slice, else object/zone)
uniform sampler2D dep;         // DEPTH_COMPONENT24
uniform sampler2D glassCol;    // optional single-layer glass linear color (alpha=1 where hit)
uniform sampler2D glassNrm;    // optional single-layer glass (nx, ny, |N.V|, spec)
uniform int hasGlass;
uniform float glassOpacity;    // base optical opacity a0 (e.g., 0.25..0.35)

uniform ivec2 texSize;
uniform vec4 bg;               // sRGB background, alpha 0 = transparent PNG
uniform float outline;         // 0..1 silhouette depth-jump ink
uniform float idOutline;       // 0..1 Goodsell C2 ID-boundary ink
uniform float width;           // ink radius in pixels
uniform vec3 lineColor;        // sRGB ink color
uniform float cue;             // 0..1 depth fog
uniform vec2 cueRange;         // [nearEyeZ, farEyeZ] in world units
uniform int ortho;
uniform vec2 clipNF;           // [near, far] of active projection
uniform float pixelWorld;      // world units per pixel at target depth

out vec4 outColor;

${GLSL_SRGB_HELPERS}

float eyeDepth(float d) {
  float n = clipNF.x, f = clipNF.y;
  if (ortho == 1) return n + d * (f - n);
  return (n * f) / max(f - d * (f - n), 1e-6);
}

float dzddAt(float d) {
  float n = clipNF.x, f = clipNF.y;
  if (ortho == 1) return (f - n);
  float denom = max(f - d * (f - n), 1e-5);
  return (n * f * (f - n)) / (denom * denom);
}

float fetchDep(ivec2 p) {
  return texelFetch(dep, clamp(p, ivec2(0), texSize - 1), 0).r;
}
uint fetchId(ivec2 p) {
  return texelFetch(idTex, clamp(p, ivec2(0), texSize - 1), 0).r;
}

void main() {
  ivec2 ip = clamp(ivec2(gl_FragCoord.xy), ivec2(0), texSize - 1);
  float d = fetchDep(ip);
  uint id = fetchId(ip);
  vec4 c = texelFetch(col, ip, 0); // linear RGB from SRGB8_ALPHA8!
  vec3 bgLin = srgbToLin(bg.rgb);
  vec3 inkLin = srgbToLin(lineColor);

  float z = eyeDepth(d);
  bool isBg = (d >= 0.99999);
  bool isSlice = (id == 1u);

  // Depth-cue fog in linear space (skipping background)
  vec3 rgbLin = isBg ? bgLin : mix(c.rgb, bgLin, cue * smoothstep(cueRange.x, cueRange.y, z));
  float outA = isBg ? bg.a : 1.0;

  // --- Hybrid Contour Detection (ChimeraX Depth Jump + Astra Jacobian Curvature Veto + Goodsell ID) ---
  float silInk = 0.0;
  float subInk = 0.0;

  if (outline > 0.0 && !isSlice) {
    // 1. Astra perspective-exact hardware-depth Jacobian curvature veto + symmetric-apex guard
    //    (zero zebra stripes on tilted planes AND zero apex dots on small smooth atom spheres!)
    float dL = fetchDep(ip + ivec2(-1, 0));
    float dR = fetchDep(ip + ivec2(1, 0));
    float dU = fetchDep(ip + ivec2(0, 1));
    float dB = fetchDep(ip + ivec2(0, -1));
    float kCurv = max(abs(dL + dR - 2.0 * d), abs(dU + dB - 2.0 * d));
    float curvWorld = kCurv * dzddAt(d);
    float rad = max(1.0, width);
    // Scale jump threshold with sample radius + physical scene depth (matches ChimeraX depthJump ~0.03)
    float jumpThr = max(pixelWorld * max(2.6, rad * 2.0), 0.016);
    bool allowInterior = isBg || (curvWorld >= 0.75 * pixelWorld * 1.4);

    if (allowInterior) {
      float maxJump = 0.0;
      for (int i = 0; i < 4; i++) {
        float a = float(i) * 0.78539816;
        ivec2 off = ivec2(round(vec2(cos(a), sin(a)) * rad));
        float q1 = fetchDep(ip + off);
        float q2 = fetchDep(ip - off);
        uint id1 = fetchId(ip + off);
        uint id2 = fetchId(ip - off);
        bool b1 = (q1 >= 0.99999);
        bool b2 = (q2 >= 0.99999);
        if (isBg) {
          if ((!b1 && id1 != 1u) || (!b2 && id2 != 1u)) maxJump = max(maxJump, jumpThr * 4.0);
        } else {
          if ((b1 && id1 != 1u) || (b2 && id2 != 1u)) {
            maxJump = max(maxJump, jumpThr * 4.0);
          } else {
            float dz1 = (id1 != 1u && !b1) ? (eyeDepth(q1) - z) : 0.0;
            float dz2 = (id2 != 1u && !b2) ? (eyeDepth(q2) - z) : 0.0;
            // Opposite-side asymmetry check: a true occlusion step jumps on ONE side only;
            // a smooth convex sphere apex drops symmetrically on BOTH sides!
            float asymJump = max(dz1 - max(dz2, 0.0) * 0.85, dz2 - max(dz1, 0.0) * 0.85);
            maxJump = max(maxJump, asymJump);
          }
        }
      }
      silInk = smoothstep(jumpThr * 0.85, jumpThr * 2.2, maxJump) * outline;
    }
  }

  if (idOutline > 0.0 && !isBg && !isSlice && id > 1u) {
    float rad = max(1.0, width * 0.85);
    float hit = 0.0;
    for (int i = 0; i < 8; i++) {
      float a = float(i) * 0.78539816;
      ivec2 off = ivec2(round(vec2(cos(a), sin(a)) * rad));
      uint idQ = fetchId(ip + off);
      if (idQ == id || idQ <= 1u) continue;
      float zq = eyeDepth(fetchDep(ip + off));
      // One-sided Goodsell tie-breaker: closer surface (or higher ID on tie) receives the crisp seam
      if (z < zq - 1e-4 || (abs(z - zq) <= 1e-4 && id > idQ)) {
        hit = 1.0;
        break;
      }
    }
    subInk = hit * idOutline;
  }

  float ink = max(silInk, subInk);
  if (ink > 0.0) {
    if (isBg) {
      // Premultiplied ink over potentially transparent background
      vec3 premul = rgbLin * outA * (1.0 - ink) + inkLin * ink;
      outA = outA * (1.0 - ink) + ink;
      rgbLin = outA > 1e-4 ? premul / outA : inkLin;
    } else {
      rgbLin = mix(rgbLin, inkLin, ink);
    }
  }

  // --- Fullscreen Single-Layer Fresnel Glass Composite (IsoNet2 Figs. 2d-h, 3b-d) ---
  if (hasGlass == 1 && glassOpacity > 0.001) {
    vec4 gc = texelFetch(glassCol, ip, 0);
    if (gc.a > 0.5) {
      vec4 gn = texelFetch(glassNrm, ip, 0);
      float ndv = max(gn.z, 0.08);
      float spec = gn.w;
      // ChimeraX single-layer optical thickness Fresnel: grazing edges thicken naturally!
      float gAlpha = 1.0 - pow(1.0 - clamp(glassOpacity, 0.01, 0.92), 1.0 / ndv);
      gAlpha = clamp(gAlpha, 0.0, 0.88);
      vec3 gRgb = gc.rgb + vec3(0.45 * spec);
      // Premultiplied over (works cleanly for both opaque and transparent backgrounds!)
      vec3 dstPremul = rgbLin * outA;
      vec3 outPremul = gRgb * gAlpha + dstPremul * (1.0 - gAlpha);
      outA = gAlpha + outA * (1.0 - gAlpha);
      rgbLin = outA > 1e-4 ? (outPremul / outA) : vec3(0.0);
    }
  }

  // Straight-alpha sRGB output (unpremultiplied in linear space BEFORE sRGB encoding -> zero dark halo!)
  outColor = vec4(linToSrgb(rgbLin), outA);
}`;

  // ---------- Startup 1-Frame D24 Self-Test (hardware sampler2DShadow PCF vs manualPCF) ----------

  function detectHardwareShadowPcf(gl) {
    try {
      const vs = gl.createShader(gl.VERTEX_SHADER);
      gl.shaderSource(vs, FULL_VERT);
      gl.compileShader(vs);
      const fs = gl.createShader(gl.FRAGMENT_SHADER);
      gl.shaderSource(fs, `#version 300 es
precision highp float;
uniform highp sampler2DShadow s;
out vec4 o;
void main() {
  float a = texture(s, vec3(0.5, 0.5, 0.25)); // expected 1.0 (0.25 <= 0.5)
  float b = texture(s, vec3(0.5, 0.5, 0.75)); // expected 0.0 (0.75 > 0.5)
  o = vec4(a, b, 0.0, 1.0);
}`);
      gl.compileShader(fs);
      if (!gl.getShaderParameter(fs, gl.COMPILE_STATUS)) {
        gl.deleteShader(vs); gl.deleteShader(fs);
        return false;
      }
      const prog = gl.createProgram();
      gl.attachShader(prog, vs); gl.attachShader(prog, fs);
      gl.linkProgram(prog);
      gl.deleteShader(vs); gl.deleteShader(fs);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
        gl.deleteProgram(prog);
        return false;
      }

      const dTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, dTex);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT24, 4, 4);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_FUNC, gl.LEQUAL);

      const fboD = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fboD);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, dTex, 0);
      gl.viewport(0, 0, 4, 4);
      gl.clearDepth(0.5);
      gl.clear(gl.DEPTH_BUFFER_BIT);

      const cTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, cTex);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, 2, 2);
      const fboC = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fboC);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, cTex, 0);
      gl.viewport(0, 0, 2, 2);
      gl.disable(gl.DEPTH_TEST);
      gl.useProgram(prog);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, dTex);
      gl.uniform1i(gl.getUniformLocation(prog, "s"), 0);
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      const px = new Uint8Array(4);
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);

      gl.bindVertexArray(null);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.deleteVertexArray(vao);
      gl.deleteFramebuffer(fboC);
      gl.deleteFramebuffer(fboD);
      gl.deleteTexture(cTex);
      gl.deleteTexture(dTex);
      gl.deleteProgram(prog);
      gl.clearDepth(1.0);
      return px[0] > 200 && px[1] < 55;
    } catch (_) {
      return false;
    }
  }

  // ---------- 64-Direction Directional-AABB Multishadow AO Atlas ----------

  class MultishadowAtlas {
    constructor(gl, hwShadowPcf) {
      this.gl = gl;
      this.hwPcf = hwShadowPcf;
      this.size = 0; // 1024 or 2048
      this.tex = null;
      this.fbo = null;
      this.ubo = gl.createBuffer();
      this.uboData = new Float32Array(64 * 16 + 64 * 4); // 5120 bytes
      gl.bindBuffer(gl.UNIFORM_BUFFER, this.ubo);
      gl.bufferData(gl.UNIFORM_BUFFER, this.uboData.byteLength, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.UNIFORM_BUFFER, null);
      this.dirtyKey = "";
      this.lightVPs = [];
    }

    ensureSize(atlasPx) {
      const gl = this.gl;
      if (this.size === atlasPx && this.tex) return;
      const prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING);
      this.free();
      this.tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, this.tex);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT24, atlasPx, atlasPx);
      if (this.hwPcf) {
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_FUNC, gl.LEQUAL);
      } else {
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.NONE);
      }
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.bindTexture(gl.TEXTURE_2D, null);

      this.fbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.tex, 0);
      gl.drawBuffers([gl.NONE]);
      gl.readBuffer(gl.NONE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo);
      this.size = atlasPx;
      this.dirtyKey = "";
    }

    /// Computes per-direction AABB-fitted orthographic light matrices and bakes all 64 tiles.
    bake(scene, o, atlasPx, cacheKey) {
      this.ensureSize(atlasPx);
      if (this.dirtyKey === cacheKey) return;
      const gl = this.gl;
      const tilePx = atlasPx >> 3;
      const [wx0, wy0, wz0, wx1, wy1, wz1] = scene.activeWorldBounds(o);
      const corners = [];
      for (let i = 0; i < 8; i++) {
        corners.push([i & 1 ? wx1 : wx0, i & 2 ? wy1 : wy0, i & 4 ? wz1 : wz0]);
      }

      this.lightVPs = [];
      for (let i = 0; i < 64; i++) {
        const L = FIB64[i]; // unit direction TOWARDS light
        const ref = Math.abs(L[1]) > 0.92 ? [1, 0, 0] : [0, 1, 0];
        let rx = ref[1] * L[2] - ref[2] * L[1];
        let ry = ref[2] * L[0] - ref[0] * L[2];
        let rz = ref[0] * L[1] - ref[1] * L[0];
        const rl = Math.hypot(rx, ry, rz) || 1;
        rx /= rl; ry /= rl; rz /= rl;
        const ux = L[1] * rz - L[2] * ry;
        const uy = L[2] * rx - L[0] * rz;
        const uz = L[0] * ry - L[1] * rx;

        let xLo = Infinity, xHi = -Infinity;
        let yLo = Infinity, yHi = -Infinity;
        let zLo = Infinity, zHi = -Infinity;
        for (const p of corners) {
          const px = p[0] * rx + p[1] * ry + p[2] * rz;
          const py = p[0] * ux + p[1] * uy + p[2] * uz;
          // Camera looks along -L -> eye-space Z = +dot(p, L)
          const pz = p[0] * L[0] + p[1] * L[1] + p[2] * L[2];
          if (px < xLo) xLo = px; if (px > xHi) xHi = px;
          if (py < yLo) yLo = py; if (py > yHi) yHi = py;
          if (pz < zLo) zLo = pz; if (pz > zHi) zHi = pz;
        }
        const mx = Math.max(1e-3, (xHi - xLo) * 0.04);
        const my = Math.max(1e-3, (yHi - yLo) * 0.04);
        const mz = Math.max(1e-3, (zHi - zLo) * 0.06);
        const view = new Float32Array([
          rx, ux, L[0], 0,
          ry, uy, L[1], 0,
          rz, uz, L[2], 0,
          0, 0, 0, 1,
        ]);
        // In GL eye space looking along -L, near = -(zHi + mz), far = -(zLo - mz)
        const proj = orthoBounds(xLo - mx, xHi + mx, yLo - my, yHi + my, -(zHi + mz), -(zLo - mz));
        const vp = mulMat4(proj, view);
        this.lightVPs.push(vp);
        this.uboData.set(vp, i * 16);

        const texelWorld = Math.max(xHi - xLo + 2 * mx, yHi - yLo + 2 * my) / tilePx;
        const nBias = texelWorld * 1.45;
        this.uboData[64 * 16 + i * 4 + 0] = L[0];
        this.uboData[64 * 16 + i * 4 + 1] = L[1];
        this.uboData[64 * 16 + i * 4 + 2] = L[2];
        this.uboData[64 * 16 + i * 4 + 3] = nBias;
      }

      gl.bindBuffer(gl.UNIFORM_BUFFER, this.ubo);
      gl.bufferSubData(gl.UNIFORM_BUFFER, 0, this.uboData);
      gl.bindBuffer(gl.UNIFORM_BUFFER, null);

      // Render all 64 depth tiles into the single D24 atlas
      const prevFbo = gl.getParameter(gl.FRAMEBUFFER_BINDING);
      const prevVp = gl.getParameter(gl.VIEWPORT);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
      gl.viewport(0, 0, atlasPx, atlasPx);
      gl.colorMask(false, false, false, false);
      gl.depthMask(true);
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LESS);
      gl.enable(gl.POLYGON_OFFSET_FILL);
      gl.polygonOffset(1.4, 2.0);
      gl.clearDepth(1.0);
      gl.clear(gl.DEPTH_BUFFER_BIT);

      for (let i = 0; i < 64; i++) {
        const tx = (i & 7) * tilePx;
        const ty = (i >> 3) * tilePx;
        gl.viewport(tx, ty, tilePx, tilePx);
        scene.drawDepthCasters(this.lightVPs[i], o, true);
      }

      gl.disable(gl.POLYGON_OFFSET_FILL);
      gl.colorMask(true, true, true, true);
      gl.bindFramebuffer(gl.FRAMEBUFFER, prevFbo);
      gl.viewport(prevVp[0], prevVp[1], prevVp[2], prevVp[3]);
      this.dirtyKey = cacheKey;
    }

    invalidate() {
      this.dirtyKey = "";
    }

    free() {
      const gl = this.gl;
      if (this.fbo) gl.deleteFramebuffer(this.fbo);
      if (this.tex) gl.deleteTexture(this.tex);
      this.fbo = this.tex = null;
      this.size = 0;
      this.dirtyKey = "";
    }

    dispose() {
      this.free();
      if (this.ubo) this.gl.deleteBuffer(this.ubo);
      this.ubo = null;
    }
  }

  // ---------- Legacy parsers (100% preserved for backward compatibility) ----------

  /// Parses the reply of `labels_surfaces` (see Surfaces::encode).
  function parse(buf) {
    const dv = new DataView(buf);
    const [w, h, d, nObj, nVert, nTri] = [0, 4, 8, 12, 16, 20].map((o) => dv.getUint32(o, true));
    const objects = [];
    let off = 24;
    for (let i = 0; i < nObj; i++, off += 32) {
      const u = (k) => dv.getUint32(off + k * 4, true);
      objects.push({ label: u(0), firstTri: u(1), tris: u(2), seed: [u(3), u(4), u(5)], pixels: u(6) });
    }
    const pos = new Float32Array(buf, off, nVert * 3);
    off += nVert * 12;
    const nrm = new Int8Array(buf, off, nVert * 4);
    off += nVert * 4;
    const tri = new Uint32Array(buf, off, nTri * 3);
    return { dims: [w, h, d], objects, pos, nrm, tri };
  }

  /// Parses the reply of `pdb_overlay_mesh` v1 OR `molecule_mesh` TMVM v2!
  function parseMolecules(buf) {
    const dv = new DataView(buf);
    if (buf.byteLength >= 64 && dv.getUint32(0, true) === TMVM_MAGIC) {
      const m = parseTmvm(buf);
      return {
        ...m,
        name: m.meta.name || "molecule.pdb",
        nResidues: m.meta.nResidues || 0,
        nAtoms: m.meta.nAtoms || 0,
        inBounds: 1,
        chains: m.meta.chains || [],
        molToPixel: m.meta.molToPixel ? new Float32Array(m.meta.molToPixel) : IDENTITY_MAT4.slice(),
        molNormalMat: m.meta.molNormalMat ? new Float32Array(m.meta.molNormalMat) : IDENTITY_MAT3.slice(),
        apix: m.meta.apixA || [1, 1, 1],
      };
    }
    const [w, h, d, , nVert, nTri, metaLen] = [0, 4, 8, 12, 16, 20, 24].map((o) => dv.getUint32(o, true));
    const metaBytes = new Uint8Array(buf, 28, metaLen);
    const meta = JSON.parse(new TextDecoder().decode(metaBytes));
    let off = 28 + ((metaLen + 3) & ~3);
    const pos = new Float32Array(buf, off, nVert * 3);
    off += nVert * 12;
    const nrm = new Int8Array(buf, off, nVert * 4);
    off += nVert * 4;
    const tri = new Uint32Array(buf, off, nTri * 3);
    return {
      isTmvm: false,
      dims: [w, h, d],
      name: meta.name || "molecule.pdb",
      nResidues: meta.nResidues || 0,
      inBounds: meta.inBounds || 0,
      chains: meta.chains || [],
      pos, nrm, tri,
    };
  }

  // ---------- SurfaceScene: unified WebGL2 publication scene ----------

  class SurfaceScene {
    constructor(gl) {
      this.gl = gl;
      const sh = (type, src) => {
        const s = gl.createShader(type);
        gl.shaderSource(s, src);
        gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
        return s;
      };
      const link = (vs, fs) => {
        const p = gl.createProgram();
        const vsh = sh(gl.VERTEX_SHADER, vs), fsh = sh(gl.FRAGMENT_SHADER, fs);
        gl.attachShader(p, vsh);
        gl.attachShader(p, fsh);
        gl.linkProgram(p);
        gl.deleteShader(vsh);
        gl.deleteShader(fsh);
        if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
        return p;
      };

      // Startup 1-frame D24 hardware PCF self-test
      this.hwShadowPcf = detectHardwareShadowPcf(gl);
      this.shadowAtlas = new MultishadowAtlas(gl, this.hwShadowPcf);

      const fragDirect = buildMeshFrag(false, this.hwShadowPcf);
      const fragMrt = buildMeshFrag(true, this.hwShadowPcf);

      this.meshDirect = link(MESH_VERT, fragDirect);
      this.meshMrt = link(MESH_VERT, fragMrt);
      this.meshDepth = link(DEPTH_VERT, DEPTH_FRAG);
      this.meshGlass = link(MESH_VERT, GLASS_GBUF_FRAG);

      this.sphereDirect = link(SPHERE_VERT, fragDirect);
      this.sphereMrt = link(SPHERE_VERT, fragMrt);
      this.sphereDepth = link(SPHERE_DEPTH_VERT, DEPTH_FRAG);

      this.sliceDirect = link(SLICE_VERT, buildSliceFrag(false));
      this.sliceMrt = link(SLICE_VERT, buildSliceFrag(true));

      // Bind ShadowBlock UBO to binding point 1 on all beauty programs
      for (const prog of [this.meshDirect, this.meshMrt, this.sphereDirect, this.sphereMrt]) {
        const idx = gl.getUniformBlockIndex(prog, "ShadowBlock");
        if (idx !== gl.INVALID_INDEX) gl.uniformBlockBinding(prog, idx, 1);
      }

      const grab = (p, names) => {
        const u = {};
        for (const k of names) u[k] = gl.getUniformLocation(p, k);
        return u;
      };
      const MESH_U = [
        "viewProj", "dims", "extent", "isMol", "molToPixel", "molNormalMat", "useVertCol", "apix",
        "color", "colorMode", "zoneLut", "scalLut", "scalRange", "clipMin", "clipMax",
        "eye", "ortho", "glow", "pickPass", "pickColor", "linearOut",
        "ao", "aoMode", "aoDirs", "atlasTilePx", "keyLight", "fillLight", "ambient", "gloss", "depthBias",
        "shadowAtlas", "labels", "lut", "labDims", "regionKind", "regionBase",
      ];
      this.umDirect = grab(this.meshDirect, MESH_U);
      this.umMrt = grab(this.meshMrt, MESH_U);
      this.umDepth = grab(this.meshDepth, ["viewProj", "dims", "extent", "isMol", "molToPixel", "clipMin", "clipMax"]);
      this.umGlass = grab(this.meshGlass, ["viewProj", "dims", "extent", "isMol", "molToPixel", "molNormalMat", "useVertCol", "color", "colorMode", "zoneLut", "scalLut", "scalRange", "clipMin", "clipMax", "eye", "ortho"]);
      this.uspDirect = grab(this.sphereDirect, MESH_U);
      this.uspMrt = grab(this.sphereMrt, MESH_U);
      this.uspDepth = grab(this.sphereDepth, ["viewProj", "dims", "extent", "molToPixel", "apix", "clipMin", "clipMax"]);

      const SLICE_U = ["viewProj", "extent", "z", "vol", "remap", "window", "pickPass", "linearOut"];
      this.usDirect = grab(this.sliceDirect, SLICE_U);
      this.usMrt = grab(this.sliceMrt, SLICE_U);

      this.emptyVao = gl.createVertexArray();
      this.vao = gl.createVertexArray();
      this.buffers = [];
      this.data = null; // legacy segmentation surfaces

      this.isoVao = gl.createVertexArray();
      this.isoBuffers = [];
      this.isoData = null; // TMVM v2 raw-density isosurface
      this.isoVersion = 0;

      this.molVao = gl.createVertexArray();
      this.molBuffers = [];
      this.molData = null; // v1 or TMVM v2 molecule
      this.molInstances = null; // optional multi-instance array [{ molToPixel, molNormalMat, score, status, pickId }]
      this.molVersion = 0;

      // Instanced icospheres for SPH molecules (beauty: 80/320 tri; shadow: 20 tri inscribed cos 37.38°)
      this.icoBeautyHi = buildIcosphere(2, 1.0);
      this.icoBeautyLo = buildIcosphere(1, 1.0);
      this.icoShadow = buildIcosphere(0, 0.79465);
      this.sphereBeautyVao = gl.createVertexArray();
      this.sphereShadowVao = gl.createVertexArray();
      this.sphereBuffers = [];
      this.sphereBeautyTriCount = 0;

      // Zone palette (256x256 SRGB8_ALPHA8) & continuous scalar colormap (256x1 SRGB8_ALPHA8)
      this.zoneLutTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, this.zoneLutTex);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.SRGB8_ALPHA8, 256, 256);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

      this.scalLutTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, this.scalLutTex);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.SRGB8_ALPHA8, 256, 1);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.bindTexture(gl.TEXTURE_2D, null);
      this.setColormap("viridis");

      this.pickFbo = null;
      this.meshVersion = 0;
    }

    setColormap(name) {
      const gl = this.gl;
      const rgba = buildColormapLut(name);
      gl.bindTexture(gl.TEXTURE_2D, this.scalLutTex);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 256, 1, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
      gl.bindTexture(gl.TEXTURE_2D, null);
    }

    uploadZonePalette(zones, fallbackRgb = [214, 210, 202]) {
      const gl = this.gl;
      const table = new Uint8Array(256 * 256 * 4);
      for (let i = 0; i < 65536; i++) {
        table[i * 4 + 0] = fallbackRgb[0];
        table[i * 4 + 1] = fallbackRgb[1];
        table[i * 4 + 2] = fallbackRgb[2];
        table[i * 4 + 3] = 255;
      }
      if (zones) {
        for (const z of zones) {
          const id = z.id & 0xffff;
          const rgb = z.rgb || fallbackRgb;
          table[id * 4 + 0] = rgb[0];
          table[id * 4 + 1] = rgb[1];
          table[id * 4 + 2] = rgb[2];
          table[id * 4 + 3] = 255;
        }
      }
      gl.bindTexture(gl.TEXTURE_2D, this.zoneLutTex);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 256, 256, gl.RGBA, gl.UNSIGNED_BYTE, table);
      gl.bindTexture(gl.TEXTURE_2D, null);
    }

    /// Raw-density `TMVM` v2 isosurface from `parseTmvm`, or null.
    setIsoMesh(m) {
      const gl = this.gl;
      this.isoBuffers.forEach((b) => gl.deleteBuffer(b));
      this.isoBuffers = [];
      this.isoData = m;
      this.isoVersion++;
      this.shadowAtlas.invalidate();
      if (!m || !m.pos || !m.pos.length) return;

      gl.bindVertexArray(this.isoVao);
      const pushBuf = (data, target = gl.ARRAY_BUFFER) => {
        const b = gl.createBuffer();
        gl.bindBuffer(target, b);
        gl.bufferData(target, data, gl.STATIC_DRAW);
        this.isoBuffers.push(b);
        return b;
      };
      pushBuf(m.pos);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);

      pushBuf(m.nrm);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 4, gl.SHORT, true, 8, 0);

      if (m.col && m.col.length) {
        pushBuf(m.col);
        gl.enableVertexAttribArray(2);
        gl.vertexAttribPointer(2, 4, gl.UNSIGNED_BYTE, true, 4, 0);
      } else {
        gl.disableVertexAttribArray(2);
        gl.vertexAttrib4f(2, 1, 1, 1, 1);
      }

      if (m.zone && m.zone.length) {
        pushBuf(m.zone);
        gl.enableVertexAttribArray(3);
        gl.vertexAttribIPointer(3, 1, gl.UNSIGNED_SHORT, 2, 0);
      } else {
        gl.disableVertexAttribArray(3);
        gl.vertexAttribI4ui(3, 0, 0, 0, 0);
      }

      if (m.scal && m.scal.length) {
        pushBuf(m.scal);
        gl.enableVertexAttribArray(4);
        gl.vertexAttribPointer(4, 1, gl.FLOAT, false, 4, 0);
      } else {
        gl.disableVertexAttribArray(4);
        gl.vertexAttrib1f(4, 0);
      }

      pushBuf(m.tri, gl.ELEMENT_ARRAY_BUFFER);
      gl.bindVertexArray(null);

      if (m.meta) this.uploadZonePalette(m.meta.zones, m.meta.otherRgb || [214, 210, 202]);
    }

    /// Updates molecule rigid transform (`molToPixel` + `molNormalMat`) in-place after `fitmap` — ZERO re-meshing!
    setMoleculeTransform(molToPixel, molNormalMat) {
      if (!this.molData || !this.molData.isTmvm) return;
      this.molData.molToPixel = new Float32Array(molToPixel);
      this.molData.molNormalMat = new Float32Array(molNormalMat);
      this.molInstances = null;
      this.molVersion++;
      this.shadowAtlas.invalidate();
    }

    /// Sets multi-instance docked poses for the active TMVM v2 molecule (shared VBOs, zero re-meshing!).
    /// Pass `null` or `[]` to fall back to single-copy `molData.molToPixel`.
    setMoleculeInstances(instances) {
      if (!instances || !instances.length) {
        this.molInstances = null;
      } else {
        this.molInstances = instances.map((inst, idx) => ({
          id: inst.id ?? idx,
          molToPixel: inst.molToPixel instanceof Float32Array ? inst.molToPixel : new Float32Array(inst.molToPixel),
          molNormalMat: inst.molNormalMat instanceof Float32Array ? inst.molNormalMat : new Float32Array(inst.molNormalMat),
          score: Number.isFinite(inst.score) ? inst.score : 0.0,
          status: inst.status || "exploratory_candidate",
          pickId: (inst.pickId ?? (idx + 1)) & 0x7fffff,
        }));
      }
      this.molVersion++;
      this.shadowAtlas.invalidate();
    }

    /// Resolves visible molecule instances (applying optional zero-latency score/tier filters).
    activeMolInstances(o) {
      const mol = this.molData;
      if (!mol) return [];
      if (this.molInstances && this.molInstances.length > 0 && mol.isTmvm) {
        const minScore = Number.isFinite(o.molMinScore) ? o.molMinScore : -Infinity;
        const hideSchem = o.molShowSchematic === false;
        const out = [];
        for (const inst of this.molInstances) {
          if (inst.score < minScore) continue;
          if (hideSchem && inst.status === "schematic_placement_only") continue;
          out.push(inst);
        }
        return out;
      }
      return [{
        id: 0,
        molToPixel: mol.isTmvm ? mol.molToPixel : IDENTITY_MAT4,
        molNormalMat: mol.isTmvm ? mol.molNormalMat : IDENTITY_MAT3,
        score: 1.0,
        status: "single",
        pickId: 1,
      }];
    }

    /// Molecular mesh from `parseMolecules` (v1 or TMVM v2 Cartoon / Tube / Spheres), or null.
    setMolecules(m) {
      const gl = this.gl;
      this.molBuffers.forEach((b) => gl.deleteBuffer(b));
      this.molBuffers = [];
      this.sphereBuffers.forEach((b) => gl.deleteBuffer(b));
      this.sphereBuffers = [];
      this.molData = m;
      this.molInstances = null;
      this.molVersion++;
      this.shadowAtlas.invalidate();
      if (!m) return;

      // Triangle mesh (v1 tubes, or v2 Cartoon / Tube)
      if (m.pos && m.pos.length && m.tri && m.tri.length) {
        gl.bindVertexArray(this.molVao);
        const pushBuf = (data, target = gl.ARRAY_BUFFER) => {
          const b = gl.createBuffer();
          gl.bindBuffer(target, b);
          gl.bufferData(target, data, gl.STATIC_DRAW);
          this.molBuffers.push(b);
          return b;
        };
        pushBuf(m.pos);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);

        pushBuf(m.nrm);
        gl.enableVertexAttribArray(1);
        if (m.isTmvm) gl.vertexAttribPointer(1, 4, gl.SHORT, true, 8, 0);
        else gl.vertexAttribPointer(1, 4, gl.BYTE, true, 4, 0);

        if (m.isTmvm && m.col && m.col.length) {
          pushBuf(m.col);
          gl.enableVertexAttribArray(2);
          gl.vertexAttribPointer(2, 4, gl.UNSIGNED_BYTE, true, 4, 0);
        } else {
          gl.disableVertexAttribArray(2);
          gl.vertexAttrib4f(2, 1, 1, 1, 1);
        }

        if (m.isTmvm && m.zone && m.zone.length) {
          pushBuf(m.zone);
          gl.enableVertexAttribArray(3);
          gl.vertexAttribIPointer(3, 1, gl.UNSIGNED_SHORT, 2, 0);
        } else {
          gl.disableVertexAttribArray(3);
          gl.vertexAttribI4ui(3, 0, 0, 0, 0);
        }
        gl.disableVertexAttribArray(4);
        gl.vertexAttrib1f(4, 0);

        pushBuf(m.tri, gl.ELEMENT_ARRAY_BUFFER);
        gl.bindVertexArray(null);
      }

      // Instanced spheres (v2 SPH)
      if (m.isTmvm && m.sph && m.sph.count > 0) {
        const beautyGeo = m.sph.count > 40000 ? this.icoBeautyLo : this.icoBeautyHi;
        this.sphereBeautyTriCount = beautyGeo.nTris;
        const pushSp = (data, target = gl.ARRAY_BUFFER) => {
          const b = gl.createBuffer();
          gl.bindBuffer(target, b);
          gl.bufferData(target, data, gl.STATIC_DRAW);
          this.sphereBuffers.push(b);
          return b;
        };
        const instPosRad = pushSp(m.sph.posRad);
        const instCol = pushSp(m.sph.rgba);
        const instZone = pushSp(m.sph.zone);

        // Beauty instanced VAO
        gl.bindVertexArray(this.sphereBeautyVao);
        pushSp(beautyGeo.pos);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);
        gl.vertexAttribDivisor(0, 0);

        gl.bindBuffer(gl.ARRAY_BUFFER, instPosRad);
        gl.enableVertexAttribArray(1);
        gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 16, 0);
        gl.vertexAttribDivisor(1, 1);

        gl.bindBuffer(gl.ARRAY_BUFFER, instCol);
        gl.enableVertexAttribArray(2);
        gl.vertexAttribPointer(2, 4, gl.UNSIGNED_BYTE, true, 4, 0);
        gl.vertexAttribDivisor(2, 1);

        gl.bindBuffer(gl.ARRAY_BUFFER, instZone);
        gl.enableVertexAttribArray(3);
        gl.vertexAttribIPointer(3, 1, gl.UNSIGNED_SHORT, 2, 0);
        gl.vertexAttribDivisor(3, 1);

        pushSp(beautyGeo.idx, gl.ELEMENT_ARRAY_BUFFER);

        // Inscribed 20-tri shadow caster instanced VAO
        gl.bindVertexArray(this.sphereShadowVao);
        pushSp(this.icoShadow.pos);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);
        gl.vertexAttribDivisor(0, 0);

        gl.bindBuffer(gl.ARRAY_BUFFER, instPosRad);
        gl.enableVertexAttribArray(1);
        gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 16, 0);
        gl.vertexAttribDivisor(1, 1);

        pushSp(this.icoShadow.idx, gl.ELEMENT_ARRAY_BUFFER);
        gl.bindVertexArray(null);
      }
    }

    /// Legacy segmentation surface mesh from `parse`, or null.
    setMesh(m) {
      const gl = this.gl;
      this.buffers.forEach((b) => gl.deleteBuffer(b));
      this.buffers = [];
      this.data = m;
      this.meshVersion++;
      this.shadowAtlas.invalidate();
      if (!m) return;
      gl.bindVertexArray(this.vao);
      const pushBuf = (data, target = gl.ARRAY_BUFFER) => {
        const b = gl.createBuffer();
        gl.bindBuffer(target, b);
        gl.bufferData(target, data, gl.STATIC_DRAW);
        this.buffers.push(b);
        return b;
      };
      pushBuf(m.pos);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);

      pushBuf(m.nrm);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 4, gl.BYTE, true, 4, 0);

      gl.disableVertexAttribArray(2);
      gl.vertexAttrib4f(2, 1, 1, 1, 1);
      gl.disableVertexAttribArray(3);
      gl.vertexAttribI4ui(3, 0, 0, 0, 0);
      gl.disableVertexAttribArray(4);
      gl.vertexAttrib1f(4, 0);

      pushBuf(m.tri, gl.ELEMENT_ARRAY_BUFFER);
      gl.bindVertexArray(null);
    }

    /// Computes tight active world-space AABB [x0,y0,z0, x1,y1,z1] for the visible shadow casters,
    /// giving 5x-10x sharper 64-dir shadow texels on ROIs and zoomed molecular complexes!
    activeWorldBounds(o) {
      const ext = o.extent;
      const cMin = o.clipMin || [0, 0, 0];
      const cMax = o.clipMax || [1, 1, 1];
      const box = [
        (cMin[0] - 0.5) * 2 * ext[0], (0.5 - cMax[1]) * 2 * ext[1], (0.5 - cMax[2]) * 2 * ext[2],
        (cMax[0] - 0.5) * 2 * ext[0], (0.5 - cMin[1]) * 2 * ext[1], (0.5 - cMin[2]) * 2 * ext[2],
      ];
      const isoIsGlass = !!(o.glassOpacity && o.glassOpacity > 0.001 && this.isoData);
      const hasIso = !!(this.isoData && this.isoData.nTri > 0 && !isoIsGlass && o.showIso !== false);
      const hasSeg = !!(this.data && this.data.objects.length && o.showSeg !== false);
      const hasMol = !!(this.molData && o.showMolecules !== false);

      let px0 = Infinity, py0 = Infinity, pz0 = Infinity;
      let px1 = -Infinity, py1 = -Infinity, pz1 = -Infinity;
      let dims = null;
      const expand = (x, y, z, r = 0) => {
        if (x - r < px0) px0 = x - r; if (x + r > px1) px1 = x + r;
        if (y - r < py0) py0 = y - r; if (y + r > py1) py1 = y + r;
        if (z - r < pz0) pz0 = z - r; if (z + r > pz1) pz1 = z + r;
      };
      if (hasIso && this.isoData.meta && this.isoData.meta.roi) {
        const r = this.isoData.meta.roi;
        dims = this.isoData.dims;
        expand(r[0], r[1], r[2]); expand(r[3], r[4], r[5]);
      } else if (hasSeg) {
        return box;
      }
      if (hasMol && this.molData.isTmvm) {
        const mol = this.molData;
        dims = dims || mol.dims;
        const m = mol.molToPixel;
        const xf = (x, y, z, r) => {
          const tx = m[0] * x + m[4] * y + m[8] * z + m[12];
          const ty = m[1] * x + m[5] * y + m[9] * z + m[13];
          const tz = m[2] * x + m[6] * y + m[10] * z + m[14];
          expand(tx, ty, tz, r);
        };
        if (mol.sph && mol.sph.count > 0) {
          const pr = mol.sph.posRad;
          const invA = 1 / Math.max(1e-4, (mol.apix && mol.apix[0]) || 1);
          for (let i = 0; i < mol.sph.count; i++) {
            xf(pr[i * 4], pr[i * 4 + 1], pr[i * 4 + 2], pr[i * 4 + 3] * invA);
          }
        } else if (mol.pos && mol.pos.length) {
          const step = Math.max(1, Math.floor((mol.pos.length / 3) / 16000));
          for (let i = 0; i < mol.pos.length; i += step * 3) {
            xf(mol.pos[i], mol.pos[i + 1], mol.pos[i + 2], 1);
          }
        }
      }
      if (!dims || !(px1 > px0)) return box;
      const toW = (px, py, pz) => [
        (px / dims[0] - 0.5) * 2 * ext[0],
        (0.5 - py / dims[1]) * 2 * ext[1],
        (0.5 - pz / dims[2]) * 2 * ext[2],
      ];
      const a = toW(px0, py1, pz1);
      const b = toW(px1, py0, pz0);
      return [
        Math.max(box[0], Math.min(a[0], b[0])),
        Math.max(box[1], Math.min(a[1], b[1])),
        Math.max(box[2], Math.min(a[2], b[2])),
        Math.min(box[3], Math.max(a[0], b[0])),
        Math.min(box[4], Math.max(a[1], b[1])),
        Math.min(box[5], Math.max(a[2], b[2])),
      ];
    }

    /// Draws all opaque shadow/depth casters with `vp` (excluding translucent glass envelope!).
    /// `forShadow = true` uses inscribed 20-tri spheres to avoid self-shadowing; `false` uses exact beauty spheres for depth prepass!
    drawDepthCasters(vp, o, forShadow = false) {
      const gl = this.gl;
      const cMin = o.clipMin || [0, 0, 0];
      const cMax = o.clipMax || [1, 1, 1];
      const clipActive = cMin[0] > 0.001 || cMin[1] > 0.001 || cMin[2] > 0.001 || cMax[0] < 0.999 || cMax[1] < 0.999 || cMax[2] < 0.999;
      const molClipMin = clipActive ? cMin : [-1e6, -1e6, -1e6];
      const molClipMax = clipActive ? cMax : [1e6, 1e6, 1e6];
      const isoIsGlass = !!(o.glassOpacity && o.glassOpacity > 0.001 && this.isoData);

      // 1. Raw-density isosurface (when opaque, i.e., not in glass mode)
      const iso = this.isoData;
      if (iso && iso.nTri > 0 && !isoIsGlass && o.showIso !== false) {
        const dr = visibleDrawRanges(iso.ctab, iso.nTri, o.isoDustFilter);
        if (dr.ranges.length) {
          gl.useProgram(this.meshDepth);
          gl.bindVertexArray(this.isoVao);
          gl.uniformMatrix4fv(this.umDepth.viewProj, false, vp);
          gl.uniform3fv(this.umDepth.dims, iso.dims);
          gl.uniform3fv(this.umDepth.extent, o.extent);
          gl.uniform1i(this.umDepth.isMol, 0);
          gl.uniformMatrix4fv(this.umDepth.molToPixel, false, IDENTITY_MAT4);
          gl.uniform3fv(this.umDepth.clipMin, cMin);
          gl.uniform3fv(this.umDepth.clipMax, cMax);
          for (const r of dr.ranges) {
            gl.drawElements(gl.TRIANGLES, r.tris * 3, gl.UNSIGNED_INT, r.firstTri * 12);
          }
        }
      }

      // 2. Legacy segmentation surfaces
      const m = this.data;
      if (m && m.objects.length && o.showSeg !== false) {
        gl.useProgram(this.meshDepth);
        gl.bindVertexArray(this.vao);
        gl.uniformMatrix4fv(this.umDepth.viewProj, false, vp);
        gl.uniform3fv(this.umDepth.dims, m.dims);
        gl.uniform3fv(this.umDepth.extent, o.extent);
        gl.uniform1i(this.umDepth.isMol, 0);
        gl.uniformMatrix4fv(this.umDepth.molToPixel, false, IDENTITY_MAT4);
        gl.uniform3fv(this.umDepth.clipMin, cMin);
        gl.uniform3fv(this.umDepth.clipMax, cMax);
        for (let i = 0; i < m.objects.length; i++) {
          const ob = m.objects[i];
          if (!ob.tris || !o.colorOf(i)) continue;
          gl.drawElements(gl.TRIANGLES, ob.tris * 3, gl.UNSIGNED_INT, ob.firstTri * 12);
        }
      }

      // 3. Molecule triangles & spheres (single OR multi-instance docked copies — identical depth/shadow pass!)
      const mol = this.molData;
      if (mol && o.showMolecules !== false) {
        const insts = this.activeMolInstances(o);
        if (insts.length && mol.pos && mol.pos.length && mol.tri && mol.tri.length) {
          gl.useProgram(this.meshDepth);
          gl.bindVertexArray(this.molVao);
          gl.uniformMatrix4fv(this.umDepth.viewProj, false, vp);
          gl.uniform3fv(this.umDepth.dims, mol.dims);
          gl.uniform3fv(this.umDepth.extent, o.extent);
          gl.uniform1i(this.umDepth.isMol, mol.isTmvm ? 1 : 0);
          gl.uniform3fv(this.umDepth.clipMin, molClipMin);
          gl.uniform3fv(this.umDepth.clipMax, molClipMax);
          for (const inst of insts) {
            gl.uniformMatrix4fv(this.umDepth.molToPixel, false, mol.isTmvm ? inst.molToPixel : IDENTITY_MAT4);
            gl.drawElements(gl.TRIANGLES, mol.tri.length, gl.UNSIGNED_INT, 0);
          }
        }
        // 4. Instanced icospheres (`SPH`): inscribed 20-tri caster for shadows, exact beauty geometry for camera depth prepass!
        if (insts.length && mol.isTmvm && mol.sph && mol.sph.count > 0) {
          gl.useProgram(this.sphereDepth);
          gl.bindVertexArray(forShadow ? this.sphereShadowVao : this.sphereBeautyVao);
          gl.uniformMatrix4fv(this.uspDepth.viewProj, false, vp);
          gl.uniform3fv(this.uspDepth.dims, mol.dims);
          gl.uniform3fv(this.uspDepth.extent, o.extent);
          gl.uniform3fv(this.uspDepth.apix, mol.apix || [1, 1, 1]);
          gl.uniform3fv(this.uspDepth.clipMin, molClipMin);
          gl.uniform3fv(this.uspDepth.clipMax, molClipMax);
          const nTris = forShadow ? this.icoShadow.nTris : this.sphereBeautyTriCount;
          for (const inst of insts) {
            gl.uniformMatrix4fv(this.uspDepth.molToPixel, false, inst.molToPixel);
            gl.drawElementsInstanced(gl.TRIANGLES, nTris * 3, gl.UNSIGNED_SHORT, 0, mol.sph.count);
          }
        }
      }
      gl.bindVertexArray(null);
    }

    /// Ensures the 64-direction AO atlas is baked for the current geometry/clip/dust/extent.
    prepareShadowAtlas(o) {
      if (!(o.ao > 0) || o.pick) return false;
      const hasGeom = !!(
        (this.isoData && this.isoData.nTri > 0 && !(o.glassOpacity > 0.001) && o.showIso !== false) ||
        (this.data && this.data.objects.length && o.showSeg !== false) ||
        (this.molData && o.showMolecules !== false)
      );
      if (!hasGeom) return false;
      const atlasPx = o.exporting ? 2048 : 1024;
      const cMin = o.clipMin || [0, 0, 0];
      const cMax = o.clipMax || [1, 1, 1];
      const df = o.isoDustFilter || {};
      const key = [
        atlasPx, this.meshVersion, this.isoVersion, this.molVersion,
        o.extent.map((v) => v.toFixed(4)).join(","),
        cMin.map((v) => v.toFixed(3)).join(","),
        cMax.map((v) => v.toFixed(3)).join(","),
        df.metric || "size", (df.limit || 0).toFixed(2), (df.hidden || []).length,
        o.segCacheKey || "",
        o.glassOpacity > 0.001 ? "g" : "o",
        o.showIso === false ? 0 : 1,
        o.showSeg === false ? 0 : 1,
        o.showMolecules === false ? 0 : 1,
      ].join("|");
      this.shadowAtlas.bake(this, o, atlasPx, key);
      return true;
    }

    /// Draws the single-layer translucent glass envelope (raw-density isosurface) into the glass G-buffer.
    drawGlassEnvelope(o) {
      const gl = this.gl;
      const iso = this.isoData;
      if (!iso || !iso.nTri || o.showIso === false) return;
      const dr = visibleDrawRanges(iso.ctab, iso.nTri, o.isoDustFilter);
      if (!dr.ranges.length) return;
      const cMin = o.clipMin || [0, 0, 0];
      const cMax = o.clipMax || [1, 1, 1];
      gl.enable(gl.DEPTH_TEST);
      gl.depthMask(true);
      gl.depthFunc(gl.LESS);
      gl.useProgram(this.meshGlass);
      gl.bindVertexArray(this.isoVao);
      gl.uniformMatrix4fv(this.umGlass.viewProj, false, o.vp);
      gl.uniform3fv(this.umGlass.dims, iso.dims);
      gl.uniform3fv(this.umGlass.extent, o.extent);
      gl.uniform1i(this.umGlass.isMol, 0);
      gl.uniformMatrix4fv(this.umGlass.molToPixel, false, IDENTITY_MAT4);
      gl.uniformMatrix3fv(this.umGlass.molNormalMat, false, IDENTITY_MAT3);
      gl.uniform3fv(this.umGlass.clipMin, cMin);
      gl.uniform3fv(this.umGlass.clipMax, cMax);
      gl.uniform3fv(this.umGlass.eye, o.eye);
      gl.uniform1i(this.umGlass.ortho, o.ortho ? 1 : 0);

      const cm = this.isoColorMode(iso, o);
      gl.uniform1i(this.umGlass.colorMode, cm);
      gl.uniform1i(this.umGlass.useVertCol, cm === 1 ? 1 : 0);
      gl.uniform3fv(this.umGlass.color, srgbToLinear3(o.glassColor || [0.80, 0.86, 0.92]));
      const sr = (iso.meta && iso.meta.scalarRange) || [0, 1];
      gl.uniform2fv(this.umGlass.scalRange, sr);
      gl.activeTexture(gl.TEXTURE0 + 10);
      gl.bindTexture(gl.TEXTURE_2D, this.zoneLutTex);
      gl.uniform1i(this.umGlass.zoneLut, 10);
      gl.activeTexture(gl.TEXTURE0 + 11);
      gl.bindTexture(gl.TEXTURE_2D, this.scalLutTex);
      gl.uniform1i(this.umGlass.scalLut, 11);

      for (const r of dr.ranges) {
        gl.drawElements(gl.TRIANGLES, r.tris * 3, gl.UNSIGNED_INT, r.firstTri * 12);
      }
      gl.bindVertexArray(null);
    }

    isoColorMode(iso, o) {
      if (o.forceUniformIso) return 0;
      const mode = iso.meta && iso.meta.colorMode;
      if (mode === "scalar" || mode === "volume") return 3;
      if (mode === "labels" || mode === "pdb") return 2; // Zero-blend categorical zone LUT!
      if (iso.col && iso.col.length) return 1;
      return 0;
    }

    /// Draws the opaque scene (slice + raw-density iso + legacy seg + molecules) into the bound FBO.
    draw(o) {
      const gl = this.gl;
      const pick = o.pick ? 1 : 0;
      const mrt = !!o.mrt && !pick;
      const linearOut = mrt ? 1 : 0;
      const cMin = o.clipMin || [0, 0, 0];
      const cMax = o.clipMax || [1, 1, 1];
      const clipActive = cMin[0] > 0.001 || cMin[1] > 0.001 || cMin[2] > 0.001 || cMax[0] < 0.999 || cMax[1] < 0.999 || cMax[2] < 0.999;
      const molClipMin = clipActive ? cMin : [-1e6, -1e6, -1e6];
      const molClipMax = clipActive ? cMax : [1e6, 1e6, 1e6];
      const isoIsGlass = !!(o.glassOpacity && o.glassOpacity > 0.001 && this.isoData);

      // Bake 64-direction multishadow AO atlas before binding beauty target (cached across orbit!)
      const hasAtlas = !pick && o.ao > 0 && this.prepareShadowAtlas(o);
      const aoDirs = hasAtlas ? (o.quick ? 16 : 64) : 0;
      const tilePx = hasAtlas ? (this.shadowAtlas.size >> 3) : 128;

      gl.enable(gl.DEPTH_TEST);
      gl.depthMask(true);
      gl.depthFunc(gl.LESS);
      gl.clearDepth(1.0);
      gl.clear(gl.DEPTH_BUFFER_BIT);

      // Depth Prepass before 64-tap AO beauty shading -> skips occluded overdraw!
      const usePrepass = !pick && hasAtlas && aoDirs >= 16;
      if (usePrepass) {
        gl.colorMask(false, false, false, false);
        this.drawDepthCasters(o.vp, o, false);
        gl.colorMask(true, true, true, true);
      }

      // 1. Orthogonal XY Slice (unlit + polygonOffset so it never Z-fights with capped surfaces)
      if (o.slice) {
        const sp = mrt ? this.sliceMrt : this.sliceDirect;
        const us = mrt ? this.usMrt : this.usDirect;
        gl.depthMask(true);
        gl.depthFunc(gl.LEQUAL);
        gl.enable(gl.POLYGON_OFFSET_FILL);
        gl.polygonOffset(1.0, 1.0);
        gl.useProgram(sp);
        gl.bindVertexArray(this.emptyVao);
        gl.activeTexture(gl.TEXTURE0 + o.slice.unit);
        gl.bindTexture(gl.TEXTURE_3D, o.slice.tex);
        gl.uniform1i(us.vol, o.slice.unit);
        gl.uniformMatrix4fv(us.viewProj, false, o.vp);
        gl.uniform3fv(us.extent, o.extent);
        gl.uniform1f(us.z, o.slice.z);
        gl.uniform2fv(us.remap, o.slice.remap);
        gl.uniform2fv(us.window, o.slice.window);
        gl.uniform1i(us.pickPass, pick);
        gl.uniform1i(us.linearOut, linearOut);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
        gl.disable(gl.POLYGON_OFFSET_FILL);
      }

      // Common beauty uniform setup helper
      const bindCommon = (prog, u, useShadow) => {
        gl.useProgram(prog);
        gl.bindBufferBase(gl.UNIFORM_BUFFER, 1, this.shadowAtlas.ubo);
        gl.uniformMatrix4fv(u.viewProj, false, o.vp);
        gl.uniform3fv(u.extent, o.extent);
        gl.uniform3fv(u.eye, o.eye);
        gl.uniform1i(u.ortho, o.ortho ? 1 : 0);
        gl.uniform1i(u.pickPass, pick);
        gl.uniform1i(u.linearOut, linearOut);
        gl.uniform3fv(u.clipMin, cMin);
        gl.uniform3fv(u.clipMax, cMax);
        gl.uniform1f(u.glow, 0.0);

        const keyL = o.keyLight ?? (o.ao > 0 ? 0.35 : 0.62);
        const fillL = o.fillLight ?? (o.ao > 0 ? 0.15 : 0.25);
        const ambL = o.ambient ?? (o.ao > 0 ? 0.95 : 0.20);
        gl.uniform1f(u.keyLight, keyL);
        gl.uniform1f(u.fillLight, fillL);
        gl.uniform1f(u.ambient, ambL);
        gl.uniform1f(u.gloss, o.gloss ?? 0.30);
        gl.uniform1f(u.depthBias, 0.0022);

        gl.activeTexture(gl.TEXTURE0 + 10);
        gl.bindTexture(gl.TEXTURE_2D, this.zoneLutTex);
        gl.uniform1i(u.zoneLut, 10);
        gl.activeTexture(gl.TEXTURE0 + 11);
        gl.bindTexture(gl.TEXTURE_2D, this.scalLutTex);
        gl.uniform1i(u.scalLut, 11);

        if (useShadow && hasAtlas && this.shadowAtlas.tex) {
          gl.activeTexture(gl.TEXTURE0 + 9);
          gl.bindTexture(gl.TEXTURE_2D, this.shadowAtlas.tex);
          gl.uniform1i(u.shadowAtlas, 9);
          gl.uniform1f(u.ao, o.ao);
          gl.uniform1i(u.aoMode, 1);
          gl.uniform1i(u.aoDirs, aoDirs);
          gl.uniform1f(u.atlasTilePx, tilePx);
          gl.uniform1i(u.labels, 13);
          gl.uniform1i(u.lut, 14);
        } else if (!pick && o.ao > 0 && o.labels) {
          gl.activeTexture(gl.TEXTURE0 + o.labels.unit);
          gl.bindTexture(gl.TEXTURE_3D, o.labels.tex);
          gl.activeTexture(gl.TEXTURE0 + o.labels.lutUnit);
          gl.bindTexture(gl.TEXTURE_2D, o.labels.lut);
          gl.uniform1i(u.labels, o.labels.unit);
          gl.uniform1i(u.lut, o.labels.lutUnit);
          gl.uniform3fv(u.labDims, o.labels.dims);
          gl.uniform1f(u.ao, o.ao);
          gl.uniform1i(u.aoMode, 2);
          gl.uniform1i(u.aoDirs, 0);
          gl.uniform1f(u.atlasTilePx, 128);
          gl.uniform1i(u.shadowAtlas, 9);
        } else {
          gl.uniform1f(u.ao, 0.0);
          gl.uniform1i(u.aoMode, 0);
          gl.uniform1i(u.aoDirs, 0);
          gl.uniform1f(u.atlasTilePx, 128);
          gl.uniform1i(u.shadowAtlas, 9);
          gl.uniform1i(u.labels, 13);
          gl.uniform1i(u.lut, 14);
        }
      };

      const prog = mrt ? this.meshMrt : this.meshDirect;
      const u = mrt ? this.umMrt : this.umDirect;

      if (usePrepass) {
        gl.depthMask(false);
        gl.depthFunc(gl.LEQUAL);
      } else {
        gl.depthMask(true);
        gl.depthFunc(gl.LEQUAL);
      }

      // 2. Raw-density Flying-Edges Isosurface (opaque mode)
      const iso = this.isoData;
      if (!pick && iso && iso.nTri > 0 && !isoIsGlass && o.showIso !== false) {
        const dr = visibleDrawRanges(iso.ctab, iso.nTri, o.isoDustFilter);
        if (dr.ranges.length) {
          bindCommon(prog, u, true);
          gl.bindVertexArray(this.isoVao);
          gl.uniform3fv(u.dims, iso.dims);
          gl.uniform1i(u.isMol, 0);
          gl.uniformMatrix4fv(u.molToPixel, false, IDENTITY_MAT4);
          gl.uniformMatrix3fv(u.molNormalMat, false, IDENTITY_MAT3);
          const cm = this.isoColorMode(iso, o);
          gl.uniform1i(u.colorMode, cm);
          gl.uniform1i(u.useVertCol, cm === 1 ? 1 : 0);
          gl.uniform3fv(u.color, srgbToLinear3(o.isoColor || [0.66, 0.78, 0.88]));
          gl.uniform2fv(u.scalRange, (iso.meta && iso.meta.scalarRange) || [0, 1]);
          if (u.regionKind) gl.uniform1ui(u.regionKind, 2);
          if (u.regionBase) gl.uniform1ui(u.regionBase, 100);
          for (const r of dr.ranges) {
            gl.drawElements(gl.TRIANGLES, r.tris * 3, gl.UNSIGNED_INT, r.firstTri * 12);
          }
        }
      }

      // 3. Legacy segmentation surfaces (picking + relabeling 100% preserved!)
      const m = this.data;
      if (m && m.objects.length && o.showSeg !== false) {
        bindCommon(prog, u, true);
        gl.bindVertexArray(this.vao);
        gl.uniform3fv(u.dims, m.dims);
        gl.uniform1i(u.isMol, 0);
        gl.uniformMatrix4fv(u.molToPixel, false, IDENTITY_MAT4);
        gl.uniformMatrix3fv(u.molNormalMat, false, IDENTITY_MAT3);
        gl.uniform1i(u.colorMode, 0);
        gl.uniform1i(u.useVertCol, 0);
        if (u.regionKind) gl.uniform1ui(u.regionKind, 1);
        for (let i = 0; i < m.objects.length; i++) {
          const ob = m.objects[i];
          const c = o.colorOf(i);
          if (!c || !ob.tris) continue;
          if (pick) {
            const id = i + 1;
            gl.uniform3f(u.pickColor, (id & 255) / 255, ((id >> 8) & 255) / 255, ((id >> 16) & 255) / 255);
          } else {
            gl.uniform3fv(u.color, srgbToLinear3(c));
            gl.uniform1f(u.glow, i === o.selected ? 0.25 : 0.0);
            if (u.regionBase) gl.uniform1ui(u.regionBase, 2 + i);
          }
          gl.drawElements(gl.TRIANGLES, ob.tris * 3, gl.UNSIGNED_INT, ob.firstTri * 12);
        }
      }

      // 4. Atomic molecules (single OR multi-instance docked copies; beauty, MRT & disjoint RGB24 picking!)
      const mol = this.molData;
      if (mol && o.showMolecules !== false) {
        const insts = this.activeMolInstances(o);
        if (insts.length && mol.pos && mol.pos.length && mol.tri && mol.tri.length) {
          bindCommon(prog, u, true);
          gl.uniform3fv(u.clipMin, molClipMin);
          gl.uniform3fv(u.clipMax, molClipMax);
          gl.bindVertexArray(this.molVao);
          gl.uniform3fv(u.dims, mol.dims);
          gl.uniform1i(u.isMol, mol.isTmvm ? 1 : 0);
          if (u.regionKind) gl.uniform1ui(u.regionKind, 3);
          if (mol.isTmvm) {
            gl.uniform1i(u.colorMode, 1);
            gl.uniform1i(u.useVertCol, 1);
            for (let idx = 0; idx < insts.length; idx++) {
              const inst = insts[idx];
              gl.uniformMatrix4fv(u.molToPixel, false, inst.molToPixel);
              gl.uniformMatrix3fv(u.molNormalMat, false, inst.molNormalMat);
              if (pick) {
                const pid = 0x800000 | (inst.pickId & 0x7fffff);
                gl.uniform3f(u.pickColor, (pid & 255) / 255, ((pid >> 8) & 255) / 255, ((pid >> 16) & 255) / 255);
              } else {
                const isSchem = inst.status === "schematic_placement_only";
                gl.uniform1f(u.gloss, isSchem ? 0.08 : Math.max(0.32, o.gloss ?? 0.30));
                if (u.regionBase) gl.uniform1ui(u.regionBase, 1000 + idx);
              }
              gl.drawElements(gl.TRIANGLES, mol.tri.length, gl.UNSIGNED_INT, 0);
            }
          } else if (!pick) {
            gl.uniformMatrix4fv(u.molToPixel, false, IDENTITY_MAT4);
            gl.uniformMatrix3fv(u.molNormalMat, false, IDENTITY_MAT3);
            gl.uniform1f(u.gloss, Math.max(0.32, o.gloss ?? 0.30));
            gl.uniform1i(u.colorMode, 0);
            gl.uniform1i(u.useVertCol, 0);
            mol.chains.forEach((ch, i) => {
              const c = o.molColorOf ? o.molColorOf(ch, i) : [1.0, 0.82, 0.4];
              if (!c || !ch.tris) return;
              gl.uniform3fv(u.color, srgbToLinear3(c));
              if (u.regionBase) gl.uniform1ui(u.regionBase, 1000 + i);
              gl.drawElements(gl.TRIANGLES, ch.tris * 3, gl.UNSIGNED_INT, ch.firstTri * 12);
            });
          }
        }
        // Instanced Goodsell / vdW Spheres (`SPH`) & HETATM ligand spheres
        if (!pick && insts.length && mol.isTmvm && mol.sph && mol.sph.count > 0) {
          const spProg = mrt ? this.sphereMrt : this.sphereDirect;
          const usp = mrt ? this.uspMrt : this.uspDirect;
          bindCommon(spProg, usp, true);
          gl.uniform3fv(usp.clipMin, molClipMin);
          gl.uniform3fv(usp.clipMax, molClipMax);
          gl.bindVertexArray(this.sphereBeautyVao);
          gl.uniform3fv(usp.dims, mol.dims);
          gl.uniform3fv(usp.apix, mol.apix || [1, 1, 1]);
          gl.uniform1i(usp.colorMode, 1);
          gl.uniform1i(usp.useVertCol, 1);
          if (usp.regionKind) gl.uniform1ui(usp.regionKind, 3);
          for (let idx = 0; idx < insts.length; idx++) {
            const inst = insts[idx];
            gl.uniformMatrix4fv(usp.molToPixel, false, inst.molToPixel);
            if (usp.regionBase) gl.uniform1ui(usp.regionBase, 2000 + idx);
            gl.drawElementsInstanced(gl.TRIANGLES, this.sphereBeautyTriCount * 3, gl.UNSIGNED_SHORT, 0, mol.sph.count);
          }
        }
      }

      gl.depthMask(true);
      gl.depthFunc(gl.LEQUAL);
      gl.bindVertexArray(null);
      gl.disable(gl.DEPTH_TEST);
    }

    /// Index of the segmentation object under device pixel (x, y), or -1.
    pick(o, x, y, w, h, viewport) {
      const gl = this.gl;
      if (!this.pickFbo || this.pickSize[0] !== w || this.pickSize[1] !== h) {
        if (this.pickFbo) {
          gl.deleteFramebuffer(this.pickFbo);
          gl.deleteRenderbuffer(this.pickColor);
          gl.deleteRenderbuffer(this.pickDepth);
        }
        this.pickFbo = gl.createFramebuffer();
        this.pickColor = gl.createRenderbuffer();
        this.pickDepth = gl.createRenderbuffer();
        gl.bindRenderbuffer(gl.RENDERBUFFER, this.pickColor);
        gl.renderbufferStorage(gl.RENDERBUFFER, gl.RGBA8, w, h);
        gl.bindRenderbuffer(gl.RENDERBUFFER, this.pickDepth);
        gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.pickFbo);
        gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, this.pickColor);
        gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this.pickDepth);
        this.pickSize = [w, h];
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.pickFbo);
      gl.viewport(...viewport);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      this.draw({ ...o, pick: true, mrt: false });
      const px = new Uint8Array(4);
      gl.readPixels(Math.round(x), Math.round(h - 1 - y), 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      return px[0] + (px[1] << 8) + (px[2] << 16) - 1;
    }

    dispose() {
      this.setMesh(null);
      this.setIsoMesh(null);
      this.setMolecules(null);
      this.shadowAtlas.dispose();
      const gl = this.gl;
      if (this.zoneLutTex) gl.deleteTexture(this.zoneLutTex);
      if (this.scalLutTex) gl.deleteTexture(this.scalLutTex);
      if (this.pickFbo) {
        gl.deleteFramebuffer(this.pickFbo);
        gl.deleteRenderbuffer(this.pickColor);
        gl.deleteRenderbuffer(this.pickDepth);
      }
    }
  }

  // ---------- FigureTarget: 12-Byte Core MRT + Optional Single-Layer Glass + Hybrid Contours ----------

  class FigureTarget {
    constructor(gl) {
      this.gl = gl;
      const sh = (type, src) => {
        const x = gl.createShader(type);
        gl.shaderSource(x, src);
        gl.compileShader(x);
        if (!gl.getShaderParameter(x, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(x));
        return x;
      };
      const p = gl.createProgram();
      const vs = sh(gl.VERTEX_SHADER, FULL_VERT);
      const fs = sh(gl.FRAGMENT_SHADER, COMPOSE_FRAG);
      gl.attachShader(p, vs);
      gl.attachShader(p, fs);
      gl.linkProgram(p);
      gl.deleteShader(vs);
      gl.deleteShader(fs);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
      this.prog = p;
      this.u = {};
      for (const k of [
        "col", "idTex", "dep", "glassCol", "glassNrm", "hasGlass", "glassOpacity",
        "texSize", "bg", "outline", "idOutline", "width", "lineColor", "cue", "cueRange",
        "ortho", "clipNF", "pixelWorld",
      ]) {
        this.u[k] = gl.getUniformLocation(p, k);
      }
      this.vao = gl.createVertexArray();
      this.size = [0, 0];
      this.glassSize = [0, 0];
      this.hasGlassThisFrame = false;
    }

    /// Binds the lean 12-byte Core MRT (`C0: SRGB8_ALPHA8`, `C2: R32UI`, `D24`), cleared.
    begin(w, h) {
      const gl = this.gl;
      if (this.size[0] !== w || this.size[1] !== h) {
        this.free();
        const mkTex = (fmt) => {
          const t = gl.createTexture();
          gl.bindTexture(gl.TEXTURE_2D, t);
          gl.texStorage2D(gl.TEXTURE_2D, 1, fmt, w, h);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
          return t;
        };
        this.col = mkTex(gl.SRGB8_ALPHA8);
        this.idTex = mkTex(gl.R32UI);
        this.dep = mkTex(gl.DEPTH_COMPONENT24);
        gl.bindTexture(gl.TEXTURE_2D, null);

        this.fbo = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.col, 0);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, this.idTex, 0);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.dep, 0);
        this.size = [w, h];
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
      gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
      gl.viewport(0, 0, w, h);
      gl.clearBufferfv(gl.COLOR, 0, ZERO_F32);
      gl.clearBufferuiv(gl.COLOR, 1, ZERO_U32);
      gl.clearBufferfv(gl.DEPTH, 0, ONE_F32);
      this.hasGlassThisFrame = false;
    }

    /// Blits opaque `D24` into the single-layer glass G-buffer and captures the nearest glass envelope!
    renderGlass(scene, o, viewport) {
      const gl = this.gl;
      const [w, h] = this.size;
      if (!w || !h || !(o.glassOpacity > 0.001) || !scene.isoData) return;
      if (this.glassSize[0] !== w || this.glassSize[1] !== h) {
        this.freeGlass();
        const mkTex = (fmt) => {
          const t = gl.createTexture();
          gl.bindTexture(gl.TEXTURE_2D, t);
          gl.texStorage2D(gl.TEXTURE_2D, 1, fmt, w, h);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
          return t;
        };
        this.gCol = mkTex(gl.SRGB8_ALPHA8);
        this.gNrm = mkTex(gl.RGBA8);
        this.gDep = mkTex(gl.DEPTH_COMPONENT24);
        gl.bindTexture(gl.TEXTURE_2D, null);

        this.gFbo = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.gFbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.gCol, 0);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, this.gNrm, 0);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.gDep, 0);
        this.glassSize = [w, h];
      }

      // Copy opaque depth into glass FBO (so opaque molecules inside strictly occlude back glass!)
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.fbo);
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this.gFbo);
      gl.blitFramebuffer(0, 0, w, h, 0, 0, w, h, gl.DEPTH_BUFFER_BIT, gl.NEAREST);

      gl.bindFramebuffer(gl.FRAMEBUFFER, this.gFbo);
      gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
      gl.viewport(0, 0, w, h);
      gl.clearBufferfv(gl.COLOR, 0, ZERO_F32);
      gl.clearBufferfv(gl.COLOR, 1, GLASS_NRM_CLEAR);
      gl.viewport(...viewport);
      scene.drawGlassEnvelope(o);
      this.hasGlassThisFrame = true;
    }

    /// Fullscreen hybrid contour + depth-cue + single-layer Fresnel glass composite onto `dst`.
    compose(dst, w, h, style) {
      const gl = this.gl;
      gl.bindFramebuffer(gl.FRAMEBUFFER, dst);
      if (dst) gl.drawBuffers([gl.COLOR_ATTACHMENT0]);
      gl.viewport(0, 0, w, h);
      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.BLEND);
      gl.useProgram(this.prog);
      gl.bindVertexArray(this.vao);

      gl.activeTexture(gl.TEXTURE0 + 10);
      gl.bindTexture(gl.TEXTURE_2D, this.col);
      gl.uniform1i(this.u.col, 10);

      gl.activeTexture(gl.TEXTURE0 + 11);
      gl.bindTexture(gl.TEXTURE_2D, this.idTex);
      gl.uniform1i(this.u.idTex, 11);

      gl.activeTexture(gl.TEXTURE0 + 12);
      gl.bindTexture(gl.TEXTURE_2D, this.dep);
      gl.uniform1i(this.u.dep, 12);

      const useGlass = this.hasGlassThisFrame && this.gCol && (style.glassOpacity || 0) > 0.001;
      gl.activeTexture(gl.TEXTURE0 + 13);
      gl.bindTexture(gl.TEXTURE_2D, useGlass ? this.gCol : this.col);
      gl.uniform1i(this.u.glassCol, 13);

      gl.activeTexture(gl.TEXTURE0 + 14);
      gl.bindTexture(gl.TEXTURE_2D, useGlass ? this.gNrm : this.col);
      gl.uniform1i(this.u.glassNrm, 14);

      gl.uniform1i(this.u.hasGlass, useGlass ? 1 : 0);
      gl.uniform1f(this.u.glassOpacity, style.glassOpacity || 0);
      gl.uniform2i(this.u.texSize, this.size[0], this.size[1]);
      gl.uniform4fv(this.u.bg, style.bg || [1, 1, 1, 1]);
      gl.uniform1f(this.u.outline, style.outline || 0);
      gl.uniform1f(this.u.idOutline, style.idOutline || 0);
      gl.uniform1f(this.u.width, style.width || 1.2);
      gl.uniform3fv(this.u.lineColor, style.line || [0.06, 0.06, 0.08]);
      gl.uniform1f(this.u.cue, style.cue || 0);
      gl.uniform2fv(this.u.cueRange, style.cueRange || [0.1, 4.0]);
      gl.uniform1i(this.u.ortho, style.ortho ? 1 : 0);
      gl.uniform2fv(this.u.clipNF, style.clipNF || [0.05, 20.0]);
      gl.uniform1f(this.u.pixelWorld, style.pixelWorld || (2.0 / Math.max(1, h)));

      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindVertexArray(null);
      for (let u = 10; u <= 14; u++) {
        gl.activeTexture(gl.TEXTURE0 + u);
        gl.bindTexture(gl.TEXTURE_2D, null);
      }
    }

    freeGlass() {
      const gl = this.gl;
      if (this.gFbo) gl.deleteFramebuffer(this.gFbo);
      if (this.gCol) gl.deleteTexture(this.gCol);
      if (this.gNrm) gl.deleteTexture(this.gNrm);
      if (this.gDep) gl.deleteTexture(this.gDep);
      this.gFbo = this.gCol = this.gNrm = this.gDep = null;
      this.glassSize = [0, 0];
      this.hasGlassThisFrame = false;
    }

    free() {
      const gl = this.gl;
      if (this.fbo) gl.deleteFramebuffer(this.fbo);
      if (this.col) gl.deleteTexture(this.col);
      if (this.idTex) gl.deleteTexture(this.idTex);
      if (this.dep) gl.deleteTexture(this.dep);
      this.fbo = this.col = this.idTex = this.dep = null;
      this.size = [0, 0];
      this.freeGlass();
    }
  }

  window.TifMrcViewPro = window.TifMrcViewPro || {};
  window.TifMrcViewPro.surfaces = {
    SurfaceScene,
    FigureTarget,
    MultishadowAtlas,
    parse,
    parseMolecules,
    parseTmvm,
    visibleDrawRanges,
    computePanoramaLayout,
    buildColormapLut,
    generateFibonacciDirs,
    buildIcosphere,
    LIGHTING_PRESETS,
    COMP_FLAG_TOUCHES_BORDER,
    COMP_FLAG_CAVITY,
  };
})();
