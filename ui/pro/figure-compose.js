"use strict";
// Pure Canvas2D publication compositor shared by Desktop GUI (`figure.js`) and
// Headless CLI/MCP renderer (`figure-host.html`).
// Handles: foreground cropping, crisp post-SSAA scale bars, axis triads,
// automatic publication Color Legends + calibrated scalar colorbars (with explicit
// "未归类 / Unassigned" and "No data" swatches), and 3-panel orthogonal panoramas.
((root) => {
  const TO_NM = { "Å": 0.1, A: 0.1, nm: 1, "µm": 1000, "μm": 1000, um: 1000, mm: 1e6 };
  const FONT_FAMILY = '-apple-system, "PingFang SC", "Helvetica Neue", "Segoe UI", Arial, sans-serif';

  /// Formats a physical length cleanly in nm / µm or file units.
  function formatScaleLength(len, hasNmUnit, rawUnit) {
    if (!hasNmUnit) return `${+len.toPrecision(3)} ${rawUnit || ""}`.trim();
    if (len >= 1000) return `${+(len / 1000).toPrecision(3)} µm`;
    return `${+len.toPrecision(3)} nm`;
  }

  /// Picks a clean 1-2-5 physical scale bar length targeting `frac` of panel width.
  function computeScaleBar(panelW, unitPerPx, unit, frac = 0.20) {
    if (!(unitPerPx > 0) || !(panelW > 0)) return null;
    const k = TO_NM[unit];
    const per = k ? unitPerPx * k : unitPerPx;
    const target = per * panelW * frac;
    if (!(target > 0)) return null;
    const e = Math.pow(10, Math.floor(Math.log10(Math.max(1e-9, target))));
    const len = [5, 2, 1].map((m) => m * e).find((x) => x <= target) || e;
    return {
      px: len / per,
      text: formatScaleLength(len, !!k, unit),
      lengthNm: k ? len : null,
    };
  }

  /// Builds a deterministic publication LegendModel from active resolved scene metadata.
  /// Respects visible zone IDs after dust filtering / component hiding!
  function buildLegendSpec({ isoMesh, dustFilter, segMesh, labelsApi, molecules, dockSpec, colorMode, colormap, scalarLabel, scalarUnit, lockedOrder }) {
    const mode = colorMode || (isoMesh && isoMesh.meta && isoMesh.meta.colorMode) || "uniform";
    const otherRgb = (isoMesh && isoMesh.meta && isoMesh.meta.otherRgb) || [214, 210, 202];

    // 1. Continuous scalar / external volume (e.g., Even-Odd Local NCC, Z height, radial)
    if ((mode === "scalar" || mode === "volume") && isoMesh && isoMesh.meta && isoMesh.meta.scalarRange) {
      const [lo, hi] = isoMesh.meta.scalarRange;
      const isAngstromAxis = mode === "scalar" && !scalarUnit;
      const scale = isAngstromAxis ? 0.1 : 1.0; // display Å axis scalars as nm cleanly
      const unit = scalarUnit !== undefined ? scalarUnit : (isAngstromAxis ? "nm" : "");
      const title = scalarLabel || (mode === "volume" ? "Local NCC" : "Scalar");
      return {
        kind: "colorbar",
        title: unit ? `${title} (${unit})` : title,
        colormap: colormap || "viridis",
        lo: lo * scale,
        hi: hi * scale,
        mid: ((lo + hi) * 0.5) * scale,
        noDataRgb: otherRgb,
        noDataLabel: "无数据 / No data",
      };
    }

    // Determine visible zone IDs from surviving components (post-dust / post-hide)
    let visibleZoneIds = null;
    if (isoMesh && isoMesh.ctab && isoMesh.ctab.length && root.TifMrcViewPro?.surfaces?.visibleDrawRanges) {
      const dr = root.TifMrcViewPro.surfaces.visibleDrawRanges(isoMesh.ctab, isoMesh.nTri, dustFilter);
      if (dr.hidden > 0) {
        visibleZoneIds = new Set();
        const hiddenSet = new Set((dustFilter && dustFilter.hidden) || []);
        for (const c of isoMesh.ctab) {
          if (hiddenSet.has(c.id)) continue;
          if (dustFilter && dustFilter.limit > 0 && dustFilter.metric === "size" && c.size < dustFilter.limit) continue;
          visibleZoneIds.add(c.zoneMajor);
        }
      }
    }

    // 2. Categorical Color Zone (labels or PDB zones on raw density isosurface)
    const items = [];
    if ((mode === "labels" || mode === "pdb") && isoMesh && isoMesh.meta && Array.isArray(isoMesh.meta.zones)) {
      const seen = new Set();
      let hasUnassigned = false;
      for (const z of isoMesh.meta.zones) {
        if (!(z.verts > 0)) continue;
        if (visibleZoneIds && !visibleZoneIds.has(z.id) && z.id !== 0) continue;
        if (z.id === 0) {
          hasUnassigned = true;
          continue;
        }
        seen.add(z.id);
        items.push({ id: z.id, name: z.name || `Zone ${z.id}`, rgb: z.rgb || otherRgb });
      }
      if (hasUnassigned) {
        items.push({ id: 0, name: "未归类密度", rgb: otherRgb, unassigned: true });
      }
    } else if (segMesh && segMesh.objects && segMesh.objects.length && labelsApi) {
      const used = new Set(segMesh.objects.map((o) => o.label));
      for (const k of [...used].sort((a, b) => a - b)) {
        if (labelsApi.hidden && labelsApi.hidden(k)) continue;
        items.push({ id: k, name: labelsApi.nameOf(k), rgb: labelsApi.colorOf(k) });
      }
    }

    // Append honest docked molecule provenance entry (distinguishing exploratory vs schematic!)
    if (dockSpec && Array.isArray(dockSpec.instances) && dockSpec.instances.length > 0) {
      const isSchem = dockSpec.outcome === "schematic_placement_only";
      const tag = isSchem ? "示意摆放 (schematic)" : "探索对接 (exploratory)";
      const name = `${dockSpec.modelName || "Docked"} (${dockSpec.instances.length}× · ${tag})`;
      items.push({
        id: 20000,
        name,
        rgb: isSchem ? [168, 172, 180] : [235, 168, 84],
      });
    }

    // Append molecular chains if PDB is overlaid alongside uniform/other density
    if (molecules && molecules.chains && molecules.chains.length && items.length === 0) {
      const CHAIN_PAL = [
        [235, 168, 84], [98, 178, 226], [138, 198, 114], [224, 118, 146],
        [172, 142, 224], [240, 214, 102], [102, 204, 186], [224, 134, 96],
      ];
      const maxShow = Math.min(molecules.chains.length, 8);
      for (let i = 0; i < maxShow; i++) {
        const ch = molecules.chains[i];
        items.push({ id: 10000 + i, name: `Chain ${ch.id}`, rgb: CHAIN_PAL[i % CHAIN_PAL.length] });
      }
      if (molecules.chains.length > maxShow) {
        items.push({ id: 19999, name: `+${molecules.chains.length - maxShow} 链`, rgb: [180, 180, 180] });
      }
    }

    // Preserve fixed comparison order if locked across panels
    if (Array.isArray(lockedOrder) && lockedOrder.length && items.length) {
      const byId = new Map(items.map((it) => [it.id, it]));
      const ordered = [];
      for (const ref of lockedOrder) {
        if (byId.has(ref.id)) {
          ordered.push(byId.get(ref.id));
          byId.delete(ref.id);
        } else {
          ordered.push({ ...ref, absent: true });
        }
      }
      for (const rest of byId.values()) ordered.push(rest);
      return { kind: "categorical", items: ordered };
    }

    if (!items.length) return null;
    return { kind: "categorical", items };
  }

  /// Draws a crisp 2-axis triad (e.g. x/y, x/z, z/y) in the bottom-left corner of a panel.
  function drawTriad(g, x0, y0, len, labelsPair, fg, isDark = false) {
    g.save();
    const lw = Math.max(2, Math.round(len * 0.085));
    const halo = isDark ? "rgba(0,0,0,0.82)" : "rgba(255,255,255,0.88)";
    g.lineCap = "round";
    g.lineJoin = "round";
    // Subtle contrasting halo so axis triad stays razor-sharp over dense Goodsel scenes
    g.strokeStyle = halo;
    g.lineWidth = lw + 4;
    g.beginPath();
    g.moveTo(x0, y0); g.lineTo(x0 + len, y0);
    g.moveTo(x0, y0); g.lineTo(x0, y0 - len);
    g.stroke();

    g.strokeStyle = fg;
    g.lineWidth = lw;
    g.beginPath();
    g.moveTo(x0, y0); g.lineTo(x0 + len, y0);
    g.moveTo(x0, y0); g.lineTo(x0, y0 - len);
    g.stroke();

    const font = Math.max(15, Math.round(len * 0.56));
    g.font = `700 ${font}px ${FONT_FAMILY}`;
    g.strokeStyle = halo;
    g.lineWidth = 4;
    g.fillStyle = fg;
    g.textBaseline = "middle";
    g.textAlign = "left";
    g.strokeText(labelsPair[0], x0 + len + 6, y0);
    g.fillText(labelsPair[0], x0 + len + 6, y0);
    g.textAlign = "center";
    g.textBaseline = "bottom";
    g.strokeText(labelsPair[1], x0, y0 - len - 5);
    g.fillText(labelsPair[1], x0, y0 - len - 5);
    g.restore();
  }

  /// Measures the required height of a horizontal multi-row legend strip fitting within `maxW`.
  function measureLegendBar(g, spec, maxW, fontPx) {
    if (!spec) return 0;
    const sw = Math.round(fontPx * 0.95);
    const gapX = Math.round(fontPx * 1.1);
    const rowH = Math.round(fontPx * 1.65);
    if (spec.kind === "colorbar") {
      return Math.round(fontPx * 3.6);
    }
    g.save();
    g.font = `600 ${fontPx}px ${FONT_FAMILY}`;
    let x = 0, rows = 1;
    for (const it of spec.items) {
      const label = it.absent ? `${it.name} (无)` : it.name;
      const w = sw + Math.round(fontPx * 0.45) + g.measureText(label).width + gapX;
      if (x > 0 && x + w > maxW) {
        rows++;
        x = w;
      } else {
        x += w;
      }
    }
    g.restore();
    return rows * rowH + Math.round(fontPx * 0.6);
  }

  /// Draws either a categorical legend or a calibrated scalar colorbar inside `box = {x, y, w, h}`.
  function drawLegend(g, spec, box, fg, isDark) {
    if (!spec || !box || box.w <= 0 || box.h <= 0) return;
    const fontPx = Math.max(14, Math.min(34, Math.round(box.fontPx || Math.min(box.w * 0.022, 26))));
    g.save();
    g.font = `600 ${fontPx}px ${FONT_FAMILY}`;
    g.textBaseline = "middle";

    if (spec.kind === "colorbar") {
      const barW = Math.min(Math.round(box.w * 0.62), Math.round(fontPx * 16));
      const barH = Math.max(12, Math.round(fontPx * 0.72));
      const bx = box.x;
      const by = box.y + Math.round(fontPx * 1.35);
      // Title
      g.fillStyle = fg;
      g.textAlign = "left";
      g.fillText(spec.title, bx, box.y + Math.round(fontPx * 0.55));
      // Gradient bar matching surfaces.js colormap LUT!
      const lut = root.TifMrcViewPro?.surfaces?.buildColormapLut
        ? root.TifMrcViewPro.surfaces.buildColormapLut(spec.colormap)
        : null;
      const grad = g.createLinearGradient(bx, 0, bx + barW, 0);
      if (lut) {
        for (let k = 0; k <= 16; k++) {
          const idx = Math.min(255, Math.round((k / 16) * 255)) * 4;
          grad.addColorStop(k / 16, `rgb(${lut[idx]},${lut[idx + 1]},${lut[idx + 2]})`);
        }
      } else {
        grad.addColorStop(0, "#440154");
        grad.addColorStop(0.5, "#21918c");
        grad.addColorStop(1, "#fde725");
      }
      g.fillStyle = grad;
      g.fillRect(bx, by, barW, barH);
      g.strokeStyle = isDark ? "rgba(255,255,255,0.45)" : "rgba(0,0,0,0.35)";
      g.lineWidth = Math.max(1, Math.round(fontPx * 0.06));
      g.strokeRect(bx, by, barW, barH);
      // Ticks (lo, mid, hi)
      const fmt = (v) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2));
      const ty = by + barH + Math.round(fontPx * 0.78);
      g.fillStyle = fg;
      g.font = `500 ${Math.round(fontPx * 0.88)}px ${FONT_FAMILY}`;
      g.textAlign = "left"; g.fillText(fmt(spec.lo), bx, ty);
      g.textAlign = "center"; g.fillText(fmt(spec.mid), bx + barW / 2, ty);
      g.textAlign = "right"; g.fillText(fmt(spec.hi), bx + barW, ty);
      // Explicit No-Data swatch right next to colorbar
      if (spec.noDataRgb) {
        const nx = bx + barW + Math.round(fontPx * 1.4);
        const sw = Math.round(fontPx * 0.85);
        g.fillStyle = `rgb(${spec.noDataRgb.join(",")})`;
        g.fillRect(nx, by + (barH - sw) / 2, sw, sw);
        g.strokeRect(nx, by + (barH - sw) / 2, sw, sw);
        g.fillStyle = fg;
        g.textAlign = "left";
        g.fillText(spec.noDataLabel || "No data", nx + sw + Math.round(fontPx * 0.4), by + barH / 2);
      }
      g.restore();
      return;
    }

    // Categorical legend (multi-row wrapping OR vertical column)
    const sw = Math.round(fontPx * 0.92);
    const gapX = Math.round(fontPx * 1.1);
    const rowH = Math.round(fontPx * 1.65);
    const vertical = !!box.vertical;
    let cx = box.x;
    let cy = box.y + rowH * 0.5;
    g.textAlign = "left";
    for (const it of spec.items) {
      const label = it.absent ? `${it.name} (无)` : it.name;
      const itemW = sw + Math.round(fontPx * 0.45) + g.measureText(label).width + gapX;
      if (!vertical && cx > box.x && cx + itemW > box.x + box.w) {
        cx = box.x;
        cy += rowH;
      }
      g.save();
      if (it.absent) g.globalAlpha = 0.45;
      g.fillStyle = `rgb(${it.rgb.join(",")})`;
      g.fillRect(cx, cy - sw / 2, sw, sw);
      g.strokeStyle = isDark ? "rgba(255,255,255,0.45)" : "rgba(0,0,0,0.35)";
      g.lineWidth = Math.max(1, Math.round(fontPx * 0.06));
      g.strokeRect(cx, cy - sw / 2, sw, sw);
      g.fillStyle = fg;
      g.fillText(label, cx + sw + Math.round(fontPx * 0.42), cy);
      g.restore();
      if (vertical) {
        cy += rowH;
      } else {
        cx += itemW;
      }
    }
    g.restore();
  }

  /// Crops a rendered RGBA canvas to non-background foreground bounds (+ 5% margin).
  function cropCanvas(c, bgRgb, transparent) {
    const w = c.width, h = c.height;
    const d = c.getContext("2d").getImageData(0, 0, w, h).data;
    const bg = bgRgb.map((x) => Math.round(x * 255));
    let x0 = w, y0 = h, x1 = -1, y1 = -1;
    for (let y = 0; y < h; y++) {
      for (let x = 0, i = y * w * 4; x < w; x++, i += 4) {
        const empty = transparent
          ? d[i + 3] === 0
          : Math.abs(d[i] - bg[0]) + Math.abs(d[i + 1] - bg[1]) + Math.abs(d[i + 2] - bg[2]) < 6;
        if (empty) continue;
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
      }
    }
    if (x1 < x0) return { canvas: c, cropRect: [0, 0, w, h] };
    const m = Math.round(Math.max(x1 - x0, y1 - y0) * 0.05);
    const cx0 = Math.max(0, x0 - m), cy0 = Math.max(0, y0 - m);
    const cw = Math.min(w - cx0, x1 - x0 + 1 + 2 * m);
    const ch = Math.min(h - cy0, y1 - y0 + 1 + 2 * m);
    const out = document.createElement("canvas");
    out.width = cw;
    out.height = ch;
    const g = out.getContext("2d");
    if (!transparent) {
      g.fillStyle = `rgb(${bg.join(",")})`;
      g.fillRect(0, 0, cw, ch);
    }
    g.drawImage(c, cx0, cy0, cw, ch, 0, 0, cw, ch);
    return { canvas: out, cropRect: [cx0, cy0, cw, ch] };
  }

  /// Composes a single-view publication PNG with optional crop, crisp scale bar, and outer Legend footer.
  function composeStill(renderedCanvas, opts) {
    const bgRgb = (opts.bg || [1, 1, 1]).slice(0, 3);
    const transparent = !!opts.transparent;
    const isDark = (bgRgb[0] + bgRgb[1] + bgRgb[2]) < 1.2;
    const fg = isDark && !transparent ? "#ffffff" : "#111111";
    const bgCss = transparent ? null : `rgb(${bgRgb.map((x) => Math.round(x * 255)).join(",")})`;

    let c = renderedCanvas;
    let cropRect = [0, 0, c.width, c.height];
    if (opts.crop) {
      const cr = cropCanvas(c, bgRgb, transparent);
      c = cr.canvas;
      cropRect = cr.cropRect;
    }

    const k = Math.max(c.width, c.height);
    const margin = Math.round(k * 0.03);
    const fontPx = Math.max(14, Math.round(k * 0.022));
    const bar = opts.scaleBar && opts.unitPerPx > 0
      ? computeScaleBar(c.width, opts.unitPerPx, opts.unit || "Å", 0.18)
      : null;
    const legend = opts.legend ? opts.legendSpec : null;

    // Measure dedicated footer room below the cropped image so overlays NEVER occlude structures!
    const tmpG = c.getContext("2d");
    const barH = bar ? Math.max(4, Math.round(k * 0.0055)) + Math.round(fontPx * 1.65) : 0;
    const legH = legend ? measureLegendBar(tmpG, legend, Math.max(200, c.width - 2 * margin), fontPx) : 0;
    const footerH = (barH > 0 || legH > 0) ? Math.max(barH, legH) + (barH > 0 && legH > 0 ? Math.round(fontPx * 0.8) + Math.min(barH, legH) : 0) + margin : 0;

    if (footerH > 0) {
      const out = document.createElement("canvas");
      out.width = c.width;
      out.height = c.height + footerH;
      const g = out.getContext("2d");
      if (bgCss) {
        g.fillStyle = bgCss;
        g.fillRect(0, 0, out.width, out.height);
      }
      g.drawImage(c, 0, 0);
      let cursorY = c.height + Math.round(margin * 0.35);
      if (legend) {
        drawLegend(g, legend, { x: margin, y: cursorY, w: out.width - 2 * margin, h: legH, fontPx }, fg, isDark);
        cursorY += legH + Math.round(fontPx * 0.4);
      }
      if (bar) {
        const t = Math.max(3, Math.round(k * 0.0055));
        const by = out.height - margin - t;
        g.fillStyle = fg;
        g.fillRect(margin, by, bar.px, t);
        g.font = `600 ${fontPx}px ${FONT_FAMILY}`;
        g.textAlign = "center";
        g.textBaseline = "bottom";
        g.fillText(bar.text, margin + bar.px / 2, by - Math.round(fontPx * 0.25));
      }
      c = out;
    }
    return { canvas: c, cropRect, scaleBar: bar };
  }

  /// Composes a 1:1 physical 3-panel orthogonal panorama (XZ top + XY bottom-left + YZ bottom-right)
  /// with panel borders, axis triads, ONE shared physical scale bar, and smartly placed Legend.
  function composePanorama(panelCanvases, layout, opts) {
    const bgRgb = (opts.bg || [1, 1, 1]).slice(0, 3);
    const transparent = !!opts.transparent;
    const isDark = (bgRgb[0] + bgRgb[1] + bgRgb[2]) < 1.2;
    const fg = isDark && !transparent ? "#ffffff" : "#111111";
    const bgCss = transparent ? null : `rgb(${bgRgb.map((x) => Math.round(x * 255)).join(",")})`;

    const legend = opts.legend ? opts.legendSpec : null;
    const fontPx = Math.max(16, Math.round(layout.totalW * 0.0135));
    // Measure whether Legend fits comfortably in a dedicated bottom footer (safest for thin Z slabs!)
    const probe = document.createElement("canvas").getContext("2d");
    const legH = legend ? measureLegendBar(probe, legend, layout.totalW - 2 * layout.padPx, fontPx) : 0;
    const extraH = legH > 0 ? legH + layout.padPx : 0;

    const out = document.createElement("canvas");
    out.width = layout.totalW;
    out.height = layout.totalH + extraH;
    const g = out.getContext("2d");
    g.imageSmoothingQuality = "high";
    if (bgCss) {
      g.fillStyle = bgCss;
      g.fillRect(0, 0, out.width, out.height);
    }

    const tLen = Math.max(22, Math.min(52, Math.round(layout.panels.xz.h * 0.22)));
    for (const key of ["xz", "xy", "yz"]) {
      const p = layout.panels[key];
      const src = panelCanvases[key];
      if (src) g.drawImage(src, 0, 0, src.width, src.height, p.x, p.y, p.w, p.h);
      g.strokeStyle = isDark ? "rgba(255,255,255,0.22)" : "rgba(0,0,0,0.18)";
      g.lineWidth = 2;
      g.strokeRect(p.x, p.y, p.w, p.h);
      if (opts.triad !== false) {
        drawTriad(g, p.x + 20, p.y + p.h - 20, tLen, p.axes, fg, isDark);
      }
    }

    // Single shared physical scale bar valid across XY, XZ, and YZ (zScale === 1!)
    let bar = null;
    if (opts.scaleBar && opts.unitPerPx > 0) {
      bar = computeScaleBar(layout.panels.xy.w, opts.unitPerPx, opts.unit || "Å", 0.22);
      if (bar) {
        const pXY = layout.panels.xy;
        const t = Math.max(6, Math.round(out.width * 0.0036));
        const bf = Math.max(22, Math.round(out.width * 0.0155));
        const padX = Math.round(bf * 0.55);
        const padY = Math.round(bf * 0.40);
        const bx = pXY.x + pXY.w - bar.px - 36;
        const by = pXY.y + pXY.h - 32;
        g.save();
        g.font = `700 ${bf}px ${FONT_FAMILY}`;
        const textW = g.measureText(bar.text).width;
        const plateW = Math.max(bar.px, textW) + padX * 2;
        const plateH = bf + t + 10 + padY * 2;
        const plateX = bx + bar.px / 2 - plateW / 2;
        const plateY = by - bf - 10 - padY;
        g.fillStyle = isDark ? "rgba(10,12,18,0.78)" : "rgba(255,255,255,0.88)";
        g.beginPath();
        if (typeof g.roundRect === "function") g.roundRect(plateX, plateY, plateW, plateH, 8);
        else g.rect(plateX, plateY, plateW, plateH);
        g.fill();
        g.fillStyle = fg;
        g.fillRect(bx, by, bar.px, t);
        g.textAlign = "center";
        g.textBaseline = "bottom";
        g.fillText(bar.text, bx + bar.px / 2, by - 8);
        g.restore();
      }
    }

    // Dedicated bottom legend strip (never crowds or clips thin XZ/YZ panels!)
    if (legend && legH > 0) {
      drawLegend(
        g,
        legend,
        {
          x: layout.padPx,
          y: layout.totalH + Math.round(layout.padPx * 0.25),
          w: out.width - 2 * layout.padPx,
          h: legH,
          fontPx,
        },
        fg,
        isDark
      );
    }

    return { canvas: out, scaleBar: bar };
  }

  const api = {
    TO_NM,
    computeScaleBar,
    buildLegendSpec,
    drawTriad,
    drawLegend,
    cropCanvas,
    composeStill,
    composePanorama,
  };

  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.TifMrcViewPro = root.TifMrcViewPro || {};
  root.TifMrcViewPro.figureCompose = api;
})(typeof window !== "undefined" ? window : globalThis);
