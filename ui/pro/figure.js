"use strict";
// Unified Pro "3D Figure Studio" (`figure.js`):
// One docked right-hand inspector adopting `#vp-iso-box`, `#vp-mol-box`, and `#vp-obj` from `volume.js`
// (zero panel-fighting, zero state loss on 2D<->3D marking round-trips, zero duplicate controls!).
//   - Step 1: One-click Zero-Click Automated 3D Segmentation (`autoseg_run`), structure visibility,
//             optional manual refinement (`volume.suspend`), and adopted PDB + Fitmap accordion.
//   - Step 2: Always-visible threshold + lock bar, 5-style strip (cached by `sceneRev`),
//             adopted density/Color-Zone/NCC-scalar/Glass/Z-clip accordion, slice toggle, live Legend preview.
//   - Step 3 (Sticky Footer): 4-view camera bar + `.figure.json` v2 (`rev: 2`) replay/lock +
//             3600px single PNG, 1:1 physical XY+XZ+YZ panorama (with automatic Color Legend & scale bar),
//             turntable MP4, and colored GLB/OBJ export.
(() => {
  const P = window.TifMrcViewPro;

  const PRESETS = [
    ["膜", [88, 174, 224]], ["质膜", [86, 190, 233]], ["囊泡", [118, 196, 108]], ["线粒体", [240, 220, 40]],
    ["内质网", [40, 60, 170]], ["微管", [238, 132, 62]], ["肌动蛋白", [224, 98, 126]], ["核糖体", [242, 192, 72]],
  ];
  const EXTRA = [[166, 132, 224], [0, 150, 136], [140, 140, 140], [170, 110, 40], [70, 240, 240], [128, 0, 0]];

  const STYLES = [
    P.surfaces.LIGHTING_PRESETS.soft,
    P.surfaces.LIGHTING_PRESETS.goodsell,
    P.surfaces.LIGHTING_PRESETS.studio,
    P.surfaces.LIGHTING_PRESETS.glass,
    P.surfaces.LIGHTING_PRESETS.classic,
  ];
  const VIEWS = [
    { key: "front", name: "正面", tip: "沿电子束方向看 (F)", at: [0, 0] },
    { key: "oblique", name: "斜视", tip: "斜视立体视角 (O)", at: [0.55, 0.42] },
    { key: "side", name: "侧面", tip: "侧视样品厚度 (S)", at: [0.25, 1.15] },
  ];

  const F = {
    open: false,
    marking: 0,
    made: new Set(),
    style: "soft",
    view: "",
    three: false,
    busy: "",
    stop: false,
    framedTokens: new Set(),
    lastThumbKey: "",
    bar: true,
    legend: true,
    clear: false,
    exportSize: 3600,
    camLock: false,
    thrLock: false,
    thrMode: "sigma", // "sigma" | "volume" | "level"
    lockedSource: "",
    lockedLegendOrder: null,
  };

  const button = document.createElement("button");
  button.id = "btn-figure";
  button.className = "toggle";
  button.title = "3D 出图工作室：全自动三维分割、原始密度等值面、PDB 贴合、套用参数档与论文级三视图导出";
  button.innerHTML = '<svg viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 16l5-5 4 4 3-3 6 6"/><circle cx="16" cy="9" r="1.5"/></svg><span>出图</span>';
  button.disabled = true;
  $("quickbar").append(button);

  const panel = document.createElement("section");
  panel.id = "fig-panel";
  panel.hidden = true;
  panel.innerHTML = `
    <div class="fig-head">
      <b>3D 出图</b>
      <button id="fig-import-spec" class="small" title="导入已有 .figure.json，锁定完全相同的物理视角、阈值与渲染样式用于跨数据集对比 (⌘O)">套用参数档…</button>
      <button id="fig-close" class="small" title="关闭 (Esc)">✕</button>
    </div>

    <div class="fig-step" id="fig-s1">
      <div class="fig-title"><span class="fig-n">1</span>场景内容与自动分割</div>
      <div class="fig-row">
        <button class="primary" id="fig-autoseg" title="全自动识别膜、囊泡、微管、细丝/丝束与大分子颗粒，零手工涂抹直接用于 Color Zone 渲染">⚡ 全自动分割</button>
        <select id="fig-as-profile" title="自动分割场景配置" style="width:auto;font-size:11px;">
          <option value="auto">通用自动</option>
          <option value="cell">细胞薄片</option>
          <option value="complex">复合物/基体</option>
          <option value="resin">树脂双轴</option>
        </select>
        <select id="fig-as-anchor" title="细丝空间锚定范围（默认保留全部细丝，按需仅保留膜管内部或膜附近相连细丝）" style="width:auto;font-size:11px;">
          <option value="none">全部细丝</option>
          <option value="lumen">仅膜管内相连</option>
          <option value="shell:0..40nm">仅膜旁 40nm</option>
        </select>
      </div>
      <div id="fig-list" role="list"></div>
      <details class="fig-acc" id="fig-acc-manual">
        <summary>手工微调标记（可选）</summary>
        <div class="fig-acc-body">
          <div id="fig-add" class="fig-chips"></div>
          <div id="fig-other" class="fig-row" hidden>
            <input id="fig-other-name" type="text" maxlength="24" placeholder="结构名称" />
            <button class="small primary" id="fig-other-ok">加上</button>
          </div>
          <p class="dim" id="fig-hint"></p>
          <div class="fig-row">
            <button class="small" id="fig-back" hidden title="挂起 3D 回到二维切片微调标记（保留相机与 PDB 贴合）">去二维微调</button>
            <button class="small" id="fig-fill" hidden title="按形状补齐未标中间层">补齐中间层</button>
          </div>
        </div>
      </details>
      <details class="fig-acc" id="fig-acc-mol">
        <summary>🧬 叠加分子 (PDB) 与贴合密度</summary>
        <div class="fig-acc-body" id="fig-mol-host"></div>
      </details>
    </div>

    <div class="fig-step" id="fig-s2">
      <div class="fig-title"><span class="fig-n">2</span>密度表面与顶刊样式</div>
      <div class="fig-row" id="fig-open-row">
        <button class="primary" id="fig-make">打开三维渲染</button>
      </div>
      <div class="fig-lock-bar" id="fig-thr-bar" hidden>
        <span class="dim" style="white-space:nowrap;">阈值</span>
        <input type="range" id="fig-sigma" min="0.2" max="4.5" step="0.05" value="1.5" title="等值面阈值 ([ / ] 微调 ±0.05σ)" />
        <span id="fig-sigma-val" style="min-width:3.2em;text-align:right;font-variant-numeric:tabular-nums;">1.50σ</span>
        <select id="fig-thr-mode" title="跨图对比锁定模式">
          <option value="sigma">按 σ</option>
          <option value="volume">按体积比</option>
          <option value="level">绝对值</option>
        </select>
        <button class="small" id="fig-thr-lock" title="锁定当前阈值用于跨样品对比">🔓</button>
      </div>
      <div class="fig-styles" id="fig-styles"></div>
      <details class="fig-acc" id="fig-acc-density">
        <summary>密度、Color Zone 与标量场</summary>
        <div class="fig-acc-body" id="fig-density-host"></div>
      </details>
      <div class="fig-row" id="fig-slice-row">
        <label class="fig-check"><input type="checkbox" id="fig-slice-on" /> 带断层切片</label>
        <input type="range" id="fig-slice" min="0" max="1" step="0.001" value="0.5" style="flex:1;" title="切片位置" />
      </div>
      <div id="fig-obj"></div>
      <div class="fig-row"><button class="small" id="fig-show-all" hidden>显示隐藏的物体</button></div>
      <div class="fig-legend-preview" id="fig-legend-preview" title="导出图片时将自动绘制的图例预览"></div>
    </div>

    <div class="fig-export-sticky" id="fig-s5">
      <div class="fig-views" id="fig-views"></div>
      <div class="fig-row">
        <label class="fig-check" title="绘制物理比例尺 (B)"><input type="checkbox" id="fig-bar" checked /> 比例尺</label>
        <label class="fig-check" title="自动绘制分类图例或标量色带 (L)"><input type="checkbox" id="fig-legend" checked /> 图例</label>
        <label class="fig-check" title="透明背景 PNG"><input type="checkbox" id="fig-clear" /> 透明</label>
        <select id="fig-size" title="导出长边像素" style="width:auto;font-size:11px;margin-left:auto;">
          <option value="2400">2400px</option>
          <option value="3600" selected>3600px</option>
        </select>
      </div>
      <div class="fig-row">
        <button class="primary" id="fig-png" title="保存高分辨率 PNG + 完整 .figure.json v2 (⌘S)">保存单图</button>
        <button class="primary" id="fig-pano" title="一键导出 1:1 物理三视图全景 XY+XZ+YZ + 自动图例 + 单一比例尺 (⌘⇧S)">三视图全景</button>
      </div>
      <div class="fig-row">
        <button class="small" id="fig-mp4" title="导出 8 秒转圈 MP4">转圈视频</button>
        <button class="small" id="fig-obj-export" title="导出带颜色和分区的 GLB / OBJ 网格">导出网格</button>
        <button class="small" id="fig-cam-lock" title="锁定当前相机视角">视角 🔓</button>
      </div>
      <div class="fig-foot"><span id="fig-status" role="status" class="dim"></span><button id="fig-cancel" class="small" hidden>取消</button></div>
    </div>`;
  $("stage").append(panel);

  const barBox = document.createElement("div");
  barBox.id = "fig-scalebar";
  barBox.hidden = true;
  barBox.innerHTML = "<span></span><i></i>";
  $("stage").append(barBox);

  const status = (t) => { $("fig-status").textContent = t || ""; };
  const labels = () => P.labels;
  const volume = () => P.volume;
  const compose = () => P.figureCompose;
  const usable = () => !!(S.info && S.info.sizeZ > 1);
  const labelsHere = () => !!(labels() && labels().token() === S.token);
  const styleOf = (key) => STYLES.find((s) => s.key === key) || STYLES[0];

  // Remember accordion expand states
  for (const id of ["fig-acc-manual", "fig-acc-mol", "fig-acc-density"]) {
    const el = $(id);
    if (!el) continue;
    const saved = localStorage.getItem(`tmv.fig.acc.${id}`);
    if (saved === "1") el.open = true;
    el.addEventListener("toggle", () => localStorage.setItem(`tmv.fig.acc.${id}`, el.open ? "1" : "0"));
  }

  function structures() {
    if (!labelsHere()) return [];
    const ks = new Set(labels().used());
    for (const k of F.made) ks.add(k);
    return [...ks].sort((a, b) => a - b);
  }

  function objectCounts() {
    const m = F.three && volume().surfacesReady() ? volume().mesh() : null;
    if (!m) return null;
    const n = new Map();
    for (const o of m.objects) n.set(o.label, (n.get(o.label) || 0) + 1);
    return n;
  }

  function sourceBadgeOf(k) {
    const lab = labels();
    const mat = lab && lab.materialOf ? lab.materialOf(k) : null;
    const src = mat && mat.source;
    if (!src) return "";
    if (src === "membrain") return "MemBrain";
    if (src.startsWith("sam")) return src.toUpperCase();
    return "数学";
  }

  function renderList() {
    const list = $("fig-list");
    list.replaceChildren();
    const ks = structures();
    const counts = objectCounts();
    for (const k of ks) {
      const row = document.createElement("div");
      row.className = "fig-struct" + (k === F.marking ? " on" : "");
      row.setAttribute("role", "listitem");
      const sw = document.createElement("span");
      sw.className = "fig-sw";
      sw.style.background = `rgb(${labels().colorOf(k).join(",")})`;
      const name = document.createElement("span");
      name.className = "fig-name";
      name.textContent = labels().nameOf(k);
      name.title = "双击或点击标记微调";
      const badgeTxt = sourceBadgeOf(k);
      const badge = badgeTxt ? Object.assign(document.createElement("span"), { className: "fig-badge", textContent: badgeTxt }) : null;
      const n = document.createElement("span");
      n.className = "dim fig-count";
      const marked = labels().count(k) > 0;
      n.textContent = !marked ? "未标" : counts ? `${counts.get(k) || 0}` : "已标";
      const eye = document.createElement("button");
      eye.className = "small fig-eye" + (labels().hidden(k) ? " off" : "");
      eye.textContent = labels().hidden(k) ? "隐" : "显";
      eye.title = "显示/隐藏此结构";
      eye.addEventListener("click", () => {
        labels().setMaterial(k, { hidden: !labels().hidden(k) });
        renderList();
        if (F.three && $("vp-iso-color").value === "labels") volume().recolorIsoMesh();
        renderLegendPreview();
      });
      const mark = document.createElement("button");
      mark.className = "small" + (k === F.marking ? " primary" : "");
      mark.textContent = k === F.marking ? "标中" : "标";
      mark.title = "去二维切片微调此结构（保留三维视角）";
      mark.addEventListener("click", () => startMarking(k));
      row.append(sw, name);
      if (badge) row.append(badge);
      row.append(n, eye, mark);
      list.append(row);
    }

    const names = new Set(ks.map((k) => labels().nameOf(k)));
    const add = $("fig-add");
    add.replaceChildren();
    for (const [name, rgb] of PRESETS) {
      if (names.has(name)) continue;
      const b = document.createElement("button");
      b.className = "fig-chip";
      b.textContent = name;
      b.style.setProperty("--c", `rgb(${rgb.join(",")})`);
      b.addEventListener("click", () => addStructure(name, rgb));
      add.append(b);
    }
    const other = document.createElement("button");
    other.className = "fig-chip fig-chip-other";
    other.textContent = "+其他…";
    other.addEventListener("click", () => {
      $("fig-other").hidden = false;
      $("fig-other-name").focus();
    });
    add.append(other);
    $("fig-hint").textContent = !labelsHere()
      ? "可点上方「⚡ 全自动分割」或直接用原始密度等值面出图。"
      : F.marking
        ? `正在二维切片标记「${labels().nameOf(F.marking)}」：标完直接点「打开三维渲染」瞬间恢复视角。`
        : "点「⚡ 全自动分割」自动识别膜/囊泡/微管/丝束/颗粒并接入 Color Zone。";
  }

  function addStructure(name, rgb) {
    if (!labelsHere()) return toast("这张图暂不支持标记");
    const k = labels().materialLabel(name, rgb);
    F.made.add(k);
    startMarking(k);
  }

  $("fig-other-ok").addEventListener("click", () => {
    const name = $("fig-other-name").value.trim();
    if (!name) return;
    const known = PRESETS.find(([n]) => n === name);
    addStructure(name, known ? known[1] : EXTRA[F.made.size % EXTRA.length]);
    $("fig-other-name").value = "";
    $("fig-other").hidden = true;
  });
  $("fig-other-name").addEventListener("keydown", (e) => {
    if (e.key === "Enter") $("fig-other-ok").click();
    e.stopPropagation();
  });

  /// Suspends 3D (WITHOUT closing or losing camera/PDB/fitmap!) and jumps to 2D slice marking.
  function startMarking(k) {
    if (!labelsHere() || F.busy) return;
    if (F.three) {
      volume().suspend();
      F.three = false;
      barBox.hidden = true;
    }
    F.marking = k;
    labels().mark(k);
    renderList();
    sync();
  }

  // ---------- Auto-Seg 1-click integration ----------

  async function runAutoSeg() {
    if (F.busy || !usable()) return;
    F.busy = "autoseg";
    const profile = $("fig-as-profile").value || "auto";
    const filamentAnchor = $("fig-as-anchor")?.value || "none";
    status("正在运行全自动三维分割（膜 / 囊泡 / 微管 / 细丝 / 颗粒）…");
    sync();
    try {
      const rep = await invoke("autoseg_run", {
        req: {
          token: S.token,
          c: 0,
          t: S.t || 0,
          profile,
          quality: "standard",
          sam: "off",
          filamentBridge: "auto",
          filamentPyramid: "auto",
          filamentAnchor,
          pixelA: S.px && S.px.x > 0 ? (S.px.unit === "nm" ? S.px.x * 10 : S.px.x) : null,
        },
      });
      if (labelsHere() && labels().reload) await labels().reload();
      else if (labelsHere() && labels().refresh) await labels().refresh();
      const clsCount = (rep && rep.classes ? rep.classes.length : 0);
      const pyrMode = rep && rep.pyramid ? rep.pyramid.mode : null;
      const pyrBadge =
        pyrMode === "multi_volume_3scale"
          ? " · 真3体积金字塔 (bin4+bin2+bin1)"
          : pyrMode === "multi_volume_2scale"
            ? " · 真2体积金字塔 (bin4+bin2)"
            : pyrMode === "multi_volume_hybrid"
              ? " · 多尺度混合金字塔"
              : "";
      status(`自动分割完成：识别 ${clsCount} 类结构（${(rep.seconds || 0).toFixed(1)} 秒${pyrBadge}），已接入 Color Zone`);
      if (!F.three) {
        await make3d();
      }
      if (F.three && clsCount > 0) {
        await volume().setColorMode("labels");
        if (F.style === "soft") pickStyle("goodsell");
      }
      renderList();
      renderLegendPreview();
    } catch (e) {
      status(`自动分割失败：${e.message || e}`);
    } finally {
      F.busy = "";
      sync();
    }
  }

  // ---------- 3D figure lifecycle (adopt controls, preserve camera) ----------

  function figSettings() {
    return { ...styleOf(F.style).fig, slice: $("fig-slice-on").checked };
  }

  function applyFigure() {
    if (!F.three) return;
    const v = volume().view();
    if (!v) return;
    v.settings.showSlice = $("fig-slice-on").checked;
    v.settings.slice = parseFloat($("fig-slice").value);
    volume().setFigure(figSettings());
  }

  const wait = (ms) => new Promise((r) => setTimeout(r, ms));

  function adoptControls() {
    volume().adopt({
      "vp-iso-box": $("fig-density-host"),
      "vp-mol-box": $("fig-mol-host"),
      "vp-obj": $("fig-obj"),
    });
  }

  async function make3d() {
    if (F.busy || !usable()) return;
    F.busy = "open";
    F.marking = 0;
    const token = S.token;
    const hasLab = labelsHere() && labels().any();
    status(volume().isSuspended() ? "正在恢复三维场景…" : hasLab ? "正在生成三维表面…" : "正在提取原始密度高精度等值面…");
    sync();
    try {
      if (hasLab) await labels().flush();
      const resumed = await volume().resume();
      if (!resumed) {
        volume().openSurfaces();
        for (let i = 0; i < 600 && (!volume().surfacesReady() || volume().isBusy()); i++) {
          await wait(150);
          if (token !== S.token || !F.open) return;
        }
        if (!volume().surfacesReady()) throw new Error("三维模型没有生成，请重试");
      }
      F.three = true;
      adoptControls();
      $("fig-slice-on").checked = styleOf(F.style).fig.slice;
      applyFigure();
      // Preserve user camera on subsequent re-entries! Auto-frame oblique ONLY once per document!
      if (!F.framedTokens.has(token)) {
        F.framedTokens.add(token);
        pickView("oblique");
      }
      syncSigmaFromVolume();
      status("");
      renderStyleButtons();
      renderViewButtons();
      renderLegendPreview();
    } catch (e) {
      status(String(e.message || e));
    } finally {
      F.busy = "";
      renderList();
      sync();
    }
  }

  function syncSigmaFromVolume() {
    const s = parseFloat($("vp-iso-sigma").value);
    if (Number.isFinite(s)) {
      $("fig-sigma").value = String(s);
      $("fig-sigma-val").textContent = `${s.toFixed(2)}σ`;
    }
  }

  function pickStyle(key) {
    F.style = key;
    volume().clearGlassOverride();
    $("fig-slice-on").checked = styleOf(key).fig.slice;
    applyFigure();
    renderStyleButtons();
    sync();
  }

  function pickView(key) {
    if (F.camLock) return toast("视角已锁定，请先解锁再切换");
    const v = volume().view();
    if (!v) return;
    if (key === "fit") {
      v.resetView();
      F.view = "";
      sync();
      return;
    }
    const d = VIEWS.find((x) => x.key === key);
    if (!d) return;
    F.view = key;
    v.lookFrom(d.at[0], d.at[1]);
    sync();
  }

  // ---------- Style & View strips (lazy cached thumbnails, ZERO slider-drag spam!) ----------

  function toCanvas(px, w, h) {
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    c.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(px.buffer, px.byteOffset, px.length), w, h), 0, 0);
    return c;
  }

  function renderStyleButtons(forceThumbs = false) {
    const host = $("fig-styles");
    const v = volume().view();
    const revKey = `${S.token}:${volume().sceneRev()}`;
    const shouldRenderThumb = F.three && v && volume().surfacesReady() && !F.busy && (forceThumbs || revKey !== F.lastThumbKey || !host.children.length);

    if (!shouldRenderThumb && host.children.length === STYLES.length) {
      for (const b of host.children) b.classList.toggle("on", b.dataset.key === F.style);
      return;
    }

    host.replaceChildren();
    const keepFig = v ? v.settings.fig : null;
    const h = 72, w = 84;
    if (shouldRenderThumb) F.lastThumbKey = revKey;
    for (const st of STYLES) {
      const b = document.createElement("button");
      b.className = "fig-thumb" + (st.key === F.style ? " on" : "");
      b.dataset.key = st.key;
      b.title = st.tip;
      if (shouldRenderThumb) {
        v.settings.fig = { ...st.fig, slice: false };
        const px = v.snapshot(w, h);
        if (px) b.append(toCanvas(px, w, h));
      }
      const cap = document.createElement("span");
      cap.textContent = st.name;
      b.append(cap);
      b.addEventListener("click", () => pickStyle(st.key));
      host.append(b);
    }
    if (shouldRenderThumb && v) {
      v.settings.fig = keepFig;
      v.draw();
    }
  }

  function renderViewButtons() {
    const host = $("fig-views");
    host.replaceChildren();
    const items = [...VIEWS, { key: "fit", name: "适合窗口", tip: "重新居中和缩放场景" }];
    for (const it of items) {
      const b = document.createElement("button");
      b.className = "small" + (it.key === F.view ? " primary" : "");
      b.textContent = it.name;
      b.title = it.tip;
      b.addEventListener("click", () => pickView(it.key));
      host.append(b);
    }
  }

  // ---------- Live Legend preview & Scale Bar ----------

  function currentLegendSpec() {
    if (!compose()) return null;
    const cMode = $("vp-iso-color") ? $("vp-iso-color").value : "uniform";
    const cmap = $("vp-iso-cmap") ? $("vp-iso-cmap").value : "viridis";
    const labelMap = { height: "Z 高度", radial: "径向距离", volume: "Local NCC" };
    return compose().buildLegendSpec({
      isoMesh: volume().isoMesh(),
      dustFilter: volume().isoDustFilter(),
      segMesh: volume().mesh(),
      labelsApi: labelsHere() ? labels() : null,
      molecules: volume().molecules(),
      colorMode: cMode,
      colormap: cmap,
      scalarLabel: labelMap[cMode],
      scalarUnit: cMode === "volume" ? "" : undefined,
      lockedOrder: F.lockedLegendOrder,
    });
  }

  function renderLegendPreview() {
    const box = $("fig-legend-preview");
    box.replaceChildren();
    if (!F.three || !F.legend) return;
    const spec = currentLegendSpec();
    if (!spec) return;
    if (spec.kind === "colorbar") {
      const span = document.createElement("span");
      span.textContent = `色带图例：${spec.title} [${spec.lo.toFixed(2)} .. ${spec.hi.toFixed(2)}]（含无数据色块）`;
      box.append(span);
      return;
    }
    for (const it of spec.items) {
      const el = document.createElement("span");
      el.className = "fig-leg-item";
      const sw = document.createElement("i");
      sw.style.background = `rgb(${it.rgb.join(",")})`;
      el.append(sw, document.createTextNode(it.name));
      box.append(el);
    }
  }

  function syncBar() {
    const v = volume().view();
    const show = F.three && F.bar && v && volume().isOpen() && compose();
    const upp = show ? v.unitsPerPixel(v.canvas.clientHeight) : 0;
    const b = show && upp > 0 ? compose().computeScaleBar(v.aspect() * v.canvas.clientHeight, upp, S.px.unit, 0.18) : null;
    barBox.hidden = !b;
    if (!b) return;
    barBox.style.left = `${freeRect().x0 + 24}px`;
    const isDarkBg = (styleOf(F.style).fig.bg[0] + styleOf(F.style).fig.bg[1] + styleOf(F.style).fig.bg[2]) < 1.2;
    barBox.classList.toggle("dark", isDarkBg);
    barBox.firstChild.textContent = b.text;
    barBox.lastChild.style.width = `${b.px}px`;
  }

  // ---------- .figure.json v2 Import & Replay ----------

  async function importSpecPath(path) {
    if (!path || F.busy || !usable()) return;
    try {
      const rawBytes = await invoke("read_file_bytes", { path }).catch(() => null);
      let text;
      if (rawBytes) text = new TextDecoder().decode(new Uint8Array(rawBytes));
      else text = await invoke("read_text_file", { path });
      const parsed = JSON.parse(text);
      if (!F.three) await make3d();
      if (parsed.style && parsed.style.preset && STYLES.some((s) => s.key === parsed.style.preset)) {
        F.style = parsed.style.preset;
      }
      const mode = F.thrMode || (parsed.surface && parsed.surface.threshold && parsed.surface.threshold.mode) || "sigma";
      const { spec, warnings } = await volume().applySpec(parsed, { thresholdMode: mode });
      if (spec.annotations) {
        F.bar = spec.annotations.scaleBar !== false;
        F.legend = spec.annotations.legend !== false;
        F.clear = !!spec.annotations.transparentBg;
        $("fig-bar").checked = F.bar;
        $("fig-legend").checked = F.legend;
        $("fig-clear").checked = F.clear;
      }
      if (spec.color && Array.isArray(spec.color.zones) && spec.color.zones.length) {
        F.lockedLegendOrder = spec.color.zones.filter((z) => z.verts > 0).map((z) => ({ id: z.id, name: z.name, rgb: z.rgb }));
      }
      F.camLock = true;
      F.thrLock = true;
      F.lockedSource = path.split(/[\\/]/).pop();
      applyFigure();
      syncSigmaFromVolume();
      renderStyleButtons(true);
      renderLegendPreview();
      sync();
      status(`已套用 ${F.lockedSource}（视角+阈值已锁${warnings.length ? "；" + warnings[0] : ""}）`);
    } catch (e) {
      status(`套用参数档失败：${e.message || e}`);
    }
  }

  async function importSpec() {
    if (F.busy || !usable()) return;
    const dir = S.info ? dirname(S.info.path) : saveDir();
    const path = await invoke("pick_figure_json", { dir }).catch(() => null);
    if (path) await importSpecPath(path);
  }

  async function openFromSpec(specPath, sourcePath) {
    if (!specPath) return;
    let src = sourcePath || "";
    if (!usable() && src) {
      try {
        await openPath(src);
      } catch {
        const sib = `${dirname(specPath)}/${basename(src)}`;
        if (sib !== src) await openPath(sib).catch(() => {});
      }
    }
    if (!usable()) return;
    if (!F.open) await open();
    await importSpecPath(specPath);
  }

  // ---------- Export (PNG, Panorama, MP4, Mesh + visible sidecar provenance errors!) ----------

  const stem = () => S.info.path.split(/[\\/]/).pop().replace(/\.[^.]+$/, "");

  async function askPath(name, filter) {
    const own = await invoke("figure_dir", { path: S.info.path }).catch(() => null);
    const path = await invoke("pick_save_path", { dir: own || saveDir(), name, ...filter }).catch(() => null);
    if (path && !own) setSaveDir(dirname(path));
    return path;
  }
  const saved = () => document.dispatchEvent(new CustomEvent("tmv-folder-changed"));

  function sizeFor(long) {
    const v = volume().view();
    const a = v.aspect();
    const cap = Math.min(long, v.maxSize());
    let w = a >= 1 ? cap : cap * a, h = a >= 1 ? cap / a : cap;
    return [Math.max(2, Math.round(w / 2) * 2), Math.max(2, Math.round(h / 2) * 2)];
  }

  function renderRawPicture(w, h, opts = {}) {
    const v = volume().view();
    const maxPixels = 28_000_000;
    let ss = Math.max(w, h) * 2 <= Math.min(v.maxSize(), 8192) && w * h * 4 <= maxPixels ? 2 : 1;
    const keep = v.settings.fig;
    const fig = { ...figSettings() };
    if (opts.clear) fig.bg = [fig.bg[0], fig.bg[1], fig.bg[2], 0];
    v.settings.fig = fig;
    const px = v.snapshot(w * ss, h * ss);
    v.settings.fig = keep;
    if (!px) return null;
    let c = toCanvas(px, w * ss, h * ss);
    if (ss > 1) {
      const d = document.createElement("canvas");
      d.width = w;
      d.height = h;
      const g = d.getContext("2d");
      g.imageSmoothingQuality = "high";
      g.drawImage(c, 0, 0, w, h);
      c = d;
    }
    return { canvas: c, fig, ss };
  }

  async function writeProvenance(pngPath, extra = {}) {
    const spec = volume().captureSpec({
      thresholdMode: F.thrMode,
      style: { preset: F.style, fig: figSettings() },
      annotations: { scaleBar: F.bar, legend: F.legend, triad: true, transparentBg: F.clear },
      output: extra.output || { kind: "single", longSidePx: F.exportSize, crop: true, supersample: extra.supersample || 2 },
      locks: { camera: F.camLock, threshold: F.thrLock, appearance: false },
      provenance: { imagePng: pngPath, ...extra.provenance },
    });
    const bytes = new TextEncoder().encode(JSON.stringify(spec, null, 2) + "\n");
    await writeFile(`${pngPath}.figure.json`, bytes);
  }

  async function savePng() {
    if (!F.three || F.busy) return;
    const path = await askPath(`${stem()}_figure.png`);
    if (!path) return;
    F.busy = "png";
    status("正在渲染高分辨率论文单图…");
    sync();
    await wait(25);
    try {
      const [w, h] = sizeFor(F.exportSize);
      const raw = renderRawPicture(w, h, { clear: F.clear });
      if (!raw) throw new Error("三维图尚未就绪");
      const v = volume().view();
      const composed = compose().composeStill(raw.canvas, {
        bg: raw.fig.bg,
        transparent: F.clear,
        crop: true,
        scaleBar: F.bar,
        legend: F.legend,
        legendSpec: currentLegendSpec(),
        unitPerPx: v.unitsPerPixel(h),
        unit: S.px ? S.px.unit : "Å",
      });
      const blob = await new Promise((res) => composed.canvas.toBlob(res, "image/png"));
      await writeFile(path, new Uint8Array(await blob.arrayBuffer()));
      let sidecarWarn = "";
      try {
        await writeProvenance(path, { supersample: raw.ss, output: { kind: "single", longSidePx: F.exportSize, crop: true, supersample: raw.ss }, provenance: { widthPx: composed.canvas.width, heightPx: composed.canvas.height } });
      } catch (se) {
        sidecarWarn = `（警告：.figure.json 写入失败：${se.message || se}）`;
      }
      status(`已保存 ${composed.canvas.width} × ${composed.canvas.height} px${sidecarWarn}：${path}`);
      saved();
    } catch (e) {
      status(`保存失败：${e.message || e}`);
    } finally {
      F.busy = "";
      sync();
      volume().view().draw();
    }
  }

  async function savePanorama() {
    if (!F.three || F.busy) return;
    const path = await askPath(`${stem()}_panorama_xy_xz_yz.png`);
    if (!path) return;
    F.busy = "pano";
    status("正在渲染 1:1 物理三视图全景 (XY + XZ + YZ)…");
    sync();
    await wait(25);
    const v = volume().view();
    const keepZScale = v.settings.zScale;
    try {
      v.settings.zScale = 1.0;
      const ext = v.extent();
      const layout = P.surfaces.computePanoramaLayout(ext, F.exportSize, 22, 36);
      const fig = { ...figSettings(), slice: false };
      if (F.clear) fig.bg = [fig.bg[0], fig.bg[1], fig.bg[2], 0];
      const maxTex = Math.min(v.maxSize(), 8192);
      const panelCanvases = {};
      let minSS = 2;
      for (const key of ["xz", "xy", "yz"]) {
        const p = layout.panels[key];
        const ss = Math.max(p.w, p.h) * 2 <= maxTex && p.w * p.h * 4 <= 28_000_000 ? 2 : 1;
        minSS = Math.min(minSS, ss);
        const px = v.snapshotWithBasis(p.w * ss, p.h * ss, p, fig);
        if (!px) throw new Error(`渲染 ${p.name} 失败`);
        panelCanvases[key] = toCanvas(px, p.w * ss, p.h * ss);
      }
      const unitPerPx = S.px && S.info && S.px.x > 0 ? ((S.px.x * S.info.width) / (2 * ext[0])) / layout.pxPerWorld : 0;
      const composed = compose().composePanorama(panelCanvases, layout, {
        bg: fig.bg,
        transparent: F.clear,
        scaleBar: F.bar,
        legend: F.legend,
        legendSpec: currentLegendSpec(),
        triad: true,
        unitPerPx,
        unit: S.px ? S.px.unit : "Å",
      });
      const blob = await new Promise((res) => composed.canvas.toBlob(res, "image/png"));
      await writeFile(path, new Uint8Array(await blob.arrayBuffer()));
      let sidecarWarn = "";
      try {
        await writeProvenance(path, { supersample: minSS, output: { kind: "panorama", longSidePx: F.exportSize, crop: false, supersample: minSS }, provenance: { widthPx: composed.canvas.width, heightPx: composed.canvas.height, enforcedZScale: 1.0 } });
      } catch (se) {
        sidecarWarn = `（警告：.figure.json 写入失败：${se.message || se}）`;
      }
      status(`已保存三视图 ${composed.canvas.width} × ${composed.canvas.height} px${sidecarWarn}：${path}`);
      saved();
    } catch (e) {
      status(`三视图导出失败：${e.message || e}`);
    } finally {
      v.settings.zScale = keepZScale;
      F.busy = "";
      sync();
      v.draw();
    }
  }

  const movieCall = (method, args, bytes) => invoke("figure_movie", bytes ?? new Uint8Array(0), {
    headers: { "x-method": method, "x-args": encodeURIComponent(JSON.stringify(args ?? null)) },
  });

  async function saveMovie() {
    if (!F.three || F.busy) return;
    const path = await askPath(`${stem()}_figure.mp4`, { filter: "MP4", exts: ["mp4"] });
    if (!path) return;
    const v = volume().view();
    const FPS = 30, N = 240;
    let [w, h] = sizeFor(1920);
    if (h > 2160) { w = Math.round((w * 2160) / h / 2) * 2; h = 2160; }
    F.busy = "mp4";
    F.stop = false;
    sync();
    const yaw0 = v.yaw;
    let begun = false;
    try {
      await movieCall("begin", { path, width: w, height: h, fps: FPS, quality: 0.8 });
      begun = true;
      for (let i = 0; i < N; i++) {
        if (F.stop) throw new Error("已取消");
        v.yaw = yaw0 + (2 * Math.PI * i) / N;
        const raw = renderRawPicture(w, h);
        if (!raw) throw new Error("三维图尚未就绪");
        const px = raw.canvas.getContext("2d").getImageData(0, 0, w, h).data;
        await movieCall("frame", null, new Uint8Array(px.buffer, px.byteOffset, px.length));
        status(`正在制作转圈视频 ${Math.round((100 * (i + 1)) / N)}%`);
      }
      await movieCall("finish");
      begun = false;
      status(`已保存 ${path}`);
      saved();
    } catch (e) {
      if (begun) await movieCall("cancel").catch(() => {});
      status(F.stop ? "已取消" : `视频失败：${e.message || e}`);
    } finally {
      v.yaw = yaw0;
      F.busy = "";
      sync();
      v.draw();
    }
  }

  // ---------- Panel state, events & keyboard shortcuts ----------

  function sync() {
    const has = usable();
    $("fig-autoseg").disabled = !has || !!F.busy;
    $("fig-import-spec").disabled = !has || !!F.busy;
    $("fig-open-row").hidden = F.three;
    $("fig-make").disabled = !has || !!F.busy;
    $("fig-make").textContent = F.busy === "open" ? "正在打开…" : volume().isSuspended() ? "恢复三维场景" : "打开三维渲染";
    $("fig-back").hidden = !F.three;
    $("fig-fill").hidden = !(F.marking && labelsHere() && labels().count(F.marking) > 0);
    $("fig-thr-bar").hidden = !F.three;
    $("fig-thr-bar").classList.toggle("locked", F.thrLock);
    $("fig-thr-lock").textContent = F.thrLock ? "🔒" : "🔓";
    $("fig-sigma").disabled = F.thrLock || !!F.busy;
    $("fig-cam-lock").textContent = F.camLock ? "视角 🔒" : "视角 🔓";
    $("fig-show-all").hidden = !(F.three && volume().hiddenObjects() > 0);
    for (const id of ["fig-png", "fig-pano", "fig-mp4", "fig-obj-export"]) $(id).disabled = !F.three || !!F.busy;
    $("fig-slice").hidden = !$("fig-slice-on").checked;
    $("fig-cancel").hidden = !(F.busy === "mp4" || F.busy === "autoseg");
    syncBar();
  }

  function open() {
    if (!usable()) return;
    F.open = true;
    panel.hidden = false;
    button.classList.add("on");
    renderList();
    renderViewButtons();
    if (!F.three) make3d();
    else {
      adoptControls();
      renderStyleButtons();
      renderLegendPreview();
    }
    sync();
  }

  function close() {
    if (F.busy === "mp4") F.stop = true;
    if (F.busy === "autoseg") invoke("autoseg_cancel").catch(() => {});
    F.open = false;
    F.marking = 0;
    panel.hidden = true;
    button.classList.remove("on");
    volume().release();
    if (F.three) {
      // Leave figure styling cleanly while keeping 3D session intact if user returns!
      volume().setFigure(null);
      volume().suspend();
      F.three = false;
    }
    barBox.hidden = true;
  }

  button.addEventListener("click", () => (F.open ? close() : open()));
  $("fig-close").addEventListener("click", close);
  $("fig-autoseg").addEventListener("click", runAutoSeg);
  $("fig-import-spec").addEventListener("click", importSpec);
  $("fig-make").addEventListener("click", make3d);
  $("fig-back").addEventListener("click", () => {
    const ks = structures();
    startMarking(ks.length ? (ks.includes(F.marking) ? F.marking : ks[0]) : 1);
  });
  $("fig-fill").addEventListener("click", async () => {
    if (!F.marking || !labelsHere()) return;
    const n = await labels().interpolate(F.marking);
    status(n ? `补齐了 ${n} 层` : "没有需要补齐的空层");
  });
  $("fig-show-all").addEventListener("click", () => { volume().showAll(); sync(); });
  $("fig-sigma").addEventListener("input", (e) => {
    if (F.thrLock) return;
    const v = parseFloat(e.target.value);
    $("fig-sigma-val").textContent = `${v.toFixed(2)}σ`;
    volume().setSigma(v, true);
  });
  $("fig-sigma").addEventListener("change", (e) => {
    if (F.thrLock) return;
    volume().setSigma(parseFloat(e.target.value), false);
  });
  $("fig-thr-mode").addEventListener("change", (e) => { F.thrMode = e.target.value; });
  $("fig-thr-lock").addEventListener("click", () => { F.thrLock = !F.thrLock; sync(); });
  $("fig-cam-lock").addEventListener("click", () => { F.camLock = !F.camLock; sync(); });
  $("fig-slice-on").addEventListener("change", () => { applyFigure(); sync(); });
  $("fig-slice").addEventListener("input", applyFigure);
  $("fig-bar").addEventListener("change", (e) => { F.bar = e.target.checked; syncBar(); });
  $("fig-legend").addEventListener("change", (e) => { F.legend = e.target.checked; renderLegendPreview(); });
  $("fig-clear").addEventListener("change", (e) => { F.clear = e.target.checked; });
  $("fig-size").addEventListener("change", (e) => { F.exportSize = +e.target.value || 3600; });
  $("fig-png").addEventListener("click", savePng);
  $("fig-pano").addEventListener("click", savePanorama);
  $("fig-mp4").addEventListener("click", saveMovie);
  $("fig-obj-export").addEventListener("click", async () => {
    if (!F.three || F.busy) return;
    const own = await invoke("figure_dir", { path: S.info.path }).catch(() => null);
    const path = await volume().exportMesh(own);
    if (path) { status(`已导出 ${path}`); saved(); }
  });
  $("fig-cancel").addEventListener("click", () => {
    F.stop = true;
    if (F.busy === "autoseg") invoke("autoseg_cancel").catch(() => {});
  });

  // React to mesh/color/PDB changes lazily (never on every slider drag!)
  document.addEventListener("tmv-3d-scene-changed", () => {
    if (!F.open || !F.three) return;
    syncSigmaFromVolume();
    renderStyleButtons();
    renderLegendPreview();
  });

  // Keyboard shortcuts when focus is NOT in an input/select
  window.addEventListener("keydown", (e) => {
    if (!F.open || !F.three) return;
    const tag = document.activeElement && document.activeElement.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "s") {
      e.preventDefault();
      if (e.shiftKey) savePanorama();
      else savePng();
      return;
    }
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "o") {
      e.preventDefault();
      importSpec();
      return;
    }
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key >= "1" && e.key <= "5") { pickStyle(STYLES[+e.key - 1].key); return; }
    const k = e.key.toLowerCase();
    if (k === "f") pickView("front");
    else if (k === "o") pickView("oblique");
    else if (k === "s") pickView("side");
    else if (k === "l") { F.legend = !F.legend; $("fig-legend").checked = F.legend; renderLegendPreview(); }
    else if (k === "b") { F.bar = !F.bar; $("fig-bar").checked = F.bar; syncBar(); }
    else if ((e.key === "[" || e.key === "]") && !F.thrLock) {
      const cur = parseFloat($("fig-sigma").value) || 1.5;
      const next = Math.max(0.2, Math.min(4.5, cur + (e.key === "]" ? 0.05 : -0.05)));
      $("fig-sigma").value = String(next);
      $("fig-sigma-val").textContent = `${next.toFixed(2)}σ`;
      volume().setSigma(next, false);
    } else if (e.key === "Escape" && F.busy) {
      $("fig-cancel").click();
    }
  });

  // Follow document changes cleanly
  let seenToken = 0, seenKey = "", redirected = "";
  setInterval(() => {
    button.disabled = !usable();
    const lm = S.info && /\.labels\.tif$/i.test(S.info.path) ? S.info.path : "";
    if (lm && lm !== redirected) {
      redirected = lm;
      const D = P.documents;
      const lmTab = D && D.current();
      openPath(lm.replace(/(\.series\d+)?\.labels\.tif$/i, "")).then(() => {
        if (lmTab && lmTab.path === lm && D.tabs.includes(lmTab) && D.current() !== lmTab) D.close(lmTab);
        if (usable()) open();
      }).catch(() => {});
      return;
    }
    if (!lm) redirected = "";
    if (!F.open) return;
    if (S.token !== seenToken) {
      seenToken = S.token;
      F.made.clear();
      F.marking = 0;
      F.three = false;
      F.lastThumbKey = "";
      if (!usable()) return close();
      renderList();
    }
    if (F.marking && S.tool !== "label") F.marking = 0;
    const key = labelsHere()
      ? structures().map((k) => `${k}:${labels().count(k) > 0}:${labels().hidden(k)}:${labels().nameOf(k)}:${labels().colorOf(k)}`).join("|") + `#${F.marking}#${F.three}`
      : "";
    if (key !== seenKey) {
      seenKey = key;
      renderList();
      renderLegendPreview();
    }
    sync();
  }, 450);

  window.TifMrcViewPro.figure = {
    open,
    close,
    importSpecPath,
    openFromSpec,
    inset: () => (panel.hidden ? 0 : panel.offsetWidth + 20),
    closed3d: () => {
      volume().release();
      F.three = false;
      barBox.hidden = true;
      if (F.open) sync();
    },
  };
})();
