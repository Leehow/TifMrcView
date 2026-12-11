"use strict";
// Minimalist 3-Step Desktop STA Selection & Review Controller (`ui/pro/sta/review.js`).
// Directly replaces `ui/pro/sta/shapes.js` (zero dual-UI maintenance debt!).
//
// Design invariants (Tri-Party Stage 4 `sta-desktop-selection-ux/tri-party/04_final_design.md`):
// 1. 3 biological-intent capsules (`颗粒` -> found.js zero-seg, `膜/囊泡` -> index open tomo #1 first, `细丝`).
// 2. Zero-IPC strictness slider via binary `TMVSCOR1` `ScoreTable` (`countsByQ[101]`).
// 3. Conflict cards (`polOk === 0`) DISABLE `Enter` (`E_NEEDS_SIDE`) and require `1` / `2` explicit side choice.
// 4. `F` ALWAYS flips in-place and STAYS on the current card for visual confirmation; NO global flip-all button!
// 5. `]` / `[` switches tomograms (never hijacks `Tab`); `H` / `V` hold-keys auto-reset on `blur`/`visibilitychange`.
// 6. WYSIWYG freeze passes authoritative `selectionDigest` -> `TMVSEED1` -> `tmv sta --seeds` (polar cone <= 60 deg).
(() => {
  const W = window.TifMrcViewPro?.sta;
  if (!W) return;
  const O = W.overlay;

  let opSeq = 1;
  const nextOpId = (prefix) => `${prefix}-${Date.now()}-${opSeq++}`;

  const R = W.review = {
    intent: "membrane", // "particle" | "membrane" | "filament"
    labelSource: "auto", // "auto" | "manual"
    session: null,
    askIndex: 0,
    tQ: 50,
    queue: Promise.resolve(),
    demoteBanner: null, // { unitId, demotedUnits }
    showOutDrawer: false,
    indexingAll: false,
    // Legacy compatibility state for `draw.js` / `found.js`
    legacyRaw: null,
    dismissed: new Map(),
  };

  // Mount minimalist 3-step selection & review UI directly before `#sta-auto-box`
  const box = document.createElement("section");
  box.id = "sta-review-ux";
  box.className = "sta-ux";
  box.innerHTML = `
    <div class="sta-ux-top">
      <div class="sta-ux-capsules" role="tablist" aria-label="选择目标类型">
        <button type="button" class="sta-cap" data-intent="particle" title="单颗粒直接挑取，无需膜分割">🟢 颗粒</button>
        <button type="button" class="sta-cap on" data-intent="membrane" title="按需先索引当前断层，支持膜与囊泡点选定侧">🔵 膜 / 囊泡</button>
        <button type="button" class="sta-cap" data-intent="filament" title="细丝与微管脊线">🟣 细丝</button>
      </div>
      <label class="sta-ux-src" title="自动分割存放在 STA 专属目录，绝不覆盖你的手工标注 .labels.tif">
        <span>分割来源</span>
        <select id="sta-ux-label-src">
          <option value="auto">自动分割</option>
          <option value="manual">我的手工标注</option>
        </select>
      </label>
    </div>

    <div id="sta-ux-particle-note" class="dim sta-ux-note" hidden>
      颗粒模式无需膜分割：直接在下方「经典手动标注」用 <b>点</b> 或 <b>涂例子</b> 标 2–3 个颗粒，或使用「自动找候选」卡片。
    </div>

    <div id="sta-ux-body">
      <div class="sta-ux-progress-bar">
        <span id="sta-ux-ready-text" class="dim">准备就绪：点击下方按钮先分析当前打开的断层</span>
        <span id="sta-ux-ro-badge" class="sta-badge warn" hidden>只读会话</span>
      </div>

      <div id="sta-ux-step1" class="sta-ux-step">
        <div class="al-row">
          <button id="sta-ux-index-cur" type="button" class="small primary">① 分析当前断层</button>
          <button id="sta-ux-index-all" type="button" class="small" hidden>应用到其余断层（后台）→</button>
        </div>
        <p id="sta-ux-probe-hint" class="dim"></p>
        <div id="sta-ux-side-warn" class="sta-ux-banner warn" hidden>
          <span>膜法线正对屏幕，平面视图无法分辨内外侧</span>
          <button id="sta-ux-open-side" type="button" class="small">切到侧面 (XZ) 点朝向</button>
        </div>
        <div id="sta-ux-neg-banner" class="sta-ux-banner" hidden>
          <span id="sta-ux-neg-text"></span>
          <button id="sta-ux-neg-only1" type="button" class="small">仅删这 1 处</button>
          <button id="sta-ux-neg-undo" type="button" class="small">撤销</button>
        </div>
      </div>

      <div id="sta-ux-step2" class="sta-ux-step" hidden>
        <div class="sta-ux-pills">
          <span id="sta-ux-pill-auto" class="sta-pill auto">✓ 已选 0 片（0 点）</span>
          <span id="sta-ux-pill-ask" class="sta-pill ask">? 待确认 0 片</span>
          <button id="sta-ux-pill-out" type="button" class="sta-pill out" title="按 E 显隐灰线，点击展开查看或捞回">× 已排除 0 片 ▸</button>
        </div>

        <div class="sta-ux-slider-row">
          <span class="dim">严格</span>
          <input id="sta-ux-slider" type="range" min="0" max="100" step="1" value="50" aria-label="选区严格度">
          <span class="dim">宽松</span>
        </div>

        <div id="sta-ux-card" class="sta-ux-card" hidden>
          <div class="sta-ux-card-head">
            <b id="sta-ux-card-title">待确认 1 / 1</b>
            <span class="sta-ux-card-nav">
              <button id="sta-ux-prev" type="button" class="small" title="上一张 (K)">←</button>
              <button id="sta-ux-next" type="button" class="small" title="下一张 (J)">→</button>
              <button id="sta-ux-sideview" type="button" class="small" title="切换正交侧面视图">看侧面</button>
            </span>
          </div>
          <p id="sta-ux-card-meta" class="dim"></p>
          <p id="sta-ux-card-reason" class="sta-ux-reason"></p>
          <div id="sta-ux-actions-conflict" class="al-row" hidden>
            <button id="sta-ux-side1" type="button" class="small primary" title="快捷键 1">← 选方向 1</button>
            <button id="sta-ux-side2" type="button" class="small primary" title="快捷键 2">选方向 2 →</button>
            <button id="sta-ux-drop-c" type="button" class="small" title="快捷键 X">× 不要</button>
          </div>
          <div id="sta-ux-actions-normal" class="al-row" hidden>
            <button id="sta-ux-flip" type="button" class="small" title="原地翻面并停留供核验 (F)">⇄ 翻面 (F)</button>
            <button id="sta-ux-accept" type="button" class="small primary" title="确认当前方向并跳下一项 (Enter)">✓ 收下 (⏎)</button>
            <button id="sta-ux-drop-n" type="button" class="small" title="快捷键 X">× 不要</button>
          </div>
        </div>

        <div id="sta-ux-out-drawer" class="sta-ux-out-drawer" hidden></div>

        <p class="dim sta-ux-keys">按住 <b>H</b> 隐叠加 · 按住 <b>V</b> 看原图 · <b>[ / ]</b> 切换断层 · <b>⌘/Ctrl+Z</b> 撤销</p>

        <div class="al-row sta-ux-go-row">
          <button id="sta-ux-go" type="button" class="primary" disabled>开始平均</button>
          <button id="sta-ux-undo-btn" type="button" class="small" title="撤销上一步 (⌘/Ctrl+Z)">撤销</button>
        </div>
      </div>

      <p id="sta-ux-msg" class="dim"></p>
    </div>
    <div id="sta-recipe-slot"></div>
  `;
  const autoBox = $("sta-auto-box");
  if (autoBox) autoBox.before(box);

  const openPathCur = () => S.info?.path || W.items?.[0]?.path || "";
  const currentTomoIdx = () => {
    const p = openPathCur();
    if (!R.session?.tomograms?.length) return 0;
    const norm = (s) => (s || "").replace(/\\/g, "/");
    const i = R.session.tomograms.findIndex((t) => norm(t.path) === norm(p) || t.name === p.split(/[\\/]/).pop());
    return i >= 0 ? i : 0;
  };
  const setMsg = (t, isErr) => {
    const el = $("sta-ux-msg");
    if (!el) return;
    el.textContent = t || "";
    el.classList.toggle("warn", !!isErr);
  };

  function setIntent(intent) {
    R.intent = intent;
    for (const b of box.querySelectorAll(".sta-cap")) {
      b.classList.toggle("on", b.dataset.intent === intent);
    }
    const isParticle = intent === "particle";
    $("sta-ux-particle-note").hidden = !isParticle;
    $("sta-ux-body").hidden = isParticle;
    if (isParticle) {
      // Zero membrane-seg overhead; open classic manual/found tools cleanly
      const classic = $("sta-classic-box");
      if (classic) classic.open = true;
    }
    render();
  }

  for (const b of box.querySelectorAll(".sta-cap")) {
    b.onclick = () => setIntent(b.dataset.intent);
  }
  $("sta-ux-label-src").onchange = async (e) => {
    R.labelSource = e.target.value;
    if (R.session) await ensureSession(true);
  };

  async function ensureSession(forceReopen) {
    if (!W.out || !W.items?.length) return null;
    if (R.session && !forceReopen && R.session.out === W.out) return R.session;
    const inputs = W.items.filter((i) => !W.cur().off.has(i.path)).map((i) => i.path);
    if (!inputs.length) return null;
    try {
      const s = await invoke("sta_pick_session_open", {
        out: W.out,
        inputs,
        intent: R.intent,
        labelSource: R.labelSource,
      });
      s.out = W.out;
      R.session = s;
      R.tQ = s.tQ ?? 50;
      $("sta-ux-slider").value = String(R.tQ);
      O.sessionId = s.sessionId;
      O.tomoIdx = currentTomoIdx();
      O.cache.clear();
      await refreshScoreTable();
      render();
      return s;
    } catch (e) {
      setMsg(`${e}`, true);
      return null;
    }
  }

  async function refreshScoreTable() {
    if (!R.session) return;
    try {
      const buf = await invoke("sta_pick_score_table", { sessionId: R.session.sessionId });
      O.setScoreTable(buf, R.tQ);
    } catch (_) { /* demo mode */ }
  }

  async function refreshSummary() {
    if (!R.session) return;
    const s = await invoke("sta_pick_summary", { sessionId: R.session.sessionId });
    s.out = R.session.out;
    R.session = s;
    await refreshScoreTable();
    render();
  }

  // Step 1a: Index ONLY the currently open tomogram first (~35s, zero cold-start 17-min block!)
  $("sta-ux-index-cur").onclick = async () => {
    if (W.busy) return;
    setMsg("");
    const sess = await ensureSession(false);
    if (!sess) { setMsg("请先打开至少一张三维断层图", true); return; }
    const idx = currentTomoIdx();
    $("sta-ux-index-cur").disabled = true;
    setMsg(`正在分析当前断层 (${sess.tomograms[idx]?.name || idx})…`);
    try {
      const updated = await invoke("sta_pick_index_tomogram", { sessionId: sess.sessionId, tomoIdx: idx });
      updated.out = sess.out;
      R.session = updated;
      O.sessionId = updated.sessionId;
      O.tomoIdx = idx;
      O.cache.clear();
      await refreshScoreTable();
      setTool("shapes");
      setMsg("当前断层已就绪：点击一片膜作为例子并点希望箭头朝向的一侧，或直接审阅待确认卡片");
      render();
    } catch (e) {
      setMsg(`${e}`, true);
    } finally {
      $("sta-ux-index-cur").disabled = false;
    }
  };

  // Step 1b: Background-index remaining tomograms without jumping active triage card!
  $("sta-ux-index-all").onclick = async () => {
    if (!R.session || R.indexingAll) return;
    R.indexingAll = true;
    $("sta-ux-index-all").disabled = true;
    const sessId = R.session.sessionId;
    const todo = R.session.tomograms.filter((t) => !t.ready).map((t) => t.tomoIdx);
    for (let k = 0; k < todo.length; k++) {
      if (!R.session || R.session.sessionId !== sessId) break;
      setMsg(`后台分析其余断层 (${k + 1}/${todo.length})… 新待确认项会自动排到队尾`);
      try {
        const updated = await invoke("sta_pick_index_tomogram", { sessionId: sessId, tomoIdx: todo[k] });
        updated.out = R.session.out;
        R.session = updated;
        await refreshScoreTable();
        render();
      } catch (e) {
        setMsg(`第 ${todo[k] + 1} 套分析失败：${e}`, true);
      }
    }
    R.indexingAll = false;
    $("sta-ux-index-all").disabled = false;
    setMsg("全部已选断层分析完成");
    render();
  };

  // Zero-IPC strictness slider: O(1) instant counts & 3-Path2D repaint on `input`; single journal op on `change`!
  const slider = $("sta-ux-slider");
  slider.oninput = () => {
    R.tQ = parseInt(slider.value, 10) || 50;
    const c = O.setStrictnessLocal(R.tQ);
    if (c) updatePills(c.autoUnits, c.autoSeeds, c.askUnits, c.outUnits);
  };
  slider.onchange = () => {
    if (!R.session) return;
    enqueueDecide({ setStrictness: { tQ: R.tQ } }, false);
  };

  function updatePills(autoU, autoS, askU, outU) {
    $("sta-ux-pill-auto").textContent = `✓ 已选 ${autoU} 片（${autoS.toLocaleString()} 点）`;
    $("sta-ux-pill-ask").textContent = `? 待确认 ${askU} 片`;
    $("sta-ux-pill-out").textContent = `× 已排除 ${outU} 片 ${R.showOutDrawer ? "▾" : "▸"}`;
    const go = $("sta-ux-go");
    const ready = R.session?.readyTomograms || 0;
    const total = R.session?.totalTomograms || 0;
    const suffix = askU > 0 ? `（跳过 ${askU} 处未确认）` : "";
    const partial = ready < total ? ` · 仅已就绪 ${ready}/${total} 套` : "";
    go.textContent = `开始平均 ${autoU} 片（${autoS} 点）${suffix}${partial}`;
    go.disabled = W.busy || autoS < 20 || R.session?.mode === "read_only";
  }

  function currentAskCard() {
    const q = R.session?.askQueue || [];
    if (!q.length) return null;
    if (R.askIndex >= q.length) R.askIndex = q.length - 1;
    if (R.askIndex < 0) R.askIndex = 0;
    return q[R.askIndex];
  }

  function focusCard(card) {
    if (!card) {
      O.focusUnitId = null;
      if (typeof draw === "function") draw();
      return;
    }
    O.focusUnitId = card.unitId;
    // Jump viewer Z to card's best Z slice if viewing that tomogram
    if (card.tomoIdx === currentTomoIdx() && typeof S !== "undefined" && S.info && card.bestZ < S.info.sizeZ) {
      S.z = card.bestZ;
      if (typeof window.goSlice === "function") window.goSlice(card.bestZ);
    }
    if (typeof draw === "function") draw();
  }

  function enqueueDecide(action, advanceAfter) {
    if (!R.session) return Promise.resolve();
    const sid = R.session.sessionId;
    const opId = nextOpId("dec");
    R.queue = R.queue.then(async () => {
      try {
        await invoke("sta_pick_decide", { sessionId: sid, opId, action });
        await refreshSummary();
        if (advanceAfter) {
          const q = R.session?.askQueue || [];
          if (R.askIndex >= q.length) R.askIndex = Math.max(0, q.length - 1);
          focusCard(currentAskCard());
        }
        setMsg("");
      } catch (e) {
        setMsg(`${e}`, true);
      }
    });
    return R.queue;
  }

  // Card action buttons
  $("sta-ux-prev").onclick = () => { R.askIndex = Math.max(0, R.askIndex - 1); render(); focusCard(currentAskCard()); };
  $("sta-ux-next").onclick = () => {
    const n = R.session?.askQueue?.length || 1;
    R.askIndex = Math.min(n - 1, R.askIndex + 1);
    render();
    focusCard(currentAskCard());
  };
  $("sta-ux-sideview").onclick = () => {
    if (typeof window.setAxis === "function") window.setAxis(S.axis === "xy" ? "xz" : "xy");
  };
  $("sta-ux-open-side").onclick = () => {
    if (typeof window.setAxis === "function") window.setAxis("xz");
    $("sta-ux-side-warn").hidden = true;
  };
  $("sta-ux-side1").onclick = () => {
    const c = currentAskCard();
    if (c) enqueueDecide({ chooseSide: { unitId: c.unitId, side: 1 } }, true);
  };
  $("sta-ux-side2").onclick = () => {
    const c = currentAskCard();
    if (c) enqueueDecide({ chooseSide: { unitId: c.unitId, side: 2 } }, true);
  };
  // `F`: ALWAYS flip in-place and STAY on current card!
  $("sta-ux-flip").onclick = () => {
    const c = currentAskCard();
    if (c) enqueueDecide({ flipUnit: { unitId: c.unitId } }, false);
  };
  // `Enter`: ONLY enabled on non-conflict cards!
  $("sta-ux-accept").onclick = () => {
    const c = currentAskCard();
    if (!c || c.conflict) { setMsg("极性冲突卡禁止盲按 Enter，请按 1 或 2 明确选一侧", true); return; }
    enqueueDecide({ acceptUnit: { unitId: c.unitId, sign: c.sign || 1 } }, true);
  };
  const dropCurrent = () => {
    const c = currentAskCard();
    if (c) enqueueDecide({ excludeUnit: { unitId: c.unitId } }, true);
  };
  $("sta-ux-drop-c").onclick = dropCurrent;
  $("sta-ux-drop-n").onclick = dropCurrent;

  $("sta-ux-pill-out").onclick = () => {
    R.showOutDrawer = !R.showOutDrawer;
    O.showOut = R.showOutDrawer;
    render();
    if (typeof draw === "function") draw();
  };

  async function doUndo() {
    if (!R.session) return;
    const res = await invoke("sta_pick_undo", { sessionId: R.session.sessionId, opId: nextOpId("undo") });
    await refreshSummary();
    if (res?.focusUnitId != null) {
      const idx = (R.session?.askQueue || []).findIndex((c) => c.unitId === res.focusUnitId);
      if (idx >= 0) R.askIndex = idx;
      O.focusUnitId = res.focusUnitId;
      render();
      if (typeof draw === "function") draw();
    }
  }
  $("sta-ux-undo-btn").onclick = () => doUndo();
  $("sta-ux-neg-undo").onclick = () => { R.demoteBanner = null; doUndo(); };
  $("sta-ux-neg-only1").onclick = async () => {
    const b = R.demoteBanner;
    R.demoteBanner = null;
    if (!b) return;
    await doUndo();
    await enqueueDecide({ excludeUnit: { unitId: b.unitId } }, false);
    render();
  };

  // WYSIWYG Anti-Drift Freeze & Run -> TMVSEED1 -> tmv sta --seeds
  $("sta-ux-go").onclick = async () => {
    if (!R.session || W.busy) return;
    await R.queue;
    const sid = R.session.sessionId;
    const digest = O.scoreTable?.selectionDigest || R.session.selectionDigest;
    const readyMode = R.session.readyTomograms < R.session.totalTomograms ? "ready_only" : "all";
    await W.go(async () => {
      return invoke("sta_pick_freeze_and_run", {
        sessionId: sid,
        opId: nextOpId("run"),
        selectionDigest: digest,
        tQ: R.tQ,
        readyMode,
        sizeA: 220.0,
      });
    }, false);
  };

  function render() {
    const s = R.session;
    const hasReady = !!(s && s.readyTomograms > 0);
    $("sta-ux-ro-badge").hidden = !(s && s.mode === "read_only");
    $("sta-ux-step2").hidden = !hasReady;
    $("sta-ux-index-all").hidden = !(s && s.readyTomograms > 0 && s.readyTomograms < s.totalTomograms);
    if (s) {
      $("sta-ux-ready-text").textContent = `已分析 ${s.readyTomograms}/${s.totalTomograms} 套 · 待确认 ${s.askCount} 处`;
      const counts = O.scoreTable ? O.scoreTable.countsByQ[R.tQ] : { autoUnits: s.autoUnits, autoSeeds: s.autoSeeds, askUnits: s.askCount, outUnits: s.outCount };
      updatePills(counts.autoUnits, counts.autoSeeds, counts.askUnits, counts.outUnits);
    }

    const card = currentAskCard();
    $("sta-ux-card").hidden = !card;
    if (card) {
      const q = s.askQueue;
      $("sta-ux-card-title").textContent = `${card.conflict ? "⚠ 极性冲突" : "? 待确认"} ${R.askIndex + 1} / ${q.length}`;
      $("sta-ux-card-meta").textContent = `${card.tomoName} · Z=${card.bestZ} · ${card.seedCount} 点 · 约 ${card.diamNm} nm`;
      $("sta-ux-card-reason").textContent = card.reason;
      $("sta-ux-actions-conflict").hidden = !card.conflict;
      $("sta-ux-actions-normal").hidden = !!card.conflict;
      O.focusUnitId = card.unitId;
    }

    // Excluded items rescue drawer
    const drawer = $("sta-ux-out-drawer");
    drawer.hidden = !R.showOutDrawer;
    if (R.showOutDrawer && s?.outList) {
      drawer.replaceChildren(...s.outList.slice(0, 30).map((it) => {
        const row = document.createElement("div");
        row.className = "sta-ux-out-row";
        row.innerHTML = `<span>${it.tomoName} Z=${it.bestZ} · ${it.reason}</span>`;
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "small";
        btn.textContent = "捞回";
        btn.onclick = () => enqueueDecide({ rescueUnit: { unitId: it.unitId } }, false);
        row.append(btn);
        return row;
      }));
    }

    // Negative-example demotion confirmation banner (U-B7)
    $("sta-ux-neg-banner").hidden = !R.demoteBanner;
    if (R.demoteBanner) {
      $("sta-ux-neg-text").textContent = `已将 ${R.demoteBanner.demotedUnits.length} 处相似结构降回「待确认」（未静默删除）`;
    }

    // Update wall badges
    W.reviewed.shapes = hasReady
      ? s.tomograms.filter((t) => t.ready).map((t) => ({ path: t.path, n: t.unitCount }))
      : [];
    document.dispatchEvent(new CustomEvent("sta-review"));
    W.panel.classList.toggle("reviewing-shapes", hasReady && R.intent !== "particle");
  }

  // ---- Canvas 2-Click Smart Probe + Side Pointing + Alt-Click Negative Example ----
  let press = null;
  if (typeof ext !== "undefined" && ext.tools) {
    ext.tools.shapes = {
      down(e, p) { press = { x: e.clientX, y: e.clientY, p, alt: e.altKey || e.button === 2, cx: S.view.cx, cy: S.view.cy, moved: false }; },
      move(e) {
        if (!press) return;
        if (!press.moved && Math.hypot(e.clientX - press.x, e.clientY - press.y) <= 4) return;
        press.moved = true;
        S.view.cx = press.cx - (e.clientX - press.x) / S.view.scale;
        S.view.cy = press.cy - (e.clientY - press.y) / S.view.scale;
        draw();
      },
      async up() {
        const t = press;
        press = null;
        if (!t || t.moved || !R.session) return;
        const pos = [t.p[0] - 0.5, t.p[1] - 0.5, S.z || 0];
        const tomoIdx = currentTomoIdx();
        try {
          if (O.pendingHit && !t.alt) {
            // Second click: specify desired side!
            const hit = O.pendingHit;
            O.pendingHit = null;
            const res = await invoke("sta_pick_add_example", {
              sessionId: R.session.sessionId,
              opId: nextOpId("ex"),
              hitId: hit.hitId,
              sidePosVox: pos,
              isNegative: false,
            });
            $("sta-ux-probe-hint").textContent = `已记录正例朝向（${res.sideSemantic || "已定侧"}）`;
            await refreshSummary();
            return;
          }
          // First click: deterministic `< 20 ms` probe!
          const hit = await invoke("sta_pick_probe", {
            sessionId: R.session.sessionId,
            tomoIdx,
            posVox: pos,
            viewFrameId: `${S.info?.path || ""}|${S.axis || "xy"}`,
          });
          if (!hit) { setMsg("此处未命中膜或囊泡，请点在膜上"); return; }
          if (t.alt) {
            // Alt-Click negative example -> bounded Auto -> Ask demotion + undoable banner!
            const res = await invoke("sta_pick_add_example", {
              sessionId: R.session.sessionId,
              opId: nextOpId("neg"),
              hitId: hit.hitId,
              sidePosVox: pos,
              isNegative: true,
            });
            R.demoteBanner = { unitId: hit.unitId, demotedUnits: res.demotedUnits || [] };
            await refreshSummary();
            return;
          }
          O.pendingHit = hit;
          O.focusUnitId = hit.unitId;
          $("sta-ux-probe-hint").textContent = `已选中：${hit.kind === "vesicle" ? "囊泡" : "一片膜"}（约 ${Math.round(hit.diamNm)} nm）· 请点希望箭头朝向的一侧`;
          $("sta-ux-side-warn").hidden = !hit.needsSideView;
          draw();
        } catch (e) {
          setMsg(`${e}`, true);
        }
      },
      active(on) { if (!on) { press = null; O.pendingHit = null; } },
    };
  }

  // ---- Keyboard shortcuts (`event.code`, NEVER hijacking `Tab`, blur-safe `H`/`V`) ----
  function isTypingTarget(el) {
    return el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA" || el.tagName === "SELECT" || el.isContentEditable);
  }
  document.addEventListener("keydown", (e) => {
    if (W.panel?.hidden || !R.session || R.intent === "particle" || isTypingTarget(e.target)) return;
    if ((e.metaKey || e.ctrlKey) && e.code === "KeyZ") {
      e.preventDefault();
      doUndo();
      return;
    }
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const card = currentAskCard();
    switch (e.code) {
      case "Digit1":
        if (card?.conflict) { e.preventDefault(); $("sta-ux-side1").click(); }
        break;
      case "Digit2":
        if (card?.conflict) { e.preventDefault(); $("sta-ux-side2").click(); }
        break;
      case "KeyF":
        if (card && !card.conflict) { e.preventDefault(); $("sta-ux-flip").click(); }
        break;
      case "Enter":
      case "Space":
        if (card && !card.conflict && e.target?.tagName !== "BUTTON") {
          e.preventDefault();
          $("sta-ux-accept").click();
        }
        break;
      case "KeyX":
      case "Backspace":
        if (card) { e.preventDefault(); dropCurrent(); }
        break;
      case "KeyJ":
      case "ArrowDown":
        if (card) { e.preventDefault(); $("sta-ux-next").click(); }
        break;
      case "KeyK":
      case "ArrowUp":
        if (card) { e.preventDefault(); $("sta-ux-prev").click(); }
        break;
      case "BracketRight":
      case "BracketLeft": {
        const list = R.session?.tomograms || [];
        if (list.length > 1 && typeof openPath === "function") {
          e.preventDefault();
          const cur = currentTomoIdx();
          const next = (cur + (e.code === "BracketRight" ? 1 : -1) + list.length) % list.length;
          openPath(list[next].path);
        }
        break;
      }
      case "KeyE":
        e.preventDefault();
        $("sta-ux-pill-out").click();
        break;
      case "KeyH":
        if (!O.hideOverlayHold) { O.hideOverlayHold = true; draw(); }
        break;
      case "KeyV":
        if (!O.rawPeekHold) { O.rawPeekHold = true; draw(); }
        break;
    }
  });
  document.addEventListener("keyup", (e) => {
    if (e.code === "KeyH" && O.hideOverlayHold) { O.hideOverlayHold = false; draw(); }
    if (e.code === "KeyV" && O.rawPeekHold) { O.rawPeekHold = false; draw(); }
  });

  // Compatibility bridge (`W.shapes`) so `draw.js`, `found.js`, and `wall.js` keep working cleanly
  W.shapes = {
    async find(marks, size) {
      setIntent("membrane");
      await $("sta-ux-index-cur").onclick();
      return { marks, size };
    },
    shown: () => !!(R.session && R.session.readyTomograms > 0 && R.intent !== "particle"),
    pendingMs: () => (R.session?.readyTomograms ? Date.now() : 0),
    recheck: () => render(),
    dismiss: () => { O.focusUnitId = null; render(); },
  };
  W.reviewShapesLoad = () => { if (!W.panel.hidden && W.out) render(); };

  document.addEventListener("tmv-opened", () => {
    if (!R.session) return;
    O.tomoIdx = currentTomoIdx();
    render();
    if (typeof draw === "function") draw();
  });
  document.addEventListener("sta-out", () => { R.session = null; O.scoreTable = null; O.cache.clear(); render(); });
})();
