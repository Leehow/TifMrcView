"use strict";
// Zero-code `.tmvrecipe` (`format: "tmvrecipe/1"`) recipe card drawer (`ui/pro/sta/recipe_card.js`).
// Displays at most 3 plain-Chinese controls (extra author defaults locked), runs via the exact
// same `TMS-1` backend engine as MCP (`sta_recipe_run`), and writes byte-reproducible `receipt.json`.
(() => {
  const W = window.TifMrcViewPro?.sta;
  if (!W) return;
  const slot = $("sta-recipe-slot");
  if (!slot) return;

  let loadedCard = null;
  let debounceTimer = 0;

  const det = document.createElement("details");
  det.id = "sta-recipe-box";
  det.className = "sta-recipe-box";
  det.innerHTML = `
    <summary>▸ 导入配方卡片（.tmvrecipe · 零代码复用高级规则）</summary>
    <div class="sta-recipe-inner">
      <div class="al-row">
        <input id="sta-recipe-path" type="text" placeholder="输入或粘贴 .tmvrecipe 文件路径" style="flex:1">
        <button id="sta-recipe-load" type="button" class="small">载入</button>
      </div>
      <div id="sta-recipe-card" hidden>
        <h4 id="sta-recipe-title"></h4>
        <p id="sta-recipe-summary" class="dim"></p>
        <div id="sta-recipe-controls" class="sta-recipe-controls"></div>
        <p id="sta-recipe-locked" class="dim" hidden></p>
        <div class="al-row">
          <button id="sta-recipe-run" type="button" class="small primary">运行配方并生成种子</button>
        </div>
      </div>
      <p id="sta-recipe-msg" class="dim"></p>
    </div>
  `;
  slot.append(det);

  function collectParams() {
    const out = {};
    if (!loadedCard) return out;
    for (const c of loadedCard.visibleControls || []) {
      const el = $(`sta-rc-${c.param}`);
      if (!el) continue;
      if (c.kind === "toggle") {
        out[c.param] = !!el.checked;
      } else if (c.unit) {
        out[c.param] = `${el.value}${c.unit}`;
      } else if (c.kind === "slider" || c.kind === "number") {
        out[c.param] = parseFloat(el.value);
      } else {
        out[c.param] = el.value;
      }
    }
    return out;
  }

  function renderCard(card) {
    loadedCard = card;
    $("sta-recipe-card").hidden = !card;
    if (!card) return;
    $("sta-recipe-title").textContent = card.title;
    $("sta-recipe-summary").textContent = card.summary;
    const ctrls = $("sta-recipe-controls");
    ctrls.replaceChildren(...(card.visibleControls || []).slice(0, 3).map((c) => {
      const row = document.createElement("label");
      row.className = "sta-rc-row";
      const sp = document.createElement("span");
      sp.textContent = c.label + (c.unit ? ` (${c.unit})` : "");
      let inp;
      if (c.kind === "toggle") {
        inp = document.createElement("input");
        inp.type = "checkbox";
        inp.checked = !!c.default;
      } else if (c.kind === "select") {
        inp = document.createElement("select");
        for (const opt of c.options || []) {
          const o = document.createElement("option");
          o.value = o.textContent = opt;
          inp.append(o);
        }
        inp.value = String(c.default ?? "");
      } else {
        inp = document.createElement("input");
        inp.type = c.kind === "slider" ? "range" : "number";
        if (c.min != null) inp.min = String(c.min);
        if (c.max != null) inp.max = String(c.max);
        if (c.step != null) inp.step = String(c.step);
        const num = typeof c.default === "string" ? parseFloat(c.default) : c.default;
        inp.value = isFinite(num) ? String(num) : "0";
      }
      inp.id = `sta-rc-${c.param}`;
      const valBadge = document.createElement("span");
      valBadge.className = "dim";
      valBadge.textContent = c.kind === "toggle" ? "" : `${inp.value}${c.unit || ""}`;
      inp.oninput = () => {
        if (c.kind !== "toggle") valBadge.textContent = `${inp.value}${c.unit || ""}`;
        clearTimeout(debounceTimer);
        debounceTimer = setTimeout(() => { $("sta-recipe-msg").textContent = "参数已调整，点「运行配方」重新计算"; }, 250);
      };
      row.append(sp, inp, valBadge);
      return row;
    }));
    const lockedCount = Object.keys(card.lockedDefaults || {}).length;
    $("sta-recipe-locked").hidden = lockedCount === 0;
    $("sta-recipe-locked").textContent = lockedCount ? `另有 ${lockedCount} 项专家参数按作者默认值锁定` : "";
  }

  $("sta-recipe-load").onclick = async () => {
    const path = $("sta-recipe-path").value.trim();
    if (!path) return;
    try {
      const card = await invoke("sta_recipe_load", { path });
      renderCard(card);
      $("sta-recipe-msg").textContent = `已验证配方（TMS-1 SHA: ${card.tms1Sha256.slice(0, 12)}）`;
    } catch (e) {
      $("sta-recipe-msg").textContent = `${e}`;
    }
  };

  $("sta-recipe-run").onclick = async () => {
    if (!loadedCard || !W.out) return;
    const open = S.info?.path || W.items?.[0]?.path || "";
    if (!open) { $("sta-recipe-msg").textContent = "请先打开一张断层图"; return; }
    const namedInputs = {};
    for (const slotDef of loadedCard.inputs || []) {
      if (slotDef.bind === "volume") namedInputs[slotDef.alias] = open;
      else if (slotDef.bind === "labels.class" || slotDef.bind === "anchor") namedInputs[slotDef.alias] = `${open}.labels.tif`;
    }
    $("sta-recipe-run").disabled = true;
    $("sta-recipe-msg").textContent = "正在沙盒中运行配方并生成可复现 receipt.json…";
    try {
      const res = await invoke("sta_recipe_run", {
        card: loadedCard,
        namedInputs,
        params: collectParams(),
        journal: [],
        out: `${W.out}/recipe_runs`,
      });
      $("sta-recipe-msg").textContent = `配方完成！result_id=${res.result?.resultId || "ok"}（已写出 receipt.json）`;
    } catch (e) {
      $("sta-recipe-msg").textContent = `${e}`;
    } finally {
      $("sta-recipe-run").disabled = false;
    }
  };
})();
