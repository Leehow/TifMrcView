"use strict";
// Step ⑤: 3D zero-phase IcoSym-3D (default, 68k params, self-supervised or ~2s
// zero-shot) / legacy 2D Noise2Noise denoising and missing-wedge correction
// (IsoNet method, crate::wedge) of the dataset's tomograms.
(() => {
  const W = window.TifMrcViewPro.cryoet;
  const host = W.sections[4];
  let zsModelPath = "";
  host.innerHTML = `
    <div class="al-head"><b>去噪 / 去伪影</b></div>
    <label class="al-wide">输入断层<select id="pp-source"></select></label>
    <div class="al-opts">
      <label class="al-wide">降噪方法
        <select id="pp-denoise-method">
          <option value="icosym" selected>IcoSym-3D（零相位三维，68k，推荐）</option>
          <option value="n2n">Noise2Noise（传统二维 U-Net）</option>
        </select>
      </label>
      <label>训练步数<select id="pp-steps"><option>100</option><option selected>150</option><option>250</option><option>400</option></select></label>
      <label class="al-check al-wide pp-ico-only" title="有奇偶两半断层时，按原始半图 3.5σ FSC 信息极限做零相位频谱护栏，防止高频虚假噪声泄露">
        <input id="pp-rh-guard" type="checkbox">启用 3.5σ RH-FSC 频谱护栏（有奇偶两半时生效）
      </label>
    </div>
    <div class="al-row pp-ico-only">
      <button id="pp-ico-pick" class="small" title="加载已导出的 0.27 MB .icosym 模型，跳过训练 ~2 秒零样本推理">选用零样本模型 (.icosym)…</button>
      <button id="pp-ico-clear" class="small" hidden>清除</button>
    </div>
    <p id="pp-ico-model-name" class="dim pp-ico-only" hidden></p>
    <p id="pp-n2n-note" class="dim"></p>
    <div class="al-row"><button id="pp-n2n" class="small primary">IcoSym-3D 去噪并打开</button></div>
    <p class="dim"><b>OctaWedge 去缺失楔 / 缺失锥</b>：八面体等变 + 三级自动金字塔 + 最小损失物理自监督，补回倾转角外缺失信息并减轻 Z 向拉长；支持直接指定 bin4 / bin2 / bin1。</p>
    <div class="al-opts">
      <label class="al-wide">OctaWedge 目标分辨率
        <select id="pp-wedge-bin">
          <option value="current" selected>跟随上方输入断层</option>
          <option value="4">bin 4（快速去楔）</option>
          <option value="2">bin 2（高分辨率 · 3D-CTF WBP）</option>
          <option value="1">bin 1（原始像素 · 3D-CTF WBP）</option>
        </select>
      </label>
      <label class="al-check al-wide" title="有奇偶两半时，一次训练会自动同时输出两份断层：① 高频保留版（_wedge.mrc，保留完整高频幅度，供 STA / 模板匹配 / 挑颗粒）；② Self-Wiener 展示版（_wedge_wiener.mrc，零重训一键降噪，适合视觉展示与出图）。勾选此项仅控制完成后优先在视口打开展示版。">
        <input id="pp-wedge-wiener" type="checkbox">完成后优先打开 Self-Wiener 展示版（两种版本均会自动同时生成）
      </label>
    </div>
    <p id="pp-wedge-note" class="dim"></p>
    <div class="al-row"><button id="pp-wedge" class="small primary">OctaWedge 去缺失楔并打开</button></div>`;

  function syncMethodUi() {
    const isIco = $("pp-denoise-method").value === "icosym";
    for (const el of host.querySelectorAll(".pp-ico-only")) el.hidden = !isIco;
    if (isIco) $("pp-ico-model-name").hidden = !zsModelPath;
    const stepSel = $("pp-steps");
    const wantOpts = isIco ? ["100", "150", "250", "400"] : ["500", "1000", "2000", "4000"];
    const cur = [...stepSel.options].map((o) => o.value);
    if (cur.join(",") !== wantOpts.join(",")) {
      stepSel.replaceChildren(...wantOpts.map((v) => {
        const o = document.createElement("option");
        o.value = v;
        o.textContent = v;
        if (v === (isIco ? "150" : "1000")) o.selected = true;
        return o;
      }));
    }
    stepSel.disabled = isIco && !!zsModelPath;
    $("pp-n2n").textContent = !isIco
      ? "Noise2Noise 去噪并打开"
      : zsModelPath
        ? "IcoSym-3D 零样本去噪并打开（~2s）"
        : "IcoSym-3D 去噪并打开";
    note();
  }

  function show(d) {
    const sel = $("pp-source");
    const keep = sel.value;
    sel.replaceChildren();
    const usable = (d?.tomograms ?? []).filter((t) => t.kind !== "even" && t.kind !== "odd");
    for (const t of usable.slice().reverse()) {
      const o = document.createElement("option");
      o.value = t.path;
      const px = d?.optics?.pixelA ? ` · ${(d.optics.pixelA * t.bin).toFixed(1)} Å` : "";
      o.textContent = `bin ${t.bin}${px} · ${W.name(t.path)}`;
      sel.append(o);
    }
    if (usable.some((t) => t.path === keep)) sel.value = keep;
    syncMethodUi();
    $("pp-n2n").disabled = !usable.length;
    $("pp-wedge").disabled = !usable.length && !d?.alignment;
  }

  function note() {
    const t = W.dataset?.tomograms.find((t) => t.path === $("pp-source").value);
    const isIco = $("pp-denoise-method").value === "icosym";
    $("pp-n2n-note").textContent = !t
      ? "先在④完成重构。"
      : isIco
        ? zsModelPath
          ? "IcoSym-3D 零样本：直接套用已选 .icosym 权重（<0.1s 校准 25 频段 RMS，0 步训练，单次全剂量推理）。"
          : t.halves
            ? "IcoSym-3D：68k 零相位三维方向收缩 + 局部对称导向核，利用奇偶两半做 CrossFold 无偏去噪，显著提升后续缺失楔补偿质量。"
            : "这个断层没有奇偶两半，IcoSym-3D 将采用零相位 Z 交错自监督训练并全剂量推理。"
        : t.halves
          ? "Noise2Noise：用这次重构的奇偶两半断层互为训练目标（信号相同、噪声独立），两半都去噪后取平均。"
          : "这个断层没有奇偶两半（运动校正时写出奇偶帧并在④勾选重构两半即可），改用相邻切片互为训练目标。";
    $("pp-wedge-note").textContent = t?.trust?.line
      || (t?.halves ? "有奇偶两半：补楔同时去噪；若样本信噪比极低，建议先做 IcoSym-3D 去噪再观察对比。需要 GPU（没有时可通过 SSH 在服务器上运行）。" : "");
    const hasHalves = !!t?.halves;
    $("pp-wedge-wiener").disabled = !hasHalves;
    if (!hasHalves) $("pp-wedge-wiener").checked = false;
    $("pp-rh-guard").disabled = !hasHalves;
    if (!hasHalves) $("pp-rh-guard").checked = false;
  }
  $("pp-source").onchange = note;
  $("pp-denoise-method").onchange = syncMethodUi;

  $("pp-ico-pick").onclick = async () => {
    const p = await invoke("pick_icosym_model", { dir: saveDir() }).catch(() => null);
    if (!p) return;
    zsModelPath = p;
    $("pp-ico-model-name").textContent = `零样本模型：${p.split(/[\\/]/).pop()}`;
    $("pp-ico-model-name").hidden = false;
    $("pp-ico-clear").hidden = false;
    syncMethodUi();
  };
  $("pp-ico-clear").onclick = () => {
    zsModelPath = "";
    $("pp-ico-model-name").hidden = true;
    $("pp-ico-clear").hidden = true;
    syncMethodUi();
  };

  $("pp-n2n").onclick = async () => {
    const method = $("pp-denoise-method").value;
    const req = {
      source: $("pp-source").value,
      steps: +$("pp-steps").value,
      method,
      model: method === "icosym" && zsModelPath ? zsModelPath : null,
      rhGuard: method === "icosym" && $("pp-rh-guard").checked,
    };
    const label = method === "icosym" ? "IcoSym-3D" : "Noise2Noise";
    const r = await W.step(label, "tomo_denoise", req);
    if (!r) return;
    W.status(`${label} 去噪完成 · ${(r.ms / 1000).toFixed(1)} s${r.note ? ` · ${r.note}` : ""}`);
    await openPath(r.paths[0]);
  };

  $("pp-wedge").onclick = async () => {
    const binChoice = $("pp-wedge-bin").value;
    let source = $("pp-source").value;
    if (binChoice !== "current") {
      const wantBin = Number(binChoice);
      const d = W.dataset;
      const existing = (d?.tomograms ?? []).slice().reverse().find(
        (t) => t.kind === "full" && t.bin === wantBin && t.halves
      );
      if (existing) {
        source = existing.path;
      } else {
        if (!d?.alignment) return W.status("请先在③完成倾转对齐后再选择 bin 重构并去楔");
        const px = d?.optics?.pixelA || 0;
        const hasCtf = !!d?.ctf;
        const hasHalves = !!((d?.even && d?.odd) || (d?.angles?.length ?? 0) >= 16);
        const refT = (d?.tomograms ?? []).find((t) => t.kind === "full");
        const refZ = refT ? Math.round((refT.thickness * refT.bin) / wantBin) : Math.round(1024 / wantBin);
        const thickness = Math.max(64, Math.min(2048, refZ));
        const zOffset = refT?.zOffset ? (refT.zOffset * refT.bin) / wantBin : 0;
        const reconRes = await W.step(`OctaWedge 准备 bin ${wantBin} 断层`, "tomo_reconstruct", {
          bin: wantBin,
          halves: hasHalves,
          phaseFlip: hasCtf,
          ctf3d: hasCtf && (px > 0 ? px * wantBin <= 10.0 : wantBin <= 2),
          params: {
            method: "wbp",
            thickness,
            iterations: 1,
            lambda: 1,
            nonNegative: false,
            zOffset,
            filter: "ramp",
            backend: "auto",
          },
        });
        if (!reconRes || !reconRes.paths?.length) return;
        source = reconRes.paths[0];
      }
    }
    const r = await W.step("OctaWedge 去缺失楔", "tomo_wedge", {
      source,
      selfWiener: $("pp-wedge-wiener").checked,
    });
    if (!r) return;
    W.status(`OctaWedge 去缺失楔完成 · ${(r.ms / 1000).toFixed(1)} s${r.note ? ` · ${r.note.replace(/^缺失楔补偿：/, "")}` : ""}`);
    await openPath(r.paths[0]);
  };

  W.register(4, { dataset: show, enter: () => show(W.dataset) });
})();
