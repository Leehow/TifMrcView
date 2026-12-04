"use strict";
// The docked 「正在处理」 pane: while a pass runs, the picture of what is being
// processed (live_picture) sits at the left edge of the stage, beside the
// image the user is looking at, whether or not the Cryo-ET panel is open.
// W.run drives it: start(), progress(text), refresh(), stop().
(() => {
  const R = window.TmvCryoRules;
  const dock = window.TifMrcViewPro.liveDock = {};
  const pane = document.createElement("aside");
  pane.id = "live-dock";
  pane.hidden = true;
  pane.innerHTML = `
    <div class="ld-head"><b>正在处理</b><span class="ld-text dim"></span><button class="small ld-fold" title="折叠 / 展开">−</button></div>
    <figure class="ld-pic"><canvas></canvas><figcaption class="dim"></figcaption></figure>`;
  $("stage").append(pane);
  const cv = pane.querySelector("canvas"), cap = pane.querySelector("figcaption"), text = pane.querySelector(".ld-text");
  const fold = pane.querySelector(".ld-fold");
  fold.onclick = () => {
    pane.classList.toggle("folded");
    fold.textContent = pane.classList.contains("folded") ? "+" : "−";
  };

  let on = false, busy = false, last = 0, timer = 0, shown = false;

  // The Cryo-ET panel floats where the user put it: the pane takes the side
  // of the stage the panel leaves free.
  const side = () => {
    const panel = $("cryoet-workspace");
    if (!panel || panel.hidden || pane.hidden) return pane.classList.remove("right");
    const s = $("stage").getBoundingClientRect(), r = panel.getBoundingClientRect();
    pane.classList.toggle("right", r.left + r.width / 2 < s.left + s.width / 2);
  };
  let watching = false;

  dock.start = async () => {
    endWatch();
    on = true;
    shown = false;
    pane.hidden = false;
    pane.querySelector(".ld-pic").hidden = true;
    if (!watching && $("cryoet-workspace")) {
      watching = true;
      new MutationObserver(side).observe($("cryoet-workspace"), { attributes: true, attributeFilter: ["hidden", "style", "class"] });
    }
    side();
    text.textContent = "";
    await invoke("live_clear").catch(() => {});
  };
  dock.progress = (t) => { text.textContent = t; text.title = t; };
  dock.stop = () => {
    on = false;
    clearTimeout(timer);
    timer = 0;
    pane.hidden = true;
  };
  dock.active = () => on;

  // At most one request in flight and one every 400 ms.
  dock.refresh = async () => {
    if (!on || busy || timer) return;
    const wait = 400 - (performance.now() - last);
    if (wait > 0) {
      timer = setTimeout(() => { timer = 0; dock.refresh(); }, wait);
      return;
    }
    busy = true;
    last = performance.now();
    try {
      const pic = R.decodePicture(await invoke("live_picture"));
      if (!on || !pic) return;
      cv.width = pic.w;
      cv.height = pic.h;
      cv.getContext("2d").putImageData(new ImageData(pic.rgba, pic.w, pic.h), 0, 0);
      cap.textContent = pic.title;
      pane.querySelector(".ld-pic").hidden = false;
      shown = true;
    } catch (_) {
      // Nothing to show yet.
    } finally {
      busy = false;
    }
  };
  dock.shown = () => shown;

  // ---------- a tmv job running outside the window ----------
  // `tmv tomo/sta/denoise/…` started in a terminal or by an AI assistant
  // keeps a record (src/jobs.rs) and copies its pictures there: the same
  // ones live_picture gives while the window runs a job (the tilt being
  // motion-corrected, the section being reconstructed, raw beside
  // denoised, each round's average). ui/pro/agent.js finds the job and
  // hands it here, so it is drawn in this same pane.
  const head = pane.querySelector(".ld-head");
  const stopBtn = document.createElement("button");
  stopBtn.className = "small ld-stop";
  stopBtn.textContent = "停止";
  stopBtn.hidden = true;
  const closeBtn = document.createElement("button");
  closeBtn.className = "small ld-close";
  closeBtn.textContent = "×";
  closeBtn.title = "关掉";
  closeBtn.hidden = true;
  head.insertBefore(stopBtn, fold);
  head.append(closeBtn);
  const whoLine = document.createElement("div");
  whoLine.className = "ld-who dim";
  whoLine.hidden = true;
  head.after(whoLine);
  const found = document.createElement("div");
  found.className = "ld-found dim";
  found.hidden = true;
  head.after(found);
  const acts = document.createElement("div");
  acts.className = "ld-acts";
  acts.hidden = true;
  pane.append(acts);
  const headTitle = head.querySelector("b");

  let watched = null, wGen = -1, wBusy = false, wEta = () => "";
  dock.watching = () => watched?.id || null;
  dock.onClose = null;

  function endWatch() {
    watched = null;
    wGen = -1;
    stopBtn.hidden = closeBtn.hidden = whoLine.hidden = acts.hidden = found.hidden = true;
    found.textContent = "";
    acts.replaceChildren();
    headTitle.textContent = "正在处理";
  }
  dock.unwatch = () => {
    endWatch();
    if (!on) pane.hidden = true;
  };
  stopBtn.onclick = async () => {
    if (!watched) return;
    stopBtn.disabled = true;
    try { await invoke("agent_job_cancel", { id: watched.id }); } catch (e) { toast(String(e), 5000); }
    stopBtn.disabled = false;
  };
  closeBtn.onclick = () => {
    const id = watched?.id;
    dock.unwatch();
    if (id) dock.onClose?.(id);
  };

  async function drawFrame(job) {
    const f = job.frame;
    if (!f || f.gen === wGen || wBusy) return;
    wBusy = true;
    try {
      const buf = await invoke("agent_job_frame", { id: job.id, png: f.kind === "png" });
      if (watched?.id !== job.id || !buf || !buf.byteLength) return;
      if (f.kind === "png") {
        const bmp = await createImageBitmap(new Blob([buf], { type: "image/png" }));
        cv.width = bmp.width;
        cv.height = bmp.height;
        cv.getContext("2d").drawImage(bmp, 0, 0);
        cap.textContent = f.title || "";
      } else {
        const pic = R.decodePicture(buf);
        if (!pic) return;
        cv.width = pic.w;
        cv.height = pic.h;
        cv.getContext("2d").putImageData(new ImageData(pic.rgba, pic.w, pic.h), 0, 0);
        cap.textContent = pic.title;
      }
      pane.querySelector(".ld-pic").hidden = false;
      wGen = f.gen;
    } catch (_) {
      // The next frame will do.
    } finally {
      wBusy = false;
    }
  }

  /** Shows job `job` (a record from agent_jobs) in the pane; `label` is
   *  {who, what, state, outputs, found}. False while the window runs a job itself. */
  dock.watch = (job, label) => {
    if (on) return false;
    if (watched?.id !== job.id) {
      endWatch();
      watched = job;
      wEta = window.TmvEta?.() || (() => "");
      pane.hidden = false;
      pane.querySelector(".ld-pic").hidden = true;
      side();
    }
    watched = job;
    headTitle.textContent = `${label.who}正在处理`;
    whoLine.hidden = false;
    whoLine.textContent = label.what;
    whoLine.title = `任务 ${job.id} · ${job.version || ""} · ${job.host || ""}`;
    // One sentence per step as it ends: what the step found (alignment residual, views left out, CTF, …).
    found.textContent = label.found || "";
    found.hidden = !label.found;
    const running = job.state === "running";
    stopBtn.hidden = !running;
    closeBtn.hidden = running;
    if (running) {
      const t = job.total > 1 ? `${job.stage} ${job.done}/${job.total}` : job.stage || "开始…";
      dock.progress([t, wEta(job)].filter(Boolean).join(" · "));
    } else {
      headTitle.textContent = `${label.who} · ${label.state}`;
      dock.progress(job.result?.error || "");
      if (acts.hidden && label.outputs.length) {
        for (const p of label.outputs) {
          const b = document.createElement("button");
          b.className = "small";
          b.textContent = label.outputs.length > 1 ? `打开 ${p.split(/[\\/]/).pop()}` : "打开结果";
          b.title = p;
          b.onclick = () => (window.TifMrcViewPro.documents ? window.TifMrcViewPro.documents.open(p) : openPath(p));
          acts.append(b);
        }
        acts.hidden = false;
      }
    }
    drawFrame(job);
    return true;
  };
})();
