// The browser stand-in for Tauri when the 网页访问 (web) plugin serves this
// interface (src-tauri/src/web_access.rs). Like the website demo's
// tauri-mock.js it provides window.__TAURI__, but every command goes back to
// the app on the server, through the hidden window that stands for this tab.
// Dialogs that would open on the server's screen are replaced by a picker of
// the server's files, which can also download them.
"use strict";

(function () {
  window.TMV_WEB = true;
  document.documentElement.dataset.web = "1";
  // One id per page load: a reloaded or duplicated tab gets its own window.
  const client = (crypto.randomUUID ? crypto.randomUUID() : Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, "0")).join(""));
  const HEAD = { "X-TMV-Web": "1", "X-TMV-Client": client };

  async function post(cmd, args, options) {
    const headers = { ...HEAD };
    if (options && options.headers) new Headers(options.headers).forEach((v, k) => (headers[k] = v));
    let body;
    if (args instanceof ArrayBuffer || ArrayBuffer.isView(args)) {
      headers["Content-Type"] = "application/octet-stream";
      body = args;
    } else {
      headers["Content-Type"] = "application/json";
      body = JSON.stringify(args === undefined ? {} : args);
    }
    let r;
    try {
      r = await fetch("__web/invoke/" + encodeURIComponent(cmd), { method: "POST", headers, body });
    } catch (e) {
      throw "连不上服务器上的 TifMrcView：" + e;
    }
    const type = r.headers.get("content-type") || "";
    if (!r.ok) {
      let err;
      try { err = type.includes("json") ? await r.json() : await r.text(); } catch (_) { err = r.statusText; }
      throw err;
    }
    if (type.includes("json")) {
      const t = await r.text();
      return t ? JSON.parse(t) : null;
    }
    return r.arrayBuffer();
  }

  // ---------- events ----------

  const listeners = new Map(); // event name -> Set of handlers
  let connectedOnce = false;
  function connect() {
    const es = new EventSource("__web/events?client=" + encodeURIComponent(client));
    es.onmessage = (m) => {
      let msg;
      try { msg = JSON.parse(m.data); } catch (_) { return; }
      if (msg.hello) {
        // The server dropped this tab's window while it was away (laptop
        // asleep, network gone): its open images are gone too, start over.
        if (msg.fresh && connectedOnce) location.reload();
        connectedOnce = true;
        return;
      }
      for (const fn of listeners.get(msg.event) || []) {
        try { fn({ event: msg.event, id: 0, payload: msg.payload }); } catch (e) { console.error(e); }
      }
    };
  }
  connect();
  addEventListener("pagehide", () => navigator.sendBeacon && navigator.sendBeacon("__web/bye", client));

  async function listen(event, fn) {
    if (!listeners.has(event)) {
      listeners.set(event, new Set());
      const r = await fetch("__web/listen", { method: "POST", headers: { ...HEAD, "Content-Type": "application/json" }, body: JSON.stringify({ event }) });
      if (!r.ok) {
        listeners.delete(event);
        throw await r.text();
      }
    }
    listeners.get(event).add(fn);
    return () => listeners.get(event) && listeners.get(event).delete(fn);
  }
  async function once(event, fn) {
    const off = await listen(event, (e) => { off(); fn(e); });
    return off;
  }

  // ---------- the server's files ----------

  const css = `
.tmvweb-picker{width:min(760px,94vw);height:min(560px,86vh);padding:0;border:1px solid #d0d7de;border-radius:10px;box-shadow:0 12px 40px rgba(0,0,0,.25);font:13px system-ui,sans-serif;color:#1f2328}
.tmvweb-picker[open]{display:flex;flex-direction:column}
.tmvweb-picker header{display:flex;gap:6px;align-items:center;padding:10px 12px;border-bottom:1px solid #d8dee4}
.tmvweb-picker header h3{margin:0 8px 0 0;font-size:14px;white-space:nowrap}
.tmvweb-picker header input{flex:1;min-width:0}
.tmvweb-picker .list{flex:1;overflow:auto;padding:4px 0}
.tmvweb-picker .row{display:flex;gap:8px;align-items:center;padding:4px 14px;cursor:default}
.tmvweb-picker .row:hover{background:#f3f6f9}
.tmvweb-picker .row.on{background:#ddf4ff}
.tmvweb-picker .row .n{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.tmvweb-picker .row.dim .n{color:#8c959f}
.tmvweb-picker .row .s{color:#656d76;font-size:12px}
.tmvweb-picker .row a{color:#0969da;text-decoration:none;padding:0 4px}
.tmvweb-picker footer{display:flex;gap:8px;align-items:center;padding:10px 12px;border-top:1px solid #d8dee4}
.tmvweb-picker footer .msg{flex:1;color:#cf222e;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.tmvweb-picker footer input{flex:1}
.tmvweb-picker button,.tmvweb-picker input{font:inherit;padding:4px 10px;border:1px solid #d0d7de;border-radius:6px;background:#f6f8fa;color:inherit}
.tmvweb-picker input{background:#fff}
.tmvweb-picker button.primary{background:#0969da;border-color:#0969da;color:#fff}
.tmvweb-picker button:disabled{opacity:.5}
html[data-edition="pro"] .tmvweb-picker button.primary{background:#cf222e;border-color:#cf222e}
html[data-web] #drop-hint{display:none!important}`;
  function addStyle() {
    const s = document.createElement("style");
    s.textContent = css;
    document.head.append(s);
  }
  if (document.head) addStyle(); else addEventListener("DOMContentLoaded", addStyle);

  const size = (n) => (n < 1024 ? `${n} B` : n < 1048576 ? `${(n / 1024).toFixed(1)} KB` : n < 1073741824 ? `${(n / 1048576).toFixed(1)} MB` : `${(n / 1073741824).toFixed(2)} GB`);
  const lastDir = () => localStorage.getItem("tmv-web-dir") || "";
  const svg = (d) => `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${d}</svg>`;
  const FOLDER = svg('<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>');
  const FILE = svg('<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8zM14 2v6h6"/>');

  /**
   * Picks a path on the server. mode: "file" (a file), "dir" (a folder),
   * "open" (an image or a folder), "save" (a folder and a file name),
   * "browse" (look around and download; resolves null).
   */
  function pick({ mode, title, dir, name, exts }) {
    return new Promise((resolve) => {
      const d = document.createElement("dialog");
      d.className = "tmvweb-picker";
      const choose = mode === "dir" ? "选这个文件夹" : mode === "save" ? "保存" : mode === "browse" ? "关闭" : "打开";
      d.innerHTML = `<header><h3></h3><button data-k="up" title="上一级">↑</button><button data-k="home" title="主目录">⌂</button><input data-k="path" spellcheck="false" aria-label="服务器上的路径" /><button data-k="go">前往</button></header>
        <div class="list" data-k="list" role="list"></div>
        <footer>${mode === "save" ? '<input data-k="name" spellcheck="false" aria-label="文件名" />' : '<span class="msg" data-k="msg"></span>'}
        ${mode === "open" ? '<button data-k="here">打开这个文件夹</button>' : ""}${mode === "browse" ? "" : '<button data-k="cancel">取消</button>'}<button data-k="ok" class="primary">${choose}</button></footer>`;
      const el = (k) => d.querySelector(`[data-k="${k}"]`);
      d.querySelector("h3").textContent = title || "服务器上的文件";
      const msg = (t) => { const m = el("msg"); if (m) m.textContent = t || ""; else if (t) alert(t); };
      let current = null, selected = null, listing = null, done = false;
      const finish = (v) => {
        if (done) return;
        done = true;
        if (current) localStorage.setItem("tmv-web-dir", current);
        d.close();
        d.remove();
        resolve(v);
      };
      const want = (e) => !exts || !exts.length || exts.some((x) => e.name.toLowerCase().endsWith("." + String(x).toLowerCase()));
      async function go(path) {
        try {
          const r = await fetch("__web/ls?path=" + encodeURIComponent(path || ""), { headers: HEAD });
          const v = await r.json();
          if (!r.ok) throw v;
          listing = v;
          current = v.path;
          selected = null;
          el("path").value = v.path;
          el("up").disabled = !v.parent;
          render();
          msg("");
        } catch (e) {
          msg(String(e));
          if (current === null && path) go("");
        }
      }
      function render() {
        const list = el("list");
        list.textContent = "";
        for (const e of listing.entries) {
          const row = document.createElement("div");
          row.className = "row";
          row.setAttribute("role", "listitem");
          const usable = e.directory || (mode !== "dir" && (mode === "browse" || want(e)));
          if (!usable || (!e.directory && mode === "open" && !e.supported && !want(e))) row.classList.add("dim");
          row.innerHTML = `${e.directory ? FOLDER : FILE}<span class="n"></span><span class="s">${e.directory ? "" : size(e.size)}</span>`;
          row.querySelector(".n").textContent = e.name;
          if (!e.directory) {
            const a = document.createElement("a");
            a.href = "__web/download?path=" + encodeURIComponent(e.path);
            a.title = "下载到这台电脑";
            a.textContent = "⤓";
            // A download needs the page's header too: fetch it, then save.
            a.onclick = async (ev) => {
              ev.preventDefault();
              ev.stopPropagation();
              try {
                const r = await fetch(a.href, { headers: HEAD });
                if (!r.ok) throw await r.text();
                const url = URL.createObjectURL(await r.blob());
                const link = Object.assign(document.createElement("a"), { href: url, download: e.name });
                document.body.append(link);
                link.click();
                link.remove();
                setTimeout(() => URL.revokeObjectURL(url), 60000);
              } catch (err) { msg(`下载失败：${err}`); }
            };
            row.append(a);
          }
          row.onclick = () => {
            if (e.directory) return go(e.path);
            if (!usable) return;
            list.querySelectorAll(".row.on").forEach((r) => r.classList.remove("on"));
            row.classList.add("on");
            selected = e;
            if (mode === "save") el("name").value = e.name;
          };
          row.ondblclick = () => { if (!e.directory && usable && mode !== "browse") ok(); };
          list.append(row);
        }
        if (!listing.entries.length) {
          const empty = document.createElement("div");
          empty.className = "row dim";
          empty.innerHTML = '<span class="n">（空文件夹）</span>';
          list.append(empty);
        }
      }
      function ok() {
        if (mode === "browse") return finish(null);
        if (mode === "dir") return finish(current);
        if (mode === "save") {
          const n = el("name").value.trim();
          if (!n || /[\\/]/.test(n)) return el("name").focus();
          const exists = listing.entries.some((e) => e.name === n);
          if (exists && !confirm(`${n} 已经存在，要覆盖吗？`)) return;
          return finish(current.replace(/[\\/]+$/, "") + listing.sep + n);
        }
        if (!selected) return msg(mode === "open" ? "选一个图像，或点「打开这个文件夹」" : "先选一个文件");
        finish(selected.path);
      }
      el("up").onclick = () => listing && listing.parent && go(listing.parent);
      el("home").onclick = () => go(listing && listing.home ? listing.home : "");
      el("go").onclick = () => go(el("path").value.trim());
      el("path").onkeydown = (e) => { if (e.key === "Enter") go(el("path").value.trim()); };
      el("ok").onclick = ok;
      if (el("cancel")) el("cancel").onclick = () => finish(null);
      if (el("here")) el("here").onclick = () => finish(current);
      if (el("name")) {
        el("name").value = name || "";
        el("name").onkeydown = (e) => { if (e.key === "Enter") ok(); };
      }
      d.addEventListener("cancel", (e) => { e.preventDefault(); finish(null); });
      document.body.append(d);
      d.showModal();
      go(dir || lastDir());
    });
  }

  const IMAGE_EXTS = null; // the app's own list lives on the server; show all files
  const PICKERS = {
    pick_file: () => pick({ mode: "file", title: "打开图像", exts: IMAGE_EXTS }),
    pick_open: (a) => pick({ mode: "open", title: "打开图像或文件夹", dir: a && a.dir }),
    pick_folder: (a) => pick({ mode: "dir", title: "选择文件夹", dir: a && a.dir }),
    pick_model: (a) => pick({ mode: "file", title: "选择 IMOD 模型", dir: a && a.dir, exts: ["mod", "fid", "imod", "seed", "3dmod"] }),
    pick_merge_project: () => pick({ mode: "file", title: "打开合成工程", exts: ["tmvmerge"] }),
    motion_pick: (a) => pick({ mode: "file", title: "选择文件", dir: a && a.dir }),
    sta_pick_map: () => pick({ mode: "file", title: "选一张现成的密度图", exts: ["mrc", "map", "rec", "em"] }),
    ssh_pick_key: () => pick({ mode: "file", title: "选择 SSH 私钥（不是 .pub 公钥）", dir: "~/.ssh" }),
    async pick_save_path(a) {
      const p = await pick({ mode: "save", title: "保存到服务器", dir: a && a.dir, name: a && a.name, exts: a && a.exts });
      if (!p) return null;
      const r = await fetch("__web/allow-save", { method: "POST", headers: { ...HEAD, "Content-Type": "application/json" }, body: JSON.stringify({ path: p }) });
      if (!r.ok) throw await r.json().catch(() => "不能存到这个位置");
      return p;
    },
    async membrane_choose(a, options) {
      if (a && a.path) return post("membrane_choose", a, options);
      const p = await pick({ mode: "file", title: "选择 MemBrain-seg 模型（.ckpt）", exts: ["ckpt", "safetensors"] });
      return p ? post("membrane_choose", { path: p }, options) : null;
    },
    pick_plugin_package: async () => { throw "网页里不能上传插件包，请用插件市场安装，或在服务器上安装"; },
    open_folder: (a) => pick({ mode: "browse", title: "服务器上的文件夹", dir: a && a.path }),
    reveal_in_folder: (a) => pick({ mode: "browse", title: "服务器上的文件夹", dir: a && a.path }),
    open_plugin_dir: async () => { throw "插件文件夹在服务器上"; },
    open_link: async (a) => { if (a && /^(https:|mailto:)/.test(a.url)) window.open(a.url, "_blank", "noopener"); },
    open_website: async () => { window.open("https://tifmrcview.com/", "_blank", "noopener"); },
    open_market: async () => { window.open("https://tifmrcview.com/tifmrcview/plugins/", "_blank", "noopener"); },
    // Which plugins are switched off is the desktop's choice, not each tab's.
    plugin_set_disabled: async () => null,
  };

  function invoke(cmd, args, options) {
    const own = PICKERS[cmd];
    if (own) return Promise.resolve().then(() => own(args, options));
    if (cmd === "plugin:event|listen" || cmd === "plugin:event|unlisten") return Promise.resolve(0);
    return post(cmd, args, options);
  }

  // ---------- window ----------

  const closeHandlers = [];
  addEventListener("beforeunload", (e) => {
    let stop = false;
    const ev = { preventDefault: () => { stop = true; } };
    for (const fn of closeHandlers) { try { fn(ev); } catch (_) {} }
    if (stop) { e.preventDefault(); e.returnValue = ""; }
  });
  const known = {
    label: "web",
    setTitle: async (t) => { document.title = t; },
    title: async () => document.title,
    listen,
    once,
    emit: (event, payload) => invoke("plugin:event|emit", { event, payload }),
    onCloseRequested: async (fn) => { closeHandlers.push(fn); return () => closeHandlers.splice(closeHandlers.indexOf(fn), 1); },
    // Files dropped from the browser's computer are not on the server.
    onDragDropEvent: async () => () => {},
    isFocused: async () => document.hasFocus(),
    isVisible: async () => true,
    scaleFactor: async () => devicePixelRatio,
  };
  // Anything else a window can do (move, resize, focus…) has no meaning here.
  const win = new Proxy(known, { get: (t, k) => (k in t ? t[k] : typeof k === "string" ? async () => {} : undefined) });

  window.__TAURI__ = {
    core: { invoke, convertFileSrc: (p) => p },
    event: { listen, once, emit: known.emit },
    app: { getName: () => post("plugin:app|name"), getVersion: () => post("plugin:app|version") },
    window: { getCurrentWindow: () => win },
    webview: { getCurrentWebview: () => win },
    webviewWindow: { getCurrentWebviewWindow: () => win },
  };
  window.TmvWeb = { pick };
})();
