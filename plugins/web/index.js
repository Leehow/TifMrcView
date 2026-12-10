"use strict";

// Plugin: 网页访问. Optional: installed from the plugin market, never
// bundled with the app. Its native half (src-tauri/src/web_access.rs) serves
// this same interface to browsers and only runs for an installed package.
// The toolbar button holds one switch, the addresses and a short guide.
{
const stylesheetUrl = new URL("style.css", document.currentScript.src).href;
TifMrcView.register({
  id: "web", name: "网页访问", version: "1.0.0",
  description: "在浏览器里使用这台电脑上的 TifMrcView",
  activate(app) {
    // Inside the browser page itself there is nothing to switch.
    if (window.TMV_WEB || !app.hasNative()) return;
    const stylesheet = document.createElement("link");
    stylesheet.rel = "stylesheet";
    stylesheet.href = stylesheetUrl;
    document.head.append(stylesheet);
    const GLOBE = '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3a14 14 0 0 1 0 18M12 3a14 14 0 0 0 0 18"/></svg>';

    const dialog = document.createElement("dialog");
    dialog.className = "web-dialog";
    dialog.setAttribute("aria-labelledby", "web-title");
    dialog.innerHTML = `
      <header><span class="web-symbol">${GLOBE}</span>
        <div><h2 id="web-title">网页访问</h2><p>在别的电脑的浏览器里使用这台电脑上的软件</p></div>
        <label class="web-switch" title="打开或关闭网页访问"><input type="checkbox" data-k="on" /><span></span></label>
        <button data-k="close" class="web-close" aria-label="关闭">×</button>
      </header>
      <section class="web-body">
        <p data-k="off-text">打开右上角的开关后，别的电脑在浏览器里输入显示的地址，就能看到和这里一样的界面。看图、处理数据都在这台电脑上进行，数据不用拷来拷去。</p>
        <div data-k="on-box" hidden>
          <div class="web-eyebrow">在浏览器里打开</div>
          <div data-k="urls" class="web-urls"></div>
          <p data-k="port-note" class="web-dim" hidden></p>
          <p class="web-warn">没有登录密码：同一网络里能连到这台电脑的人，知道地址就能打开和使用。从外网访问、或想加密码和 HTTPS，请看下面的教程。</p>
        </div>
        <p data-k="error" class="web-error" role="alert" hidden></p>
        <details data-k="guide" class="web-guide"><summary>远程访问教程（反向代理）</summary><div data-k="guide-body"></div></details>
      </section>`;
    document.body.append(dialog);
    const el = (k) => dialog.querySelector(`[data-k="${k}"]`);
    let state = { running: false, port: 8765 }, busy = false, disposed = false;

    const toolbar = app.ui.addToolbarButton({ label: "网页", title: "网页访问：在别的电脑的浏览器里使用这台电脑上的软件", onClick: () => {
      if (!dialog.open) dialog.showModal();
      refresh();
    } });
    toolbar.innerHTML = `${GLOBE}<span>网页</span>`;
    toolbar.classList.add("web-toolbar");

    const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
    function render() {
      el("on").checked = !!state.running;
      el("on").disabled = busy;
      el("off-text").hidden = !!state.running;
      el("on-box").hidden = !state.running;
      toolbar.classList.toggle("web-live", !!state.running);
      toolbar.title = state.running ? `网页访问已打开：${(state.urls || [])[0] || ""}` : "网页访问：在别的电脑的浏览器里使用这台电脑上的软件";
      const urls = el("urls");
      urls.textContent = "";
      for (const [i, url] of (state.urls || []).entries()) {
        const row = document.createElement("div");
        row.className = "web-url";
        row.innerHTML = `<code></code><span class="web-dim">${i === (state.urls.length - 1) ? "只在这台电脑上" : "同一网络里的电脑"}</span><button>复制</button>`;
        row.querySelector("code").textContent = url;
        row.querySelector("button").onclick = async (e) => {
          try { await navigator.clipboard.writeText(url); e.target.textContent = "已复制"; setTimeout(() => (e.target.textContent = "复制"), 1500); }
          catch (_) { app.ui.toast(url); }
        };
        urls.append(row);
      }
      const wanted = app.settings.get("port", 8765);
      el("port-note").hidden = !state.running || state.port === wanted;
      el("port-note").textContent = `端口 ${wanted} 被别的程序占用，已自动换成 ${state.port}。`;
      el("guide-body").innerHTML = guide(state.port || wanted);
    }
    function error(e) {
      el("error").hidden = !e;
      el("error").textContent = e ? `${e}` : "";
    }
    async function refresh() {
      try { state = await app.native("status"); error(""); } catch (e) { error(e); }
      if (!disposed) render();
    }
    el("on").onchange = async () => {
      if (busy) return;
      busy = true;
      render();
      try {
        state = el("on").checked ? await app.native("start", { port: app.settings.get("port", 8765) }) : await app.native("stop");
        error("");
      } catch (e) { error(e); await refresh(); }
      busy = false;
      if (!disposed) render();
    };
    el("close").onclick = () => dialog.close();
    dialog.addEventListener("click", (e) => { if (e.target === dialog) dialog.close(); });

    function guide(port) {
      const code = (s) => `<pre><code>${esc(s)}</code></pre>`;
      return `
        <h3>1. 同一个局域网</h3>
        <p>不用任何设置：在别的电脑的浏览器里打开上面「同一网络里的电脑」那个地址。打不开时，看看这台电脑的防火墙是否放行了端口 ${port}（例如 Ubuntu：<code>sudo ufw allow ${port}/tcp</code>）。</p>
        <h3>2. 最简单的远程方式：SSH 隧道</h3>
        <p>能 SSH 登录这台服务器就行，不用开放端口，传输自动加密。在你自己的电脑上运行：</p>
        ${code(`ssh -N -L ${port}:127.0.0.1:${port} 用户名@服务器地址`)}
        <p>保持这个窗口开着，然后在自己电脑的浏览器里打开 <code>http://127.0.0.1:${port}/</code>。</p>
        <h3>3. 用域名访问：nginx 反向代理</h3>
        <p>把下面这段放进 nginx 的配置（如 <code>/etc/nginx/conf.d/tifmrcview.conf</code>），把域名换成你的，然后 <code>sudo nginx -s reload</code>：</p>
        ${code(`server {
    listen 80;
    server_name tmv.example.com;
    client_max_body_size 1g;

    location / {
        proxy_pass http://127.0.0.1:${port};
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header Connection "";
        proxy_buffering off;        # 处理进度要实时推到网页
        proxy_read_timeout 1d;      # 长时间处理不断线

        # 想加密码就去掉下面两行的 #，并先生成密码文件：
        #   sudo htpasswd -c /etc/nginx/tmv.htpasswd 用户名
        # auth_basic "TifMrcView";
        # auth_basic_user_file /etc/nginx/tmv.htpasswd;
    }
}`)}
        <p>HTTPS：装好 certbot 后运行 <code>sudo certbot --nginx -d tmv.example.com</code>。放在子路径下（如 <code>/tmv/</code>）时，写 <code>location /tmv/ { proxy_pass http://127.0.0.1:${port}/; … }</code>，地址末尾的 <code>/</code> 不能少。</p>
        <h3>4. 更省事：Caddy（自动 HTTPS）</h3>
        <p>域名已解析到这台服务器时，Caddyfile 里写：</p>
        ${code(`tmv.example.com {
    reverse_proxy 127.0.0.1:${port} {
        flush_interval -1
    }
    # 想加密码：先运行 caddy hash-password 得到一串密文，再去掉下面三行的 #
    # basic_auth {
    #     用户名 密文
    # }
}`)}
        <h3>5. 没有桌面的服务器</h3>
        <p>软件本身需要一个图形环境才能启动。服务器没有桌面时，用虚拟屏幕运行（Ubuntu 先 <code>sudo apt install xvfb</code>）：</p>
        ${code(`xvfb-run -a tifmrcview --web          # 标准版
xvfb-run -a tifmrcview-pro --web      # Pro`)}
        <p><code>--web</code> 会直接打开网页访问，并在终端里显示地址；端口可用 <code>TMV_WEB_PORT=${port}</code> 指定。插件需要先装好：在有桌面的地方装一次，或把插件压缩包解压到 <code>~/.local/share/com.leehow.tifmrcview/plugins/web/</code>（Pro 为 <code>com.leehow.tifmrcview.pro</code>）。</p>
        <h3>安全提示</h3>
        <p>能打开网页的人，就能用这台电脑上运行软件的账号读写文件、运行处理。对外开放时请务必加密码和 HTTPS，或只用 SSH 隧道。</p>`;
    }

    if (app.settings.get("port", null) === null) app.settings.set("port", 8765);
    refresh();
    this.deactivate = () => {
      disposed = true;
      // Switching the plugin off closes the door too.
      app.native("stop").catch(() => {});
      dialog.remove();
    };
  },
});
}
