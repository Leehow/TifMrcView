# Web access (`plugins/web`)

**网页访问** is an optional trusted plugin, installed from the plugin market
like SSH; nothing of it shows before it is installed. Once installed, a
**网页** toolbar button opens a panel with one switch. Switched on, the app
serves its own interface over HTTP so a browser on another computer can view
images and run processing on this computer, typically a Linux GPU server.

- Port 8765 by default; when it is taken, the next free one up to +20, then
  any free port. The panel shows the LAN address and `127.0.0.1`.
- **No login** (the owner's decision: most users are not computer people).
  Anyone who reaches the port can use the app with this account's rights.
  The panel says so and its guide covers SSH tunnels, nginx and Caddy with a
  password (`auth_basic` / `basic_auth`) and HTTPS.
- The switch is remembered in `<app config dir>/web-access.json`; the
  service comes back when the app starts. `--web` (or `TMV_WEB=1`) turns it
  on at start and prints the addresses; `TMV_WEB_PORT` picks the port. On a
  server without a desktop: `xvfb-run -a tifmrcview --web`
  (`tifmrcview-pro` for Pro).
- Switching the plugin off or uninstalling it stops the service; every
  request checks that the package is still installed.

## How it works (src-tauri/src/web_access.rs)

No second implementation of the app: the browser runs the bundled `ui/`
(served from Tauri's asset resolver) with `ui/web/shim.js` loaded first. The
shim is a `window.__TAURI__` stand-in, like the website demo's
`tauri-mock.js`, but it posts every command to `/__web/invoke/<cmd>`.

- Each browser tab gets a hidden window `web-<n>`. Its commands go through
  that window's normal IPC entry (`Webview::on_message`, on the main thread)
  with the app's own URL and invoke key, so the same commands, ACL and
  per-window image state apply as on the desktop. Hidden windows never take
  files opened on the desktop (`target_window`, `handle_links`) and do not
  keep the app alive: closing the last real window stops the service.
  A tab gone for 60 s loses its window; if it comes back it reloads.
- Events: `/__web/listen` registers the event name on the tab's window;
  `/__web/events` is a Server-Sent Events stream.
- Commands that would open something on the server's screen (`pick_*`,
  `motion_pick`, `sta_pick_map`, `ssh_pick_key`, `membrane_choose` without
  a path, `open_folder`, `open_link`, updater, window/dialog plugins) are
  refused by the server. The shim replaces the pickers with its own picker
  of the server's files (`/__web/ls`), which can also download files
  (`/__web/download`). A save picked there is allowed like the save dialog
  (`allow_save_path`). Dropping files from the browser's computer is not
  supported; nothing is uploaded.
- `/__web/*` requests need the `X-TMV-Web` header, which another website's
  page cannot add, so a page the user visits cannot drive the app. Plugin
  scripts come from `/tmvplugin/` (`plugins::plugin_file`).
- Plain HTTP/1.1 on `std::net` with `httparse`, a thread per connection.
  TLS, passwords and domains belong to the reverse proxy.

## Checks

- `cargo test --lib web_access` (port fallback, listing, names).
- `node scripts/web-access-ui-checks.cjs` starts nothing itself: run the app
  with the plugin installed under `xvfb-run -a … --web`, then point it at
  the printed address (see the script header).
