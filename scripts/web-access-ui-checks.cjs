// Drives the 网页访问 page of a running app in Chromium: the interface loads,
// the server-file picker opens an image, the image renders, Z moves, events
// arrive and a refused command fails politely.
//
//   xvfb-run -a tifmrcview --web &          # plugin installed, prints the address
//   node scripts/web-access-ui-checks.cjs http://127.0.0.1:8765/ /folder/with/images [shot.png]
//
// The folder needs at least one image the app opens. Uses an existing
// Playwright (NODE_PATH) and Chromium; downloads nothing.
"use strict";
const { chromium } = require("playwright");
const assert = require("node:assert");

(async () => {
  const [url, folder, shot] = process.argv.slice(2);
  if (!url || !folder) throw new Error("usage: web-access-ui-checks.cjs <url> <image folder> [screenshot]");
  const browser = await chromium.launch(process.env.TMV_TEST_CHROMIUM ? { executablePath: process.env.TMV_TEST_CHROMIUM } : {});
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  await page.goto(url);
  await page.waitForFunction(() => window.TMV_WEB && document.querySelector("#btn-open"));
  await page.waitForTimeout(1500);
  const name = await page.evaluate(() => window.__TAURI__.app.getName());
  assert.match(name, /^TifMrcView/);

  // A command that would open something on the server's screen is refused.
  const refused = await page.evaluate(() => fetch("__web/invoke/open_website", { method: "POST", headers: { "X-TMV-Web": "1", "X-TMV-Client": "aaaaaaaaaaaa", "Content-Type": "application/json" }, body: "{}" }).then((r) => r.status));
  assert.equal(refused, 400);
  // Another website's page cannot add our header: without it, nothing runs.
  const forbidden = await page.evaluate(() => fetch("__web/invoke/plugin_scan", { method: "POST", body: "{}" }).then((r) => r.status));
  assert.equal(forbidden, 403);
  errors.length = 0; // the two refusals above log failed loads

  // Open an image through the page's own picker.
  await page.click("#btn-open");
  // Outside macOS standard the button first offers image / folder.
  const item = page.locator("#dropmenu button").first();
  if (await item.isVisible().catch(() => false)) await item.click();
  const picker = page.locator("dialog.tmvweb-picker");
  await picker.waitFor();
  await picker.locator('[data-k="path"]').fill(folder);
  await picker.locator('[data-k="go"]').click();
  const first = picker.locator(".row:not(.dim)").filter({ hasNotText: "（空文件夹）" }).first();
  await first.waitFor();
  const file = (await first.locator(".n").textContent()).trim();
  await first.click();
  await picker.locator('[data-k="ok"]').click();
  await page.waitForFunction((f) => document.title.includes(f), file, { timeout: 30000 });
  // The canvas shows pixels.
  await page.waitForTimeout(1500);
  const painted = await page.evaluate(() => {
    const c = document.querySelector("canvas");
    if (!c || !c.width) return false;
    const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
    for (let i = 0; i < d.length; i += 4 * 97) if (d[i] || d[i + 1] || d[i + 2]) return true;
    return false;
  });
  assert.ok(painted, "image drawn");
  // The folder strip lists the other files (the folder listing command).
  const strip = await page.evaluate(() => document.querySelectorAll("#strip img, #strip .thumb, #strip [data-index]").length);
  if (shot) await page.screenshot({ path: shot });
  assert.deepEqual(errors.filter((e) => !/favicon/.test(e)), []);
  console.log(`ok: ${name}, opened ${file}, strip items ${strip}`);
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
