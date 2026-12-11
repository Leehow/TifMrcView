import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';

const read = (rel) => fs.readFileSync(new URL(`../${rel}`, import.meta.url), 'utf8');

const indexJs = read('ui/pro/sta/index.js');
const layersJs = read('ui/pro/sta/layers.js');
const drawJs = read('ui/pro/sta/draw.js');
const foundJs = read('ui/pro/sta/found.js');
const proCss = read('ui/pro/pro.css');

test('STA live preview and status note sit outside the collapsed auto-candidates details box', () => {
  const linePos = indexJs.indexOf('id="sta-line"');
  const livePos = indexJs.indexOf('id="sta-live"');
  const autoBoxPos = indexJs.indexOf('id="sta-auto-box"');
  assert.ok(linePos > 0 && livePos > 0 && autoBoxPos > 0);
  assert.ok(linePos < autoBoxPos, '#sta-line must be outside (before) #sta-auto-box');
  assert.ok(livePos < autoBoxPos, '#sta-live must be outside (before) #sta-auto-box');
});

test('STA exposes advanced options (symmetry, particle cap, 2D pose refinement) and STAR/TBL export', () => {
  assert.match(indexJs, /id="sta-opts-box"/);
  assert.match(indexJs, /id="sta-opt-sym"/);
  assert.match(indexJs, /id="sta-opt-max"/);
  assert.match(indexJs, /id="sta-opt-2d"/);
  assert.match(indexJs, /invoke\("sta_options_get"/);
  assert.match(indexJs, /invoke\("sta_options_set"/);
  assert.match(indexJs, /id="sta-export"/);
  assert.match(indexJs, /invoke\("sta_export_star"/);
});

test('STA draw panel has a single visible heading and physical nm size controls with custom input', () => {
  assert.doesNotMatch(drawJs, /<h4>自己标注<\/h4>/);
  assert.doesNotMatch(proCss, /#sta-draw\s*>\s*h4:first-child\s*\{\s*display:\s*none/);
  assert.match(drawJs, /小 13 nm/);
  assert.match(drawJs, /中 22 nm/);
  assert.match(drawJs, /大 36 nm/);
  assert.match(drawJs, /id = "sta-size-custom"/);
});

test('STA layers warns on incompatible mixed families and folds extra unlabelled tomograms', () => {
  assert.match(layersJs, /id="sta-layers-warn"/);
  assert.match(layersJs, /hasParticles && hasShapes/);
  assert.match(layersJs, /sta-layers-empty/);
});

test('STA found and placed overlays support XY, XZ and YZ orthogonal views', () => {
  assert.match(foundJs, /function onAxis\(p\)/);
  assert.match(foundJs, /function fromAxis\(u, v, d\)/);
  assert.match(foundJs, /S\.axis !== "xy" && S\.axis !== "xz" && S\.axis !== "yz"/);
  assert.doesNotMatch(foundJs, /S\.axis !== "xy"\)\s*return/);
});

test('Minimalist STA UX replaces shapes.js with overlay.js + review.js + recipe_card.js', () => {
  const proJs = read('ui/pro/pro.js');
  const overlayJs = read('ui/pro/sta/overlay.js');
  const reviewJs = read('ui/pro/sta/review.js');
  const recipeJs = read('ui/pro/sta/recipe_card.js');

  assert.doesNotMatch(proJs, /pro\/sta\/shapes\.js/);
  assert.match(proJs, /pro\/sta\/overlay\.js/);
  assert.match(proJs, /pro\/sta\/review\.js/);
  assert.match(proJs, /pro\/sta\/recipe_card\.js/);
  assert.ok(!fs.existsSync(new URL('../ui/pro/sta/shapes.js', import.meta.url)), 'shapes.js should be removed');

  // 3 intent capsules & collapsed classic manual drawer
  assert.match(indexJs, /id="sta-classic-box"/);
  assert.match(reviewJs, /data-intent="particle"/);
  assert.match(reviewJs, /data-intent="membrane"/);
  assert.match(reviewJs, /data-intent="filament"/);
  // No global flip-all button
  assert.doesNotMatch(reviewJs, /全部翻面/);
  // Conflict cards disable blind Enter and require 1/2
  assert.match(reviewJs, /if \(!c \|\| c\.conflict\)/);
  assert.match(reviewJs, /Digit1/);
  assert.match(reviewJs, /Digit2/);
  // Tomogram switch uses [ / ] and never hijacks Tab
  assert.match(reviewJs, /BracketRight/);
  assert.match(reviewJs, /BracketLeft/);
  assert.doesNotMatch(reviewJs, /case "Tab"/);
  // Hold H/V auto-reset on blur and visibilitychange
  assert.match(overlayJs, /addEventListener\("blur", resetHoldKeys\)/);
  assert.match(overlayJs, /visibilitychange/);
  // Recipe card caps visible controls at 3
  assert.match(recipeJs, /\.slice\(0, 3\)/);
});

test('Binary TMVSCOR1 ScoreTable decoder matches 101-notch counts and state transition rules', async () => {
  const overlaySrc = read('ui/pro/sta/overlay.js');
  const ctx = { TifMrcViewPro: {} };
  const fn = new Function('window', 'globalThis', overlaySrc);
  fn(ctx, ctx);
  const { decodeScoreTable, computeStatesAtQ, clusterQuestionBadges, ST_AUTO, ST_ASK, ST_OUT } = ctx.TifMrcViewPro.sta.overlay;

  // Build synthetic TMVSCOR1 binary buffer with 3 patches:
  // p0: auto at q>=30, ask at q>=15, polOk=1
  // p1: conflict (polOk=0) -> always Ask regardless of slider!
  // p2: hard edge flag (bit 1) -> always Out!
  const n = 3;
  const buf = new ArrayBuffer(25 + 101 * 16 + n * 22 + 32);
  const u8 = new Uint8Array(buf);
  const dv = new DataView(buf);
  for (let i = 0; i < 8; i++) u8[i] = 'TMVSCOR1'.charCodeAt(i);
  dv.setUint16(8, 1, true);
  dv.setUint8(10, 0);
  dv.setBigUint64(11, 7n, true);
  dv.setUint16(19, 22, true);
  dv.setUint32(21, n, true);
  for (let q = 0; q <= 100; q++) {
    const off = 25 + q * 16;
    dv.setUint32(off, q >= 30 ? 1 : 0, true);
    dv.setUint32(off + 4, q >= 30 ? 50 : 0, true);
    dv.setUint32(off + 8, q >= 15 && q < 30 ? 2 : 1, true);
    dv.setUint32(off + 12, q < 15 ? 2 : 1, true);
  }
  const writePatch = (i, pid, uid, ea, ek, flags, polOk, sign, nSeeds) => {
    const off = 25 + 101 * 16 + i * 22;
    dv.setUint32(off, pid, true);
    dv.setUint32(off + 4, uid, true);
    dv.setUint16(off + 8, 0, true);
    dv.setUint8(off + 10, ea);
    dv.setUint8(off + 11, ek);
    dv.setUint8(off + 12, flags);
    dv.setUint8(off + 13, polOk);
    dv.setInt8(off + 14, sign);
    dv.setUint8(off + 15, 0);
    dv.setUint16(off + 16, nSeeds, true);
    dv.setUint16(off + 18, 20, true);
  };
  writePatch(0, 10, 1, 30, 15, 0, 1, 1, 50);
  writePatch(1, 11, 2, 255, 10, 0, 0, -1, 40);
  writePatch(2, 12, 3, 5, 5, 1 << 1, 1, 1, 30);

  const tbl = decodeScoreTable(buf);
  assert.equal(tbl.rev, 7);
  assert.equal(tbl.n, 3);
  assert.equal(tbl.countsByQ[50].autoSeeds, 50);
  assert.equal(tbl.countsByQ[10].autoSeeds, 0);

  const st10 = computeStatesAtQ(tbl, 10);
  assert.deepEqual([...st10], [ST_OUT, ST_ASK, ST_OUT]);
  const st20 = computeStatesAtQ(tbl, 20);
  assert.deepEqual([...st20], [ST_ASK, ST_ASK, ST_OUT]);
  const st50 = computeStatesAtQ(tbl, 50);
  assert.deepEqual([...st50], [ST_AUTO, ST_ASK, ST_OUT]);

  // Question badge clustering merges close `?` into `?xN`
  const clusters = clusterQuestionBadges([{ x: 100, y: 100, unitId: 1 }, { x: 110, y: 105, unitId: 2 }, { x: 300, y: 300, unitId: 3 }], 30);
  assert.equal(clusters.length, 2);
  assert.equal(clusters[0].count, 2);
});
