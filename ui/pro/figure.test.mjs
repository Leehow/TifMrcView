import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "../..");

function loadProModules() {
  const sandbox = {
    window: null,
    globalThis: null,
    console,
    Math,
    Float32Array,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Int16Array,
    Uint8ClampedArray,
    DataView,
    ArrayBuffer,
    TextDecoder,
    Number,
    Array,
    Object,
    Set,
    Map,
    JSON,
    Error,
  };
  sandbox.window = sandbox;
  sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  for (const rel of ["surfaces.js", "figure-spec.js", "figure-compose.js"]) {
    const code = fs.readFileSync(path.join(__dirname, rel), "utf8");
    vm.runInContext(code, sandbox, { filename: rel });
  }
  return sandbox.TifMrcViewPro;
}

const pro = loadProModules();

test("shared golden figure_v2.json parses identically in JS", () => {
  const fixturePath = path.join(repoRoot, "src-tauri/tests/fixtures/figure_v2.json");
  const raw = JSON.parse(fs.readFileSync(fixturePath, "utf8"));
  const { spec, warnings, legacy } = pro.figureSpec.normalizeSpec(raw);
  assert.equal(legacy, false);
  assert.equal(warnings.length, 0);
  assert.equal(spec.schema, "tmv.figure.v2");
  assert.equal(spec.rev, 2);
  assert.equal(spec.style.preset, "goodsell");
  assert.equal(spec.output.kind, "panorama");
  assert.equal(spec.surface.threshold.mode, "sigma");
  assert.equal(spec.surface.threshold.sigma, 1.6);
  assert.deepEqual(spec.surface.roi, [384, 384, 40, 1152, 1152, 280]);
  assert.equal(spec.color.mode, "labels");
  assert.equal(spec.locks.threshold, true);
});

test("cameraToPhysical <-> physicalToCamera round-trip preserves exact physical view", () => {
  const dims = [1024, 1024, 240];
  const apix = [10.09, 10.09, 10.09];
  const ext = [1.0, 1.0, 240 / 1024];
  const camIn = { yaw: 0.62, pitch: 0.38, dist: 3.1, target: [0.15, -0.08, 0.04], zScale: 1.0 };
  const phys = pro.figureSpec.cameraToPhysical(camIn, dims, apix, ext);
  const camOut = pro.figureSpec.physicalToCamera(phys, dims, apix, ext);
  assert.ok(Math.abs(camOut.yaw - camIn.yaw) < 1e-6);
  assert.ok(Math.abs(camOut.pitch - camIn.pitch) < 1e-6);
  assert.ok(Math.abs(camOut.dist - camIn.dist) < 1e-5);
  for (let i = 0; i < 3; i++) {
    assert.ok(Math.abs(camOut.target[i] - camIn.target[i]) < 1e-5);
  }
});

test("legacy rev-1 .figure.json upgrades cleanly to rev: 2 with warning", () => {
  const { spec, warnings, legacy } = pro.figureSpec.normalizeSpec({
    kind: "panorama_xy_xz_yz",
    preset: "studio",
    iso: { sigma: 2.1, smoothSigma: 0.5, cap: true, colorMode: "labels" },
    camera: { yaw: 0.4, pitch: 0.2, zScale: 1.0 },
  });
  assert.equal(legacy, true);
  assert.ok(warnings.length >= 1);
  assert.equal(spec.rev, 2);
  assert.equal(spec.output.kind, "panorama");
  assert.equal(spec.style.preset, "studio");
  assert.equal(spec.surface.threshold.sigma, 2.1);
  assert.equal(spec.surface.cap, true);
});

test("computePanoramaLayout preserves true physical aspect ratio on thin cryo-FIB lamellae", () => {
  // 1536 x 1536 x 120 thin slab (Z is 1/12.8 of X/Y -> triggers minH=64 clamp on XZ/YZ!)
  const ext = [1.0, 1.0, 120 / 1536];
  const layout = pro.surfaces.computePanoramaLayout(ext, 2400, 22, 36);
  for (const key of ["xy", "xz", "yz"]) {
    const p = layout.panels[key];
    // Frustum aspect ratio MUST exactly equal canvas aspect ratio (zero distortion!)
    const frustAspect = p.halfW / p.halfH;
    const pixAspect = p.w / p.h;
    assert.ok(
      Math.abs(frustAspect - pixAspect) < 1e-5,
      `${key}: frustAspect ${frustAspect} != pixAspect ${pixAspect}`
    );
    // Physical scale (world units per pixel) MUST be identical across all 3 orthogonal panels!
    const worldPerPxW = (2 * p.halfW) / p.w;
    const worldPerPxH = (2 * p.halfH) / p.h;
    const expected = 1 / layout.pxPerWorld;
    assert.ok(Math.abs(worldPerPxW - expected) < 1e-5, `${key}: worldPerPxW drift`);
    assert.ok(Math.abs(worldPerPxH - expected) < 1e-5, `${key}: worldPerPxH drift`);
  }
});

test("buildLegendSpec produces categorical legend with mandatory unassigned swatch and scalar colorbar", () => {
  const cat = pro.figureCompose.buildLegendSpec({
    isoMesh: {
      meta: {
        colorMode: "labels",
        otherRgb: [214, 210, 202],
        zones: [
          { id: 1, name: "膜", rgb: [88, 174, 224], verts: 1200 },
          { id: 2, name: "微管", rgb: [238, 132, 62], verts: 400 },
          { id: 0, name: "Unassigned", rgb: [214, 210, 202], verts: 300 },
        ],
      },
    },
    colorMode: "labels",
  });
  assert.equal(cat.kind, "categorical");
  assert.equal(cat.items.length, 3);
  assert.equal(cat.items[2].unassigned, true);
  assert.equal(cat.items[2].name, "未归类密度");

  const bar = pro.figureCompose.buildLegendSpec({
    isoMesh: {
      meta: {
        colorMode: "volume",
        otherRgb: [214, 210, 202],
        scalarRange: [0.0, 0.85],
      },
    },
    colorMode: "volume",
    colormap: "turbo",
    scalarLabel: "Even-Odd Local NCC",
  });
  assert.equal(bar.kind, "colorbar");
  assert.equal(bar.colormap, "turbo");
  assert.equal(bar.title, "Even-Odd Local NCC");
  assert.equal(bar.lo, 0.0);
  assert.equal(bar.hi, 0.85);
});
