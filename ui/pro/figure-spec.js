"use strict";
// Canonical bidirectional `.figure.json` v2 (rev: 2) contract shared identically by:
//   - Desktop GUI export & import (`figure.js` / `volume.js`)
//   - Headless CLI & MCP renderer (`figure-host.html` / `src-tauri/src/figure_spec.rs`)
//   - Node unit tests (`node --test`)
((root) => {
  const SCHEMA = "tmv.figure.v2";
  const REV = 2;
  const FOVY = 0.7; // vertical FOV matching volume.js

  const isFiniteNum = (x) => typeof x === "number" && Number.isFinite(x);
  const vec3Ok = (v) => Array.isArray(v) && v.length === 3 && v.every(isFiniteNum);

  /// Computes right-handed camera basis `(right, up, back)` from orbit `(yaw, pitch)`.
  function basisFromOrbit(yaw, pitch) {
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const back = [cp * sy, sp, cp * cy]; // unit vector from target toward eye
    const right = [cy, 0, -sy];          // cross([0,1,0], back) normalized
    const up = [
      back[1] * right[2] - back[2] * right[1],
      back[2] * right[0] - back[0] * right[2],
      back[0] * right[1] - back[1] * right[0],
    ];
    return { right, up, back };
  }

  /// Recovers orbit `(yaw, pitch)` from orthonormal `(right, up, back)` basis.
  function orbitFromBasis(back) {
    const pitch = Math.asin(Math.max(-1, Math.min(1, back[1])));
    const yaw = Math.atan2(back[0], back[2]);
    return { yaw, pitch };
  }

  /// Converts interactive normalized WebGL camera (`yaw, pitch, dist, target, extent`) + physical
  /// volume size `(dims, apixA)` into physical Ångström camera coordinates (`targetA, orthoHeightA`).
  function cameraToPhysical(cam, dims, apixA, extent) {
    const ex = Math.max(1e-5, extent[0]);
    const physW = dims[0] * apixA[0];
    const aPerWorld = physW / (2 * ex);
    const { right, up, back } = basisFromOrbit(cam.yaw || 0, cam.pitch || 0);
    // Right-handed world box R = (1, -1, -1): map target world offset to center-relative Å
    const tgt = cam.target || [0, 0, 0];
    const targetA = [
      tgt[0] * aPerWorld,
      -tgt[1] * aPerWorld,
      -tgt[2] * aPerWorld,
    ];
    const halfHWorld = Math.max(1e-4, (cam.dist || 2.8) * Math.tan(FOVY / 2));
    const orthoHeightA = 2 * halfHWorld * aPerWorld;
    return {
      projection: "ortho",
      yaw: cam.yaw || 0,
      pitch: cam.pitch || 0,
      right,
      up,
      back,
      targetA,
      orthoHeightA,
      zScale: isFiniteNum(cam.zScale) ? cam.zScale : 1.0,
    };
  }

  /// Converts physical Ångström camera back into normalized WebGL camera parameters for a target volume.
  function physicalToCamera(physCam, dims, apixA, extent) {
    const ex = Math.max(1e-5, extent[0]);
    const physW = dims[0] * apixA[0];
    const aPerWorld = physW / (2 * ex);
    let yaw = isFiniteNum(physCam.yaw) ? physCam.yaw : 0;
    let pitch = isFiniteNum(physCam.pitch) ? physCam.pitch : 0;
    if (vec3Ok(physCam.back)) {
      const o = orbitFromBasis(physCam.back);
      yaw = o.yaw;
      pitch = o.pitch;
    }
    const targetA = vec3Ok(physCam.targetA) ? physCam.targetA : [0, 0, 0];
    const target = [
      targetA[0] / aPerWorld,
      -targetA[1] / aPerWorld,
      -targetA[2] / aPerWorld,
    ];
    const halfHWorld = isFiniteNum(physCam.orthoHeightA) && physCam.orthoHeightA > 0
      ? (physCam.orthoHeightA * 0.5) / aPerWorld
      : 2.8 * Math.tan(FOVY / 2);
    const dist = Math.max(0.2, Math.min(20, halfHWorld / Math.tan(FOVY / 2)));
    return {
      yaw,
      pitch,
      dist,
      target,
      zScale: isFiniteNum(physCam.zScale) ? physCam.zScale : 1.0,
    };
  }

  /// Normalizes any loaded `.figure.json` (both canonical rev: 2 and legacy rev-1 files without `rev`).
  /// Returns `{ spec, warnings, legacy }`.
  function normalizeSpec(raw) {
    if (!raw || typeof raw !== "object") {
      throw new Error("无效的 .figure.json 文件（非 JSON 对象）");
    }
    const warnings = [];
    const legacy = raw.rev === undefined && raw.revision === undefined;
    if (raw.schema && raw.schema !== SCHEMA) {
      warnings.push(`未知 schema "${raw.schema}"，按 ${SCHEMA} 兼容解析`);
    }

    if (!legacy) {
      const spec = {
        schema: SCHEMA,
        rev: REV,
        source: raw.source || {},
        surface: raw.surface || {},
        color: raw.color || {},
        molecule: raw.molecule || null,
        camera: raw.camera || {},
        clip: raw.clip || { zMin: 0, zMax: 1 },
        slice: raw.slice || { enabled: false, position: 0.5 },
        style: raw.style || { preset: "soft", fig: {} },
        annotations: {
          scaleBar: raw.annotations?.scaleBar ?? true,
          legend: raw.annotations?.legend ?? true,
          triad: raw.annotations?.triad ?? true,
          transparentBg: raw.annotations?.transparentBg ?? false,
        },
        output: raw.output || { kind: "single", longSidePx: 3600, crop: true, supersample: 2 },
        locks: raw.locks || { camera: false, threshold: false, appearance: false },
        provenance: raw.provenance || {},
      };
      return { spec, warnings, legacy: false };
    }

    // Legacy rev-1 importer (saved before rev: 2 existed)
    warnings.push("导入了旧版 .figure.json（无 rev 字段）；相机按原视口归一化参数尽力恢复");
    const iso = raw.iso || {};
    const cam = raw.camera || {};
    const spec = {
      schema: SCHEMA,
      rev: REV,
      source: {
        path: raw.imagePng || "",
        dims: iso.dims || [1, 1, 1],
        apixA: iso.apixA || [1, 1, 1],
        originA: iso.mrcOriginA || [0, 0, 0],
        stats: {
          rawMean: iso.rawMean ?? 0,
          rawStd: iso.rawStd ?? 1,
        },
      },
      surface: {
        enabled: true,
        threshold: {
          mode: "sigma",
          sigma: isFiniteNum(iso.sigma) ? iso.sigma : 1.5,
          level: isFiniteNum(iso.level) ? iso.level : null,
          volumeFrac: isFiniteNum(iso.volumeFrac) ? iso.volumeFrac : null,
          invert: iso.sign !== undefined ? iso.sign < 0 : true,
        },
        smoothSigma: isFiniteNum(iso.smoothSigma) ? iso.smoothSigma : 0.75,
        stride: iso.stride || 1,
        cap: !!iso.cap,
        dust: raw.dust || { metric: "size", limit: 0, hidden: [] },
      },
      color: {
        mode: iso.colorMode || "uniform",
        otherRgb: iso.otherRgb || [214, 210, 202],
        scalarRange: iso.scalarRange || null,
      },
      molecule: raw.molecule || null,
      camera: {
        projection: "ortho",
        yaw: isFiniteNum(cam.yaw) ? cam.yaw : 0.55,
        pitch: isFiniteNum(cam.pitch) ? cam.pitch : 0.42,
        legacyDist: isFiniteNum(cam.dist) ? cam.dist : null,
        legacyTarget: vec3Ok(cam.target) ? cam.target : null,
        zScale: isFiniteNum(cam.zScale) ? cam.zScale : 1.0,
      },
      clip: { zMin: 0, zMax: 1 },
      slice: { enabled: !!(raw.style && raw.style.slice), position: 0.5 },
      style: {
        preset: raw.preset || "soft",
        fig: raw.style || {},
      },
      annotations: {
        scaleBar: raw.scaleBar ?? true,
        legend: false,
        triad: true,
        transparentBg: !!raw.transparentBg,
      },
      output: {
        kind: raw.kind === "panorama_xy_xz_yz" ? "panorama" : "single",
        longSidePx: Math.max(raw.widthPx || 3600, raw.heightPx || 3600),
        crop: raw.kind !== "panorama_xy_xz_yz",
        supersample: 2,
      },
      locks: { camera: true, threshold: true, appearance: true },
      provenance: { savedAt: raw.savedAt || "" },
    };
    return { spec, warnings, legacy: true };
  }

  /// Builds a canonical `tmv.figure.v2` (`rev: 2`) JSON object from current GUI or headless scene state.
  function buildFigureSpec(state) {
    return {
      schema: SCHEMA,
      rev: REV,
      source: state.source || {},
      surface: state.surface || {},
      color: state.color || {},
      molecule: state.molecule || null,
      camera: state.camera || {},
      clip: state.clip || { zMin: 0, zMax: 1 },
      slice: state.slice || { enabled: false, position: 0.5 },
      style: state.style || { preset: "soft", fig: {} },
      annotations: state.annotations || { scaleBar: true, legend: true, triad: true, transparentBg: false },
      output: state.output || { kind: "single", longSidePx: 3600, crop: true, supersample: 2 },
      locks: state.locks || { camera: false, threshold: false, appearance: false },
      provenance: state.provenance || {},
    };
  }

  const api = {
    SCHEMA,
    REV,
    FOVY,
    basisFromOrbit,
    orbitFromBasis,
    cameraToPhysical,
    physicalToCamera,
    normalizeSpec,
    buildFigureSpec,
  };

  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.TifMrcViewPro = root.TifMrcViewPro || {};
  root.TifMrcViewPro.figureSpec = api;
})(typeof window !== "undefined" ? window : globalThis);
