"use strict";
// Standalone WebGL2 publication figure renderer shared by headless `tmv figure` (`figure-host.html`)
// and desktop GUI parity checks — zero dependency on `S`, Tauri `invoke`, or panel DOM!
((root) => {
  const FOVY = 0.7;

  function mulMat4(a, b) {
    const o = new Float32Array(16);
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 4; j++) {
        let s = 0;
        for (let k = 0; k < 4; k++) s += a[k * 4 + j] * b[i * 4 + k];
        o[i * 4 + j] = s;
      }
    }
    return o;
  }

  function orthoBox(halfW, halfH, near, far) {
    const nf = 1 / (near - far);
    return new Float32Array([
      1 / Math.max(1e-5, halfW), 0, 0, 0,
      0, 1 / Math.max(1e-5, halfH), 0, 0,
      0, 0, 2 * nf, 0,
      0, 0, (far + near) * nf, 1,
    ]);
  }

  function lookBasis(eye, right, up, back) {
    const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    return new Float32Array([
      right[0], up[0], back[0], 0,
      right[1], up[1], back[1], 0,
      right[2], up[2], back[2], 0,
      -dot(right, eye), -dot(up, eye), -dot(back, eye), 1,
    ]);
  }

  function worldExtent(dims, apixA, zScale = 1.0) {
    const sx = dims[0] * apixA[0];
    const sy = dims[1] * apixA[1];
    const sz = dims[2] * apixA[2] * zScale;
    const m = Math.max(sx, sy, sz, 1e-6);
    return [sx / m, sy / m, sz / m];
  }

  function pixelsToCanvas(px, w, h) {
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    c.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(px.buffer, px.byteOffset, px.length), w, h), 0, 0);
    return c;
  }

  function downsampleCanvas(src, w, h) {
    if (src.width === w && src.height === h) return src;
    const d = document.createElement("canvas");
    d.width = w;
    d.height = h;
    const g = d.getContext("2d");
    g.imageSmoothingQuality = "high";
    g.drawImage(src, 0, 0, w, h);
    return d;
  }

  /// Creates an offscreen WebGL2 figure renderer with full 64-dir AO, hybrid contours, and Fresnel glass.
  function createHeadlessRenderer() {
    const S = root.TifMrcViewPro.surfaces;
    const FS = root.TifMrcViewPro.figureSpec;
    const FC = root.TifMrcViewPro.figureCompose;

    const canvas = document.createElement("canvas");
    canvas.width = 64;
    canvas.height = 64;
    const gl = canvas.getContext("webgl2", {
      alpha: true,
      antialias: false,
      depth: true,
      preserveDrawingBuffer: true,
      powerPreference: "high-performance",
    });
    if (!gl) throw new Error("WebGL2 context unavailable in headless browser");

    const dbg = gl.getExtension("WEBGL_debug_renderer_info");
    const glRenderer = dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
    const glVendor = dbg ? gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL) : gl.getParameter(gl.VENDOR);
    const maxTex = Math.min(gl.getParameter(gl.MAX_TEXTURE_SIZE) || 4096, gl.getParameter(gl.MAX_RENDERBUFFER_SIZE) || 4096, 8192);

    const scene = new S.SurfaceScene(gl);
    const target = new S.FigureTarget(gl);

    // Optional single XY slice texture for slice-coupled renders
    let sliceTex = null;
    function uploadSliceTexture(sliceObj) {
      if (sliceTex) { gl.deleteTexture(sliceTex); sliceTex = null; }
      if (!sliceObj || !sliceObj.u8 || !(sliceObj.w > 0) || !(sliceObj.h > 0)) return;
      sliceTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_3D, sliceTex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);
      gl.texImage3D(gl.TEXTURE_3D, 0, gl.R8, sliceObj.w, sliceObj.h, 1, 0, gl.RED, gl.UNSIGNED_BYTE, sliceObj.u8);
      gl.bindTexture(gl.TEXTURE_3D, null);
    }

    function computeSafeSS(w, h, requestedSS = 2) {
      const maxPixels = 28_000_000; // cap FBO memory safely (~112 MB RGBA8 + D24)
      let ss = requestedSS >= 2 ? 2 : 1;
      if (ss > 1 && (Math.max(w, h) * ss > maxTex || w * h * ss * ss > maxPixels)) ss = 1;
      return ss;
    }

    /// Renders a single panel with explicit orthonormal camera basis `(right, up, back)` and frustum `(halfW, halfH)`.
    /// Mirrors `volume.js::drawFigure` + `snapshotCamera` 1:1 so Desktop GUI and headless CLI produce pixel-identical WebGL2 output!
    function renderPanel({ w, h, dims, extent, fig, right, up, back, halfW, halfH, targetWorld, clipMin, clipMax, slice, isoDustFilter, isoMesh, molMesh, ssReq }) {
      const ss = computeSafeSS(w, h, ssReq);
      const rw = Math.max(2, Math.round(w * ss));
      const rh = Math.max(2, Math.round(h * ss));
      const rad = Math.hypot(...extent);
      const dist = rad * 2.2;
      const near = Math.max(0.05, dist - rad * 1.45);
      const far = dist + rad * 1.45;
      const tgt = targetWorld || [0, 0, 0];
      const eyePos = [tgt[0] + back[0] * dist, tgt[1] + back[1] * dist, tgt[2] + back[2] * dist];
      const proj = orthoBox(halfW, halfH, near, far);
      const vp = mulMat4(proj, lookBasis(eyePos, right, up, back));

      // Exact half-voxel XY slice matching right-handed world R = (1, -1, -1)
      let sliceOpt = null;
      if (slice && slice.enabled && sliceTex && fig.slice !== false) {
        const dz = Math.max(2, dims[2] || 2);
        const uSlice = ((dz - 1) * slice.position + 0.5) / dz;
        sliceOpt = {
          tex: sliceTex,
          unit: 6,
          remap: [0, 1],
          window: [0, 1],
          z: extent[2] * (1 - 2 * uSlice),
        };
      }

      // Single effective glassOpacity (no Math.max override!)
      const glassOpacity = Number.isFinite(fig.glassOpacity) ? fig.glassOpacity : 0.0;
      const drawOpts = {
        vp,
        eye: back.slice(), // ortho=true uses unit view vector `back` in SurfaceScene
        extent,
        slice: sliceOpt,
        colorOf: () => null,
        selected: -1,
        ortho: true,
        ao: fig.ao ?? 0.72,
        keyLight: fig.keyLight ?? 0.35,
        fillLight: fig.fillLight ?? 0.15,
        ambient: fig.ambient ?? 0.92,
        quick: false,
        gloss: fig.gloss ?? 0.25,
        exporting: true,
        labels: null,
        mrt: true,
        showIso: !!isoMesh,
        showSeg: false,
        showMolecules: !!molMesh,
        isoColor: [0.66, 0.78, 0.88],
        isoDustFilter: isoDustFilter || { metric: "size", limit: 0, hidden: [] },
        glassOpacity,
        clipMin: clipMin || [0, 0, 0],
        clipMax: clipMax || [1, 1, 1],
      };

      const fbo = gl.createFramebuffer();
      const rb = gl.createRenderbuffer();
      gl.bindRenderbuffer(gl.RENDERBUFFER, rb);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.RGBA8, rw, rh);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, rb);

      target.begin(rw, rh);
      gl.viewport(0, 0, rw, rh);
      scene.draw(drawOpts);
      if (glassOpacity > 0.001 && scene.isoData) {
        target.renderGlass(scene, drawOpts, [0, 0, rw, rh]);
      }

      const midZ = (near + far) * 0.5;
      const cueRange = [midZ - rad * 0.95, midZ + rad * 0.95];
      const outlineScale = Math.max(1, Math.min(rw, rh) / 720);
      target.compose(fbo, rw, rh, {
        ...fig,
        glassOpacity,
        width: (fig.width || 1.15) * outlineScale,
        cue: fig.cue || 0,
        cueRange,
        ortho: true,
        clipNF: [near, far],
        pixelWorld: (2 * halfH) / Math.max(1, rh),
      });

      const px = new Uint8Array(rw * rh * 4);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.readPixels(0, 0, rw, rh, gl.RGBA, gl.UNSIGNED_BYTE, px);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.deleteFramebuffer(fbo);
      gl.deleteRenderbuffer(rb);
      target.free();

      // Flip Y from WebGL bottom-up to Canvas top-down
      const flipped = new Uint8Array(rw * rh * 4);
      const row = rw * 4;
      for (let y = 0; y < rh; y++) {
        flipped.set(px.subarray((rh - 1 - y) * row, (rh - y) * row), y * row);
      }
      return { canvas: downsampleCanvas(pixelsToCanvas(flipped, rw, rh), w, h), actualSS: ss };
    }

    /// Full scene render entrypoint driven by canonical `tmv.figure.v2` spec + binary TMVM buffers.
    function renderScene({ spec, isoBuf, molBuf, sliceData }) {
      const isoMesh = isoBuf ? S.parseTmvm(isoBuf) : null;
      const molMesh = molBuf ? S.parseMolecules(molBuf) : null;
      scene.setIsoMesh(isoMesh);
      scene.setMolecules(molMesh);
      if (spec.dock && Array.isArray(spec.dock.instances) && spec.dock.instances.length > 0) {
        scene.setMoleculeInstances(spec.dock.instances);
      }
      if (spec.color && spec.color.colormap) scene.setColormap(spec.color.colormap);
      uploadSliceTexture(sliceData);

      const presetKey = (spec.style && spec.style.preset) || "soft";
      const basePreset = S.LIGHTING_PRESETS[presetKey] || S.LIGHTING_PRESETS.soft;
      const fig = { ...basePreset.fig, ...(spec.style && spec.style.fig ? spec.style.fig : {}) };
      if (spec.annotations && spec.annotations.transparentBg) {
        fig.bg = [fig.bg[0], fig.bg[1], fig.bg[2], 0];
      }

      const dims = (spec.source && spec.source.dims) || (isoMesh && isoMesh.meta && isoMesh.meta.dims) || [128, 128, 128];
      const apix = (spec.source && spec.source.apixA) || (isoMesh && isoMesh.meta && isoMesh.meta.apixA) || [10, 10, 10];
      const kind = (spec.output && spec.output.kind) || "single";
      const longSide = (spec.output && spec.output.longSidePx) || 2400;
      const ssReq = (spec.output && spec.output.supersample) || 2;
      const clipMin = [0, 0, (spec.clip && Number.isFinite(spec.clip.zMin)) ? spec.clip.zMin : 0];
      const clipMax = [1, 1, (spec.clip && Number.isFinite(spec.clip.zMax)) ? spec.clip.zMax : 1];
      const dustFilter = (spec.surface && spec.surface.dust) || { metric: "size", limit: 0, hidden: [] };

      const legendSpec = FC.buildLegendSpec({
        isoMesh,
        dustFilter,
        molecules: molMesh,
        dockSpec: spec.dock,
        colorMode: (spec.color && spec.color.mode) || (isoMesh && isoMesh.meta && isoMesh.meta.colorMode),
        colormap: (spec.color && spec.color.colormap) || "viridis",
        scalarLabel: spec.color && spec.color.scalarLabel,
        scalarUnit: spec.color && spec.color.scalarUnit,
      });

      const roi = (spec.surface && Array.isArray(spec.surface.roi) && spec.surface.roi.length === 6)
        ? spec.surface.roi
        : (isoMesh && isoMesh.meta && Array.isArray(isoMesh.meta.roi) && isoMesh.meta.roi.length === 6 ? isoMesh.meta.roi : null);

      function activeBox(ext) {
        if (!roi) return { center: [0, 0, 0], half: [ext[0], ext[1], ext[2]] };
        const center = [
          (((roi[0] + roi[3]) / Math.max(1, dims[0])) - 1) * ext[0],
          (((roi[1] + roi[4]) / Math.max(1, dims[1])) - 1) * ext[1],
          (((roi[2] + roi[5]) / Math.max(1, dims[2])) - 1) * ext[2],
        ];
        const half = [
          Math.max(1e-4, ((roi[3] - roi[0]) / Math.max(1, dims[0])) * ext[0]),
          Math.max(1e-4, ((roi[4] - roi[1]) / Math.max(1, dims[1])) * ext[1]),
          Math.max(1e-4, ((roi[5] - roi[2]) / Math.max(1, dims[2])) * ext[2]),
        ];
        return { center, half };
      }

      if (kind === "panorama") {
        // Calibrated panoramas enforce physical zScale === 1.0!
        const ext = worldExtent(dims, apix, 1.0);
        const box = activeBox(ext);
        const layout = S.computePanoramaLayout(box.half, longSide, 22, 36);
        const panels = {};
        let minSS = ssReq;
        for (const key of ["xz", "xy", "yz"]) {
          const p = layout.panels[key];
          const r = renderPanel({
            w: p.w,
            h: p.h,
            dims,
            extent: ext,
            apix,
            fig: { ...fig, slice: false },
            right: p.right,
            up: p.up,
            back: p.back,
            halfW: p.halfW,
            halfH: p.halfH,
            targetWorld: box.center,
            clipMin,
            clipMax,
            slice: null,
            isoDustFilter: dustFilter,
            isoMesh,
            molMesh,
            ssReq,
          });
          panels[key] = r.canvas;
          minSS = Math.min(minSS, r.actualSS);
        }
        const unitPerPx = (dims[0] * apix[0] / (2 * ext[0])) / layout.pxPerWorld;
        const composed = FC.composePanorama(panels, layout, {
          bg: fig.bg,
          transparent: !!(spec.annotations && spec.annotations.transparentBg),
          scaleBar: spec.annotations ? spec.annotations.scaleBar !== false : true,
          triad: spec.annotations ? spec.annotations.triad !== false : true,
          legend: spec.annotations ? spec.annotations.legend !== false : true,
          legendSpec,
          unitPerPx,
          unit: "Å",
        });
        return {
          canvas: composed.canvas,
          widthPx: composed.canvas.width,
          heightPx: composed.canvas.height,
          actualSS: minSS,
          glRenderer,
          glVendor,
          legendSpec,
          scaleBar: composed.scaleBar,
        };
      }

      // Single-panel publication render
      const zScale = (spec.camera && Number.isFinite(spec.camera.zScale)) ? spec.camera.zScale : 1.0;
      const ext = worldExtent(dims, apix, zScale);
      const box = activeBox(ext);
      const cam = FS.physicalToCamera(spec.camera || {}, dims, apix, ext);
      const explicitTarget = spec.camera && Array.isArray(spec.camera.targetA)
        && (Math.abs(spec.camera.targetA[0]) > 1e-6 || Math.abs(spec.camera.targetA[1]) > 1e-6 || Math.abs(spec.camera.targetA[2]) > 1e-6);
      const targetWorld = explicitTarget ? cam.target : box.center;
      const basis = (spec.camera && Array.isArray(spec.camera.right) && Array.isArray(spec.camera.up) && Array.isArray(spec.camera.back))
        ? { right: spec.camera.right, up: spec.camera.up, back: spec.camera.back }
        : FS.basisFromOrbit(cam.yaw, cam.pitch);

      // Compute projected bounding box of the active ROI/volume to choose clean framing when orthoHeightA wasn't explicitly locked
      const corners = [];
      for (const sx of [-box.half[0], box.half[0]]) {
        for (const sy of [-box.half[1], box.half[1]]) {
          for (const sz of [-box.half[2], box.half[2]]) corners.push([sx, sy, sz]);
        }
      }
      const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
      let projW = 0, projH = 0;
      for (const c of corners) {
        projW = Math.max(projW, Math.abs(dot(c, basis.right)));
        projH = Math.max(projH, Math.abs(dot(c, basis.up)));
      }
      const aspect = Math.max(0.5, Math.min(2.2, projW / Math.max(1e-4, projH)));
      const w = aspect >= 1 ? longSide : Math.round((longSide * aspect) / 2) * 2;
      const h = aspect >= 1 ? Math.round((longSide / aspect) / 2) * 2 : longSide;

      const aPerWorld = (dims[0] * apix[0]) / (2 * ext[0]);
      const halfH = (spec.camera && Number.isFinite(spec.camera.orthoHeightA) && spec.camera.orthoHeightA > 0)
        ? (spec.camera.orthoHeightA * 0.5) / aPerWorld
        : Math.max(projH * 1.12, (projW * 1.12) / aspect);
      const halfW = halfH * (w / h);

      const r = renderPanel({
        w,
        h,
        dims,
        extent: ext,
        apix,
        fig,
        right: basis.right,
        up: basis.up,
        back: basis.back,
        halfW,
        halfH,
        targetWorld,
        clipMin,
        clipMax,
        slice: spec.slice ? { ...spec.slice, invert: spec.surface ? spec.surface.threshold?.invert !== false : true } : null,
        isoDustFilter: dustFilter,
        isoMesh,
        molMesh,
        ssReq,
      });

      const unitPerPx = (2 * halfH * aPerWorld) / h;
      const composed = FC.composeStill(r.canvas, {
        bg: fig.bg,
        transparent: !!(spec.annotations && spec.annotations.transparentBg),
        crop: spec.output ? spec.output.crop !== false : true,
        scaleBar: spec.annotations ? spec.annotations.scaleBar !== false : true,
        legend: spec.annotations ? spec.annotations.legend !== false : true,
        legendSpec,
        unitPerPx,
        unit: "Å",
      });
      return {
        canvas: composed.canvas,
        widthPx: composed.canvas.width,
        heightPx: composed.canvas.height,
        actualSS: r.actualSS,
        glRenderer,
        glVendor,
        legendSpec,
        scaleBar: composed.scaleBar,
      };
    }

    return { renderScene, glRenderer, glVendor, maxTex };
  }

  const api = { createHeadlessRenderer, worldExtent };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.TifMrcViewPro = root.TifMrcViewPro || {};
  root.TifMrcViewPro.figureScene = api;
})(typeof window !== "undefined" ? window : globalThis);
