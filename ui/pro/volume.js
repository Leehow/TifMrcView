"use strict";
// Pro 3D view: the current Z stack as a WebGL2 volume (ray marching), or
// the segmentation as smooth surfaces over a slice of it (surfaces.js).
// Shares app.js globals: S (viewer state), invoke, $.
(() => {
  const MAX_CHANNELS = 4;
  const FOVY = 0.7; // vertical field of view of the 3D camera
  // Same order as labels.js, so a label has one colour in 2D and 3D.
  const LABEL_COLORS = window.TifMrcViewPro.LABEL_COLORS;
  const VOXEL_BUDGET = 96 << 20; // all channels together

  const VERT = `#version 300 es
in vec2 pos;
out vec2 ndc;
void main() { ndc = pos; gl_Position = vec4(pos, 0.0, 1.0); }`;

  const FRAG = `#version 300 es
precision highp float;
precision highp sampler3D;
precision highp usampler3D;
in vec2 ndc;
out vec4 outColor;
uniform mat4 invViewProj;
uniform vec3 extent;      // half size of the box
uniform sampler3D vol[${MAX_CHANNELS}];
uniform vec3 color[${MAX_CHANNELS}];
uniform int nch;
uniform int mode;         // 0 MIP, 1 translucent, 2 surface (3, segmentation surfaces, is drawn by surfaces.js)
// Per channel: the levels set on channel 0's histogram, moved to the same
// number of standard deviations above each channel's own mean.
uniform float threshold[${MAX_CHANNELS}]; // surface level, or where MIP / translucent start
uniform float upper[${MAX_CHANNELS}];     // where MIP / translucent reach full brightness
uniform float opacity;
uniform float brightness;
uniform int steps;
uniform vec3 texel;       // 1 / voxel counts
uniform usampler3D labels; // segmentation labels, 0 = none
uniform int hasLabels;
uniform float labelOpacity;
uniform sampler2D lut;     // colour per label byte, alpha 0 = hidden

uint labelAt(vec3 t) {
  uint l = texture(labels, t).r;
  return l == 0u || texelFetch(lut, ivec2(int(l), 0), 0).a < 0.5 ? 0u : l;
}

// Shaded colour of the label at t, lit by the outline of its region (right-handed R = (1, -1, -1)).
vec3 labelColor(uint l, vec3 t, vec3 rd) {
  vec3 d = vec3(
    float(labelAt(t + vec3(texel.x, 0, 0)) == l) - float(labelAt(t - vec3(texel.x, 0, 0)) == l),
    float(labelAt(t - vec3(0, texel.y, 0)) == l) - float(labelAt(t + vec3(0, texel.y, 0)) == l),
    float(labelAt(t - vec3(0, 0, texel.z)) == l) - float(labelAt(t + vec3(0, 0, texel.z)) == l));
  vec3 g = d / max(extent * texel, vec3(1e-5));
  vec3 n = length(g) > 1e-5 ? -normalize(g) : -rd;
  return texelFetch(lut, ivec2(int(l), 0), 0).rgb * (0.35 + 0.65 * abs(dot(n, -rd)));
}

uniform int invert;       // dark structures (cryo-EM density) shown bright
uniform vec2 remap[${MAX_CHANNELS}]; // stretch of each channel after smoothing: (start, scale)

float sampleRaw(int c, vec3 t) {
  // Indexing a sampler array needs a constant index in GLSL ES.
  if (c == 0) return texture(vol[0], t).r;
  if (c == 1) return texture(vol[1], t).r;
  if (c == 2) return texture(vol[2], t).r;
  return texture(vol[3], t).r;
}

float sampleCh(int c, vec3 t) {
  float v = clamp((sampleRaw(c, t) - remap[c].x) * remap[c].y, 0.0, 1.0);
  return invert == 1 ? 1.0 - v : v;
}

vec3 toTex(vec3 p) {
  vec3 t = p / extent * 0.5 + 0.5;
  return vec3(t.x, 1.0 - t.y, 1.0 - t.z);
}

void main() {
  vec4 a = invViewProj * vec4(ndc, -1.0, 1.0);
  vec4 b = invViewProj * vec4(ndc, 1.0, 1.0);
  vec3 ro = a.xyz / a.w;
  vec3 rd = normalize(b.xyz / b.w - ro);
  vec3 inv = 1.0 / rd;
  vec3 t0 = (-extent - ro) * inv, t1 = (extent - ro) * inv;
  vec3 tmin = min(t0, t1), tmax = max(t0, t1);
  float tn = max(max(tmin.x, tmin.y), max(tmin.z, 0.0));
  float tf = min(min(tmax.x, tmax.y), tmax.z);
  if (tf <= tn) { outColor = vec4(0.0); return; }
  float dt = (tf - tn) / float(steps);
  vec3 acc = vec3(0.0);
  float alpha = 0.0;
  vec3 surf = vec3(0.0);
  bool surfHit = false;
  vec3 lab = vec3(0.0);
  bool labHit = false;
  float mx[${MAX_CHANNELS}];
  for (int c = 0; c < ${MAX_CHANNELS}; c++) mx[c] = 0.0;
  for (int i = 0; i < 2048; i++) {
    if (i >= steps) break;
    vec3 tc = toTex(ro + rd * (tn + (float(i) + 0.5) * dt));
    if (hasLabels == 1 && !labHit) {
      uint l = labelAt(tc);
      if (l > 0u) {
        vec3 lc = labelColor(l, tc, rd);
        if (mode == 1) {
          // Labels take part in the translucent blend like dense voxels.
          float a1 = 1.0 - pow(1.0 - labelOpacity, dt * 200.0);
          acc += (1.0 - alpha) * a1 * lc;
          alpha += (1.0 - alpha) * a1;
          if (alpha > 0.98) break;
          continue;
        }
        lab = lc;
        labHit = true;
        if (mode == 2 && !surfHit) break;
      }
    }
    if (mode == 0) {
      for (int c = 0; c < ${MAX_CHANNELS}; c++) if (c < nch) mx[c] = max(mx[c], sampleCh(c, tc));
    } else if (mode == 1) {
      vec3 col = vec3(0.0);
      float a1 = 0.0;
      for (int c = 0; c < ${MAX_CHANNELS}; c++) {
        if (c >= nch) break;
        float v = clamp((sampleCh(c, tc) - threshold[c]) / max(upper[c] - threshold[c], 1e-3), 0.0, 1.0);
        col += color[c] * v;
        a1 = max(a1, smoothstep(0.0, 1.0, v));
      }
      a1 = 1.0 - pow(1.0 - clamp(a1 * opacity, 0.0, 1.0), dt * 200.0);
      acc += (1.0 - alpha) * a1 * col * brightness;
      alpha += (1.0 - alpha) * a1;
      if (alpha > 0.98) break;
    } else {
      for (int c = 0; c < ${MAX_CHANNELS}; c++) {
        if (c >= nch) break;
        if (sampleCh(c, tc) > threshold[c]) {
          vec3 d = vec3(
            sampleCh(c, tc + vec3(texel.x, 0, 0)) - sampleCh(c, tc - vec3(texel.x, 0, 0)),
            sampleCh(c, tc - vec3(0, texel.y, 0)) - sampleCh(c, tc + vec3(0, texel.y, 0)),
            sampleCh(c, tc - vec3(0, 0, texel.z)) - sampleCh(c, tc + vec3(0, 0, texel.z)));
          vec3 g = d / max(extent * texel, vec3(1e-5));
          vec3 n = length(g) > 1e-5 ? -normalize(g) : -rd;
          float diff = abs(dot(n, -rd));
          surf = color[c] * (0.25 + 0.75 * diff) * brightness;
          surfHit = true;
          break;
        }
      }
      // A surface in front hides the labels behind it.
      if (surfHit) break;
    }
  }
  vec3 base;
  if (mode == 0) {
    base = vec3(0.0);
    for (int c = 0; c < ${MAX_CHANNELS}; c++) {
      if (c < nch) base += color[c] * clamp((mx[c] - threshold[c]) / max(upper[c] - threshold[c], 1e-3), 0.0, 1.0);
    }
    base *= brightness;
  } else if (mode == 1) {
    base = acc;
  } else {
    base = surf;
  }
  // In MIP mode the nearest label is laid over the picture.
  // (In surface mode a label reached first is a surface itself.)
  float k = mode == 2 ? 1.0 : labelOpacity;
  outColor = vec4(labHit && mode != 1 ? mix(base, lab, k) : base, 1.0);
}`;

  // --- GPU helpers: Gaussian smoothing and histograms of the volume textures ---
  // Both draw without vertex buffers; positions come from gl_VertexID.
  const BLUR_VERT = `#version 300 es
void main() { gl_Position = vec4(float((gl_VertexID & 1) * 4 - 1), float((gl_VertexID >> 1) * 4 - 1), 0.0, 1.0); }`;

  // One pass of a separable blur along `axis`, writing one Z layer.
  const BLUR_FRAG = `#version 300 es
precision highp float;
precision highp sampler3D;
uniform sampler3D src;
uniform ivec3 size;
uniform ivec3 axis;
uniform int layer;
uniform int radius;
uniform float weights[32];
out vec4 outColor;
void main() {
  ivec3 p = ivec3(ivec2(gl_FragCoord.xy), layer);
  float acc = 0.0;
  for (int i = -radius; i <= radius; i++) {
    acc += weights[i + radius] * texelFetch(src, clamp(p + axis * i, ivec3(0), size - 1), 0).r;
  }
  outColor = vec4(acc, 0.0, 0.0, 1.0);
}`;

  // Every voxel (or every stride-th) adds 1 to its bin in an n x 1 float target.
  const HIST_VERT = `#version 300 es
precision highp float;
precision highp sampler3D;
uniform sampler3D src;
uniform ivec3 size;
uniform int stride;
uniform float lo;
uniform float hi;
uniform int bins;
void main() {
  int id = gl_VertexID * stride;
  ivec3 p = ivec3(id % size.x, (id / size.x) % size.y, id / (size.x * size.y));
  float v = texelFetch(src, p, 0).r;
  float b = clamp(floor((v - lo) / (hi - lo) * float(bins)), 0.0, float(bins - 1));
  gl_Position = vec4((b + 0.5) / float(bins) * 2.0 - 1.0, 0.0, 0.0, 1.0);
  gl_PointSize = 1.0;
}`;
  const HIST_FRAG = `#version 300 es
precision highp float;
out vec4 outColor;
void main() { outColor = vec4(1.0); }`;

  // --- 4x4 matrices, column-major like WebGL ---
  const mul = (a, b) => {
    const o = new Float32Array(16);
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += a[k * 4 + j] * b[i * 4 + k];
      o[i * 4 + j] = s;
    }
    return o;
  };
  const orthographic = (halfH, aspect, near, far) => {
    const nf = 1 / (near - far);
    return new Float32Array([1 / (halfH * aspect), 0, 0, 0, 0, 1 / halfH, 0, 0, 0, 0, 2 * nf, 0, 0, 0, (far + near) * nf, 1]);
  };
  const perspective = (fovy, aspect, near, far) => {
    const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
    return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0]);
  };
  const lookAt = (eye) => {
    const len = (v) => Math.hypot(...v);
    const norm = (v) => v.map((x) => x / len(v));
    const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const z = norm(eye);
    const x = norm(cross([0, 1, 0], z));
    const y = cross(z, x);
    return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1]);
  };
  const invert = (m) => {
    const inv = new Float32Array(16);
    inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15] + m[9] * m[7] * m[14] + m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
    inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15] - m[8] * m[7] * m[14] - m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
    inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15] + m[8] * m[7] * m[13] + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
    inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14] - m[8] * m[6] * m[13] - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];
    inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15] - m[9] * m[3] * m[14] - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
    inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15] + m[8] * m[3] * m[14] + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
    inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15] - m[8] * m[3] * m[13] - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
    inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14] + m[8] * m[2] * m[13] + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];
    inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15] + m[5] * m[3] * m[14] + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
    inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15] - m[4] * m[3] * m[14] - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
    inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15] + m[4] * m[3] * m[13] + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
    inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14] - m[4] * m[2] * m[13] - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];
    inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11] - m[5] * m[3] * m[10] - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
    inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11] + m[4] * m[3] * m[10] + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
    inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11] - m[4] * m[3] * m[9] - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
    inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10] + m[4] * m[2] * m[9] + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];
    const det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
    return inv.map((v) => v / det);
  };

  /// Parses the reply of the `volume_data` command (see volume.rs).
  function parseVolume(buf) {
    const dv = new DataView(buf);
    const [w, h, d, n] = [0, 4, 8, 12].map((o) => dv.getUint32(o, true));
    const voxel = [16, 20, 24].map((o) => dv.getFloat32(o, true));
    const chans = [];
    let off = 28;
    for (let c = 0; c < n; c++) {
      const min = dv.getFloat32(off, true), max = dv.getFloat32(off + 4, true);
      off += 8;
      chans.push({ min, max, data: new Uint8Array(buf, off, w * h * d) });
      off += w * h * d;
    }
    return { w, h, d, voxel, chans };
  }

  class VolumeView {
    constructor(canvas) {
      this.canvas = canvas;
      const gl = canvas.getContext("webgl2", { antialias: true, preserveDrawingBuffer: true });
      if (!gl) throw new Error("这台电脑的显卡不支持 WebGL2，无法显示 3D");
      this.gl = gl;
      const sh = (type, src) => {
        const s = gl.createShader(type);
        gl.shaderSource(s, src);
        gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
        return s;
      };
      const link = (vs, fs) => {
        const p = gl.createProgram();
        gl.attachShader(p, sh(gl.VERTEX_SHADER, vs));
        gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs));
        gl.linkProgram(p);
        if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
        return p;
      };
      const prog = link(VERT, FRAG);
      this.prog = prog;
      // Smoothing and histograms run on the GPU when it can render to and blend
      // float textures; otherwise volume.rs smooths and the histogram is counted here.
      this.gpu = !!(gl.getExtension("EXT_color_buffer_float") && gl.getExtension("EXT_float_blend"));
      if (this.gpu) {
        this.blurProg = link(BLUR_VERT, BLUR_FRAG);
        this.histProg = link(HIST_VERT, HIST_FRAG);
        this.emptyVao = gl.createVertexArray();
        this.fbo = gl.createFramebuffer();
      }
      gl.useProgram(prog);
      this.vao = gl.createVertexArray();
      gl.bindVertexArray(this.vao);
      const vbo = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
      const loc = gl.getAttribLocation(prog, "pos");
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
      this.u = {};
      for (const name of ["invViewProj", "extent", "nch", "mode", "threshold", "upper", "opacity", "brightness", "steps", "texel", "hasLabels", "labelOpacity", "invert", "remap"]) {
        this.u[name] = gl.getUniformLocation(prog, name);
      }
      gl.uniform1iv(gl.getUniformLocation(prog, "vol"), [0, 1, 2, 3]);
      gl.uniform1i(gl.getUniformLocation(prog, "labels"), MAX_CHANNELS);
      gl.uniform1i(gl.getUniformLocation(prog, "lut"), MAX_CHANNELS + 3);
      this.lut = gl.createTexture();
      const table = new Uint8Array(256 * 4);
      for (let b = 1; b < 256; b++) table.set([...LABEL_COLORS[(b - 1) % LABEL_COLORS.length], 255], b * 4);
      this.setColorTable(table);
      this.uColor = gl.getUniformLocation(prog, "color");
      this.textures = []; // what the ray marcher samples: the raw R8 volumes or their smoothed copies
      this.raw = [];
      this.smoothed = [];
      this.remap = new Float32Array(MAX_CHANNELS * 2).fill(1);
      this.labelTex = null;
      this.setLabels(null);
      // levels[3] is unused (mode 3 = publication surfaces / raw-density isosurface / molecules).
      this.settings = {
        mode: 0, levels: [[0, 1], [0.25, 1], [0.25, 1], [0, 1]],
        opacity: 0.2, brightness: 1.2, zScale: 1, showLabels: true, labelOpacity: 0.7,
        invert: false, smooth: 0, showSlice: true, slice: 0.5, ortho: false, fig: null,
        showIso: true, showSeg: true, showMolecules: true,
        isoColor: [0.66, 0.78, 0.88], glassOpacity: 0, clipMin: [0, 0, 0], clipMax: [1, 1, 1],
      };
      // fig (figure.js): null, or {bg: [r, g, b, a], ao, gloss, outline, width, line, slice} for
      // the segmentation surfaces drawn as a figure; ortho: parallel projection (true scale bars).
      this.scene = null; // surfaces.js SurfaceScene, made when surfaces arrive
      this.selected = -1; // picked object of the surfaces
      this.objectColor = () => null; // object index -> [r, g, b] in 0..1, or null when hidden
      this.resetView();
    }

    resetView() {
      this.yaw = 0.6;
      this.pitch = 0.35;
      this.dist = 2.6;
      this.target = [0, 0, 0]; // point the camera orbits, moved by panning
      this.draw();
    }

    setVolume(vol, colors) {
      const gl = this.gl;
      this.dropSmoothed();
      this.raw.forEach((t) => gl.deleteTexture(t));
      this.raw = [];
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      vol.chans.slice(0, MAX_CHANNELS).forEach((c, i) => {
        const tex = gl.createTexture();
        gl.activeTexture(gl.TEXTURE0 + i);
        gl.bindTexture(gl.TEXTURE_3D, tex);
        gl.texImage3D(gl.TEXTURE_3D, 0, gl.R8, vol.w, vol.h, vol.d, 0, gl.RED, gl.UNSIGNED_BYTE, c.data);
        gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, p, gl.CLAMP_TO_EDGE);
        this.raw.push(tex);
      });
      this.textures = this.raw.slice();
      this.remap.fill(1);
      for (let i = 0; i < MAX_CHANNELS; i++) this.remap[i * 2] = 0;
      this.vol = vol;
      this.colors = colors.slice(0, MAX_CHANNELS);
      this.draw();
    }

    dropSmoothed() {
      this.smoothed.forEach((t) => this.gl.deleteTexture(t));
      this.smoothed = [];
    }

    float3D(filter) {
      const gl = this.gl, v = this.vol;
      const tex = gl.createTexture();
      gl.activeTexture(gl.TEXTURE0 + MAX_CHANNELS + 1);
      gl.bindTexture(gl.TEXTURE_3D, tex);
      gl.texStorage3D(gl.TEXTURE_3D, 1, gl.R16F, v.w, v.h, v.d);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, filter);
      for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, p, gl.CLAMP_TO_EDGE);
      gl.bindTexture(gl.TEXTURE_3D, null);
      return tex;
    }

    /// Gaussian smoothing on the GPU (sigma in voxels, 0 = off): three separable
    /// passes into half-float textures, then each channel is stretched so its
    /// 0.1–99.9 % range fills 0..1, like volume.rs does on the CPU.
    /// Returns per channel [a, b], the kept range in 0..1 of the raw values.
    smooth(sigma) {
      const gl = this.gl, v = this.vol;
      this.dropSmoothed();
      const ranges = [];
      if (!(sigma > 0) || !this.gpu) {
        this.textures = this.raw.slice();
        this.raw.forEach((_, c) => { this.remap[c * 2] = 0; this.remap[c * 2 + 1] = 1; ranges.push([0, 1]); });
        this.draw();
        return ranges;
      }
      const radius = Math.min(15, Math.ceil(sigma * 3));
      const w = new Float32Array(32);
      let sum = 0;
      for (let i = -radius; i <= radius; i++) sum += (w[i + radius] = Math.exp(-(i * i) / (2 * sigma * sigma)));
      w.forEach((x, i) => (w[i] = x / sum));
      const p = this.blurProg;
      gl.useProgram(p);
      gl.bindVertexArray(this.emptyVao);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
      gl.viewport(0, 0, v.w, v.h);
      gl.disable(gl.BLEND);
      gl.uniform1i(gl.getUniformLocation(p, "src"), MAX_CHANNELS + 2);
      gl.uniform3i(gl.getUniformLocation(p, "size"), v.w, v.h, v.d);
      gl.uniform1i(gl.getUniformLocation(p, "radius"), radius);
      gl.uniform1fv(gl.getUniformLocation(p, "weights"), w);
      const uAxis = gl.getUniformLocation(p, "axis"), uLayer = gl.getUniformLocation(p, "layer");
      const pass = (src, dst, axis) => {
        gl.activeTexture(gl.TEXTURE0 + MAX_CHANNELS + 2);
        gl.bindTexture(gl.TEXTURE_3D, src);
        gl.uniform3i(uAxis, ...axis);
        for (let z = 0; z < v.d; z++) {
          gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, dst, 0, z);
          gl.uniform1i(uLayer, z);
          gl.drawArrays(gl.TRIANGLES, 0, 3);
        }
      };
      this.raw.forEach((raw, c) => {
        const a = this.float3D(gl.LINEAR), b = this.float3D(gl.NEAREST);
        pass(raw, a, [1, 0, 0]);
        pass(a, b, [0, 1, 0]);
        if (v.d > 1) pass(b, a, [0, 0, 1]);
        else pass(b, a, [0, 0, 0]);
        gl.deleteTexture(b);
        this.smoothed.push(a);
        // Percentiles from a fine histogram of the blurred values.
        const counts = this.histogram(a, 0, 1, 4096);
        const total = counts.reduce((x, y) => x + y, 0);
        const pick = (frac) => {
          let seen = 0;
          for (let i = 0; i < counts.length; i++) {
            seen += counts[i];
            if (seen > total * frac) return i / 4096;
          }
          return 1;
        };
        const lo = pick(0.001);
        const hi = Math.max(pick(0.999) + 1 / 4096, lo + 1 / 255);
        this.remap[c * 2] = lo;
        this.remap[c * 2 + 1] = 1 / (hi - lo);
        ranges.push([lo, hi]);
      });
      this.textures = this.smoothed.slice();
      this.draw();
      return ranges;
    }

    /// Counts of channel c's shown values (after the stretch) in `bins` bins over 0..1.
    shownHistogram(c, bins) {
      const a = this.remap[c * 2], k = this.remap[c * 2 + 1];
      return this.histogram(this.textures[c], a, a + 1 / k, bins);
    }

    /// GPU histogram of a volume texture: `bins` counts of values in lo..hi.
    histogram(tex, lo, hi, bins) {
      const gl = this.gl, v = this.vol;
      const n = v.w * v.h * v.d;
      // Float sums stay exact up to 2^24, so very large volumes are sampled.
      const stride = Math.max(1, Math.ceil(n / (1 << 24)));
      const target = gl.createTexture();
      gl.activeTexture(gl.TEXTURE0 + MAX_CHANNELS + 1);
      gl.bindTexture(gl.TEXTURE_2D, target);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, bins, 1);
      gl.bindTexture(gl.TEXTURE_2D, null);
      const p = this.histProg;
      gl.useProgram(p);
      gl.bindVertexArray(this.emptyVao);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, target, 0);
      gl.viewport(0, 0, bins, 1);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.activeTexture(gl.TEXTURE0 + MAX_CHANNELS + 2);
      gl.bindTexture(gl.TEXTURE_3D, tex);
      gl.uniform1i(gl.getUniformLocation(p, "src"), MAX_CHANNELS + 2);
      gl.uniform3i(gl.getUniformLocation(p, "size"), v.w, v.h, v.d);
      gl.uniform1i(gl.getUniformLocation(p, "stride"), stride);
      gl.uniform1f(gl.getUniformLocation(p, "lo"), lo);
      gl.uniform1f(gl.getUniformLocation(p, "hi"), hi);
      gl.uniform1i(gl.getUniformLocation(p, "bins"), bins);
      gl.drawArrays(gl.POINTS, 0, Math.ceil(n / stride));
      gl.disable(gl.BLEND);
      const px = new Float32Array(bins * 4);
      gl.readPixels(0, 0, bins, 1, gl.RGBA, gl.FLOAT, px);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0);
      gl.deleteTexture(target);
      const counts = new Float64Array(bins);
      for (let i = 0; i < bins; i++) counts[i] = px[i * 4] * stride;
      return counts;
    }

    /// 256 RGBA bytes: colour of each label byte, alpha 0 hides it.
    setColorTable(table) {
      const gl = this.gl;
      gl.activeTexture(gl.TEXTURE0 + MAX_CHANNELS + 3);
      gl.bindTexture(gl.TEXTURE_2D, this.lut);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, table);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      this.draw();
    }

    /// Label volume {w, h, d, data} matching the image volume, or null.
    setLabels(lab) {
      const gl = this.gl;
      if (this.labelTex) gl.deleteTexture(this.labelTex);
      const ok = lab && this.vol && lab.w === this.vol.w && lab.h === this.vol.h && lab.d === this.vol.d;
      this.labelTex = gl.createTexture();
      gl.activeTexture(gl.TEXTURE0 + MAX_CHANNELS);
      gl.bindTexture(gl.TEXTURE_3D, this.labelTex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      // Integer textures cannot be filtered; an empty 1x1x1 one stands in when there are no labels.
      if (ok) gl.texImage3D(gl.TEXTURE_3D, 0, gl.R8UI, lab.w, lab.h, lab.d, 0, gl.RED_INTEGER, gl.UNSIGNED_BYTE, lab.data);
      else gl.texImage3D(gl.TEXTURE_3D, 0, gl.R8UI, 1, 1, 1, 0, gl.RED_INTEGER, gl.UNSIGNED_BYTE, new Uint8Array(1));
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_3D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(gl.TEXTURE_3D, p, gl.CLAMP_TO_EDGE);
      this.hasLabels = !!ok;
      this.labDims = ok ? [lab.w, lab.h, lab.d] : null;
      this.draw();
    }

    extent() {
      const v = this.vol;
      const size = [v.w * v.voxel[0], v.h * v.voxel[1], v.d * v.voxel[2] * this.settings.zScale];
      const m = Math.max(...size);
      return size.map((s) => (0.5 * s) / m);
    }

    draw(fast = false) {
      if (this.frame) return;
      this.frame = requestAnimationFrame(() => {
        this.frame = 0;
        this.render(fast);
      });
    }

    render(fast) {
      const gl = this.gl, c = this.canvas;
      const dpr = window.devicePixelRatio || 1;
      const scale = fast ? 0.5 : 1;
      const w = Math.max(1, Math.round(c.clientWidth * dpr * scale));
      const h = Math.max(1, Math.round(c.clientHeight * dpr * scale));
      if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.bindVertexArray(this.vao);
      gl.disable(gl.BLEND);
      gl.viewport(0, 0, w, h);
      // Segmentation surfaces sit on white, like figures of segmented tomograms.
      const white = this.settings.mode === 3 ? 1 : 0;
      gl.clearColor(white, white, white, 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
      if (!this.vol) return;
      // Centre the volume in the part not covered by the tools panel (app.js freeRect).
      // (and, in figure mode, not by the figure panel on the right).
      const x0 = Math.min(w - 1, Math.round(freeRect().x0 * dpr * scale));
      const vw = Math.max(1, w - x0 - Math.round(this.rightInset() * dpr * scale));
      gl.viewport(x0, 0, vw, h);
      this.lastViewport = [x0, 0, vw, h];
      const s = this.settings;
      const cam = this.camera(vw / h, h);
      const { vp, eye } = cam;
      if (s.mode === 3) {
        this.last = { vp, eye, clipNF: cam.clipNF, pixelWorld: cam.pixelWorld, viewport: [x0, 0, vw, h], w, h };
        if (!this.scene) return;
        // Dragging stays smooth on any GPU: 16-dir AO during drag, 64-dir when still.
        this.quick = fast;
        if (s.fig || (s.glassOpacity > 0.001 && this.scene.isoData)) {
          this.drawFigure(null, w, h, this.last.viewport, 1);
        } else {
          this.scene.draw(this.sceneOptions());
        }
        return;
      }
      gl.useProgram(this.prog);
      // Unused samplers still need a valid texture bound.
      for (let i = 0; i < MAX_CHANNELS; i++) {
        gl.activeTexture(gl.TEXTURE0 + i);
        gl.bindTexture(gl.TEXTURE_3D, this.textures[Math.min(i, this.textures.length - 1)]);
      }
      gl.activeTexture(gl.TEXTURE0 + MAX_CHANNELS);
      gl.bindTexture(gl.TEXTURE_3D, this.labelTex);
      gl.activeTexture(gl.TEXTURE0 + MAX_CHANNELS + 3);
      gl.bindTexture(gl.TEXTURE_2D, this.lut);
      gl.uniform2fv(this.u.remap, this.remap);
      gl.uniformMatrix4fv(this.u.invViewProj, false, invert(vp));
      gl.uniform3fv(this.u.extent, this.extent());
      gl.uniform1i(this.u.nch, this.textures.length);
      gl.uniform1i(this.u.mode, s.mode);
      const [lo, hi] = s.levels[s.mode];
      const [thr, upp] = this.levelsPerChannel(lo, hi);
      gl.uniform1fv(this.u.threshold, thr);
      gl.uniform1fv(this.u.upper, upp);
      gl.uniform1f(this.u.opacity, s.opacity);
      gl.uniform1f(this.u.brightness, s.brightness);
      gl.uniform1i(this.u.hasLabels, this.hasLabels && s.showLabels ? 1 : 0);
      gl.uniform1f(this.u.labelOpacity, s.labelOpacity);
      gl.uniform1i(this.u.invert, s.invert ? 1 : 0);
      const v = this.vol;
      const full = Math.min(2048, Math.round(1.5 * Math.max(v.w, v.h, v.d)));
      gl.uniform1i(this.u.steps, fast ? Math.max(64, full >> 2) : full);
      gl.uniform3fv(this.u.texel, [1 / v.w, 1 / v.h, 1 / v.d]);
      const cols = new Float32Array(MAX_CHANNELS * 3);
      this.colors.forEach((rgb, i) => cols.set(rgb.map((x) => x / 255), i * 3));
      gl.uniform3fv(this.uColor, cols);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    /// CSS pixels on the right covered by the figure panel.
    rightInset() {
      const f = window.TifMrcViewPro.figure;
      const r = this.settings.fig && f ? f.inset() : 0;
      return this.canvas.clientWidth - freeRect().x0 - r >= 200 ? r : 0;
    }

    /// Width / height of the part of the canvas the scene is drawn in.
    aspect() {
      const c = this.canvas;
      return Math.max(1, c.clientWidth - freeRect().x0 - this.rightInset()) / Math.max(1, c.clientHeight);
    }

    /// Looks from (yaw, pitch) with the whole box just filling the view.
    lookFrom(yaw, pitch) {
      this.yaw = yaw;
      this.pitch = pitch;
      this.target = [0, 0, 0];
      const z = [Math.cos(pitch) * Math.sin(yaw), Math.sin(pitch), Math.cos(pitch) * Math.cos(yaw)];
      const xl = Math.hypot(z[2], z[0]) || 1;
      const x = [z[2] / xl, 0, -z[0] / xl];
      const y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
      const e = this.extent();
      let mx = 0, my = 0;
      for (let i = 0; i < 8; i++) {
        const c = [i & 1 ? e[0] : -e[0], i & 2 ? e[1] : -e[1], i & 4 ? e[2] : -e[2]];
        mx = Math.max(mx, Math.abs(c[0] * x[0] + c[1] * x[1] + c[2] * x[2]));
        my = Math.max(my, Math.abs(c[0] * y[0] + c[1] * y[1] + c[2] * y[2]));
      }
      const halfH = Math.max(my, mx / this.aspect()) * 1.08;
      this.dist = Math.max(0.3, Math.min(8, halfH / Math.tan(FOVY / 2)));
      this.draw();
    }

    /// View-projection for a viewport of this aspect, with scene-sphere tightened near/far
    /// so hardware depth and Jacobian curvature veto work identically in ortho & perspective.
    camera(aspect, hPx = 600) {
      const s = this.settings;
      const eye = [
        this.dist * Math.cos(this.pitch) * Math.sin(this.yaw),
        this.dist * Math.sin(this.pitch),
        this.dist * Math.cos(this.pitch) * Math.cos(this.yaw),
      ];
      const t = this.target;
      const pan = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -t[0], -t[1], -t[2], 1]);
      const rad = Math.hypot(...this.extent()) + 0.2;
      const halfH = this.dist * Math.tan(FOVY / 2);
      const near = s.ortho ? this.dist - rad * 1.4 : Math.max(0.05, this.dist - rad * 1.5);
      const far = s.ortho ? this.dist + rad * 1.4 : Math.max(near + 0.5, this.dist + rad * 1.5);
      const proj = s.ortho
        ? orthographic(halfH, aspect, near, far)
        : perspective(FOVY, aspect, near, far);
      const vp = mul(proj, mul(lookAt(eye), pan));
      const pixelWorld = (2 * halfH) / Math.max(1, hPx);
      return { vp, eye: s.ortho ? eye : eye.map((v, i) => v + t[i]), clipNF: [near, far], pixelWorld };
    }

    /// Orthographic camera directly from orthonormal right-handed `(right, up, back)` basis
    /// (zero lookAt Y-pole singularity for XZ / YZ orthogonal panorama strips!).
    cameraFromBasis(right, up, back, halfW, halfH, hPx, target = [0, 0, 0]) {
      const rad = Math.hypot(...this.extent()) + 0.25;
      const dist = rad * 1.6;
      const ex = target[0] + back[0] * dist;
      const ey = target[1] + back[1] * dist;
      const ez = target[2] + back[2] * dist;
      const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
      const view = new Float32Array([
        right[0], up[0], back[0], 0,
        right[1], up[1], back[1], 0,
        right[2], up[2], back[2], 0,
        -dot(right, [ex, ey, ez]), -dot(up, [ex, ey, ez]), -dot(back, [ex, ey, ez]), 1,
      ]);
      const near = dist - rad * 1.35;
      const far = dist + rad * 1.35;
      const nf = 1 / (near - far);
      const proj = new Float32Array([
        1 / Math.max(1e-5, halfW), 0, 0, 0,
        0, 1 / Math.max(1e-5, halfH), 0, 0,
        0, 0, 2 * nf, 0,
        0, 0, (far + near) * nf, 1,
      ]);
      return {
        vp: mul(proj, view),
        eye: back.slice(),
        clipNF: [near, far],
        pixelWorld: (2 * halfH) / Math.max(1, hPx),
      };
    }

    /// The surfaces as a publication figure (64-dir AO MRT + optional Fresnel glass + hybrid contours).
    drawFigure(dst, w, h, viewport, scale) {
      const gl = this.gl, s = this.settings;
      if (!this.figure) this.figure = new window.TifMrcViewPro.surfaces.FigureTarget(gl);
      const fig = s.fig || {
        bg: [1, 1, 1, 1], ao: 0.72, keyLight: 0.35, fillLight: 0.15, ambient: 0.92,
        gloss: 0.25, outline: 0.35, idOutline: 0.15, width: 1.0, line: [0.06, 0.06, 0.08], cue: 0.12,
      };
      // Single effective glass opacity: explicit UI override wins over preset (allows explicit 0!)
      const glassOp = s.glassOpacity !== null && s.glassOpacity !== undefined ? s.glassOpacity : (fig.glassOpacity || 0);
      const opts = { ...this.sceneOptions(), mrt: true, glassOpacity: glassOp };
      this.figure.begin(w, h);
      gl.viewport(...viewport);
      this.scene.draw(opts);
      if (glassOp > 0.001 && this.scene.isoData) {
        this.figure.renderGlass(this.scene, opts, viewport);
      }
      const rad = Math.hypot(...this.extent());
      const [near, far] = (this.last && this.last.clipNF) || [Math.max(0.05, this.dist - rad * 1.4), this.dist + rad * 1.4];
      const midZ = (near + far) * 0.5;
      const cueRange = [midZ - rad * 0.95, midZ + rad * 0.95];
      this.figure.compose(dst, w, h, {
        ...fig,
        glassOpacity: glassOp,
        width: (fig.width || 1.15) * scale * (this.exporting ? 1 : (window.devicePixelRatio || 1)),
        cue: fig.cue || 0,
        cueRange,
        ortho: s.ortho,
        clipNF: [near, far],
        pixelWorld: (this.last && this.last.pixelWorld) || (2 / Math.max(1, h)),
      });
    }

    /// Renders an exact camera frame at w x h into an offscreen RGBA8 buffer (top-down rows).
    snapshotCamera(w, h, cam, figOverride = null, orthoOverride = null, outlineScale = null) {
      const gl = this.gl, s = this.settings;
      if (!this.scene || !this.vol) return null;
      const keepFig = s.fig, keepOrtho = s.ortho;
      s.fig = figOverride || s.fig || window.TifMrcViewPro.surfaces.LIGHTING_PRESETS.soft.fig;
      if (orthoOverride !== null) s.ortho = orthoOverride;
      this.exporting = true;
      const prev = this.last;
      this.last = { vp: cam.vp, eye: cam.eye, clipNF: cam.clipNF, pixelWorld: cam.pixelWorld, viewport: [0, 0, w, h], w, h };

      const fbo = gl.createFramebuffer(), rb = gl.createRenderbuffer();
      gl.bindRenderbuffer(gl.RENDERBUFFER, rb);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.RGBA8, w, h);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, rb);
      const scale = outlineScale ?? (h / Math.max(1, prev ? prev.h : h));
      this.drawFigure(fbo, w, h, [0, 0, w, h], scale);
      const px = new Uint8Array(w * h * 4);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.deleteFramebuffer(fbo);
      gl.deleteRenderbuffer(rb);
      if (this.figure) this.figure.free();

      s.fig = keepFig;
      s.ortho = keepOrtho;
      this.exporting = false;
      this.last = prev;
      const out = new Uint8Array(px.length), row = w * 4;
      for (let y = 0; y < h; y++) out.set(px.subarray((h - 1 - y) * row, (h - y) * row), y * row);
      return out;
    }

    /// The figure as it is on screen, rendered at w x h pixels (same view & aspect).
    snapshot(w, h) {
      if (!this.scene || !this.vol) return null;
      const cam = this.camera(w / h, h);
      return this.snapshotCamera(w, h, cam);
    }

    /// Renders one orthogonal panorama panel using an explicit det=+1 world basis.
    snapshotWithBasis(w, h, panelSpec, figOverride = null) {
      if (!this.scene || !this.vol) return null;
      const cam = this.cameraFromBasis(panelSpec.right, panelSpec.up, panelSpec.back, panelSpec.halfW, panelSpec.halfH, h);
      const scale = Math.max(1, Math.min(w, h) / 720);
      return this.snapshotCamera(w, h, cam, figOverride, true, scale);
    }

    /// Length in the image's units of one pixel of a picture `hPx` high with
    /// the parallel projection, or 0 (perspective, or no pixel size).
    unitsPerPixel(hPx) {
      if (!this.settings.ortho || !this.vol || !S.px || !S.info) return 0;
      const ext = this.extent();
      const perWorld = (S.px.x * S.info.width) / (2 * ext[0]);
      return (2 * this.dist * Math.tan(FOVY / 2) * perWorld) / Math.max(1, hPx);
    }

    /// Largest picture this GPU can render.
    maxSize() {
      const gl = this.gl;
      return Math.min(gl.getParameter(gl.MAX_TEXTURE_SIZE), gl.getParameter(gl.MAX_RENDERBUFFER_SIZE), ...gl.getParameter(gl.MAX_VIEWPORT_DIMS));
    }

    /// Surfaces + raw-density isosurface + molecules + half-voxel-exact XY slice.
    sceneOptions() {
      const s = this.settings, ext = this.extent(), st = (this.stats || [])[0];
      const dz = Math.max(2, (S.info && S.info.sizeZ) || (this.vol && this.vol.d) || 2);
      // Exact half-voxel alignment matching R = (1, -1, -1): u = ((D.z-1)*f + 0.5)/D.z, zWorld = E.z*(1 - 2*u)
      const uSlice = ((dz - 1) * s.slice + 0.5) / dz;
      const slice = s.showSlice && this.textures.length ? {
        tex: this.textures[0], unit: MAX_CHANNELS + 2,
        remap: [this.remap[0], this.remap[1]],
        window: st && st.sd > 1e-3 ? [st.m - 3 * st.sd, st.m + 3 * st.sd] : [0, 1],
        z: ext[2] * (1 - 2 * uSlice),
      } : null;
      const f = s.fig;
      const labels = f && f.ao > 0 && this.hasLabels && this.labDims
        ? { tex: this.labelTex, unit: MAX_CHANNELS, lut: this.lut, lutUnit: MAX_CHANNELS + 3, dims: this.labDims } : null;
      return {
        vp: this.last.vp, eye: this.last.eye, extent: ext, slice: f && f.slice === false ? null : slice,
        colorOf: this.objectColor, selected: this.exporting ? -1 : this.selected,
        ortho: s.ortho,
        ao: f ? f.ao : 0.72,
        keyLight: f ? f.keyLight : 0.38,
        fillLight: f ? f.fillLight : 0.16,
        ambient: f ? f.ambient : 0.88,
        quick: !!this.quick && !this.exporting,
        gloss: f ? f.gloss : 0.25,
        exporting: !!this.exporting,
        labels,
        showIso: s.showIso !== false,
        showSeg: s.showSeg !== false,
        showMolecules: s.showMolecules !== false,
        isoColor: s.isoColor || [0.66, 0.78, 0.88],
        isoDustFilter: this.isoDustFilter || { metric: "size", limit: 0, hidden: [] },
        glassOpacity: s.glassOpacity !== null && s.glassOpacity !== undefined ? s.glassOpacity : ((f && f.glassOpacity) || 0),
        clipMin: s.clipMin || [0, 0, 0],
        clipMax: s.clipMax || [1, 1, 1],
        segCacheKey: this.segCacheKey || "",
        molColorOf: this.molColorOf,
      };
    }

    /// Raw-density TMVM v2 isosurface parsed by surfaces.js `parseTmvm`, or null.
    setIsoMesh(mesh) {
      if (!this.scene && mesh) this.scene = new window.TifMrcViewPro.surfaces.SurfaceScene(this.gl);
      if (this.scene) this.scene.setIsoMesh(mesh);
      this.draw();
    }

    /// Mesh parsed by surfaces.js, or null.
    setSurfaces(mesh) {
      if (!this.scene && mesh) this.scene = new window.TifMrcViewPro.surfaces.SurfaceScene(this.gl);
      if (this.scene) this.scene.setMesh(mesh);
      this.selected = -1;
      this.draw();
    }

    /// Molecular mesh parsed by surfaces.js `parseMolecules`, or null.
    setMolecules(mol) {
      if (!this.scene && mol) this.scene = new window.TifMrcViewPro.surfaces.SurfaceScene(this.gl);
      if (this.scene) this.scene.setMolecules(mol);
      this.draw();
    }

    /// Object under CSS pixel (x, y) of the canvas, or -1 (surfaces of the last frame).
    pickAt(x, y) {
      if (!this.scene || !this.last || this.settings.mode !== 3) return -1;
      const dpr = this.last.w / Math.max(1, this.canvas.clientWidth);
      const id = this.scene.pick(this.sceneOptions(), x * dpr, y * dpr, this.last.w, this.last.h, this.last.viewport);
      return id;
    }

    /// Levels for each channel: channel 0 takes `lo`/`hi` as they are; the
    /// others the same distance from their mean in their own standard
    /// deviations, so a dim or sparse channel is not cut off by levels
    /// chosen on a bright one. `this.stats` holds {m, sd} per channel in
    /// 0..1 units before inverting.
    levelsPerChannel(lo, hi) {
      const thr = new Float32Array(MAX_CHANNELS).fill(lo), upp = new Float32Array(MAX_CHANNELS).fill(hi);
      const st = (this.stats || []).map((x) => ({ m: this.settings.invert ? 1 - x.m : x.m, sd: x.sd })), s0 = st[0];
      if (!s0 || !(s0.sd > 1e-3)) return [thr, upp];
      const c01 = (x) => Math.max(0, Math.min(1, x));
      for (let c = 1; c < Math.min(st.length, MAX_CHANNELS); c++) {
        if (!(st[c] && st[c].sd > 1e-3)) continue;
        thr[c] = c01(st[c].m + ((lo - s0.m) / s0.sd) * st[c].sd);
        upp[c] = Math.max(c01(st[c].m + ((hi - s0.m) / s0.sd) * st[c].sd), thr[c] + 0.002);
      }
      return [thr, upp];
    }

    /// Moves the view by (dx, dy) CSS pixels, so the volume follows the pointer.
    panBy(dx, dy) {
      const z = [Math.cos(this.pitch) * Math.sin(this.yaw), Math.sin(this.pitch), Math.cos(this.pitch) * Math.cos(this.yaw)];
      const x = [z[2], 0, -z[0]];
      const xl = Math.hypot(...x) || 1;
      x.forEach((v, i) => (x[i] = v / xl));
      const y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
      const k = (2 * this.dist * Math.tan(FOVY / 2)) / Math.max(1, this.canvas.clientHeight);
      this.target = this.target.map((v, i) => v - x[i] * dx * k + y[i] * dy * k);
    }

    dispose() {
      this.setSurfaces(null);
      this.dropSmoothed();
      this.raw.forEach((t) => this.gl.deleteTexture(t));
      this.raw = [];
      this.textures = [];
      this.vol = null;
      this.setLabels(null);
    }
  }

  // --- UI: quick toolbar button, overlay canvas and settings panel ---
  const btn = document.createElement("button");
  btn.id = "btn-3d";
  btn.title = "3D 视图：把 Z 堆栈显示成可以旋转的三维体（拖动旋转，右键拖动（触控板双指按下拖动或 Control+拖动）、中键或 Shift+拖动平移，滚轮或双指捏合缩放，双击复位）";
  btn.innerHTML = '<svg viewBox="0 0 24 24"><path d="M12 2l9 5v10l-9 5-9-5V7z"/><path d="M3 7l9 5 9-5M12 12v10"/></svg>';
  btn.disabled = true;
  // At the right end of the quick toolbar, after its own separator.
  const sep = document.createElement("span");
  sep.className = "sep";
  $("quickbar").append(sep, btn);

  const stage = $("stage");
  const canvas3d = document.createElement("canvas");
  canvas3d.id = "vol3d";
  canvas3d.hidden = true;
  stage.appendChild(canvas3d);

  const panel = document.createElement("div");
  panel.id = "vol-panel";
  panel.hidden = true;
  panel.innerHTML = `
    <div class="vp-title">3D</div>
    <label>显示方式
      <select id="vp-mode">
        <option value="0">最大强度投影</option>
        <option value="1">半透明</option>
        <option value="2">表面</option>
        <option value="3" id="vp-mode-seg">三维渲染 / 等值面</option>
      </select>
    </label>
    <div id="vp-levels">
      <canvas id="vp-hist" title="密度直方图：拖动竖线调整显示的密度范围"></canvas>
      <div class="vp-row vp-nums">
        <span id="vp-lo-label">等值面</span>
        <input type="number" id="vp-lo" step="any" title="密度值">
        <input type="number" id="vp-hi" step="any" title="密度值">
      </div>
      <div class="vp-sigma" id="vp-sigma"></div>
    </div>
    <label id="vp-op-row">不透明度 <input type="range" id="vp-op" min="0.02" max="1" step="0.01" value="0.2"></label>
    <div class="vp-row vp-pre">
      <label class="vp-check" title="暗的结构显示为亮，冷冻电镜的断层和密度图一般要开"><input type="checkbox" id="vp-inv"> 反相</label>
      <label class="vp-inline" title="先做高斯平滑再显示，噪声大的断层用它才能看出连续的膜">平滑
        <select id="vp-smooth">
          <option value="0">无</option>
          <option value="1">轻</option>
          <option value="2">中</option>
          <option value="3">强</option>
        </select>
      </label>
    </div>
    <div id="vp-seg-rows" hidden>
      <div class="vp-iso" id="vp-iso-box">
        <div class="vp-row">
          <label class="vp-check" title="直接从原始断层密度提取 Flying-Edges 高精度等值面（无需分割标签即可出图）"><input type="checkbox" id="vp-iso-on" checked> 原始密度等值面</label>
          <label class="vp-check" title="封闭被裁剪边界切开的实体断面"><input type="checkbox" id="vp-iso-cap"> 封口</label>
        </div>
        <div id="vp-iso-ctrl">
          <label>等值面阈值 (<span id="vp-iso-sigma-val">1.50</span> σ)<input type="range" id="vp-iso-sigma" min="0.2" max="4.5" step="0.05" value="1.5"></label>
          <label>密度平滑 (<span id="vp-iso-smooth-val">0.75</span> 体素)<input type="range" id="vp-iso-smooth" min="0" max="2.5" step="0.25" value="0.75"></label>
          <label title="按 ChimeraX Hide Dust 逻辑隐藏小于指定尺寸的零碎噪声块">隐藏碎渣 (<span id="vp-iso-dust-val">关</span>)<input type="range" id="vp-iso-dust" min="0" max="1" step="0.01" value="0"></label>
          <label>表面着色 (Color Zone)
            <select id="vp-iso-color">
              <option value="uniform">单色（柔蓝灰）</option>
              <option value="labels">按分割标签 (Color Zone)</option>
              <option value="pdb">按分子链 (PDB Zone)</option>
              <option value="height">按 Z 高度渐变</option>
              <option value="radial">按径向距离渐变</option>
              <option value="volume">外部标量体 (NCC / 局部分辨率)</option>
            </select>
          </label>
          <div class="vp-row" id="vp-iso-scalvol-row" hidden>
            <button id="vp-iso-scalvol-pick" class="small" title="加载外部 3D 标量 .mrc（例如 Even/Odd 局部 NCC 或局部分辨率图）映射到大分子表面">选择标量体…</button>
            <span id="vp-iso-scalvol-name" class="dim" style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;"></span>
          </div>
          <div class="vp-row" id="vp-iso-zone-row" hidden>
            <label class="vp-inline" id="vp-iso-zrad-wrap">半径(Å)<input type="number" id="vp-iso-zrad" min="2" max="200" step="2" value="18" style="width:54px"></label>
            <label class="vp-inline" id="vp-iso-cmap-wrap" hidden>色带
              <select id="vp-iso-cmap">
                <option value="viridis">Viridis</option>
                <option value="magma">Magma</option>
                <option value="turbo">Turbo</option>
                <option value="bwr">BWR</option>
                <option value="locres">LocRes</option>
              </select>
            </label>
          </div>
          <label title="单层菲涅耳玻璃半透明包膜，适合在等值面内部展示不透明卡通 PDB 分子">玻璃包膜透明度 (<span id="vp-iso-glass-val">自动</span>)<input type="range" id="vp-iso-glass" min="0" max="0.6" step="0.02" value="0"></label>
          <div class="vp-row" id="vp-sec-clip">
            <label>Z 裁前<input type="range" id="vp-clip-z0" min="0" max="0.95" step="0.01" value="0"></label>
            <label>Z 裁后<input type="range" id="vp-clip-z1" min="0.05" max="1" step="0.01" value="1"></label>
          </div>
        </div>
      </div>
      <label class="vp-check" title="在三维结构下方显示一张正交 XY 断层切片"><input type="checkbox" id="vp-slice-on" checked> 切片</label>
      <label>切片位置 <input type="range" id="vp-slice" min="0" max="1" step="0.001" value="0.5"></label>
      <div class="vp-obj" id="vp-obj" hidden></div>
      <div class="vp-row">
        <button id="vp-obj-all" hidden>全部显示</button>
        <button id="vp-export-obj" title="导出带颜色和分区的 glTF 2.0 (.glb) 或 OBJ 网格，可直接导入 Blender / ChimeraX">导出网格</button>
        <button id="vp-export-png" title="把当前 3D 画面存成 PNG 图片">保存图片</button>
      </div>
    </div>
    <div class="vp-mol" id="vp-mol-box">
      <div class="vp-row">
        <button id="vp-pdb-open" title="叠加 PDB / mmCIF 原子结构，自动按像素尺寸与 MRC 原点对齐当前 3D 断层">叠加分子 (PDB)</button>
        <button id="vp-pdb-clear" hidden title="清除当前叠加的分子结构">清除</button>
      </div>
      <div id="vp-pdb-ctrl" hidden>
        <div class="vp-mol-name" id="vp-pdb-name"></div>
        <div class="vp-row">
          <label class="vp-check"><input type="checkbox" id="vp-pdb-show" checked> 显示分子</label>
          <button id="vp-pdb-dock" class="small" title="自动分子对接（按分割膜/细丝/全图约束搜索并抗膜壁残差评分）">自动对接</button>
          <button id="vp-pdb-fit" class="small" title="局部刚体相关性精修（ChimeraX Fit in Map）：自动优化分子在密度中的刚体位置与旋转，不重建网格">贴合密度</button>
        </div>
        <div class="vp-row" id="vp-pdb-dock-opts">
          <select id="vp-pdb-dock-target" title="对接几何目标">
            <option value="auto">目标：自动</option>
            <option value="track">沿细丝</option>
            <option value="surface">贴合到膜</option>
            <option value="free">整图/选区</option>
          </select>
          <button id="vp-pdb-prev" class="small" hidden title="上一个候选位姿">←</button>
          <button id="vp-pdb-next" class="small" hidden title="下一个候选位姿">→</button>
        </div>
        <div id="vp-pdb-dock-badge" hidden style="font-size:11px;padding:4px 6px;border-radius:4px;margin:4px 0;background:rgba(140,145,155,0.18);color:inherit;"></div>
        <label>分子形态
          <select id="vp-pdb-repr">
            <option value="cartoon">卡通飘带 (Cartoon)</option>
            <option value="surface">分子表面 (Surface 6 Å)</option>
            <option value="tube">骨架管 (Tube)</option>
            <option value="spheres">原子球 (Goodsell)</option>
          </select>
        </label>
        <label>分子配色
          <select id="vp-pdb-color">
            <option value="chain">按链区分</option>
            <option value="ss">二级结构 (α螺旋/β折叠)</option>
            <option value="goodsell">Goodsell 亚基柔和色</option>
            <option value="pair">二聚体金青 (链对)</option>
            <option value="bfactor">置信度 / B-factor</option>
            <option value="element">原子元素 (CPK)</option>
          </select>
        </label>
        <label id="vp-pdb-rad-row" hidden>骨架管径 (<span id="vp-pdb-rad-val">2.5</span> Å)<input type="range" id="vp-pdb-rad" min="1.0" max="10" step="0.5" value="2.5"></label>
      </div>
    </div>
    <label id="vp-br-row">亮度 <input type="range" id="vp-br" min="0.2" max="4" step="0.05" value="1.2"></label>
    <label>Z 比例 <input type="range" id="vp-z" min="0.1" max="5" step="0.05" value="1"></label>
    <div id="vp-lab-rows" hidden>
      <label class="vp-check"><input type="checkbox" id="vp-lab" checked> 显示标签</label>
      <label>标签不透明度 <input type="range" id="vp-lab-op" min="0.05" max="1" step="0.01" value="0.7"></label>
    </div>
    <div class="vp-row">
      <button id="vp-reset">复位视角</button>
      <button id="vp-reload" title="按 2D 视图当前的通道和对比度重新读取">刷新</button>
    </div>
    <div class="vp-status" id="vp-status"></div>`;
  stage.appendChild(panel);

  let view = null;
  let shownToken = 0;
  const status = (text) => { $("vp-status").textContent = text; };

  function syncRows() {
    const mode = view ? view.settings.mode : 0;
    const labels = window.TifMrcViewPro.labels;
    const hasLab = !!(labels && labels.token() === S.token && labels.any());
    const hasMol = !!(molecules && molToken === S.token);
    const hasIso = !!(isoMesh && isoToken === S.token);
    $("vp-mode-seg").hidden = false;
    $("vp-mode-seg").textContent = hasMol ? "三维渲染 + 分子" : hasLab ? "三维渲染 / 分割表面" : "三维渲染 / 等值面";
    $("vp-op-row").hidden = mode !== 1;
    $("vp-levels").hidden = mode === 3;
    $("vp-br-row").hidden = mode === 3;
    $("vp-seg-rows").hidden = mode !== 3;
    $("vp-iso-ctrl").hidden = !$("vp-iso-on").checked;
    const cMode = $("vp-iso-color").value;
    $("vp-iso-zone-row").hidden = !(cMode === "labels" || cMode === "pdb" || cMode === "height" || cMode === "radial" || cMode === "volume");
    $("vp-iso-zrad-wrap").hidden = !(cMode === "labels" || cMode === "pdb");
    $("vp-iso-cmap-wrap").hidden = !(cMode === "height" || cMode === "radial" || cMode === "volume");
    $("vp-iso-scalvol-row").hidden = cMode !== "volume";
    $("vp-pdb-rad-row").hidden = $("vp-pdb-repr").value !== "tube";
    $("vp-export-obj").hidden = !(hasLab || hasIso);
    $("vp-lab-rows").hidden = mode === 3 || !hasLab;
    $("vp-hi").hidden = mode === 2;
    $("vp-lo-label").textContent = mode === 2 ? "等值面" : "范围";
    syncLevels();
  }

  // --- density histogram with draggable levels (like ChimeraX's Volume Viewer) ---
  // Values are shown in the file's units: v in 0..1 maps to the first channel's min..max.
  const histCanvas = $("vp-hist");
  let hist = null; // {counts, min, max, mean, sd}

  /// `range` is the first channel's [a, b] kept by smoothing, in 0..1 of its raw values.
  function computeHist(vol, range = [0, 1]) {
    const c = vol.chans[0];
    const min = c.min + range[0] * (c.max - c.min), max = c.min + range[1] * (c.max - c.min);
    let counts;
    if (view.gpu) {
      counts = view.shownHistogram(0, 256);
    } else {
      counts = new Float64Array(256);
      for (const v of c.data) counts[v]++;
    }
    let n = 0, s1 = 0, s2 = 0;
    for (let b = 0; b < 256; b++) {
      const x = min + (b / 255) * (max - min);
      n += counts[b];
      s1 += counts[b] * x;
      s2 += counts[b] * x * x;
    }
    const mean = s1 / Math.max(1, n);
    const sd = Math.sqrt(Math.max(0, s2 / Math.max(1, n) - mean * mean));
    hist = { counts, min, max, mean, sd };
    // Mean and spread of every channel (0..1, before inverting), for per-channel levels.
    view.stats = vol.chans.slice(0, MAX_CHANNELS).map((ch, i) => {
      const k = i === 0 ? counts : view.gpu ? view.shownHistogram(i, 256) : (() => {
        const h = new Float64Array(256);
        for (const v of ch.data) h[v]++;
        return h;
      })();
      let n = 0, a = 0, b = 0;
      for (let j = 0; j < 256; j++) {
        const x = j / 255;
        n += k[j];
        a += k[j] * x;
        b += k[j] * x * x;
      }
      const m = a / Math.max(1, n);
      return { m, sd: Math.sqrt(Math.max(0, b / Math.max(1, n) - m * m)) };
    });
  }

  // With invert on, 0..1 runs from the brightest value down to the darkest.
  const inv = () => !!(view && view.settings.invert);
  const toValue = (v) => (inv() ? hist.max - v * (hist.max - hist.min) : hist.min + v * (hist.max - hist.min));
  const fromValue = (x) => {
    if (!(hist.max > hist.min)) return 0;
    const f = (x - hist.min) / (hist.max - hist.min);
    return inv() ? 1 - f : f;
  };
  const num = (x) => +x.toPrecision(4);
  // σ above the mean, without rounding noise such as -1.4e-16.
  const sigmas = (v) => {
    const k = (v - hist.mean) / hist.sd;
    return Math.abs(k) < 1e-6 ? 0 : num(k);
  };

  function drawHist() {
    const dpr = window.devicePixelRatio || 1;
    const w = histCanvas.clientWidth, h = histCanvas.clientHeight;
    if (!w) return;
    histCanvas.width = Math.round(w * dpr);
    histCanvas.height = Math.round(h * dpr);
    const g = histCanvas.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    if (!hist || !view) return;
    const logs = Array.from(hist.counts, (n) => Math.log1p(n));
    if (inv()) logs.reverse();
    const top = Math.max(...logs) || 1;
    g.fillStyle = "#8c959f";
    for (let b = 0; b < 256; b++) {
      const bh = (logs[b] / top) * (h - 4);
      g.fillRect((b / 256) * w, h - bh, Math.max(1, w / 256), bh);
    }
    const s = view.settings, [lo, hi] = s.levels[s.mode];
    const accent = getComputedStyle(document.documentElement).getPropertyValue("--accent").trim() || "#e71316";
    if (s.mode !== 2) {
      // Ramp from "starts to show" to "full".
      g.strokeStyle = accent;
      g.lineWidth = 1;
      g.beginPath();
      g.moveTo(0, h - 1);
      g.lineTo(lo * w, h - 1);
      g.lineTo(hi * w, 1);
      g.lineTo(w, 1);
      g.stroke();
    }
    g.lineWidth = 2;
    g.strokeStyle = accent;
    for (const v of s.mode === 2 ? [lo] : [lo, hi]) {
      g.beginPath();
      g.moveTo(v * w, 0);
      g.lineTo(v * w, h);
      g.stroke();
    }
  }

  function syncLevels() {
    if (!view || !hist) { drawHist(); return; }
    const s = view.settings, [lo, hi] = s.levels[s.mode];
    if (document.activeElement !== $("vp-lo")) $("vp-lo").value = num(toValue(lo));
    if (document.activeElement !== $("vp-hi")) $("vp-hi").value = num(toValue(hi));
    $("vp-sigma").textContent = hist.sd > 0 ? `${sigmas(toValue(lo))} σ · 平均 ${num(hist.mean)} · σ ${num(hist.sd)}` : "";
    drawHist();
  }

  /// Starting levels from the value spread, like ChimeraX's σ levels:
  /// MIP mean..mean+4σ, translucent mean+0.5σ..mean+3σ, surface mean+2σ
  /// (in the shown direction, so after invert they pick the dark side).
  let levelsFor = 0;
  function autoLevels() {
    if (!view || !hist || !(hist.sd > 0)) return;
    const span = hist.max - hist.min;
    let m = (hist.mean - hist.min) / span;
    const sd = hist.sd / span;
    if (inv()) m = 1 - m;
    const c = (x) => Math.max(0, Math.min(1, x));
    view.settings.levels = [
      [c(m), c(m + 4 * sd)],
      [c(m + 0.5 * sd), c(m + 3 * sd)],
      [c(m + 2 * sd), 1],
      [0, 1],
    ];
  }

  function setLevel(which, v) {
    const s = view.settings, lv = s.levels[s.mode].slice();
    v = Math.max(0, Math.min(1, v));
    if (which === 0) lv[0] = s.mode === 2 ? v : Math.min(v, lv[1] - 0.002);
    else lv[1] = Math.max(v, lv[0] + 0.002);
    s.levels[s.mode] = lv;
    syncLevels();
    view.draw(true);
    clearTimeout(view.settle);
    view.settle = setTimeout(() => view.draw(), 150);
  }

  let levelDrag = -1;
  histCanvas.addEventListener("pointerdown", (e) => {
    if (!view || !hist) return;
    const r = histCanvas.getBoundingClientRect();
    const v = (e.clientX - r.left) / r.width;
    const s = view.settings, [lo, hi] = s.levels[s.mode];
    levelDrag = s.mode === 2 || Math.abs(v - lo) <= Math.abs(v - hi) ? 0 : 1;
    histCanvas.setPointerCapture(e.pointerId);
    setLevel(levelDrag, v);
  });
  histCanvas.addEventListener("pointermove", (e) => {
    if (levelDrag < 0) return;
    const r = histCanvas.getBoundingClientRect();
    setLevel(levelDrag, (e.clientX - r.left) / r.width);
  });
  const endLevel = () => { levelDrag = -1; };
  histCanvas.addEventListener("pointerup", endLevel);
  histCanvas.addEventListener("pointercancel", endLevel);
  for (const [id, which] of [["vp-lo", 0], ["vp-hi", 1]]) {
    $(id).addEventListener("change", (e) => {
      const x = parseFloat(e.target.value);
      if (view && hist && Number.isFinite(x)) setLevel(which, fromValue(x));
    });
  }

  /// Cryo-ET tomograms (MRC slabs much thinner than wide) start inverted and
  /// lightly smoothed; other stacks start as they are. Per image.
  let defaultsFor = 0;
  function applyDefaults() {
    if (!view || defaultsFor === S.token || !S.info) return;
    defaultsFor = S.token;
    const i = S.info;
    const tomo = /mrc|rec|st\b/i.test(i.format) && i.sizeZ * 2 <= Math.max(i.width, i.height);
    view.settings.invert = tomo;
    view.settings.smooth = tomo ? 1 : 0;
    view.settings.glassOpacity = null; // follow style preset until user drags slider
    $("vp-inv").checked = view.settings.invert;
    $("vp-smooth").value = String(view.settings.smooth);
    // Cryo-ET tomograms default straight into publication 3D Isosurface (mode 3) on first open!
    const savedMode = localStorage.getItem("tmv.pro.vol.mode");
    if (tomo && view.settings.mode === 0) {
      view.settings.mode = savedMode !== null ? (+savedMode) : 3;
      $("vp-mode").value = String(view.settings.mode);
    }
  }

  async function load() {
    applyDefaults();
    const chans = S.chans.map((c, i) => ({ c, i })).filter(({ c }) => c.visible).slice(0, MAX_CHANNELS);
    if (!chans.length) { status("没有显示中的通道"); return; }
    const token = S.token;
    const req = {
      token, t: S.t,
      channels: chans.map(({ c, i }) => ({ index: i, min: c.min ?? null, max: c.max ?? null })),
      maxVoxels: Math.floor(VOXEL_BUDGET / chans.length),
      // Without GPU float targets volume.rs smooths instead.
      smooth: view && !view.gpu ? view.settings.smooth : 0,
    };
    status("正在读取整个 Z 堆栈…");
    const started = performance.now();
    try {
      const vol = parseVolume(await invoke("volume_data", { req }));
      if (token !== S.token || !view) return;
      view.setVolume(vol, chans.map(({ c }) => c.color));
      computeHist(vol, view.smooth(view.settings.smooth)[0]);
      if (levelsFor !== token) {
        levelsFor = token;
        autoLevels();
      }
      syncLevels();
      shownToken = token;
      lastBudget = req.maxVoxels;
      await loadLabels();
      const secs = ((performance.now() - started) / 1000).toFixed(1);
      status(`${vol.w} × ${vol.h} × ${vol.d} 体素 · ${secs} 秒`);
      if (view && view.settings.mode === 3) {
        await loadSurfaces();
        if ($("vp-iso-on").checked) await loadIsoMesh(1);
      }
    } catch (e) {
      status(String(e));
    }
  }

  let lastBudget = 0;

  /// Lays the segmentation labels of this image (labels.js) into the volume.
  async function loadLabels() {
    const labels = window.TifMrcViewPro.labels;
    const has = !!(labels && labels.token() === S.token && labels.any());
    syncRows();
    if (!view || !view.vol) return;
    if (!has) { view.setLabels(null); return; }
    view.setColorTable(labels.colorTable());
    const token = S.token;
    try {
      const buf = await invoke("labels_volume", { token, maxVoxels: lastBudget });
      if (token !== S.token || !view || !view.vol) return;
      const dv = new DataView(buf);
      const [w, h, d] = [0, 4, 8].map((o) => dv.getUint32(o, true));
      view.setLabels({ w, h, d, data: new Uint8Array(buf, 12, w * h * d) });
    } catch (e) {
      status(String(e));
    }
  }

  // --- raw-density isosurface, segmentation surfaces & PDB molecules (mode 3) ---
  let surfaces = null; // parsed segmentation mesh
  let surfToken = 0;
  let surfStale = true;
  const hiddenObjects = new Set();
  let dust = 0;

  let isoMesh = null; // parsed TMVM v2 raw-density isosurface
  let isoToken = 0;
  let isoReqSeq = 0;
  let isoBusy = false;
  let isoPendingStride = 0;
  let isoDustFilter = { metric: "size", limit: 0, hidden: [] };
  let isoLevelOverride = null;      // explicit physical density level lock (null = sigma/volumeFrac)
  let isoVolumeFracOverride = null; // explicit voxel fraction lock (0..1)
  let scalarVolPath = "";           // optional external scalar .mrc (e.g., Even/Odd NCC)
  let scalarVolRange = null;
  let sceneRev = 0;
  const bumpSceneRev = () => {
    sceneRev++;
    document.dispatchEvent(new CustomEvent("tmv-3d-scene-changed", { detail: { rev: sceneRev } }));
  };

  let molecules = null; // parsed TMVM v2 (or v1) PDB/mmCIF structure
  let molToken = 0;
  let molPath = "";
  let molRepr = "cartoon";
  let molColorMode = "chain";
  let molRadius = 2.5;
  let molTransform = null; // 4x4 row-major Mat4d from last fitmap
  let dockInstances = []; // multi-instance candidates from molecule_dock
  let dockActiveIdx = -1; // -1 = show all instances, >= 0 = inspect single candidate
  let lastFitResult = null;
  let suspended = false;

  function buildIsoColorSpec() {
    const mode = $("vp-iso-color").value;
    const rawRad = parseFloat($("vp-iso-zrad").value);
    const zrad = Math.max(1, Number.isFinite(rawRad) ? rawRad : 18);
    const cmap = $("vp-iso-cmap").value || "viridis";
    if (mode === "labels") return { kind: "labels", radiusA: zrad, otherRgb: [214, 210, 202] };
    if (mode === "pdb" && molPath) {
      return { kind: "pdb", path: molPath, radiusA: zrad, otherRgb: [214, 210, 202], transform: molTransform };
    }
    if (mode === "volume" && scalarVolPath) {
      return { kind: "volume", path: scalarVolPath, colormap: cmap, range: scalarVolRange, otherRgb: [214, 210, 202] };
    }
    if (mode === "height") {
      return { kind: "scalar", field: { kind: "axis", dir: [0, 0, 1] }, colormap: cmap, otherRgb: [214, 210, 202] };
    }
    if (mode === "radial" && S.info) {
      return {
        kind: "scalar",
        field: { kind: "radial", centerPx: [S.info.width * 0.5, S.info.height * 0.5, S.info.sizeZ * 0.5] },
        colormap: cmap,
        otherRgb: [214, 210, 202],
      };
    }
    return { kind: "uniform", rgb: [168, 200, 224] };
  }

  /// Latest-only Flying-Edges raw-density isosurface extraction (`stride=2` during drag, `1` on release).
  async function loadIsoMesh(stride = 1) {
    if (!view || !view.vol || !$("vp-iso-on").checked) return;
    if (isoBusy) {
      isoPendingStride = isoPendingStride ? Math.min(isoPendingStride, stride) : stride;
      return;
    }
    isoBusy = true;
    const token = S.token;
    const mySeq = ++isoReqSeq;
    const rawSig = parseFloat($("vp-iso-sigma").value);
    const sigma = Number.isFinite(rawSig) ? rawSig : 1.5;
    const rawSm = parseFloat($("vp-iso-smooth").value);
    const smoothSigma = Number.isFinite(rawSm) ? rawSm : 0;
    const cap = $("vp-iso-cap").checked;
    const invert = !!(view && view.settings.invert);
    status(stride > 1 ? "正在预览密度等值面…" : "正在提取高清密度等值面…");
    try {
      const buf = await invoke("density_iso", {
        req: {
          token, c: 0, t: S.t || 0,
          level: isoLevelOverride,
          sigma,
          volumeFrac: isoVolumeFracOverride,
          invert, smoothSigma, stride, cap,
          apixOverride: currentPixelSizeA(),
          color: buildIsoColorSpec(),
        },
      });
      if (token !== S.token || mySeq !== isoReqSeq || !view || !view.vol) return;
      const m = window.TifMrcViewPro.surfaces.parseTmvm(buf);
      isoMesh = m;
      isoToken = token;
      view.settings.showIso = $("vp-iso-on").checked;
      view.setIsoMesh(m);
      if (view.scene) view.scene.setColormap($("vp-iso-cmap").value || "viridis");
      applyIsoDustSlider();
      syncRows();
      if (stride <= 1) bumpSceneRev();
      const mm = m.meta || {};
      const dt = ((mm.elapsedMs || 0) / 1000).toFixed(2);
      status(`等值面 ${m.nTri.toLocaleString()} 三角形 · ${m.nComp.toLocaleString()} 连通块 · ${(mm.sigma ?? sigma).toFixed(2)} σ · ${dt} 秒`);
    } catch (e) {
      status(String(e));
    } finally {
      isoBusy = false;
      if (isoPendingStride) {
        const nextS = isoPendingStride;
        isoPendingStride = 0;
        loadIsoMesh(nextS);
      }
    }
  }

  /// Instant Color-Zone / scalar recoloring of the cached isosurface without re-extracting triangles!
  async function recolorIsoMesh() {
    if (!view || !isoMesh || isoToken !== S.token) return;
    const token = S.token;
    status("正在更新表面着色…");
    try {
      const buf = await invoke("density_iso_recolor", { token, color: buildIsoColorSpec() });
      if (token !== S.token || !view) return;
      const m = window.TifMrcViewPro.surfaces.parseTmvm(buf);
      isoMesh = m;
      view.setIsoMesh(m);
      if (view.scene) view.scene.setColormap($("vp-iso-cmap").value || "viridis");
      bumpSceneRev();
      status(`着色完成（${(m.meta && m.meta.zones ? m.meta.zones.length : 1)} 分区）`);
    } catch (e) {
      status(String(e));
    }
  }

  function applyIsoDustSlider() {
    const t = parseFloat($("vp-iso-dust").value) || 0;
    const maxS = (isoMesh && isoMesh.meta && isoMesh.meta.dustMaxSize) || 0;
    if (!isoMesh || !(t > 0) || !(maxS > 0)) {
      isoDustFilter = { metric: "size", limit: 0, hidden: [] };
      $("vp-iso-dust-val").textContent = "关";
    } else {
      const lo = Math.max(1, maxS * 0.01);
      const hi = Math.max(lo * 2, maxS * 0.65);
      const cut = lo * Math.pow(hi / lo, t);
      isoDustFilter = { metric: "size", limit: cut, hidden: [] };
      const dr = window.TifMrcViewPro.surfaces.visibleDrawRanges(isoMesh.ctab, isoMesh.nTri, isoDustFilter);
      const unit = cut >= 100 ? `${(cut / 10).toFixed(1)} nm` : `${cut.toFixed(0)} Å`;
      $("vp-iso-dust-val").textContent = `隐藏 ${dr.hidden} 块 · ≥${unit}`;
    }
    if (view) {
      view.isoDustFilter = isoDustFilter;
      if (view.scene) view.scene.shadowAtlas.invalidate();
      view.draw();
    }
  }

  function reprSpec() {
    if (molRepr === "surface") return { kind: "surface", resolutionA: 6.0 };
    if (molRepr === "tube") return { kind: "tube", radiusA: molRadius };
    if (molRepr === "spheres") return { kind: "spheres", goodsellRadii: molColorMode === "goodsell", residueLod: false };
    return { kind: "cartoon", scale: 1.0, nucleicRungs: true };
  }

  function rustMolColorMode() {
    const m = { chain: "chain", ss: "secondaryStructure", goodsell: "goodsell", pair: "pair", bfactor: "bFactor", element: "element" };
    return m[molColorMode] || "chain";
  }
  const CHAIN_PALETTE = [
    [1.00, 0.82, 0.40], [0.00, 0.96, 0.83], [1.00, 0.42, 0.55], [0.45, 0.78, 1.00],
    [0.68, 0.92, 0.36], [0.85, 0.58, 1.00], [1.00, 0.62, 0.28], [0.36, 0.88, 0.62],
    [0.98, 0.48, 0.82], [0.58, 0.68, 1.00], [0.95, 0.90, 0.35], [0.30, 0.82, 0.95],
  ];

  function molColorOf(ch, i) {
    if (molColorMode === "pair") {
      return i % 2 === 0 ? [1.00, 0.82, 0.40] : [0.00, 0.96, 0.83];
    }
    if (molColorMode === "bfactor" && molecules && molecules.chains.length) {
      let lo = Infinity, hi = -Infinity;
      for (const c of molecules.chains) { lo = Math.min(lo, c.bMean); hi = Math.max(hi, c.bMean); }
      const t = hi > lo + 1e-3 ? Math.max(0, Math.min(1, (ch.bMean - lo) / (hi - lo))) : 0.7;
      // Plasma-inspired ramp: deep purple -> coral -> bright gold
      const r = Math.min(1, 0.35 + 0.85 * t);
      const g = Math.min(1, Math.max(0, 1.25 * t - 0.15));
      const b = Math.min(1, Math.max(0.12, 0.72 - 0.58 * t));
      return [r, g, b];
    }
    return CHAIN_PALETTE[i % CHAIN_PALETTE.length];
  }

  function currentPixelSizeA() {
    if (!S.info) return null;
    const unitScale = (u) => (u === "nm" ? 10 : (u === "µm" || u === "μm" || u === "um") ? 10000 : 1);
    const pz = S.info.pixelSize && S.info.pixelSize[2];
    if (S.px && S.px.x > 0 && S.px.y > 0) {
      const s = unitScale(S.px.unit);
      const z = pz > 0 ? pz * unitScale(S.info.unit) : S.px.x * s;
      return [S.px.x * s, S.px.y * s, z];
    }
    if (S.info.pixelSize && S.info.pixelSize[0] > 0) {
      const s = unitScale(S.info.unit);
      const [x, y, z] = S.info.pixelSize;
      return [x * s, y * s, (z > 0 ? z : x) * s];
    }
    return null;
  }

  async function loadMoleculePath(path, keepTransform = false) {
    if (!view || !view.vol || !path) return;
    const token = S.token;
    if (!keepTransform) { molTransform = null; lastFitResult = null; }
    status("正在生成原子分子网格 (Cartoon/Spheres)…");
    const started = performance.now();
    try {
      const buf = await invoke("molecule_mesh", {
        token, path,
        repr: reprSpec(),
        colorMode: rustMolColorMode(),
        apixOverride: currentPixelSizeA(),
        transform: molTransform,
      });
      if (token !== S.token || !view || !view.vol) return;
      const mol = window.TifMrcViewPro.surfaces.parseMolecules(buf);
      molecules = mol;
      molToken = token;
      molPath = path;
      view.molColorOf = molColorOf;
      view.settings.showMolecules = $("vp-pdb-show").checked;
      view.setMolecules(mol);
      $("vp-pdb-clear").hidden = false;
      $("vp-pdb-ctrl").hidden = false;
      const ssTag = mol.meta && mol.meta.ssSource === "estimated" ? " · P-SEA推定" : "";
      $("vp-pdb-name").textContent = `${mol.name} (${mol.chains.length} 链 · ${mol.nResidues.toLocaleString()} 残基${ssTag})`;
      $("vp-pdb-name").title = path;
      if (view.settings.mode !== 3) {
        setMode(3);
        const labels = window.TifMrcViewPro.labels;
        if (labels && labels.token() === S.token && labels.any() && (surfStale || surfToken !== S.token)) {
          await loadSurfaces();
        }
        if ($("vp-iso-on").checked && (!isoMesh || isoToken !== S.token)) {
          await loadIsoMesh(1);
        }
      } else {
        syncRows();
        view.draw();
      }
      const secs = ((performance.now() - started) / 1000).toFixed(2);
      const countText = mol.sph ? `${mol.sph.count.toLocaleString()} 原子球` : `${(mol.tri.length / 3).toLocaleString()} 三角形`;
      status(`分子 ${mol.chains.length} 链 · ${countText} · ${secs} 秒`);
    } catch (e) {
      status(String(e));
    }
  }

  /// Bounded local rigid-body correlation fitting (`fitmap`) — updates GPU `molToPixel` with ZERO re-meshing!
  async function runMoleculeFit() {
    if (!view || !molPath || !molecules || molToken !== S.token) return;
    const token = S.token;
    const apix = currentPixelSizeA() || [4, 4, 4];
    const resA = Math.max(6.0, Math.min(25.0, apix[0] * 2.5));
    const start = molTransform || [
      [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1],
    ];
    status("正在局部刚体贴合密度 (Fit in Map)…");
    try {
      const reply = await invoke("molecule_fit", {
        token, path: molPath,
        opts: {
          mode: { kind: "simMap", resolutionA: resA, maskFrac: 0.2, aboutMean: true },
          sign: view.settings.invert ? -1.0 : 1.0,
          translate: true, rotate: true,
          maxSteps: 1200, stepMax: 0.5, stepMin: 0.01,
          maxShiftA: 25.0, maxAngleDeg: 30.0,
          start,
        },
        c: 0, t: S.t || 0,
        smoothSigma: parseFloat($("vp-iso-smooth").value) || 0,
        apixOverride: currentPixelSizeA(),
      });
      if (token !== S.token || !view || !view.scene) return;
      const f = reply.fit;
      lastFitResult = f;
      if (f.improved) {
        molTransform = f.transform;
        view.scene.setMoleculeTransform(reply.molToPixel, reply.molNormalMat);
        view.draw();
        status(`贴合完成：CC ${f.ccBefore.toFixed(3)} → ${f.ccAfter.toFixed(3)} · 平移 ${f.shiftA.toFixed(2)} Å · 旋转 ${f.angleDeg.toFixed(2)}°`);
        if ($("vp-iso-color").value === "pdb") recolorIsoMesh();
      } else {
        status(`未更新位姿：${f.rejectedReason || "相关系数未提升"} (CC=${f.ccBefore.toFixed(3)})`);
      }
    } catch (e) {
      status(String(e));
    }
  }

  /// Minimalist 1-click Auto-Dock (`molecule_dock`) with honest epistemic badge & top-K switcher!
  async function runMoleculeDock() {
    if (!view || !molPath || !molecules || molToken !== S.token) return;
    const token = S.token;
    const target = ($("vp-pdb-dock-target") && $("vp-pdb-dock-target").value) || "auto";
    const labelsMod = window.TifMrcViewPro.labels;
    const labelsPath = (labelsMod && labelsMod.token() === S.token && labelsMod.any() && labelsMod.path) ? labelsMod.path() : null;
    status("正在自动分子对接（抗膜磁铁残差评估）…");
    try {
      const reply = await invoke("molecule_dock", {
        token, path: molPath, target, labelsPath,
        multiplicity: target === "surface" || target === "track" ? "many" : "single",
        topK: 8,
        apixOverride: currentPixelSizeA(),
      });
      if (token !== S.token || !view || !view.scene) return;
      dockInstances = reply.instances || [];
      dockActiveIdx = dockInstances.length > 1 ? -1 : 0;
      const badge = $("vp-pdb-dock-badge");
      if (badge) {
        badge.hidden = false;
        const isSchem = reply.outcome === "schematic_placement_only";
        badge.style.background = isSchem ? "rgba(140,145,155,0.22)" : "rgba(64,148,220,0.22)";
        const tag = isSchem ? "仅示意摆放 (建议 STA)" : (reply.outcome === "exploratory_candidate" ? "探索候选 (P0 未锁绿牌)" : reply.outcome);
        badge.textContent = `${tag} · ${dockInstances.length} 位姿 · ${reply.summary}`;
      }
      if ($("vp-pdb-prev")) $("vp-pdb-prev").hidden = dockInstances.length <= 1;
      if ($("vp-pdb-next")) $("vp-pdb-next").hidden = dockInstances.length <= 1;
      if (dockInstances.length > 0) {
        view.scene.setMoleculeInstances(dockInstances);
        view.draw();
        status(`对接完成（${reply.domainKind}）：${dockInstances.length} 个位姿，最高残差 r=${dockInstances[0].score.toFixed(3)}`);
      } else {
        status(`未检出支持位点：${reply.summary}`);
      }
    } catch (e) {
      status(String(e));
    }
  }

  function stepDockCandidate(delta) {
    if (!dockInstances.length || !view || !view.scene) return;
    // Cycle: -1 (all) -> 0 -> 1 -> ... -> N-1 -> -1
    const n = dockInstances.length;
    dockActiveIdx = ((dockActiveIdx + 1 + delta) % (n + 1) + (n + 1)) % (n + 1) - 1;
    if (dockActiveIdx < 0) {
      view.scene.setMoleculeInstances(dockInstances);
      status(`显示全部 ${n} 个对接位姿`);
    } else {
      const c = dockInstances[dockActiveIdx];
      view.scene.setMoleculeInstances([c]);
      status(`候选 ${dockActiveIdx + 1}/${n} · r=${c.score.toFixed(3)} · rawCC=${c.rawCc.toFixed(3)} · ${c.status}`);
    }
    view.draw();
  }

  function clearMolecules() {
    molecules = null;
    molToken = 0;
    molPath = "";
    molTransform = null;
    lastFitResult = null;
    dockInstances = [];
    dockActiveIdx = -1;
    $("vp-pdb-clear").hidden = true;
    $("vp-pdb-ctrl").hidden = true;
    $("vp-pdb-name").textContent = "";
    if ($("vp-pdb-dock-badge")) $("vp-pdb-dock-badge").hidden = true;
    if ($("vp-pdb-prev")) $("vp-pdb-prev").hidden = true;
    if ($("vp-pdb-next")) $("vp-pdb-next").hidden = true;
    if (view) view.setMolecules(null);
    syncRows();
  }

  function setMode(m) {
    view.settings.mode = m;
    $("vp-mode").value = String(m);
    syncRows();
    view.draw();
  }

  /// Rebuilds the surfaces of the labels (labels_surfaces) and shows them.
  async function loadSurfaces() {
    if (!view || !view.vol || view.settings.mode !== 3) return;
    const labels = window.TifMrcViewPro.labels;
    if (!labels || labels.token() !== S.token || !labels.any()) {
      surfaces = null;
      if (view) view.setSurfaces(null);
      return;
    }
    const token = S.token;
    status("正在生成分割表面…");
    const started = performance.now();
    try {
      const mesh = window.TifMrcViewPro.surfaces.parse(await invoke("labels_surfaces", { token }));
      if (token !== S.token || !view || !view.vol) return;
      surfaces = mesh;
      surfToken = token;
      surfStale = false;
      hiddenObjects.clear();
      view.setSurfaces(mesh);
      showObject(-1);
      const secs = ((performance.now() - started) / 1000).toFixed(1);
      status(`${mesh.objects.length.toLocaleString()} 个物体 · ${(mesh.tri.length / 3).toLocaleString()} 个三角形 · ${secs} 秒`);
    } catch (e) {
      status(String(e));
    }
  }

  function objectColor(i) {
    const labels = window.TifMrcViewPro.labels;
    const o = surfaces && surfaces.objects[i];
    if (!o || !labels || hiddenObjects.has(i) || o.pixels < dust || labels.hidden(o.label)) return null;
    return labels.colorOf(o.label).map((x) => x / 255);
  }

  /// Size of an object: pixels, and its volume when the voxel size is known.
  function objectSize(o) {
    let s = `约 ${o.pixels.toLocaleString()} 像素`;
    const pz = S.info && S.info.pixelSize && S.info.pixelSize[2];
    if (S.px && pz > 0) s += ` · ${+(o.pixels * S.px.x * S.px.y * pz).toPrecision(3)} ${S.px.unit}³`;
    return s;
  }

  // One-click classes for picked objects, coloured like published
  // segmentation figures (e.g. Houcek et al. 2026, Fig. 4). "囊泡" matches
  // the material membrane segmentation writes vesicles to.
  const CLASSES = [
    ["囊泡", [92, 190, 60]], ["其他囊泡", [140, 140, 140]], ["质膜", [86, 190, 233]], ["线粒体", [240, 220, 40]],
    ["内质网", [40, 60, 170]], ["微管", [240, 110, 20]], ["突触后致密区", [190, 140, 230]], ["其他膜", [255, 196, 0]],
  ];

  /// Shows what is known about the picked object (-1 = none) with its actions.
  function showObject(i) {
    const labels = window.TifMrcViewPro.labels;
    if (view) {
      view.selected = i;
      view.draw();
    }
    $("vp-obj-all").hidden = !hiddenObjects.size;
    const box = $("vp-obj");
    const o = i >= 0 && surfaces && surfaces.objects[i];
    box.hidden = !o;
    if (!o || !labels) return;
    box.replaceChildren();
    const title = document.createElement("div");
    title.className = "vp-obj-name";
    const sw = document.createElement("span");
    sw.className = "vp-swatch";
    sw.style.background = `rgb(${labels.colorOf(o.label).join(",")})`;
    title.append(sw, `${labels.nameOf(o.label)} · 物体 ${i + 1}`);
    const size = document.createElement("div");
    size.className = "dim";
    size.textContent = objectSize(o);
    const move = document.createElement("select");
    move.title = "把这个物体改成另一个标签（可以撤销）";
    move.append(new Option("改为标签…", ""));
    const used = labels.used();
    for (const k of used) if (k !== o.label) move.append(new Option(labels.nameOf(k), String(k)));
    move.append(new Option("新标签", String(Math.max(0, ...used) + 1)));
    move.addEventListener("change", () => {
      const k = +move.value;
      if (k) relabel(i, k);
    });
    const hide = document.createElement("button");
    hide.textContent = "隐藏";
    hide.title = "只在 3D 里隐藏这个物体，不改标签";
    hide.addEventListener("click", () => {
      hiddenObjects.add(i);
      showObject(-1);
    });
    const del = document.createElement("button");
    del.textContent = "删除";
    del.title = "把这个物体从标签里擦掉（可以撤销）";
    del.addEventListener("click", () => relabel(i, 0));
    const row = document.createElement("div");
    row.className = "vp-row";
    row.append(hide, del);
    const chips = document.createElement("div");
    chips.className = "vp-classes";
    chips.title = "把这个物体归到一类结构（可以撤销）";
    for (const [name, rgb] of CLASSES) {
      const b = document.createElement("button");
      b.className = "vp-class";
      b.textContent = name;
      b.style.setProperty("--c", `rgb(${rgb.join(",")})`);
      if (labels.nameOf(o.label) === name) b.classList.add("on");
      b.addEventListener("click", () => {
        if (labels.nameOf(o.label) === name) return;
        relabel(i, labels.materialLabel(name, rgb));
      });
      chips.append(b);
    }
    box.append(title, size, chips, move, row);
  }

  async function relabel(i, label) {
    const labels = window.TifMrcViewPro.labels;
    if (!labels || surfToken !== S.token) return;
    status("正在修改标签…");
    // labels.js reports the change through labelsChanged, which rebuilds the surfaces.
    await labels.relabelObject(i, label);
  }

  /// Saves the shown raw-density isosurface or segmentation surfaces as colored glTF 2.0 (.glb) or OBJ.
  async function exportMesh(dir) {
    const labels = window.TifMrcViewPro.labels;
    const hasIso = !!(isoMesh && isoToken === S.token && view && view.settings.showIso !== false);
    const hasLab = !!(surfaces && labels && surfToken === S.token);
    if (!hasIso && !hasLab) return null;
    const stem = S.info.path.split(/[\\/]/).pop().replace(/\.[^.]+$/, "");
    const defName = hasIso ? `${stem}_isosurface.glb` : `${stem}_surfaces.glb`;
    const path = await invoke("pick_save_path", {
      dir: dir || saveDir(), name: defName, filter: "glTF 2.0 / OBJ", exts: ["glb", "obj"],
    }).catch(() => null);
    if (!path) return null;
    if (!dir) setSaveDir(dirname(path));
    const pz = S.info.pixelSize && S.info.pixelSize[2];
    const known = !!(S.px && pz > 0);
    const scale = known ? [S.px.x, S.px.y, pz] : [1, 1, 1];
    const unit = known ? S.px.unit : "pixel";
    status("正在导出带颜色 3D 网格…");
    try {
      if (hasIso) {
        const stats = await invoke("density_iso_export", {
          token: S.token, path, filter: isoDustFilter, scale, unit,
        });
        status(`已导出 ${path} (${stats.triangles.toLocaleString()} 三角形 · ${stats.nodes} 分区)`);
        return path;
      }
      const shown = [...new Set(surfaces.objects.map((o) => o.label))].filter((k) => !labels.hidden(k));
      const materials = shown.map((k) => ({ label: k, name: labels.nameOf(k), color: labels.colorOf(k) }));
      await invoke("labels_surfaces_export", {
        token: S.token, path, materials,
        skip: [...new Set([...hiddenObjects, ...surfaces.objects.map((o, i) => (o.pixels < dust ? i : -1)).filter((i) => i >= 0)])],
        scale, unit,
      });
      status(`已导出 ${path}`);
      return path;
    } catch (e) {
      status(String(e));
      return null;
    }
  }

  /// The 3D picture as PNG, without the part under the tools panel.
  async function exportPicture() {
    if (!view || !view.vol) return;
    const stem = S.info.path.split(/[\\/]/).pop().replace(/\.[^.]+$/, "");
    const path = await invoke("pick_save_path", { dir: saveDir(), name: `${stem}_3d.png` }).catch(() => null);
    if (!path) return;
    setSaveDir(dirname(path));
    view.render(false);
    const [x, , w, h] = view.lastViewport;
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    c.getContext("2d").drawImage(canvas3d, x, 0, w, h, 0, 0, w, h);
    const blob = await new Promise((res) => c.toBlob(res, "image/png"));
    try {
      await writeFile(path, new Uint8Array(await blob.arrayBuffer()));
      status(`已保存 ${path}`);
    } catch (e) {
      status(String(e));
    }
  }

  /// Opens the 3D publication view (supports labels, raw-density isosurface, and/or PDB molecules!).
  function openSurfaces() {
    if (canvas3d.hidden) open();
    if (!view) return;
    if (view.settings.mode !== 3) setMode(3);
    const labels = window.TifMrcViewPro.labels;
    const hasLab = !!(labels && labels.token() === S.token && labels.any());
    if (view.vol && shownToken === S.token) {
      if (hasLab && (surfStale || surfToken !== S.token)) loadSurfaces();
      if (!hasLab) {
        $("vp-iso-on").checked = true;
        view.settings.showIso = true;
      }
      if ($("vp-iso-on").checked && (!isoMesh || isoToken !== S.token)) loadIsoMesh(1);
    }
  }

  function open() {
    if (!view) {
      try {
        view = new VolumeView(canvas3d);
        view.objectColor = objectColor;
        view.molColorOf = molColorOf;
      } catch (e) {
        alert(String(e.message || e));
        return;
      }
    }
    canvas3d.hidden = false;
    panel.hidden = false;
    btn.classList.add("on");
    if (S.info && S.info.sizeZ > 1) {
      const frac = Math.max(0, Math.min(1, S.z / (S.info.sizeZ - 1)));
      view.settings.slice = frac;
      $("vp-slice").value = frac;
    }
    syncRows();
    view.draw();
    load();
  }

  function close() {
    panel.classList.remove("vp-figure");
    if (view) { view.settings.fig = null; view.settings.ortho = false; }
    dust = 0;
    if (window.TifMrcViewPro.figure) window.TifMrcViewPro.figure.closed3d();
    surfaces = null;
    isoMesh = null;
    isoToken = 0;
    molecules = null;
    molToken = 0;
    molPath = "";
    molTransform = null;
    lastFitResult = null;
    $("vp-pdb-clear").hidden = true;
    $("vp-pdb-ctrl").hidden = true;
    $("vp-pdb-name").textContent = "";
    hiddenObjects.clear();
    $("vp-obj").hidden = true;
    canvas3d.hidden = true;
    panel.hidden = true;
    btn.classList.remove("on");
    if (view) view.dispose();
    shownToken = 0;
    if (S.info) requestRender();
  }

  btn.addEventListener("click", () => (canvas3d.hidden ? open() : close()));

  // Enable the button for stacks; leave 3D when another image opens.
  setInterval(() => {
    const stack = !!(S.info && S.info.sizeZ > 1);
    btn.disabled = !stack;
    if (!canvas3d.hidden && shownToken && S.token !== shownToken) close();
  }, 400);

  // Drag to rotate, wheel to zoom, double-click to reset.
  let drag = null;
  // Right button (a two-finger click-drag on a Mac trackpad, or Control +
  // drag), middle button or Shift + left drag pans.
  canvas3d.addEventListener("pointerdown", (e) => {
    if (e.button === 1 || e.button === 2) e.preventDefault();
    const pan = e.button === 1 || e.button === 2 || (e.button === 0 && (e.shiftKey || e.ctrlKey));
    drag = { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, yaw: view.yaw, pitch: view.pitch, pan };
    canvas3d.style.cursor = pan ? "move" : "";
    canvas3d.setPointerCapture(e.pointerId);
  });
  canvas3d.addEventListener("mousedown", (e) => { if (e.button === 1) e.preventDefault(); });
  // The right button pans, so no context menu over the 3D view.
  canvas3d.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas3d.addEventListener("auxclick", (e) => e.preventDefault());
  canvas3d.addEventListener("pointermove", (e) => {
    if (!drag) return;
    if (drag.pan) {
      view.panBy(e.clientX - drag.x, e.clientY - drag.y);
      drag.x = e.clientX;
      drag.y = e.clientY;
    } else {
      view.yaw = drag.yaw - (e.clientX - drag.x) * 0.01;
      view.pitch = Math.max(-1.55, Math.min(1.55, drag.pitch + (e.clientY - drag.y) * 0.01));
    }
    view.draw(true);
  });
  const endDrag = () => { if (drag) { drag = null; canvas3d.style.cursor = ""; view.draw(); } };
  // A click without dragging picks an object of the segmentation surfaces.
  canvas3d.addEventListener("pointerup", (e) => {
    const click = drag && !drag.pan && Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0) < 4;
    if (click && view.settings.mode === 3 && surfaces) {
      const r = canvas3d.getBoundingClientRect();
      showObject(view.pickAt(e.clientX - r.left, e.clientY - r.top));
    }
    endDrag();
  });
  canvas3d.addEventListener("pointercancel", endDrag);
  canvas3d.addEventListener("wheel", (e) => {
    e.preventDefault();
    view.dist = Math.max(0.6, Math.min(8, view.dist * Math.exp(e.deltaY * 0.001)));
    view.draw(true);
    clearTimeout(view.settle);
    view.settle = setTimeout(() => view.draw(), 150);
  }, { passive: false });
  canvas3d.addEventListener("dblclick", () => view.resetView());
  const redraw = () => { if (view && !canvas3d.hidden) view.draw(); };
  new ResizeObserver(redraw).observe(canvas3d);
  // The volume is centred beside the tools panel, so follow it opening, closing and resizing.
  new ResizeObserver(redraw).observe($("tools"));
  new MutationObserver(redraw).observe($("tools"), { attributes: true, attributeFilter: ["hidden", "class"] });

  const bind = (id, key, parse) => {
    $(id).addEventListener("input", (e) => {
      if (!view) return;
      view.settings[key] = parse(e.target.value);
      syncRows();
      view.draw(true);
      clearTimeout(view.settle);
      view.settle = setTimeout(() => view.draw(), 150);
    });
  };
  bind("vp-mode", "mode", (v) => +v);
  $("vp-mode").addEventListener("change", () => {
    if (!view) return;
    localStorage.setItem("tmv.pro.vol.mode", String(view.settings.mode));
    if (view.settings.mode !== 3) return;
    if (surfStale || surfToken !== S.token) loadSurfaces();
    if ($("vp-iso-on").checked && (!isoMesh || isoToken !== S.token)) loadIsoMesh(1);
  });
  $("vp-iso-scalvol-pick").addEventListener("click", async () => {
    if (!S.info) return;
    const dir = dirname(S.info.path) || saveDir();
    const path = await invoke("pick_scalar_volume", { dir }).catch(() => null);
    if (!path) return;
    scalarVolPath = path;
    $("vp-iso-scalvol-name").textContent = path.split(/[\\/]/).pop();
    $("vp-iso-scalvol-name").title = path;
    $("vp-iso-color").value = "volume";
    syncRows();
    await recolorIsoMesh();
  });
  $("vp-iso-on").addEventListener("change", (e) => {
    if (!view) return;
    view.settings.showIso = e.target.checked;
    syncRows();
    if (e.target.checked && (!isoMesh || isoToken !== S.token)) loadIsoMesh(1);
    else { if (view.scene) view.scene.shadowAtlas.invalidate(); view.draw(); }
  });
  $("vp-iso-cap").addEventListener("change", () => loadIsoMesh(1));
  $("vp-iso-sigma").addEventListener("input", (e) => {
    isoLevelOverride = null;
    isoVolumeFracOverride = null;
    $("vp-iso-sigma-val").textContent = parseFloat(e.target.value).toFixed(2);
    loadIsoMesh(2); // fast level-1 prefiltered preview while dragging
  });
  $("vp-iso-sigma").addEventListener("change", () => loadIsoMesh(1));
  $("vp-iso-smooth").addEventListener("input", (e) => {
    $("vp-iso-smooth-val").textContent = parseFloat(e.target.value).toFixed(2);
  });
  $("vp-iso-smooth").addEventListener("change", () => loadIsoMesh(1));
  $("vp-iso-dust").addEventListener("input", applyIsoDustSlider);
  $("vp-iso-color").addEventListener("change", () => { syncRows(); recolorIsoMesh(); });
  $("vp-iso-zrad").addEventListener("change", recolorIsoMesh);
  $("vp-iso-cmap").addEventListener("change", () => {
    if (view && view.scene) view.scene.setColormap($("vp-iso-cmap").value || "viridis");
    recolorIsoMesh();
  });
  $("vp-iso-glass").addEventListener("input", (e) => {
    const g = parseFloat(e.target.value) || 0;
    $("vp-iso-glass-val").textContent = `${Math.round(g * 100)}%`;
    if (!view) return;
    view.settings.glassOpacity = g;
    if (view.scene) view.scene.shadowAtlas.invalidate();
    view.draw();
  });
  const syncClip = () => {
    if (!view) return;
    const z0 = Math.min(parseFloat($("vp-clip-z0").value) || 0, (parseFloat($("vp-clip-z1").value) || 1) - 0.02);
    const z1 = Math.max(parseFloat($("vp-clip-z1").value) || 1, z0 + 0.02);
    view.settings.clipMin = [0, 0, z0];
    view.settings.clipMax = [1, 1, z1];
    if (view.scene) view.scene.shadowAtlas.invalidate();
    view.draw(true);
    clearTimeout(view.settle);
    view.settle = setTimeout(() => view.draw(), 120);
  };
  $("vp-clip-z0").addEventListener("input", syncClip);
  $("vp-clip-z1").addEventListener("input", syncClip);
  $("vp-slice-on").addEventListener("change", (e) => {
    if (!view) return;
    view.settings.showSlice = e.target.checked;
    view.draw();
  });
  let syncingSliceFrom3d = false;
  $("vp-slice").addEventListener("input", (e) => {
    if (!view) return;
    const frac = parseFloat(e.target.value);
    view.settings.slice = frac;
    syncRows();
    view.draw(true);
    clearTimeout(view.settle);
    view.settle = setTimeout(() => view.draw(), 150);
    if (S.info && S.info.sizeZ > 1 && S.axis === "xy") {
      const z = Math.max(0, Math.min(S.info.sizeZ - 1, Math.round(frac * (S.info.sizeZ - 1))));
      if (z !== S.z) {
        syncingSliceFrom3d = true;
        S.z = z;
        $("zslider").value = z;
        updateZLabel();
        syncingSliceFrom3d = false;
      }
    }
  });
  document.addEventListener("tmv-slice", ({ detail }) => {
    if (syncingSliceFrom3d || !view || canvas3d.hidden || !S.info || S.info.sizeZ <= 1 || S.axis !== "xy") return;
    const frac = Math.max(0, Math.min(1, detail.z / (S.info.sizeZ - 1)));
    view.settings.slice = frac;
    $("vp-slice").value = frac;
    view.draw(true);
    clearTimeout(view.settle);
    view.settle = setTimeout(() => view.draw(), 150);
  });
  $("vp-obj-all").addEventListener("click", () => {
    hiddenObjects.clear();
    showObject(-1);
  });
  $("vp-export-obj").addEventListener("click", () => exportMesh());
  $("vp-export-png").addEventListener("click", exportPicture);
  $("vp-pdb-open").addEventListener("click", async () => {
    if (!S.info) return;
    const dir = dirname(S.info.path) || saveDir();
    const path = await invoke("pick_pdb", { dir }).catch(() => null);
    if (path) await loadMoleculePath(path);
  });
  $("vp-pdb-clear").addEventListener("click", clearMolecules);
  $("vp-pdb-show").addEventListener("change", (e) => {
    if (!view) return;
    view.settings.showMolecules = e.target.checked;
    view.draw();
  });
  $("vp-pdb-fit").addEventListener("click", runMoleculeFit);
  if ($("vp-pdb-dock")) $("vp-pdb-dock").addEventListener("click", runMoleculeDock);
  if ($("vp-pdb-prev")) $("vp-pdb-prev").addEventListener("click", () => stepDockCandidate(-1));
  if ($("vp-pdb-next")) $("vp-pdb-next").addEventListener("click", () => stepDockCandidate(1));
  $("vp-pdb-repr").addEventListener("change", (e) => {
    molRepr = e.target.value;
    syncRows();
    if (molPath) loadMoleculePath(molPath, true);
  });
  $("vp-pdb-color").addEventListener("change", (e) => {
    molColorMode = e.target.value;
    if (molPath) loadMoleculePath(molPath, true);
    else if (view) view.draw();
  });
  let pdbRadTimer = 0;
  $("vp-pdb-rad").addEventListener("input", (e) => {
    molRadius = parseFloat(e.target.value);
    $("vp-pdb-rad-val").textContent = molRadius.toFixed(1);
    if (!molPath || molRepr !== "tube") return;
    clearTimeout(pdbRadTimer);
    pdbRadTimer = setTimeout(() => loadMoleculePath(molPath, true), 120);
  });
  bind("vp-op", "opacity", parseFloat);
  bind("vp-br", "brightness", parseFloat);
  bind("vp-z", "zScale", parseFloat);
  bind("vp-lab-op", "labelOpacity", parseFloat);
  $("vp-inv").addEventListener("change", (e) => {
    if (!view) return;
    view.settings.invert = e.target.checked;
    autoLevels();
    syncLevels();
    if (view.settings.mode === 3 && $("vp-iso-on").checked) loadIsoMesh(1);
    else view.draw();
  });
  $("vp-smooth").addEventListener("change", (e) => {
    if (!view) return;
    view.settings.smooth = +e.target.value;
    if (!view.gpu || !view.vol) { load(); return; }
    const started = performance.now();
    computeHist(view.vol, view.smooth(view.settings.smooth)[0]);
    syncLevels();
    status(`${view.vol.w} × ${view.vol.h} × ${view.vol.d} 体素 · 平滑 ${((performance.now() - started) / 1000).toFixed(2)} 秒`);
  });
  $("vp-lab").addEventListener("change", (e) => {
    if (!view) return;
    view.settings.showLabels = e.target.checked;
    view.draw();
  });
  $("vp-reset").addEventListener("click", () => view && view.resetView());
  $("vp-reload").addEventListener("click", load);

  // Labels changed in 2D: refresh them in the open 3D view.
  let labelTimer = 0;
  function labelsChanged() {
    surfStale = true;
    if (canvas3d.hidden || !view || !view.vol) return;
    clearTimeout(labelTimer);
    labelTimer = setTimeout(async () => {
      await loadLabels();
      if (view && view.settings.mode === 3) loadSurfaces();
    }, 300);
  }

  // Label colours or visibility changed: only the colour table needs updating.
  function materialsChanged() {
    const labels = window.TifMrcViewPro.labels;
    if (!view || canvas3d.hidden || !labels || labels.token() !== S.token) return;
    view.setColorTable(labels.colorTable());
    if (surfaces) showObject(view.selected);
  }

  // Adoptable control sections for unified Figure Studio (`figure.js`) — zero duplicate DOM or listeners!
  const adoptedHomes = new Map();
  function adopt(hostMap) {
    for (const [id, host] of Object.entries(hostMap || {})) {
      const el = $(id);
      if (!el || !host) continue;
      if (!adoptedHomes.has(id)) adoptedHomes.set(id, { parent: el.parentElement, next: el.nextSibling });
      host.append(el);
    }
    syncRows();
  }
  function release() {
    for (const [id, home] of adoptedHomes.entries()) {
      const el = $(id);
      if (el && home.parent) home.parent.insertBefore(el, home.next || null);
    }
    adoptedHomes.clear();
    syncRows();
  }

  /// Suspends the 3D viewport when switching back to 2D slice marking WITHOUT destroying
  /// `view`, `isoMesh`, loaded PDB, `molTransform`, `lastFitResult`, or camera!
  function suspend() {
    if (canvas3d.hidden) return;
    suspended = true;
    canvas3d.hidden = true;
    panel.hidden = true;
    if (S.info) requestRender();
  }

  /// Resumes a suspended 3D scene immediately, refreshing only stale labels/recoloring.
  async function resume() {
    if (!suspended || !view || shownToken !== S.token) return false;
    suspended = false;
    canvas3d.hidden = false;
    panel.hidden = panel.classList.contains("vp-figure");
    view.draw();
    if (surfStale) {
      await loadLabels();
      if (view.settings.mode === 3) {
        await loadSurfaces();
        if (isoMesh && $("vp-iso-color").value === "labels") await recolorIsoMesh();
      }
    }
    return true;
  }

  /// Builds a canonical `tmv.figure.v2` (`rev: 2`) spec capturing physical camera, threshold, color, molecule & locks.
  function captureSpec(extra = {}) {
    const FS = window.TifMrcViewPro.figureSpec;
    const apix = currentPixelSizeA() || [1, 1, 1];
    const dims = S.info ? [S.info.width, S.info.height, S.info.sizeZ] : [1, 1, 1];
    const ext = view ? view.extent() : [1, 1, 1];
    const camPhys = view && FS
      ? FS.cameraToPhysical({ yaw: view.yaw, pitch: view.pitch, dist: view.dist, target: view.target, zScale: view.settings.zScale }, dims, apix, ext)
      : {};
    const meta = isoMesh && isoToken === S.token ? isoMesh.meta : null;
    const spec = {
      source: {
        path: S.info ? S.info.path : "",
        dims,
        apixA: apix,
        originA: (meta && meta.mrcOriginA) || [0, 0, 0],
        stats: meta ? { rawMean: meta.rawMean, rawStd: meta.rawStd, mean: meta.mean, std: meta.std } : {},
      },
      surface: {
        enabled: $("vp-iso-on").checked,
        threshold: {
          mode: extra.thresholdMode || (isoLevelOverride !== null ? "level" : isoVolumeFracOverride !== null ? "volume" : "sigma"),
          sigma: meta ? meta.sigma : (parseFloat($("vp-iso-sigma").value) || 1.5),
          level: meta ? meta.level : isoLevelOverride,
          requestedLevel: meta ? meta.requestedLevel : isoLevelOverride,
          volumeFrac: meta ? meta.volumeFrac : isoVolumeFracOverride,
          invert: !!(view && view.settings.invert),
        },
        smoothSigma: parseFloat($("vp-iso-smooth").value) || 0,
        stride: meta ? meta.stride : 1,
        cap: $("vp-iso-cap").checked,
        dust: isoDustFilter,
      },
      color: {
        mode: $("vp-iso-color").value,
        zoneRadiusA: parseFloat($("vp-iso-zrad").value) || 18,
        colormap: $("vp-iso-cmap").value || "viridis",
        scalarVolumePath: scalarVolPath || null,
        scalarRange: (meta && meta.scalarRange) || scalarVolRange,
        otherRgb: (meta && meta.otherRgb) || [214, 210, 202],
        zones: meta ? meta.zones : [],
      },
      molecule: molecules && molToken === S.token ? {
        path: molPath,
        repr: molRepr,
        colorMode: molColorMode,
        radiusA: molRadius,
        transformA: molTransform,
        fit: lastFitResult,
      } : null,
      camera: camPhys,
      clip: { zMin: parseFloat($("vp-clip-z0").value) || 0, zMax: parseFloat($("vp-clip-z1").value) || 1 },
      slice: { enabled: !!(view && view.settings.showSlice), position: view ? view.settings.slice : 0.5 },
      style: extra.style || { preset: "soft", fig: (view && view.settings.fig) || {} },
      annotations: extra.annotations || { scaleBar: true, legend: true, triad: true, transparentBg: false },
      output: extra.output || { kind: "single", longSidePx: 3600, crop: true, supersample: 2 },
      locks: extra.locks || { camera: false, threshold: false, appearance: false },
      provenance: {
        savedAt: new Date().toISOString(),
        ...(extra.provenance || {}),
      },
    };
    return FS ? FS.buildFigureSpec(spec) : spec;
  }

  /// Applies a normalized `tmv.figure.v2` spec transactionally (camera, threshold mode, style, clip, color, molecule).
  async function applySpec(rawSpec, opts = {}) {
    const FS = window.TifMrcViewPro.figureSpec;
    const { spec, warnings } = FS ? FS.normalizeSpec(rawSpec) : { spec: rawSpec, warnings: [] };
    if (!view || !view.vol) return { warnings };
    const applyCam = opts.camera !== false;
    const applyThr = opts.threshold !== false;
    const applyStyle = opts.appearance !== false;

    if (applyStyle && spec.clip) {
      $("vp-clip-z0").value = String(spec.clip.zMin ?? 0);
      $("vp-clip-z1").value = String(spec.clip.zMax ?? 1);
      syncClip();
    }
    if (applyStyle && spec.surface && spec.surface.cap !== undefined) {
      $("vp-iso-cap").checked = !!spec.surface.cap;
    }
    if (applyStyle && spec.surface && Number.isFinite(spec.surface.smoothSigma)) {
      $("vp-iso-smooth").value = String(spec.surface.smoothSigma);
      $("vp-iso-smooth-val").textContent = spec.surface.smoothSigma.toFixed(2);
    }
    if (applyStyle && spec.color && spec.color.mode) {
      if (["uniform", "labels", "pdb", "height", "radial", "volume"].includes(spec.color.mode)) {
        $("vp-iso-color").value = spec.color.mode;
      }
      if (Number.isFinite(spec.color.zoneRadiusA)) $("vp-iso-zrad").value = String(spec.color.zoneRadiusA);
      if (spec.color.colormap) {
        $("vp-iso-cmap").value = spec.color.colormap;
        if (view.scene) view.scene.setColormap(spec.color.colormap);
      }
    }
    if (applyThr && spec.surface && spec.surface.threshold) {
      const th = spec.surface.threshold;
      const mode = opts.thresholdMode || th.mode || "sigma";
      if (th.invert !== undefined) {
        view.settings.invert = !!th.invert;
        $("vp-inv").checked = !!th.invert;
      }
      isoLevelOverride = null;
      isoVolumeFracOverride = null;
      if (mode === "level" && Number.isFinite(th.level)) {
        isoLevelOverride = th.level;
      } else if (mode === "volume" && Number.isFinite(th.volumeFrac) && th.volumeFrac > 0) {
        isoVolumeFracOverride = th.volumeFrac;
      } else if (Number.isFinite(th.sigma)) {
        $("vp-iso-sigma").value = String(Math.max(0.2, Math.min(4.5, th.sigma)));
        $("vp-iso-sigma-val").textContent = th.sigma.toFixed(2);
      }
      await loadIsoMesh(1);
    }
    if (applyCam && spec.camera && FS) {
      const apix = currentPixelSizeA() || [1, 1, 1];
      const dims = S.info ? [S.info.width, S.info.height, S.info.sizeZ] : [1, 1, 1];
      const ext = view.extent();
      if (Number.isFinite(spec.camera.zScale)) {
        view.settings.zScale = spec.camera.zScale;
        $("vp-z").value = String(spec.camera.zScale);
      }
      if (spec.camera.legacyDist !== undefined && spec.camera.legacyDist !== null) {
        view.yaw = spec.camera.yaw ?? view.yaw;
        view.pitch = spec.camera.pitch ?? view.pitch;
        view.dist = spec.camera.legacyDist;
        if (Array.isArray(spec.camera.legacyTarget)) view.target = spec.camera.legacyTarget.slice();
      } else {
        const c = FS.physicalToCamera(spec.camera, dims, apix, ext);
        view.yaw = c.yaw;
        view.pitch = c.pitch;
        view.dist = c.dist;
        view.target = c.target;
      }
      view.draw();
    }
    if (opts.molecule !== false && spec.molecule && spec.molecule.path && !molPath) {
      molRepr = spec.molecule.repr || "cartoon";
      molColorMode = spec.molecule.colorMode || "chain";
      molTransform = spec.molecule.transformA || null;
      $("vp-pdb-repr").value = molRepr;
      $("vp-pdb-color").value = molColorMode;
      await loadMoleculePath(spec.molecule.path, true).catch(() => {});
    }
    bumpSceneRev();
    return { spec, warnings };
  }

  /// Figure mode (figure.js): the surfaces drawn with `fig` settings and the
  /// parallel projection, the expert 3D panel put away; null leaves it.
  function setFigure(fig) {
    if (!view) return;
    view.settings.fig = fig;
    view.settings.ortho = !!fig;
    panel.classList.toggle("vp-figure", !!fig);
    if (fig) panel.hidden = true;
    else if (!canvas3d.hidden) panel.hidden = false;
    view.draw();
  }

  window.TifMrcViewPro.volume = {
    open, close, suspend, resume, adopt, release,
    openSurfaces, parseVolume, labelsChanged, materialsChanged,
    setFigure, exportMesh, loadIsoMesh, recolorIsoMesh,
    captureSpec, applySpec,
    sceneRev: () => sceneRev,
    isBusy: () => isoBusy,
    isSuspended: () => suspended,
    clearGlassOverride: () => {
      if (view) view.settings.glassOpacity = null;
      $("vp-iso-glass").value = "0";
      $("vp-iso-glass-val").textContent = "自动";
    },
    setColorMode: async (m) => {
      $("vp-iso-color").value = m;
      syncRows();
      await recolorIsoMesh();
    },
    view: () => view,
    isOpen: () => !canvas3d.hidden,
    canvas: canvas3d,
    /** Publication 3D scene is ready (requested layers ready and not mid-stride-1 extraction). */
    surfacesReady: () => {
      if (!view || view.settings.mode !== 3) return false;
      const segOk = !!(surfaces && surfToken === S.token && !surfStale);
      const isoOk = !!(isoMesh && isoToken === S.token);
      const molOk = !!(molecules && molToken === S.token);
      return segOk || isoOk || molOk;
    },
    /** Objects hidden in 3D only. */
    hiddenObjects: () => hiddenObjects.size,
    showAll: () => { hiddenObjects.clear(); showObject(-1); },
    mesh: () => surfaces,
    isoMesh: () => (isoToken === S.token ? isoMesh : null),
    isoDustFilter: () => isoDustFilter,
    molecules: () => (molToken === S.token ? molecules : null),
    /** Hides segmentation objects of fewer than `n` pixels (0 = none), and syncs iso dust slider if raw-density iso is active. */
    setDust: (n) => {
      dust = n;
      if (view) {
        view.segCacheKey = `${n}:${hiddenObjects.size}`;
        if (view.scene) view.scene.shadowAtlas.invalidate();
        showObject(-1);
      }
    },
    setIsoDustFrac: (frac) => {
      $("vp-iso-dust").value = String(frac);
      applyIsoDustSlider();
    },
    setSigma: (s, preview = false) => {
      isoLevelOverride = null;
      isoVolumeFracOverride = null;
      $("vp-iso-sigma").value = String(s);
      $("vp-iso-sigma-val").textContent = Number(s).toFixed(2);
      loadIsoMesh(preview ? 2 : 1);
    },
    provenance: () => captureSpec(),
    status: (t) => status(t),
  };
})();
