function buildVertexShader(is360) {
  const inputHeader = is360
    ? `layout(location=0) in uint sortIndex;
uniform highp usampler2D splatTex;
uniform uint texWidth;
uniform uint subjectSplats;

vec4 unpackU8(uint packedVal) {
  return vec4(
    float(packedVal & 0xFFu),
    float((packedVal >> 8u) & 0xFFu),
    float((packedVal >> 16u) & 0xFFu),
    float((packedVal >> 24u) & 0xFFu)
  ) / 255.0;
}`
    : `layout(location=0) in vec3 center;
layout(location=1) in vec3 scale;
layout(location=2) in vec4 rgba;
layout(location=3) in vec4 encodedQ;`;

  const fetchBody = is360
    ? `uint texelIdx = 2u * sortIndex;
  ivec2 uv0 = ivec2(int(texelIdx % texWidth), int(texelIdx / texWidth));
  uvec4 t0 = texelFetch(splatTex, uv0, 0);
  uvec4 t1 = texelFetch(splatTex, ivec2(uv0.x + 1, uv0.y), 0);
  vec3 center = uintBitsToFloat(t0.xyz);
  vec3 scale = vec3(uintBitsToFloat(t0.w), uintBitsToFloat(t1.x), uintBitsToFloat(t1.y));
  vec4 rgba = unpackU8(t1.z);
  vec4 encodedQ = unpackU8(t1.w);
  float isBackground = sortIndex >= subjectSplats ? 1.0 : 0.0;`
    : `float isBackground = 0.0;`;

  return `#version 300 es
precision highp float;
${inputHeader}
uniform vec2 frame;
uniform vec2 pan;
uniform vec3 ndcToCamera;
uniform mat3 worldToCamera;
uniform vec3 focusCenter;
uniform float focal;
uniform float bgAlpha;
out vec2 local;
out vec4 color;

void main() {
  ${fetchBody}
  vec3 point = worldToCamera * (center * ndcToCamera - focusCenter) + focusCenter;
  if (point.z < .0001) {
    gl_Position = vec4(2., 2., 2., 1.);
    return;
  }

  // The packed quaternion is ordered w, x, y, z.
  vec4 q = (encodedQ * 255. - 128.) / 127.;
  q = dot(q,q) < .0001 ? vec4(1.,0.,0.,0.) : normalize(q);
  float w = q.x, x = q.y, y = q.z, z = q.w;
  mat3 rotation = mat3(
    1.-2.*(y*y+z*z), 2.*(x*y+w*z), 2.*(x*z-w*y),
    2.*(x*y-w*z), 1.-2.*(x*x+z*z), 2.*(y*z+w*x),
    2.*(x*z+w*y), 2.*(y*z-w*x), 1.-2.*(x*x+y*y)
  );
  float projection = focal / point.z;
  vec3 dx = vec3(projection, 0., -projection * point.x / point.z);
  vec3 dy = vec3(0., projection, -projection * point.y / point.z);
  vec3 px = ((dx * worldToCamera) * ndcToCamera) * rotation * scale;
  vec3 py = ((dy * worldToCamera) * ndcToCamera) * rotation * scale;

  float a = dot(px, px) + .1;
  float b = dot(px, py);
  float d = dot(py, py) + .1;
  float halfTrace = .5 * (a+d);
  float radius = length(vec2(.5*(a-d), b));
  float major = halfTrace + radius;
  float minor = max(.1, halfTrace - radius);
  vec2 axis = abs(b) > 0.00001 ? normalize(vec2(b, major-a)) :
              (a >= d ? vec2(1.,0.) : vec2(0.,1.));

  vec2 corner = vec2((gl_VertexID & 1) == 0 ? -1. : 1.,
                     (gl_VertexID & 2) == 0 ? -1. : 1.);
  local = corner * 2.8;
  vec2 ellipse = axis * local.x * min(sqrt(major), 768.) +
                 vec2(-axis.y, axis.x) * local.y * min(sqrt(minor), 768.);
  vec2 pixel = point.xy * projection + pan + ellipse;
  gl_Position = vec4(pixel / frame * vec2(2., -2.), 0., 1.);
  color = vec4(rgba.rgb, rgba.a * (isBackground > 0.5 ? bgAlpha : 1.0));
}`;
}

const fragment = `#version 300 es
precision mediump float;
in vec2 local;
in vec4 color;
out vec4 pixel;

void main() {
  float alpha = color.a * exp(-.5 * dot(local, local));
  if (alpha < .006) discard;
  pixel = vec4(color.rgb * alpha, alpha);
}`;

function shader(gl, type, source) {
  const value = gl.createShader(type);
  gl.shaderSource(value, source);
  gl.compileShader(value);
  if (!gl.getShaderParameter(value, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(value));
  return value;
}

function linkProgram(gl, vertexSource, uniformNames) {
  const program = gl.createProgram();
  const vert = shader(gl, gl.VERTEX_SHADER, vertexSource);
  const frag = shader(gl, gl.FRAGMENT_SHADER, fragment);
  gl.attachShader(program, vert);
  gl.attachShader(program, frag);
  gl.linkProgram(program);
  gl.deleteShader(vert);
  gl.deleteShader(frag);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
  const uniforms = Object.fromEntries(
    uniformNames.map(name => [name, gl.getUniformLocation(program, name)]),
  );
  return { program, uniforms };
}

// Favor the opaque surface on the original center ray.
export function centerDepth(scene, data) {
  const view = new DataView(data);
  const stride = Math.max(1, Math.floor(scene.splats / 150_000));
  const samples = [];
  let weight = 0;
  for (let index = 0; index < scene.splats; index += stride) {
    const offset = index * 32;
    const alpha = view.getUint8(offset + 27);
    if (alpha < 64) continue;
    const depth = view.getFloat32(offset + 8, true);
    if (!Number.isFinite(depth) || depth <= 0) continue;
    const radius = Math.hypot(view.getFloat32(offset, true), view.getFloat32(offset + 4, true)) / depth;
    if (radius >= .085) continue;
    const contribution = alpha * (1 - radius / .085);
    samples.push({ depth, contribution });
    weight += contribution;
  }
  samples.sort((a, b) => a.depth - b.depth);
  let cumulative = 0;
  for (const sample of samples) {
    cumulative += sample.contribution;
    if (cumulative >= weight * .35) return sample.depth;
  }
  return scene.depth;
}

export const MAX_TILT = Math.PI / 20;
export const MAX_ORBIT_PITCH = (75 * Math.PI) / 180;
export const TILT_COVERAGE = 0.2;
export const MIN_ZOOM = 0.5;
export const MAX_ZOOM = 4;

const BG_FADE_START = (75 * Math.PI) / 180;
const BG_FADE_END = (105 * Math.PI) / 180;
const SORT_BUCKETS = 65536;
const SPLAT_TEX_WIDTH = 2048;
const SORT_DIR_DOT_THRESHOLD = Math.cos(0.025);

const sortCounts = new Uint32Array(SORT_BUCKETS);
let sortKeys = new Uint16Array(0);

export function clampZoom(zoom) {
  return Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, zoom));
}

export function clampPan(panX, panY, zoom) {
  const maxPan = Math.max(0, (zoom - 1) * 0.5);
  if (maxPan === 0) return [0, 0];
  return [
    Math.min(maxPan, Math.max(-maxPan, panX)),
    Math.min(maxPan, Math.max(-maxPan, panY)),
  ];
}

export function zoomAroundPoint(panX, panY, zoom, factor, anchorX = 0, anchorY = 0) {
  const nextZoom = clampZoom(zoom * factor);
  const scale = zoom > 0 ? nextZoom / zoom : 1;
  const nextPanX = anchorX - (anchorX - panX) * scale;
  const nextPanY = anchorY - (anchorY - panY) * scale;
  return { zoom: nextZoom, pan: clampPan(nextPanX, nextPanY, nextZoom) };
}

export function maxTiltAngle(width, height, focal) {
  const coverage = Math.atan((TILT_COVERAGE * Math.min(width, height)) / focal);
  return Math.min(MAX_TILT, coverage);
}

export function clampTilt(yaw, pitch, width, height, focal) {
  // Share one angular budget across both axes so a diagonal drag keeps the corners covered.
  const length = Math.hypot(yaw, pitch);
  const maximum = maxTiltAngle(width, height, focal);
  const ratio = length > maximum ? maximum / length : 1;
  return [yaw * ratio, pitch * ratio];
}

export function clampOrbitAngles(yaw, pitch, orbitMode, width, height, focal) {
  if (orbitMode === "360") {
    const safeYaw = Number.isFinite(yaw) ? yaw : 0;
    const safePitch = Number.isFinite(pitch) ? pitch : 0;
    return [safeYaw, Math.min(MAX_ORBIT_PITCH, Math.max(-MAX_ORBIT_PITCH, safePitch))];
  }
  return clampTilt(yaw, pitch, width, height, focal);
}

export function bgFadeAlpha(yaw) {
  if (!Number.isFinite(yaw)) return 1;
  const twoPi = Math.PI * 2;
  const wrapped = (((yaw + Math.PI) % twoPi) + twoPi) % twoPi - Math.PI;
  const absYaw = Math.abs(wrapped);
  if (absYaw <= BG_FADE_START) return 1;
  if (absYaw >= BG_FADE_END) return 0;
  const t = (absYaw - BG_FADE_START) / (BG_FADE_END - BG_FADE_START);
  return 1 - t * t * (3 - 2 * t);
}

export function activeSplatCount(scene, showBackground, yaw) {
  if (!scene || !Number.isFinite(scene.splats) || scene.splats <= 0) return 0;
  const total = Math.floor(scene.splats);
  if (scene.orbit_mode !== "360") return total;
  if (showBackground && bgFadeAlpha(yaw) > 0) return total;
  if (!Number.isFinite(scene.subject_splats)) return total;
  return Math.min(total, Math.max(1, Math.floor(scene.subject_splats)));
}

export function countingSortSplats(positions, activeCount, viewDir, orderOut) {
  const count = Math.max(0, Math.min(activeCount | 0, Math.floor(positions.length / 3)));
  const out = orderOut ?? new Uint32Array(count);
  if (count === 0) return out;

  const vx = viewDir[0];
  const vy = viewDir[1];
  const vz = viewDir[2];
  let minD = Infinity;
  let maxD = -Infinity;
  for (let i = 0; i < count; i += 1) {
    const base = i * 3;
    const d = vx * positions[base] + vy * positions[base + 1] + vz * positions[base + 2];
    if (d < minD) minD = d;
    if (d > maxD) maxD = d;
  }

  if (!(maxD > minD)) {
    for (let i = 0; i < count; i += 1) out[i] = i;
    return out;
  }

  if (sortKeys.length < count) sortKeys = new Uint16Array(count);
  sortCounts.fill(0);
  const scale = (SORT_BUCKETS - 1) / (maxD - minD);
  for (let i = 0; i < count; i += 1) {
    const base = i * 3;
    const d = vx * positions[base] + vy * positions[base + 1] + vz * positions[base + 2];
    let bucket = ((maxD - d) * scale) | 0;
    if (bucket < 0) bucket = 0;
    else if (bucket >= SORT_BUCKETS) bucket = SORT_BUCKETS - 1;
    sortKeys[i] = bucket;
    sortCounts[bucket] += 1;
  }

  let offset = 0;
  for (let b = 0; b < SORT_BUCKETS; b += 1) {
    const c = sortCounts[b];
    sortCounts[b] = offset;
    offset += c;
  }

  for (let i = 0; i < count; i += 1) {
    const bucket = sortKeys[i];
    out[sortCounts[bucket]] = i;
    sortCounts[bucket] += 1;
  }

  return out;
}

function viewDirection(yaw, pitch) {
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const cx = Math.cos(pitch);
  const sx = Math.sin(pitch);
  return [cx * sy, sx, cx * cy];
}

function viewDirChanged(a, b) {
  const dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  return dot < SORT_DIR_DOT_THRESHOLD;
}

function fitScale(scene, width, height) {
  return Math.min(width / scene.width, height / scene.height);
}

function angleDelta(current, initial) {
  return ((current - initial + 540) % 360) - 180;
}

export class SplatViewer {
  constructor(canvas, onIssue, onViewChange = () => {}) {
    this.canvas = canvas;
    this.frame = canvas.parentElement;
    this.onViewChange = onViewChange;
    this.gl = canvas.getContext("webgl2", {
      alpha: true, premultipliedAlpha: true, antialias: false, depth: false,
    });
    if (!this.gl) throw new Error("This browser needs WebGL 2 to show the 3D scene.");
    const gl = this.gl;
    const baseUniforms = [
      "frame", "pan", "ndcToCamera", "worldToCamera", "focusCenter", "focal", "bgAlpha",
    ];
    this.tiltPipeline = linkProgram(gl, buildVertexShader(false), baseUniforms);
    this.orbitPipeline = null;
    this.tiltVao = gl.createVertexArray();
    this.orbitVao = null;
    this.buffer = gl.createBuffer();
    gl.bindVertexArray(this.tiltVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
    for (const [location, size, type, normalized, offset] of [
      [0, 3, gl.FLOAT, false, 0], [1, 3, gl.FLOAT, false, 12],
      [2, 4, gl.UNSIGNED_BYTE, true, 24], [3, 4, gl.UNSIGNED_BYTE, true, 28],
    ]) {
      gl.enableVertexAttribArray(location);
      gl.vertexAttribPointer(location, size, type, normalized, 32, offset);
      gl.vertexAttribDivisor(location, 1);
    }
    gl.bindVertexArray(null);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    this.angles = [0, 0];
    this.zoom = 1;
    this.pan = [0, 0];
    this.orbitMode = "tilt";
    this.focusCenter = [0, 0, 1];
    this.showBackground = true;
    this.sceneGeneration = 0;
    this.sortEpoch = 0;
    this.inFlightEpoch = 0;
    this.sortWorker = null;
    this.sortWorkerFailed = false;
    this.sortInFlight = false;
    this.pendingSort = null;
    this.positions = null;
    this.sortOrder = null;
    this.sortIndexBuffer = null;
    this.splatTex = null;
    this.texWidth = SPLAT_TEX_WIDTH;
    this.sortedActiveCount = 0;
    this.sortedViewDir = [0, 0, 1];
    this.pointers = new Map();
    this.pinch = undefined;
    this.exporting = null;
    new ResizeObserver(() => {
      if (!this.exporting && this.scene && canvas.clientWidth && canvas.clientHeight) this.look(...this.angles);
    }).observe(canvas);
    canvas.addEventListener("webglcontextlost", event => {
      event.preventDefault();
      this.sortEpoch += 1;
      this.inFlightEpoch = 0;
      this.sortInFlight = false;
      this.pendingSort = null;
      onIssue("The 3D graphics context was lost. Reload the page to restore it.");
    });
    canvas.addEventListener("contextmenu", event => event.preventDefault());

    canvas.addEventListener("pointerdown", event => {
      if (this.exporting) return;
      this.pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
      canvas.setPointerCapture(event.pointerId);
      if (this.pointers.size === 2) {
        this.drag = undefined;
        const [a, b] = [...this.pointers.values()];
        this.pinch = {
          distance: Math.hypot(b.x - a.x, b.y - a.y),
          midX: (a.x + b.x) / 2,
          midY: (a.y + b.y) / 2,
        };
        return;
      }
      if (!event.isPrimary) return;
      if (event.button === 2 || event.button === 1 || (event.button === 0 && event.shiftKey)) {
        this.drag = { mode: "pan", pointerId: event.pointerId, x: event.clientX, y: event.clientY, pan: [...this.pan] };
      } else if (event.button === 0) {
        this.drag = { mode: "tilt", pointerId: event.pointerId, x: event.clientX, y: event.clientY, angles: [...this.angles] };
      }
    });
    canvas.addEventListener("pointermove", event => {
      if (this.exporting) return;
      if (this.pointers.has(event.pointerId)) {
        this.pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
      }
      if (this.pointers.size === 2 && this.pinch && this.scene) {
        const [a, b] = [...this.pointers.values()];
        const distance = Math.hypot(b.x - a.x, b.y - a.y);
        const midX = (a.x + b.x) / 2;
        const midY = (a.y + b.y) / 2;
        const rect = canvas.getBoundingClientRect();
        const factor = this.pinch.distance > 0 && distance > 0 ? distance / this.pinch.distance : 1;
        const anchorX = rect.width ? (midX - rect.left) / rect.width - 0.5 : 0;
        const anchorY = rect.height ? (midY - rect.top) / rect.height - 0.5 : 0;
        const next = zoomAroundPoint(this.pan[0], this.pan[1], this.zoom, factor, anchorX, anchorY);
        const dx = rect.width ? (midX - this.pinch.midX) / rect.width : 0;
        const dy = rect.height ? (midY - this.pinch.midY) / rect.height : 0;
        this.zoom = next.zoom;
        this.pan = clampPan(next.pan[0] + dx, next.pan[1] + dy, this.zoom);
        this.pinch = { distance, midX, midY };
        this.applyView();
        return;
      }
      const drag = this.drag;
      if (!drag || drag.pointerId !== event.pointerId || !this.scene) return;
      if (drag.mode === "pan") {
        if (!canvas.clientWidth || !canvas.clientHeight) return;
        this.pan = clampPan(
          drag.pan[0] + (event.clientX - drag.x) / canvas.clientWidth,
          drag.pan[1] + (event.clientY - drag.y) / canvas.clientHeight,
          this.zoom,
        );
        this.applyView();
        return;
      }
      if (this.orbitMode === "360") {
        const yawScale = (Math.PI * 2) / Math.max(240, canvas.clientWidth * this.zoom);
        const pitchScale = Math.PI / Math.max(240, canvas.clientHeight * this.zoom);
        this.look(
          drag.angles[0] - (event.clientX - drag.x) * yawScale,
          drag.angles[1] - (event.clientY - drag.y) * pitchScale,
        );
        return;
      }
      const fit = fitScale(this.scene, canvas.clientWidth, canvas.clientHeight);
      const focal = this.scene.focal * fit * this.zoom;
      this.look(drag.angles[0] - Math.atan2(event.clientX - drag.x, focal),
                drag.angles[1] - Math.atan2(event.clientY - drag.y, focal));
    });
    const endPointer = event => {
      this.pointers.delete(event.pointerId);
      if (this.pointers.size < 2) this.pinch = undefined;
      if (this.drag?.pointerId === event.pointerId || !this.pointers.size) {
        this.drag = undefined;
        this.motionReference = null;
      }
    };
    canvas.addEventListener("pointerup", endPointer);
    canvas.addEventListener("pointercancel", endPointer);
    canvas.addEventListener("lostpointercapture", endPointer);
    canvas.addEventListener("wheel", event => {
      if (!this.scene || this.exporting) return;
      event.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const anchorX = rect.width ? (event.clientX - rect.left) / rect.width - 0.5 : 0;
      const anchorY = rect.height ? (event.clientY - rect.top) / rect.height - 0.5 : 0;
      this.magnify(Math.exp(-event.deltaY * .001), anchorX, anchorY);
    }, { passive: false });
    canvas.addEventListener("keydown", event => {
      if (!this.scene || this.exporting) return;
      const step = Math.PI / 90;
      switch (event.key) {
        case "ArrowLeft": this.look(this.angles[0] - step, this.angles[1]); break;
        case "ArrowRight": this.look(this.angles[0] + step, this.angles[1]); break;
        case "ArrowUp": this.look(this.angles[0], this.angles[1] - step); break;
        case "ArrowDown": this.look(this.angles[0], this.angles[1] + step); break;
        case "+": case "=": this.magnify(1.1); break;
        case "-": this.magnify(1 / 1.1); break;
        case "Home": this.reset(); break;
        default: return;
      }
      event.preventDefault();
    });
  }

  ensureOrbitPipeline() {
    if (this.orbitPipeline) return;
    const gl = this.gl;
    this.orbitPipeline = linkProgram(gl, buildVertexShader(true), [
      "splatTex", "texWidth", "subjectSplats",
      "frame", "pan", "ndcToCamera", "worldToCamera", "focusCenter", "focal", "bgAlpha",
    ]);
    this.orbitVao = gl.createVertexArray();
    this.sortIndexBuffer = gl.createBuffer();
    this.splatTex = gl.createTexture();
    gl.bindVertexArray(this.orbitVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.sortIndexBuffer);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribIPointer(0, 1, gl.UNSIGNED_INT, 0, 0);
    gl.vertexAttribDivisor(0, 1);
    gl.bindVertexArray(null);
    gl.bindTexture(gl.TEXTURE_2D, this.splatTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  }

  ensureSortWorker() {
    if (this.sortWorkerFailed || this.sortWorker || typeof Worker === "undefined") {
      return this.sortWorkerFailed ? null : this.sortWorker;
    }
    try {
      const worker = new Worker(new URL("./sort_worker.js", import.meta.url), { type: "module" });
      worker.onmessage = event => {
        const msg = event.data;
        if (msg?.epoch !== this.inFlightEpoch) return;
        this.sortInFlight = false;
        if (msg?.type === "sorted" && msg.generation === this.sceneGeneration &&
            msg.epoch === this.sortEpoch && this.orbitMode === "360" && !this.exporting) {
          this.uploadSortOrder(msg.order, msg.activeCount, msg.viewDir);
          this.invalidate();
        }
        const next = this.pendingSort;
        this.pendingSort = null;
        if (next && next.generation === this.sceneGeneration && this.orbitMode === "360" &&
            !this.exporting &&
            (next.activeCount !== this.sortedActiveCount || viewDirChanged(next.viewDir, this.sortedViewDir))) {
          this.dispatchWorkerSort(next.viewDir, next.activeCount);
        }
      };
      worker.onerror = () => {
        this.sortWorkerFailed = true;
        this.sortWorker = null;
        this.sortInFlight = false;
        this.inFlightEpoch = 0;
        this.pendingSort = null;
        worker.terminate?.();
        if (this.orbitMode === "360" && !this.exporting) {
          this.sortSync();
          this.invalidate();
        }
      };
      this.sortWorker = worker;
    } catch {
      this.sortWorker = null;
    }
    return this.sortWorker;
  }

  uploadSortOrder(orderSlice, activeCount, viewDir) {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.sortIndexBuffer);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, orderSlice);
    this.sortedActiveCount = activeCount;
    this.sortedViewDir = [...viewDir];
  }

  dispatchWorkerSort(viewDir, activeCount) {
    const worker = this.ensureSortWorker();
    if (!worker) {
      this.sortSync(viewDir, activeCount);
      return;
    }
    this.sortEpoch += 1;
    this.inFlightEpoch = this.sortEpoch;
    this.sortInFlight = true;
    worker.postMessage({
      type: "sort",
      generation: this.sceneGeneration,
      epoch: this.inFlightEpoch,
      activeCount,
      viewDir,
    });
  }

  requestSort(viewDir, activeCount) {
    if (!this.ensureSortWorker()) {
      this.sortSync(viewDir, activeCount);
      return;
    }
    if (this.sortInFlight) {
      this.pendingSort = {
        viewDir: [...viewDir],
        activeCount,
        generation: this.sceneGeneration,
      };
      return;
    }
    this.dispatchWorkerSort(viewDir, activeCount);
  }

  sortSync(viewDirOverride, activeCountOverride) {
    if (!this.scene || this.orbitMode !== "360" || !this.positions || !this.sortOrder) return;
    this.sortEpoch += 1;
    const viewDir = viewDirOverride ?? viewDirection(this.angles[0], this.angles[1]);
    const activeCount = activeCountOverride ?? activeSplatCount(
      this.scene,
      this.showBackground,
      this.angles[0],
    );
    countingSortSplats(this.positions, activeCount, viewDir, this.sortOrder);
    this.uploadSortOrder(this.sortOrder.subarray(0, activeCount), activeCount, viewDir);
  }

  setScene(scene, data) {
    if (!Number.isSafeInteger(scene.splats) || scene.splats <= 0 ||
        data.byteLength !== scene.splats * 32 ||
        ![scene.width, scene.height, scene.focal, scene.depth].every(x => Number.isFinite(x) && x > 0)) {
      throw new Error("The scene data is incomplete.");
    }
    const gl = this.gl;
    this.sceneGeneration += 1;
    this.sortEpoch += 1;
    this.inFlightEpoch = 0;
    this.sortInFlight = false;
    this.pendingSort = null;
    this.scene = scene;
    this.orbitMode = scene.orbit_mode === "360" ? "360" : "tilt";
    this.showBackground = true;
    this.frame.style.setProperty("--scene-aspect", String(scene.width / scene.height));
    this.focusDepth = centerDepth(scene, data);

    if (this.orbitMode === "360") {
      this.ensureOrbitPipeline();
      this.focusCenter = Array.isArray(scene.focus_center) &&
        scene.focus_center.length === 3 &&
        scene.focus_center.every(Number.isFinite)
        ? [...scene.focus_center]
        : [0, 0, this.focusDepth];

      const maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE) || SPLAT_TEX_WIDTH;
      const texWidth = maxTex >= 4096 ? 4096 : SPLAT_TEX_WIDTH;
      const texHeight = Math.ceil((scene.splats * 2) / texWidth);
      const padded = new Uint32Array(texWidth * texHeight * 4);
      padded.set(new Uint32Array(data));
      gl.bindTexture(gl.TEXTURE_2D, this.splatTex);
      gl.texImage2D(
        gl.TEXTURE_2D, 0, gl.RGBA32UI, texWidth, texHeight, 0,
        gl.RGBA_INTEGER, gl.UNSIGNED_INT, padded,
      );
      this.texWidth = texWidth;

      const rawFloats = new Float32Array(data);
      const sx = scene.width / (2 * scene.focal);
      const sy = scene.height / (2 * scene.focal);
      const positions = new Float32Array(scene.splats * 3);
      for (let i = 0; i < scene.splats; i += 1) {
        const src = i * 8;
        const dst = i * 3;
        positions[dst] = rawFloats[src] * sx;
        positions[dst + 1] = rawFloats[src + 1] * sy;
        positions[dst + 2] = rawFloats[src + 2];
      }
      this.positions = positions;
      this.sortOrder = new Uint32Array(scene.splats);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.sortIndexBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, scene.splats * 4, gl.DYNAMIC_DRAW);

      this.angles = [0, 0];
      const worker = this.ensureSortWorker();
      if (worker) {
        const copy = positions.slice();
        worker.postMessage({ type: "init", positions: copy }, [copy.buffer]);
      }
    } else {
      this.positions = null;
      this.sortOrder = null;
      this.sortedActiveCount = 0;
      this.focusCenter = [0, 0, this.focusDepth];
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    }

    this.reset();
  }

  setShowBackground(show) {
    this.showBackground = Boolean(show);
    if (!this.scene) return;
    if (this.orbitMode === "360") {
      this.pendingSort = null;
      this.sortSync();
    }
    this.invalidate();
  }

  look(yaw, pitch) {
    const { clientWidth: width, clientHeight: height } = this.canvas;
    const focal = this.scene.focal * fitScale(this.scene, width, height);
    this.angles = clampOrbitAngles(yaw, pitch, this.orbitMode, width, height, focal);
    this.invalidate();
  }

  applyDeviceTilt(beta, gamma, screenAngle) {
    if (!this.scene || this.drag || this.canvas.hidden || this.exporting) return;
    const reference = this.motionReference;
    if (!reference || reference.screenAngle !== screenAngle) {
      this.motionReference = { beta, gamma, screenAngle, angles: [...this.angles] };
      return;
    }
    const screenRadians = screenAngle * Math.PI / 180;
    const x = angleDelta(gamma, reference.gamma);
    const y = angleDelta(beta, reference.beta);
    const radians = Math.PI / 180 * .60;
    const yaw = reference.angles[0] + (Math.cos(screenRadians) * x + Math.sin(screenRadians) * y) * radians;
    const pitch = reference.angles[1] + (-Math.sin(screenRadians) * x + Math.cos(screenRadians) * y) * radians;
    const nextYaw = this.angles[0] + (yaw - this.angles[0]) * .28;
    const nextPitch = this.angles[1] + (pitch - this.angles[1]) * .28;
    if (Math.abs(nextYaw - this.angles[0]) + Math.abs(nextPitch - this.angles[1]) > .0008) {
      this.look(nextYaw, nextPitch);
    }
  }

  applyView() {
    this.onViewChange({
      zoom: this.zoom,
      pan: [...this.pan],
      minZoom: MIN_ZOOM,
      maxZoom: MAX_ZOOM,
    });
    this.invalidate();
  }

  setZoom(zoom, anchorX = 0, anchorY = 0) {
    const factor = this.zoom > 0 ? zoom / this.zoom : 1;
    const next = zoomAroundPoint(this.pan[0], this.pan[1], this.zoom, factor, anchorX, anchorY);
    this.zoom = next.zoom;
    this.pan = next.pan;
    this.applyView();
  }

  magnify(factor, anchorX = 0, anchorY = 0) {
    const next = zoomAroundPoint(this.pan[0], this.pan[1], this.zoom, factor, anchorX, anchorY);
    this.zoom = next.zoom;
    this.pan = next.pan;
    this.applyView();
  }

  panBy(dx, dy) {
    this.pan = clampPan(this.pan[0] + dx, this.pan[1] + dy, this.zoom);
    this.applyView();
  }

  resetZoom() {
    this.zoom = 1;
    this.pan = [0, 0];
    this.applyView();
  }

  reset() {
    this.motionReference = null;
    this.angles = [0, 0];
    this.zoom = 1;
    this.pan = [0, 0];
    if (this.orbitMode === "360") {
      this.pendingSort = null;
      this.sortSync([0, 0, 1], activeSplatCount(this.scene, this.showBackground, 0));
    }
    this.applyView();
  }

  maxTiltForSize(width, height) {
    if (!this.scene) return MAX_TILT;
    const focal = this.scene.focal * fitScale(this.scene, width, height);
    return maxTiltAngle(width, height, focal);
  }

  beginExport(width, height, clearColor = [0.063, 0.078, 0.071, 1]) {
    if (this.pending) {
      cancelAnimationFrame(this.pending);
      this.pending = 0;
    }
    this.pendingSort = null;
    this.sortEpoch += 1;
    this.exporting = { width, height, clearColor, savedAngles: [...this.angles] };
  }

  setExportAngles(angles) {
    this.angles = [...angles];
    if (this.orbitMode === "360") {
      this.sortSync();
    }
    this.draw();
  }

  endExport() {
    if (!this.exporting) return;
    this.angles = this.exporting.savedAngles;
    this.exporting = null;
    if (this.orbitMode === "360") {
      this.sortSync();
    }
    this.draw();
  }

  invalidate() {
    if (this.pending) return;
    this.pending = requestAnimationFrame(() => {
      this.pending = 0;
      this.draw();
    });
  }

  draw() {
    const scene = this.scene;
    const canvas = this.canvas;
    const exportState = this.exporting;
    if (!scene || (!exportState && (canvas.hidden || !canvas.clientWidth))) return;
    const gl = this.gl;
    const ratio = Math.min(window.devicePixelRatio, 2);
    const width = exportState ? exportState.width : Math.max(1, Math.round(canvas.clientWidth * ratio));
    const height = exportState ? exportState.height : Math.max(1, Math.round(canvas.clientHeight * ratio));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const fit = fitScale(scene, width, height);
    const is360 = this.orbitMode === "360";
    const pipeline = is360 ? this.orbitPipeline : this.tiltPipeline;
    const u = pipeline.uniforms;
    gl.useProgram(pipeline.program);
    gl.bindVertexArray(is360 ? this.orbitVao : this.tiltVao);
    gl.viewport(0, 0, width, height);
    const bg = exportState ? exportState.clearColor : [0, 0, 0, 0];
    gl.clearColor(bg[0], bg[1], bg[2], bg[3]);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform2f(u.frame, width, height);
    gl.uniform2f(u.pan, this.pan[0] * width, this.pan[1] * height);
    gl.uniform3f(u.ndcToCamera, scene.width / (2 * scene.focal), scene.height / (2 * scene.focal), 1);
    const [yaw, pitch] = this.angles;
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cx = Math.cos(pitch), sx = Math.sin(pitch);
    gl.uniformMatrix3fv(u.worldToCamera, false, [
      cy, -sx * sy, cx * sy,
      0, cx, sx,
      -sy, -sx * cy, cx * cy,
    ]);
    gl.uniform3fv(u.focusCenter, this.focusCenter);
    gl.uniform1f(u.focal, scene.focal * fit * this.zoom);

    if (is360) {
      const viewDir = [cx * sy, sx, cx * cy];
      const desiredCount = activeSplatCount(scene, this.showBackground, yaw);
      if (!exportState && (desiredCount !== this.sortedActiveCount || viewDirChanged(viewDir, this.sortedViewDir))) {
        this.requestSort(viewDir, desiredCount);
      }
      const bgAlpha = this.showBackground ? bgFadeAlpha(yaw) : 0;
      const subjectSplats = Number.isFinite(scene.subject_splats)
        ? Math.min(scene.splats, Math.max(1, Math.floor(scene.subject_splats)))
        : scene.splats;
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.splatTex);
      gl.uniform1i(u.splatTex, 0);
      gl.uniform1ui(u.texWidth, this.texWidth);
      gl.uniform1ui(u.subjectSplats, subjectSplats);
      gl.uniform1f(u.bgAlpha, bgAlpha);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.sortedActiveCount);
    } else {
      gl.uniform1f(u.bgAlpha, 1.0);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, scene.splats);
    }
    gl.bindVertexArray(null);
  }
}
