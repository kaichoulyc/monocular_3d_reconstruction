const vertex = `#version 300 es
precision highp float;
layout(location=0) in vec3 center;
layout(location=1) in vec3 scale;
layout(location=2) in vec4 rgba;
layout(location=3) in vec4 encodedQ;
uniform vec2 frame;
uniform vec2 pan;
uniform vec3 ndcToCamera;
uniform mat3 worldToCamera;
uniform float focusDepth;
uniform float focal;
out vec2 local;
out vec4 color;

void main() {
  vec3 focus = vec3(0., 0., focusDepth);
  vec3 point = worldToCamera * (center * ndcToCamera - focus) + focus;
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

  float a = dot(px, px) + .3;
  float b = dot(px, py);
  float d = dot(py, py) + .3;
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
  color = rgba;
}`;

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
export const TILT_COVERAGE = 0.2;
export const MIN_ZOOM = 0.5;
export const MAX_ZOOM = 4;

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
    const program = gl.createProgram();
    const vert = shader(gl, gl.VERTEX_SHADER, vertex);
    const frag = shader(gl, gl.FRAGMENT_SHADER, fragment);
    gl.attachShader(program, vert);
    gl.attachShader(program, frag);
    gl.linkProgram(program);
    gl.deleteShader(vert);
    gl.deleteShader(frag);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    this.uniforms = Object.fromEntries(["frame", "pan", "ndcToCamera", "worldToCamera", "focusDepth", "focal"].map(
      name => [name, gl.getUniformLocation(program, name)],
    ));
    this.buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
    for (const [location, size, type, normalized, offset] of [
      [0, 3, gl.FLOAT, false, 0], [1, 3, gl.FLOAT, false, 12],
      [2, 4, gl.UNSIGNED_BYTE, true, 24], [3, 4, gl.UNSIGNED_BYTE, true, 28],
    ]) {
      gl.enableVertexAttribArray(location);
      gl.vertexAttribPointer(location, size, type, normalized, 32, offset);
      gl.vertexAttribDivisor(location, 1);
    }
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    this.angles = [0, 0];
    this.zoom = 1;
    this.pan = [0, 0];
    this.pointers = new Map();
    this.pinch = undefined;
    this.exporting = null;
    new ResizeObserver(() => {
      if (!this.exporting && this.scene && canvas.clientWidth && canvas.clientHeight) this.look(...this.angles);
    }).observe(canvas);
    canvas.addEventListener("webglcontextlost", event => {
      event.preventDefault();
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

  setScene(scene, data) {
    if (!Number.isSafeInteger(scene.splats) || scene.splats <= 0 ||
        data.byteLength !== scene.splats * 32 ||
        ![scene.width, scene.height, scene.focal, scene.depth].every(x => Number.isFinite(x) && x > 0)) {
      throw new Error("The scene data is incomplete.");
    }
    this.gl.bindBuffer(this.gl.ARRAY_BUFFER, this.buffer);
    this.gl.bufferData(this.gl.ARRAY_BUFFER, data, this.gl.STATIC_DRAW);
    this.scene = scene;
    this.frame.style.setProperty("--scene-aspect", String(scene.width / scene.height));
    this.focusDepth = centerDepth(scene, data);
    this.reset();
  }

  look(yaw, pitch) {
    const { clientWidth: width, clientHeight: height } = this.canvas;
    const focal = this.scene.focal * fitScale(this.scene, width, height);
    this.angles = clampTilt(yaw, pitch, width, height, focal);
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
    this.exporting = { width, height, clearColor, savedAngles: [...this.angles] };
  }

  setExportAngles(angles) {
    this.angles = [...angles];
    this.draw();
  }

  endExport() {
    if (!this.exporting) return;
    this.angles = this.exporting.savedAngles;
    this.exporting = null;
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
    const ratio = Math.min(window.devicePixelRatio, 1.5);
    const width = exportState ? exportState.width : Math.max(1, Math.round(canvas.clientWidth * ratio));
    const height = exportState ? exportState.height : Math.max(1, Math.round(canvas.clientHeight * ratio));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const fit = fitScale(scene, width, height);
    const u = this.uniforms;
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
    gl.uniform1f(u.focusDepth, this.focusDepth);
    gl.uniform1f(u.focal, scene.focal * fit * this.zoom);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, scene.splats);
  }
}
