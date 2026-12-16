const vertex = `#version 300 es
precision highp float;
layout(location=0) in vec3 center;
layout(location=1) in vec3 scale;
layout(location=2) in vec4 rgba;
layout(location=3) in vec4 encodedQ;
uniform vec2 frame;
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
  vec2 pixel = point.xy * projection + ellipse;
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

const MAX_TILT = Math.PI / 40;

function fitScale(scene, width, height) {
  return Math.min(width / scene.width, height / scene.height);
}

function angleDelta(current, initial) {
  return ((current - initial + 540) % 360) - 180;
}

export class SplatViewer {
  constructor(canvas, onIssue) {
    this.canvas = canvas;
    this.frame = canvas.parentElement;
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
    this.uniforms = Object.fromEntries(["frame", "ndcToCamera", "worldToCamera", "focusDepth", "focal"].map(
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
    new ResizeObserver(() => {
      if (this.scene && canvas.clientWidth && canvas.clientHeight) this.look(...this.angles);
    }).observe(canvas);
    canvas.addEventListener("webglcontextlost", event => {
      event.preventDefault();
      onIssue("The 3D graphics context was lost. Reload the page to restore it.");
    });

    canvas.addEventListener("pointerdown", event => {
      if (!event.isPrimary || event.button !== 0) return;
      canvas.setPointerCapture(event.pointerId);
      this.drag = { x: event.clientX, y: event.clientY, angles: [...this.angles] };
    });
    canvas.addEventListener("pointermove", event => {
      const drag = this.drag;
      if (!drag || !event.isPrimary || !this.scene) return;
      const fit = fitScale(this.scene, canvas.clientWidth, canvas.clientHeight);
      const focal = this.scene.focal * fit * this.zoom;
      this.look(drag.angles[0] - Math.atan2(event.clientX - drag.x, focal),
                drag.angles[1] - Math.atan2(event.clientY - drag.y, focal));
    });
    canvas.addEventListener("lostpointercapture", () => {
      this.drag = undefined;
      this.motionReference = null;
    });
    canvas.addEventListener("wheel", event => {
      if (!this.scene) return;
      event.preventDefault();
      this.magnify(Math.exp(-event.deltaY * .001));
    }, { passive: false });
    canvas.addEventListener("keydown", event => {
      if (!this.scene) return;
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
    const coverage = Math.atan(.095 * Math.min(width, height) / focal);
    // Share one angular budget across both axes so a diagonal drag keeps the corners covered.
    const length = Math.hypot(yaw, pitch);
    const maximum = Math.min(MAX_TILT, coverage);
    const ratio = length > maximum ? maximum / length : 1;
    this.angles = [yaw * ratio, pitch * ratio];
    this.invalidate();
  }

  applyDeviceTilt(beta, gamma, screenAngle) {
    if (!this.scene || this.drag || this.canvas.hidden) return;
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

  setZoom(zoom) {
    this.zoom = Math.min(2, Math.max(1, zoom));
    this.frame.style.setProperty("--scene-scale", String(this.zoom));
    this.invalidate();
  }

  magnify(factor) {
    this.setZoom(this.zoom * factor);
  }

  reset() {
    this.motionReference = null;
    this.angles = [0, 0];
    this.setZoom(1);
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
    if (!scene || canvas.hidden || !canvas.clientWidth) return;
    const gl = this.gl;
    const ratio = Math.min(window.devicePixelRatio, 1.5);
    const width = Math.max(1, Math.round(canvas.clientWidth * ratio));
    const height = Math.max(1, Math.round(canvas.clientHeight * ratio));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const fit = fitScale(scene, width, height);
    const u = this.uniforms;
    gl.viewport(0, 0, width, height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform2f(u.frame, width, height);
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
