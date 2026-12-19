export const SPV1_HEADER_BYTES = 64;
export const MAX_TILT = Math.PI / 20;
export const MAX_ORBIT_PITCH = (75 * Math.PI) / 180;
export const MAX_FREE_PITCH = (89 * Math.PI) / 180;
export const TILT_COVERAGE = 0.2;
export const MIN_ZOOM = 0.5;
export const MAX_ZOOM = 4;

const MAX_TILT_CAP = Math.PI / 6;
const BG_FADE_START = (75 * Math.PI) / 180;
const BG_FADE_END = (105 * Math.PI) / 180;
const SORT_BUCKETS = 65536;
const NEAR_CULL_Z = 0.01;
const SPLAT_TEX_WIDTH = 2048;
const SPLAT_TEX_SHIFT = 11;
const SPLAT_TEX_MASK = SPLAT_TEX_WIDTH - 1;
const SORT_DIR_DOT_THRESHOLD = Math.cos(0.008);
const INV_SQRT2 = Math.SQRT1_2;
const SQRT2 = Math.SQRT2;
const SPV1_FLAG_ANTIALIASED = 1;
const SPV1_FLAG_METRIC = 2;

const SH_C1 = 0.4886025119029199;
const SH_C2_0 = 1.0925484305920792;
const SH_C2_1 = -1.0925484305920792;
const SH_C2_2 = 0.31539156525252005;
const SH_C2_3 = -1.0925484305920792;
const SH_C2_4 = 0.5462742152960396;
const SH_C3_0 = -0.5900435899266435;
const SH_C3_1 = 2.890611442640554;
const SH_C3_2 = -0.4570457994644658;
const SH_C3_3 = 0.3731763325901154;
const SH_C3_4 = -0.4570457994644658;
const SH_C3_5 = 1.445305721320277;
const SH_C3_6 = -0.5900435899266435;

const sortCounts = new Uint32Array(SORT_BUCKETS);
const f32BitsBuf = new ArrayBuffer(4);
const f32View = new Float32Array(f32BitsBuf);
const u32View = new Uint32Array(f32BitsBuf);
let sortKeys = new Uint16Array(0);
let sortVisIdx = new Uint32Array(0);
let sortVisBits = new Uint32Array(0);

function buildShBlock(shDegree) {
  if (shDegree <= 0) return "";
  let code = `
  {
  vec3 shDir = normalize(worldPos - cameraPos);
  float shX = shDir.x, shY = shDir.y, shZ = shDir.z;
  uvec4 shS0 = texelFetch(shTex0, uv, 0);
  vec4 shA0 = unpackSnorm4x8u(shS0.x);
  vec4 shA1 = unpackSnorm4x8u(shS0.y);
  vec4 shA2 = unpackSnorm4x8u(shS0.z);
  vec4 shA3 = unpackSnorm4x8u(shS0.w);
  vec3 shC0 = vec3(shA0.x, shA0.y, shA0.z);
  vec3 shC1 = vec3(shA0.w, shA1.x, shA1.y);
  vec3 shC2 = vec3(shA1.z, shA1.w, shA2.x);
  rgb += shScales.x * (
    ${-SH_C1} * shY * shC0 +
    ${SH_C1} * shZ * shC1 +
    ${-SH_C1} * shX * shC2
  );`;

  if (shDegree >= 2) {
    code += `
  uvec4 shS1 = texelFetch(shTex1, uv, 0);
  vec4 shB0 = unpackSnorm4x8u(shS1.x);
  vec4 shB1 = unpackSnorm4x8u(shS1.y);
  vec3 shC3 = vec3(shA2.y, shA2.z, shA2.w);
  vec3 shC4 = vec3(shA3.x, shA3.y, shA3.z);
  vec3 shC5 = vec3(shA3.w, shB0.x, shB0.y);
  vec3 shC6 = vec3(shB0.z, shB0.w, shB1.x);
  vec3 shC7 = vec3(shB1.y, shB1.z, shB1.w);
  float shXX = shX * shX, shYY = shY * shY, shZZ = shZ * shZ;
  float shXY = shX * shY, shYZ = shY * shZ, shXZ = shX * shZ;
  rgb += shScales.y * (
    ${SH_C2_0} * shXY * shC3 +
    ${SH_C2_1} * shYZ * shC4 +
    ${SH_C2_2} * (2.0 * shZZ - shXX - shYY) * shC5 +
    ${SH_C2_3} * shXZ * shC6 +
    ${SH_C2_4} * (shXX - shYY) * shC7
  );`;
  }

  if (shDegree >= 3) {
    code += `
  uvec4 shS2 = texelFetch(shTex2, uv, 0);
  vec4 shB2 = unpackSnorm4x8u(shS1.z);
  vec4 shB3 = unpackSnorm4x8u(shS1.w);
  vec4 shD0 = unpackSnorm4x8u(shS2.x);
  vec4 shD1 = unpackSnorm4x8u(shS2.y);
  vec4 shD2 = unpackSnorm4x8u(shS2.z);
  vec4 shD3 = unpackSnorm4x8u(shS2.w);
  vec3 shC8 = vec3(shB2.x, shB2.y, shB2.z);
  vec3 shC9 = vec3(shB2.w, shB3.x, shB3.y);
  vec3 shC10 = vec3(shB3.z, shB3.w, shD0.x);
  vec3 shC11 = vec3(shD0.y, shD0.z, shD0.w);
  vec3 shC12 = vec3(shD1.x, shD1.y, shD1.z);
  vec3 shC13 = vec3(shD1.w, shD2.x, shD2.y);
  vec3 shC14 = vec3(shD2.z, shD2.w, shD3.x);
  rgb += shScales.z * (
    ${SH_C3_0} * shY * (3.0 * shXX - shYY) * shC8 +
    ${SH_C3_1} * shXY * shZ * shC9 +
    ${SH_C3_2} * shY * (4.0 * shZZ - shXX - shYY) * shC10 +
    ${SH_C3_3} * shZ * (2.0 * shZZ - 3.0 * shXX - 3.0 * shYY) * shC11 +
    ${SH_C3_4} * shX * (4.0 * shZZ - shXX - shYY) * shC12 +
    ${SH_C3_5} * shZ * (shXX - shYY) * shC13 +
    ${SH_C3_6} * shX * (shXX - 3.0 * shYY) * shC14
  );`;
  }

  return `${code}\n  }`;
}

export function buildVertexShader(shDegree) {
  let shUniforms = "";
  if (shDegree >= 1) shUniforms += "\nuniform highp usampler2D shTex0;\nuniform vec3 shScales;";
  if (shDegree >= 2) shUniforms += "\nuniform highp usampler2D shTex1;";
  if (shDegree >= 3) shUniforms += "\nuniform highp usampler2D shTex2;";
  const shBlock = buildShBlock(shDegree);

  return `#version 300 es
precision highp float;
layout(location=0) in uint sortIndex;
uniform highp sampler2D posTex;
uniform highp usampler2D geomTex;${shUniforms}
uniform uint texWidthMask;
uniform uint texWidthShift;
uniform uint subjectSplats;
uniform vec2 frame;
uniform vec2 pan;
uniform vec3 ndcToCamera;
uniform mat3 worldToCamera;
uniform vec3 cameraPos;
uniform float focal;
uniform float bgAlpha;
uniform float ewaFilter;
uniform float useMipComp;
uniform float nearPlane;
out vec2 local;
out vec4 color;

vec4 unpackSnorm4x8u(uint p) {
  vec4 u = vec4(
    float(p & 0xFFu),
    float((p >> 8u) & 0xFFu),
    float((p >> 16u) & 0xFFu),
    float((p >> 24u) & 0xFFu)
  );
  return (u - 128.0) / 127.0;
}

vec4 decodeQuat(uint p) {
  uint largest = (p >> 30u) & 3u;
  float a = (float(p & 1023u) / 1023.0 * 2.0 - 1.0) * 0.70710678;
  float b = (float((p >> 10u) & 1023u) / 1023.0 * 2.0 - 1.0) * 0.70710678;
  float c = (float((p >> 20u) & 1023u) / 1023.0 * 2.0 - 1.0) * 0.70710678;
  float w = sqrt(max(0.0, 1.0 - (a * a + b * b + c * c)));
  if (largest == 0u) return vec4(w, a, b, c);
  if (largest == 1u) return vec4(a, w, b, c);
  if (largest == 2u) return vec4(a, b, w, c);
  return vec4(a, b, c, w);
}

void main() {
  ivec2 uv = ivec2(int(sortIndex & texWidthMask), int(sortIndex >> texWidthShift));
  vec4 posAlpha = texelFetch(posTex, uv, 0);
  vec3 worldPos = posAlpha.xyz * ndcToCamera;
  vec3 pCam = worldToCamera * (worldPos - cameraPos);
  if (pCam.z < nearPlane) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  uvec4 geom = texelFetch(geomTex, uv, 0);
  vec2 ls01 = unpackHalf2x16(geom.x);
  vec2 ls2r = unpackHalf2x16(geom.y);
  vec2 dcgb = unpackHalf2x16(geom.z);
  vec3 scale = exp(vec3(ls01.x, ls01.y, ls2r.x));
  vec4 q = decodeQuat(geom.w);
  float w = q.x, qx = q.y, qy = q.z, qz = q.w;
  mat3 rotation = mat3(
    1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy + w * qz), 2.0 * (qx * qz - w * qy),
    2.0 * (qx * qy - w * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz + w * qx),
    2.0 * (qx * qz + w * qy), 2.0 * (qy * qz - w * qx), 1.0 - 2.0 * (qx * qx + qy * qy)
  );

  float limX = 1.3 * (0.5 * frame.x / max(focal, 1e-3));
  float limY = 1.3 * (0.5 * frame.y / max(focal, 1e-3));
  float tx = clamp(pCam.x / pCam.z, -limX, limX);
  float ty = clamp(pCam.y / pCam.z, -limY, limY);
  float proj = focal / pCam.z;
  vec3 dx = vec3(proj, 0.0, -proj * tx);
  vec3 dy = vec3(0.0, proj, -proj * ty);
  vec3 px = ((dx * worldToCamera) * ndcToCamera) * rotation * scale;
  vec3 py = ((dy * worldToCamera) * ndcToCamera) * rotation * scale;

  float a0 = dot(px, px);
  float b = dot(px, py);
  float d0 = dot(py, py);
  float detOrig = max(a0 * d0 - b * b, 0.0);
  float a = a0 + ewaFilter;
  float d = d0 + ewaFilter;
  float detBlur = max(a * d - b * b, 1e-6);
  float comp = useMipComp > 0.5 ? sqrt(clamp(detOrig / detBlur, 0.0, 1.0)) : 1.0;

  float isBackground = sortIndex >= subjectSplats ? 1.0 : 0.0;
  float effAlpha = posAlpha.w * (isBackground > 0.5 ? bgAlpha : 1.0) * comp;
  if (effAlpha < (1.0 / 255.0)) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  float halfTrace = 0.5 * (a + d);
  float radius = length(vec2(0.5 * (a - d), b));
  float major = halfTrace + radius;
  float minor = max(ewaFilter, halfTrace - radius);
  float maxSigma = min(3.33, sqrt(2.0 * log(effAlpha * 255.0)));
  float rx = min(sqrt(major) * maxSigma, 1024.0);
  float ry = min(sqrt(minor) * maxSigma, 1024.0);

  vec2 centerPx = pCam.xy * proj + pan;
  float maxR = max(rx, ry);
  vec2 halfFrame = frame * 0.5;
  if (abs(centerPx.x) - maxR > halfFrame.x || abs(centerPx.y) - maxR > halfFrame.y) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  vec2 axis = abs(b) > 0.00001 ? normalize(vec2(b, major - a)) :
              (a >= d ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
  vec2 corner = vec2((gl_VertexID & 1) == 0 ? -1.0 : 1.0,
                     (gl_VertexID & 2) == 0 ? -1.0 : 1.0);
  local = corner * maxSigma;
  vec2 ellipse = axis * (corner.x * rx) + vec2(-axis.y, axis.x) * (corner.y * ry);
  vec2 pixel = centerPx + ellipse;
  gl_Position = vec4(pixel / frame * vec2(2.0, -2.0), 0.0, 1.0);

  vec3 rgb = vec3(ls2r.y, dcgb.x, dcgb.y);${shBlock}
  color = vec4(clamp(rgb, 0.0, 1.0), effAlpha);
}`;
}

const fragment = `#version 300 es
precision highp float;
in vec2 local;
in vec4 color;
out vec4 pixel;

void main() {
  float r2 = dot(local, local);
  if (r2 > 11.1) discard;
  float alpha = min(0.99, color.a * exp(-0.5 * r2));
  if (alpha < (1.0 / 255.0)) discard;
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

export function parseSpv1Header(buffer) {
  if (!buffer || buffer.byteLength < 4) return null;
  const view = new DataView(buffer);
  const magic =
    String.fromCharCode(view.getUint8(0)) +
    String.fromCharCode(view.getUint8(1)) +
    String.fromCharCode(view.getUint8(2)) +
    String.fromCharCode(view.getUint8(3));
  if (magic !== "SPV1") return null;
  if (buffer.byteLength < SPV1_HEADER_BYTES) {
    throw new Error("The SPV1 scene header is truncated.");
  }
  const version = view.getUint32(4, true);
  if (version !== 1) throw new Error(`Unsupported SPV1 version: ${version}.`);
  const count = view.getUint32(8, true);
  const shDegree = view.getUint32(12, true);
  const flags = view.getUint32(16, true);
  const subjectSplats = view.getUint32(20, true);
  const ewaFilter = view.getFloat32(24, true);
  const shScales = [
    view.getFloat32(28, true),
    view.getFloat32(32, true),
    view.getFloat32(36, true),
  ];
  const texWidth = view.getUint32(40, true);
  const texHeight = view.getUint32(44, true);
  if (count === 0 || shDegree > 3 || texWidth <= 0 || texHeight <= 0 || (texWidth & (texWidth - 1)) !== 0) {
    throw new Error("The SPV1 scene header is invalid.");
  }
  const texels = texWidth * texHeight;
  const expectedBytes = SPV1_HEADER_BYTES + texels * 16 * (2 + shDegree);
  if (buffer.byteLength !== expectedBytes) {
    throw new Error("The SPV1 scene payload size does not match its header.");
  }
  return {
    count,
    shDegree,
    antialiased: Boolean(flags & SPV1_FLAG_ANTIALIASED),
    metric: Boolean(flags & SPV1_FLAG_METRIC),
    subjectSplats: Math.min(count, subjectSplats),
    ewaFilter: Number.isFinite(ewaFilter) && ewaFilter >= 0 ? ewaFilter : 0.15,
    shScales,
    texWidth,
    texHeight,
    byteLength: expectedBytes,
  };
}

export function encodeSmallestThreeQuat(w, x, y, z) {
  let norm = Math.hypot(w, x, y, z);
  let q = norm > 1e-8 ? [w / norm, x / norm, y / norm, z / norm] : [1, 0, 0, 0];
  let largest = 0;
  let maxAbs = Math.abs(q[0]);
  for (let i = 1; i < 4; i += 1) {
    const absVal = Math.abs(q[i]);
    if (absVal > maxAbs) {
      maxAbs = absVal;
      largest = i;
    }
  }
  if (q[largest] < 0) q = [-q[0], -q[1], -q[2], -q[3]];
  const rem = [];
  for (let i = 0; i < 4; i += 1) {
    if (i !== largest) rem.push(q[i]);
  }
  const qa = Math.round(Math.min(1, Math.max(0, rem[0] * SQRT2 * 0.5 + 0.5)) * 1023) >>> 0;
  const qb = Math.round(Math.min(1, Math.max(0, rem[1] * SQRT2 * 0.5 + 0.5)) * 1023) >>> 0;
  const qc = Math.round(Math.min(1, Math.max(0, rem[2] * SQRT2 * 0.5 + 0.5)) * 1023) >>> 0;
  return (((largest & 3) << 30) | (qc << 20) | (qb << 10) | qa) >>> 0;
}

export function decodeSmallestThreeQuat(packed) {
  const p = packed >>> 0;
  const largest = (p >>> 30) & 3;
  const a = ((p & 1023) / 1023 * 2 - 1) * INV_SQRT2;
  const b = (((p >>> 10) & 1023) / 1023 * 2 - 1) * INV_SQRT2;
  const c = (((p >>> 20) & 1023) / 1023 * 2 - 1) * INV_SQRT2;
  const w = Math.sqrt(Math.max(0, 1 - (a * a + b * b + c * c)));
  if (largest === 0) return [w, a, b, c];
  if (largest === 1) return [a, w, b, c];
  if (largest === 2) return [a, b, w, c];
  return [a, b, c, w];
}

export function evaluateShColor(dcRgb, shCoeffs, shDegree, dir) {
  const x = dir[0];
  const y = dir[1];
  const z = dir[2];
  let r = dcRgb[0];
  let g = dcRgb[1];
  let b = dcRgb[2];
  if (shDegree >= 1 && shCoeffs?.length >= 9) {
    const w0 = -SH_C1 * y;
    const w1 = SH_C1 * z;
    const w2 = -SH_C1 * x;
    r += w0 * shCoeffs[0] + w1 * shCoeffs[3] + w2 * shCoeffs[6];
    g += w0 * shCoeffs[1] + w1 * shCoeffs[4] + w2 * shCoeffs[7];
    b += w0 * shCoeffs[2] + w1 * shCoeffs[5] + w2 * shCoeffs[8];
  }
  if (shDegree >= 2 && shCoeffs?.length >= 24) {
    const xx = x * x;
    const yy = y * y;
    const zz = z * z;
    const xy = x * y;
    const yz = y * z;
    const xz = x * z;
    const w3 = SH_C2_0 * xy;
    const w4 = SH_C2_1 * yz;
    const w5 = SH_C2_2 * (2 * zz - xx - yy);
    const w6 = SH_C2_3 * xz;
    const w7 = SH_C2_4 * (xx - yy);
    r += w3 * shCoeffs[9] + w4 * shCoeffs[12] + w5 * shCoeffs[15] + w6 * shCoeffs[18] + w7 * shCoeffs[21];
    g += w3 * shCoeffs[10] + w4 * shCoeffs[13] + w5 * shCoeffs[16] + w6 * shCoeffs[19] + w7 * shCoeffs[22];
    b += w3 * shCoeffs[11] + w4 * shCoeffs[14] + w5 * shCoeffs[17] + w6 * shCoeffs[20] + w7 * shCoeffs[23];
  }
  if (shDegree >= 3 && shCoeffs?.length >= 45) {
    const xx = x * x;
    const yy = y * y;
    const zz = z * z;
    const xy = x * y;
    const w8 = SH_C3_0 * y * (3 * xx - yy);
    const w9 = SH_C3_1 * xy * z;
    const w10 = SH_C3_2 * y * (4 * zz - xx - yy);
    const w11 = SH_C3_3 * z * (2 * zz - 3 * xx - 3 * yy);
    const w12 = SH_C3_4 * x * (4 * zz - xx - yy);
    const w13 = SH_C3_5 * z * (xx - yy);
    const w14 = SH_C3_6 * x * (xx - 3 * yy);
    r += w8 * shCoeffs[24] + w9 * shCoeffs[27] + w10 * shCoeffs[30] + w11 * shCoeffs[33] + w12 * shCoeffs[36] + w13 * shCoeffs[39] + w14 * shCoeffs[42];
    g += w8 * shCoeffs[25] + w9 * shCoeffs[28] + w10 * shCoeffs[31] + w11 * shCoeffs[34] + w12 * shCoeffs[37] + w13 * shCoeffs[40] + w14 * shCoeffs[43];
    b += w8 * shCoeffs[26] + w9 * shCoeffs[29] + w10 * shCoeffs[32] + w11 * shCoeffs[35] + w12 * shCoeffs[38] + w13 * shCoeffs[41] + w14 * shCoeffs[44];
  }
  return [
    Math.min(1, Math.max(0, r)),
    Math.min(1, Math.max(0, g)),
    Math.min(1, Math.max(0, b)),
  ];
}

export function computeEwaMipCompensation(a0, b, d0, ewaFilter) {
  const detOrig = Math.max(a0 * d0 - b * b, 0);
  const detBlur = Math.max((a0 + ewaFilter) * (d0 + ewaFilter) - b * b, 1e-6);
  return Math.sqrt(Math.min(1, Math.max(0, detOrig / detBlur)));
}

function floatToHalfBits(val) {
  if (!Number.isFinite(val)) return val > 0 ? 0x7C00 : val < 0 ? 0xFC00 : 0x7E00;
  f32View[0] = val;
  const bits = u32View[0];
  const sign = (bits >>> 16) & 0x8000;
  const exp = ((bits >>> 23) & 0xFF) - 127 + 15;
  let mant = bits & 0x7FFFFF;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x800000) >>> (1 - exp);
    return sign | ((mant + 0x1000) >>> 13);
  }
  if (exp >= 31) return sign | 0x7C00;
  return sign | (exp << 10) | ((mant + 0x1000) >>> 13);
}

function packHalf2x16(a, b) {
  return (floatToHalfBits(a) | (floatToHalfBits(b) << 16)) >>> 0;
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
    if (radius >= 0.085) continue;
    const contribution = alpha * (1 - radius / 0.085);
    samples.push({ depth, contribution });
    weight += contribution;
  }
  samples.sort((a, b) => a.depth - b.depth);
  let cumulative = 0;
  for (const sample of samples) {
    cumulative += sample.contribution;
    if (cumulative >= weight * 0.35) return sample.depth;
  }
  return scene.depth;
}

function centerDepthMetric(posTex, count, fallback) {
  const stride = Math.max(1, Math.floor(count / 150_000));
  const samples = [];
  let weight = 0;
  for (let i = 0; i < count; i += stride) {
    const base = i * 4;
    const alpha = posTex[base + 3];
    if (alpha < 0.25) continue;
    const depth = posTex[base + 2];
    if (!Number.isFinite(depth) || depth <= 0) continue;
    const radius = Math.hypot(posTex[base], posTex[base + 1]) / depth;
    if (radius >= 0.35) continue;
    const contribution = alpha * (1 - radius / 0.35);
    samples.push({ depth, contribution });
    weight += contribution;
  }
  samples.sort((a, b) => a.depth - b.depth);
  let cumulative = 0;
  for (const sample of samples) {
    cumulative += sample.contribution;
    if (cumulative >= weight * 0.35) return sample.depth;
  }
  return fallback;
}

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

function clampSceneTilt(yaw, pitch, scene, width, height, focal) {
  if (Number.isFinite(scene?.max_tilt_deg) && scene.max_tilt_deg > 0) {
    const trainedMax = Math.min((scene.max_tilt_deg * Math.PI) / 180, MAX_TILT_CAP);
    const length = Math.hypot(yaw, pitch);
    const ratio = length > trainedMax ? trainedMax / length : 1;
    return [yaw * ratio, pitch * ratio];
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

function viewDirection(yaw, pitch) {
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const cx = Math.cos(pitch);
  const sx = Math.sin(pitch);
  return [cx * sy, sx, cx * cy];
}

function rotationMatrix(yaw, pitch) {
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const cx = Math.cos(pitch);
  const sx = Math.sin(pitch);
  return [
    cy, -sx * sy, cx * sy,
    0, cx, sx,
    -sy, -sx * cy, cx * cy,
  ];
}

export function freeOrbitCameraPose(target, distance, yaw, pitch) {
  const viewDir = viewDirection(yaw, pitch);
  const worldToCamera = rotationMatrix(yaw, pitch);
  const cameraPos = [
    target[0] - viewDir[0] * distance,
    target[1] - viewDir[1] * distance,
    target[2] - viewDir[2] * distance,
  ];
  return { worldToCamera, cameraPos, viewDir };
}

function framedCameraPose(focusCenter, yaw, pitch) {
  const viewDir = viewDirection(yaw, pitch);
  const worldToCamera = rotationMatrix(yaw, pitch);
  const fx = focusCenter[0];
  const fy = focusCenter[1];
  const fz = focusCenter[2];
  // R^T * focusCenter (columns of worldToCamera are rows of R^T).
  const rx = worldToCamera[0] * fx + worldToCamera[1] * fy + worldToCamera[2] * fz;
  const ry = worldToCamera[3] * fx + worldToCamera[4] * fy + worldToCamera[5] * fz;
  const rz = worldToCamera[6] * fx + worldToCamera[7] * fy + worldToCamera[8] * fz;
  return {
    worldToCamera,
    cameraPos: [fx - rx, fy - ry, fz - rz],
    viewDir,
  };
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

export function sortSplatsDepth(positions, activeCount, viewDir, cameraPos, orderOut) {
  const count = Math.max(0, Math.min(activeCount | 0, Math.floor(positions.length / 3)));
  const out = orderOut ?? new Uint32Array(count);
  if (count === 0) return { order: out, count: 0 };
  if (!Array.isArray(cameraPos) || cameraPos.length !== 3) {
    countingSortSplats(positions, count, viewDir, out);
    return { order: out, count };
  }

  if (sortKeys.length < count) sortKeys = new Uint16Array(count);
  if (sortVisIdx.length < count) sortVisIdx = new Uint32Array(count);
  if (sortVisBits.length < count) sortVisBits = new Uint32Array(count);

  const vx = viewDir[0];
  const vy = viewDir[1];
  const vz = viewDir[2];
  const cx = cameraPos[0];
  const cy = cameraPos[1];
  const cz = cameraPos[2];
  let visCount = 0;
  let minBits = 0xFFFFFFFF;
  let maxBits = 0;
  for (let i = 0; i < count; i += 1) {
    const base = i * 3;
    const d =
      vx * (positions[base] - cx) +
      vy * (positions[base + 1] - cy) +
      vz * (positions[base + 2] - cz);
    if (!(d > NEAR_CULL_Z)) continue;
    f32View[0] = d;
    const bits = u32View[0];
    sortVisIdx[visCount] = i;
    sortVisBits[visCount] = bits;
    if (bits < minBits) minBits = bits;
    if (bits > maxBits) maxBits = bits;
    visCount += 1;
  }

  if (visCount === 0) return { order: out, count: 0 };
  if (maxBits === minBits) {
    for (let i = 0; i < visCount; i += 1) out[i] = sortVisIdx[i];
    return { order: out, count: visCount };
  }

  sortCounts.fill(0);
  const scale = (SORT_BUCKETS - 1) / (maxBits - minBits);
  for (let i = 0; i < visCount; i += 1) {
    let bucket = ((maxBits - sortVisBits[i]) * scale) | 0;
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

  for (let i = 0; i < visCount; i += 1) {
    const bucket = sortKeys[i];
    out[sortCounts[bucket]] = sortVisIdx[i];
    sortCounts[bucket] += 1;
  }
  return { order: out, count: visCount };
}

function viewDirChanged(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] < SORT_DIR_DOT_THRESHOLD;
}

function cameraPosChanged(a, b, dist) {
  const thresh = Math.max(0.01, dist * 0.02);
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) > thresh;
}

function fitScale(scene, width, height) {
  return Math.min(width / scene.width, height / scene.height);
}

function angleDelta(current, initial) {
  return ((current - initial + 540) % 360) - 180;
}

function makeIntTexture(gl) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return tex;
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
    this.pipelines = new Map();
    this.vao = gl.createVertexArray();
    this.sortIndexBuffer = gl.createBuffer();
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.sortIndexBuffer);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribIPointer(0, 1, gl.UNSIGNED_INT, 0, 0);
    gl.vertexAttribDivisor(0, 1);
    gl.bindVertexArray(null);
    this.posTex = makeIntTexture(gl);
    this.geomTex = makeIntTexture(gl);
    this.shTextures = [null, null, null];
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    this.angles = [0, 0];
    this.zoom = 1;
    this.pan = [0, 0];
    this.orbitMode = "tilt";
    this.cameraMode = "framed";
    this.focusCenter = [0, 0, 1];
    this.orbitTarget = [0, 0, 1];
    this.orbitDistance = 1;
    this.baseOrbitDistance = 1;
    this.ndcToCamera = [1, 1, 1];
    this.shDegree = 0;
    this.shScales = [0, 0, 0];
    this.ewaFilter = 0.15;
    this.useMipComp = 1;
    this.subjectSplats = 0;
    this.texWidth = SPLAT_TEX_WIDTH;
    this.texWidthShift = SPLAT_TEX_SHIFT;
    this.texWidthMask = SPLAT_TEX_MASK;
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
    this.sortedActiveCount = 0;
    this.sortedRequestedCount = 0;
    this.sortedViewDir = [0, 0, 1];
    this.sortedCameraPos = [0, 0, 0];
    this.pointers = new Map();
    this.pinch = undefined;
    this.exporting = null;
    this.bindEvents(canvas, onIssue);
    this.ensurePipeline(0);
  }

  bindEvents(canvas, onIssue) {
    new ResizeObserver(() => {
      if (!this.exporting && this.scene && canvas.clientWidth && canvas.clientHeight) {
        this.invalidate();
      }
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
        this.drag = {
          mode: "pan",
          pointerId: event.pointerId,
          x: event.clientX,
          y: event.clientY,
          pan: [...this.pan],
          target: [...this.orbitTarget],
        };
      } else if (event.button === 0) {
        this.drag = {
          mode: "tilt",
          pointerId: event.pointerId,
          x: event.clientX,
          y: event.clientY,
          angles: [...this.angles],
        };
      }
    });
    canvas.addEventListener("pointermove", event => this.handlePointerMove(event));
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
      this.magnify(Math.exp(-event.deltaY * 0.001), anchorX, anchorY);
    }, { passive: false });
    canvas.addEventListener("keydown", event => this.handleKeyDown(event));
  }

  handlePointerMove(event) {
    const canvas = this.canvas;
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
      const dx = rect.width ? (midX - this.pinch.midX) / rect.width : 0;
      const dy = rect.height ? (midY - this.pinch.midY) / rect.height : 0;
      if (this.cameraMode === "free") {
        this.dolly(factor);
        this.panFreeWorld(dx * canvas.clientWidth, dy * canvas.clientHeight, this.orbitTarget);
      } else {
        const anchorX = rect.width ? (midX - rect.left) / rect.width - 0.5 : 0;
        const anchorY = rect.height ? (midY - rect.top) / rect.height - 0.5 : 0;
        const next = zoomAroundPoint(this.pan[0], this.pan[1], this.zoom, factor, anchorX, anchorY);
        this.zoom = next.zoom;
        this.pan = clampPan(next.pan[0] + dx, next.pan[1] + dy, this.zoom);
        this.applyView();
      }
      this.pinch = { distance, midX, midY };
      return;
    }
    const drag = this.drag;
    if (!drag || drag.pointerId !== event.pointerId || !this.scene) return;
    if (drag.mode === "pan") {
      if (!canvas.clientWidth || !canvas.clientHeight) return;
      if (this.cameraMode === "free") {
        this.panFreeWorld(event.clientX - drag.x, event.clientY - drag.y, drag.target);
        return;
      }
      this.pan = clampPan(
        drag.pan[0] + (event.clientX - drag.x) / canvas.clientWidth,
        drag.pan[1] + (event.clientY - drag.y) / canvas.clientHeight,
        this.zoom,
      );
      this.applyView();
      return;
    }
    if (this.cameraMode === "free" || this.orbitMode === "360") {
      const yawScale = (Math.PI * 2) / Math.max(240, canvas.clientWidth * (this.cameraMode === "free" ? 1 : this.zoom));
      const pitchScale = Math.PI / Math.max(240, canvas.clientHeight * (this.cameraMode === "free" ? 1 : this.zoom));
      this.look(
        drag.angles[0] - (event.clientX - drag.x) * yawScale,
        drag.angles[1] - (event.clientY - drag.y) * pitchScale,
      );
      return;
    }
    const fit = fitScale(this.scene, canvas.clientWidth, canvas.clientHeight);
    const focal = this.scene.focal * fit * this.zoom;
    this.look(
      drag.angles[0] - Math.atan2(event.clientX - drag.x, focal),
      drag.angles[1] - Math.atan2(event.clientY - drag.y, focal),
    );
  }

  handleKeyDown(event) {
    if (!this.scene || this.exporting) return;
    const step = Math.PI / 90;
    const panStep = 24;
    switch (event.key) {
      case "ArrowLeft": this.look(this.angles[0] - step, this.angles[1]); break;
      case "ArrowRight": this.look(this.angles[0] + step, this.angles[1]); break;
      case "ArrowUp": this.look(this.angles[0], this.angles[1] - step); break;
      case "ArrowDown": this.look(this.angles[0], this.angles[1] + step); break;
      case "+": case "=": this.magnify(1.1); break;
      case "-": this.magnify(1 / 1.1); break;
      case "w": case "W": if (this.cameraMode === "free") this.dolly(1.12); else return; break;
      case "s": case "S": if (this.cameraMode === "free") this.dolly(1 / 1.12); else return; break;
      case "a": case "A": if (this.cameraMode === "free") this.panFreeWorld(panStep, 0, this.orbitTarget); else return; break;
      case "d": case "D": if (this.cameraMode === "free") this.panFreeWorld(-panStep, 0, this.orbitTarget); else return; break;
      case "Home": this.reset(); break;
      default: return;
    }
    event.preventDefault();
  }

  ensurePipeline(shDegree) {
    const key = Math.min(3, Math.max(0, shDegree | 0));
    if (this.pipelines.has(key)) return this.pipelines.get(key);
    const uniforms = [
      "posTex", "geomTex", "texWidthMask", "texWidthShift", "subjectSplats",
      "frame", "pan", "ndcToCamera", "worldToCamera", "cameraPos", "focal",
      "bgAlpha", "ewaFilter", "useMipComp", "nearPlane",
    ];
    if (key >= 1) uniforms.push("shTex0", "shScales");
    if (key >= 2) uniforms.push("shTex1");
    if (key >= 3) uniforms.push("shTex2");
    const pipeline = linkProgram(this.gl, buildVertexShader(key), uniforms);
    this.pipelines.set(key, pipeline);
    return pipeline;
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
            msg.epoch === this.sortEpoch && !this.exporting) {
          this.uploadSortOrder(
            msg.order,
            msg.activeCount,
            msg.requestedCount ?? msg.activeCount,
            msg.viewDir,
            msg.cameraPos ?? this.sortedCameraPos,
          );
          this.invalidate();
        }
        const next = this.pendingSort;
        this.pendingSort = null;
        if (next && next.generation === this.sceneGeneration && !this.exporting &&
            this.needsResort(next.activeCount, next.viewDir, next.cameraPos)) {
          this.dispatchWorkerSort(next.viewDir, next.activeCount, next.cameraPos);
        }
      };
      worker.onerror = () => {
        this.sortWorkerFailed = true;
        this.sortWorker = null;
        this.sortInFlight = false;
        this.inFlightEpoch = 0;
        this.pendingSort = null;
        worker.terminate?.();
        if (!this.exporting) {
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

  currentPose() {
    const [yaw, pitch] = this.angles;
    if (this.cameraMode === "free") {
      return freeOrbitCameraPose(this.orbitTarget, this.orbitDistance, yaw, pitch);
    }
    return framedCameraPose(this.focusCenter, yaw, pitch);
  }

  needsResort(desiredCount, viewDir, cameraPos) {
    if (desiredCount !== this.sortedRequestedCount) return true;
    if (viewDirChanged(viewDir, this.sortedViewDir)) return true;
    if (this.cameraMode === "free" && cameraPosChanged(cameraPos, this.sortedCameraPos, this.orbitDistance)) {
      return true;
    }
    return false;
  }

  uploadSortOrder(orderSlice, visibleCount, requestedCount, viewDir, cameraPos) {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.sortIndexBuffer);
    if (orderSlice.length > 0) gl.bufferSubData(gl.ARRAY_BUFFER, 0, orderSlice);
    this.sortedActiveCount = visibleCount;
    this.sortedRequestedCount = requestedCount;
    this.sortedViewDir = [...viewDir];
    if (Array.isArray(cameraPos)) this.sortedCameraPos = [...cameraPos];
  }

  dispatchWorkerSort(viewDir, activeCount, cameraPos) {
    const worker = this.ensureSortWorker();
    if (!worker) {
      this.sortSync(viewDir, activeCount, cameraPos);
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
      cameraPos,
    });
  }

  requestSort(viewDir, activeCount, cameraPos) {
    if (!this.ensureSortWorker()) {
      this.sortSync(viewDir, activeCount, cameraPos);
      return;
    }
    if (this.sortInFlight) {
      this.pendingSort = {
        viewDir: [...viewDir],
        cameraPos: [...cameraPos],
        activeCount,
        generation: this.sceneGeneration,
      };
      return;
    }
    this.dispatchWorkerSort(viewDir, activeCount, cameraPos);
  }

  sortSync(viewDirOverride, activeCountOverride, cameraPosOverride) {
    if (!this.scene || !this.positions || !this.sortOrder) return;
    this.sortEpoch += 1;
    const pose = this.currentPose();
    const viewDir = viewDirOverride ?? pose.viewDir;
    const cameraPos = cameraPosOverride ?? pose.cameraPos;
    const activeCount = activeCountOverride ?? activeSplatCount(
      this.scene,
      this.showBackground,
      this.angles[0],
    );
    const result = sortSplatsDepth(this.positions, activeCount, viewDir, cameraPos, this.sortOrder);
    this.uploadSortOrder(result.order.subarray(0, result.count), result.count, activeCount, viewDir, cameraPos);
  }

  uploadSpv1Scene(scene, data, header) {
    const gl = this.gl;
    const texels = header.texWidth * header.texHeight;
    let offset = SPV1_HEADER_BYTES;
    const posTex = new Float32Array(data, offset, texels * 4);
    offset += texels * 16;
    const geomTex = new Uint32Array(data, offset, texels * 4);
    offset += texels * 16;

    gl.bindTexture(gl.TEXTURE_2D, this.posTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, header.texWidth, header.texHeight, 0, gl.RGBA, gl.FLOAT, posTex);
    gl.bindTexture(gl.TEXTURE_2D, this.geomTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32UI, header.texWidth, header.texHeight, 0, gl.RGBA_INTEGER, gl.UNSIGNED_INT, geomTex);

    for (let i = 0; i < header.shDegree; i += 1) {
      if (!this.shTextures[i]) this.shTextures[i] = makeIntTexture(gl);
      const shData = new Uint32Array(data, offset, texels * 4);
      offset += texels * 16;
      gl.bindTexture(gl.TEXTURE_2D, this.shTextures[i]);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32UI, header.texWidth, header.texHeight, 0, gl.RGBA_INTEGER, gl.UNSIGNED_INT, shData);
    }

    const positions = new Float32Array(header.count * 3);
    for (let i = 0; i < header.count; i += 1) {
      const src = i * 4;
      const dst = i * 3;
      positions[dst] = posTex[src];
      positions[dst + 1] = posTex[src + 1];
      positions[dst + 2] = posTex[src + 2];
    }

    this.texWidth = header.texWidth;
    this.texWidthShift = Math.round(Math.log2(header.texWidth));
    this.texWidthMask = header.texWidth - 1;
    this.ndcToCamera = [1, 1, 1];
    this.shDegree = header.shDegree;
    this.shScales = [...header.shScales];
    this.ewaFilter = header.ewaFilter;
    this.useMipComp = header.antialiased ? 1 : 0;
    this.subjectSplats = header.subjectSplats;
    this.focusDepth = centerDepthMetric(posTex, header.count, scene.depth);
    this.ensurePipeline(header.shDegree);
    return positions;
  }

  uploadLegacySplatScene(scene, data) {
    const gl = this.gl;
    const count = scene.splats;
    const texWidth = SPLAT_TEX_WIDTH;
    const texHeight = Math.max(1, Math.ceil(count / texWidth));
    const texels = texWidth * texHeight;
    const posTex = new Float32Array(texels * 4);
    const geomTex = new Uint32Array(texels * 4);
    const positions = new Float32Array(count * 3);
    const view = new DataView(data);
    const sx = scene.width / (2 * scene.focal);
    const sy = scene.height / (2 * scene.focal);

    for (let i = 0; i < count; i += 1) {
      const off = i * 32;
      const x = view.getFloat32(off, true);
      const y = view.getFloat32(off + 4, true);
      const z = view.getFloat32(off + 8, true);
      const scaleX = Math.max(1e-7, view.getFloat32(off + 12, true));
      const scaleY = Math.max(1e-7, view.getFloat32(off + 16, true));
      const scaleZ = Math.max(1e-7, view.getFloat32(off + 20, true));
      const r = view.getUint8(off + 24) / 255;
      const g = view.getUint8(off + 25) / 255;
      const b = view.getUint8(off + 26) / 255;
      const a = view.getUint8(off + 27) / 255;
      const qw = (view.getUint8(off + 28) - 128) / 127;
      const qx = (view.getUint8(off + 29) - 128) / 127;
      const qy = (view.getUint8(off + 30) - 128) / 127;
      const qz = (view.getUint8(off + 31) - 128) / 127;

      const pBase = i * 4;
      posTex[pBase] = x;
      posTex[pBase + 1] = y;
      posTex[pBase + 2] = z;
      posTex[pBase + 3] = a;

      geomTex[pBase] = packHalf2x16(Math.log(scaleX), Math.log(scaleY));
      geomTex[pBase + 1] = packHalf2x16(Math.log(scaleZ), r);
      geomTex[pBase + 2] = packHalf2x16(g, b);
      geomTex[pBase + 3] = encodeSmallestThreeQuat(qw, qx, qy, qz);

      const dBase = i * 3;
      positions[dBase] = x * sx;
      positions[dBase + 1] = y * sy;
      positions[dBase + 2] = z;
    }

    gl.bindTexture(gl.TEXTURE_2D, this.posTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, texWidth, texHeight, 0, gl.RGBA, gl.FLOAT, posTex);
    gl.bindTexture(gl.TEXTURE_2D, this.geomTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32UI, texWidth, texHeight, 0, gl.RGBA_INTEGER, gl.UNSIGNED_INT, geomTex);

    this.texWidth = texWidth;
    this.texWidthShift = SPLAT_TEX_SHIFT;
    this.texWidthMask = SPLAT_TEX_MASK;
    this.ndcToCamera = [sx, sy, 1];
    this.shDegree = 0;
    this.shScales = [0, 0, 0];
    this.ewaFilter = Number.isFinite(scene.ewa_filter) ? scene.ewa_filter : 0.1;
    this.useMipComp = scene.antialiased ? 1 : 0;
    this.subjectSplats = Number.isFinite(scene.subject_splats)
      ? Math.min(count, Math.max(1, Math.floor(scene.subject_splats)))
      : count;
    this.focusDepth = centerDepth(scene, data);
    this.ensurePipeline(0);
    return positions;
  }

  setScene(scene, data) {
    if (!Number.isSafeInteger(scene.splats) || scene.splats <= 0 ||
        ![scene.width, scene.height, scene.focal, scene.depth].every(x => Number.isFinite(x) && x > 0)) {
      throw new Error("The scene data is incomplete.");
    }
    const header = parseSpv1Header(data);
    if (!header && data.byteLength !== scene.splats * 32) {
      throw new Error("The scene data is incomplete.");
    }
    if (header && header.count !== scene.splats) {
      throw new Error("The scene metadata does not match the SPV1 payload.");
    }

    const gl = this.gl;
    this.sceneGeneration += 1;
    this.sortEpoch += 1;
    this.inFlightEpoch = 0;
    this.sortInFlight = false;
    this.pendingSort = null;
    this.scene = scene;
    this.orbitMode = scene.orbit_mode === "360" ? "360" : "tilt";
    this.cameraMode = scene.default_camera_mode === "free" ? "free" : "framed";
    this.showBackground = true;
    this.frame.style.setProperty("--scene-aspect", String(scene.width / scene.height));

    this.positions = header
      ? this.uploadSpv1Scene(scene, data, header)
      : this.uploadLegacySplatScene(scene, data);
    this.focusCenter = Array.isArray(scene.focus_center) &&
      scene.focus_center.length === 3 &&
      scene.focus_center.every(Number.isFinite)
      ? [...scene.focus_center]
      : [0, 0, this.focusDepth];
    this.baseOrbitDistance = Number.isFinite(scene.orbit_distance) && scene.orbit_distance > 0
      ? scene.orbit_distance
      : Math.max(0.1, Math.hypot(...this.focusCenter));
    this.orbitDistance = this.baseOrbitDistance;
    this.orbitTarget = [...this.focusCenter];

    this.sortOrder = new Uint32Array(scene.splats);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.sortIndexBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, scene.splats * 4, gl.DYNAMIC_DRAW);

    const worker = this.ensureSortWorker();
    if (worker) {
      const copy = this.positions.slice();
      worker.postMessage({ type: "init", positions: copy }, [copy.buffer]);
    }
    this.reset();
  }

  setCameraMode(mode) {
    const next = mode === "free" ? "free" : "framed";
    if (next === this.cameraMode || !this.scene) {
      this.cameraMode = next;
      return;
    }
    if (next === "free") {
      const pose = framedCameraPose(this.focusCenter, this.angles[0], this.angles[1]);
      const dx = this.focusCenter[0] - pose.cameraPos[0];
      const dy = this.focusCenter[1] - pose.cameraPos[1];
      const dz = this.focusCenter[2] - pose.cameraPos[2];
      const dist = Math.max(0.1, dx * pose.viewDir[0] + dy * pose.viewDir[1] + dz * pose.viewDir[2]);
      this.baseOrbitDistance = dist;
      this.orbitDistance = dist / Math.max(0.1, this.zoom);
      this.orbitTarget = [
        pose.cameraPos[0] + pose.viewDir[0] * dist,
        pose.cameraPos[1] + pose.viewDir[1] * dist,
        pose.cameraPos[2] + pose.viewDir[2] * dist,
      ];
      this.pan = [0, 0];
      this.cameraMode = "free";
    } else {
      this.cameraMode = "framed";
      const { clientWidth: width, clientHeight: height } = this.canvas;
      const focal = this.scene.focal * fitScale(this.scene, width || this.scene.width, height || this.scene.height);
      this.angles = this.orbitMode === "360"
        ? clampOrbitAngles(this.angles[0], this.angles[1], "360", width, height, focal)
        : clampSceneTilt(this.angles[0], this.angles[1], this.scene, width, height, focal);
      this.zoom = clampZoom(this.baseOrbitDistance / Math.max(1e-3, this.orbitDistance));
      this.pan = [0, 0];
    }
    this.pendingSort = null;
    this.sortSync();
    this.applyView();
  }

  setShowBackground(show) {
    this.showBackground = Boolean(show);
    if (!this.scene) return;
    this.pendingSort = null;
    this.sortSync();
    this.invalidate();
  }

  look(yaw, pitch) {
    if (this.cameraMode === "free") {
      const safeYaw = Number.isFinite(yaw) ? yaw : 0;
      const safePitch = Number.isFinite(pitch) ? pitch : 0;
      this.angles = [safeYaw, Math.min(MAX_FREE_PITCH, Math.max(-MAX_FREE_PITCH, safePitch))];
      this.invalidate();
      return;
    }
    const { clientWidth: width, clientHeight: height } = this.canvas;
    const focal = this.scene.focal * fitScale(this.scene, width, height);
    this.angles = this.orbitMode === "360"
      ? clampOrbitAngles(yaw, pitch, "360", width, height, focal)
      : clampSceneTilt(yaw, pitch, this.scene, width, height, focal);
    this.invalidate();
  }

  dolly(factor) {
    const safeFactor = Number.isFinite(factor) && factor > 0 ? factor : 1;
    const minDist = this.baseOrbitDistance * 0.05;
    const maxDist = this.baseOrbitDistance * 10;
    this.orbitDistance = Math.min(maxDist, Math.max(minDist, this.orbitDistance / safeFactor));
    this.zoom = this.baseOrbitDistance / this.orbitDistance;
    this.applyView();
  }

  panFreeWorld(dxPx, dyPx, originTarget) {
    const width = this.canvas.clientWidth || this.scene.width;
    const height = this.canvas.clientHeight || this.scene.height;
    const focal = Math.max(1, this.scene.focal * fitScale(this.scene, width, height));
    const worldPerPx = this.orbitDistance / focal;
    const r = rotationMatrix(this.angles[0], this.angles[1]);
    // Camera right is row 0 of R; camera up is row 1 of R (Y-down screen).
    this.orbitTarget = [
      originTarget[0] - (dxPx * r[0] + dyPx * r[1]) * worldPerPx,
      originTarget[1] - (dxPx * r[3] + dyPx * r[4]) * worldPerPx,
      originTarget[2] - (dxPx * r[6] + dyPx * r[7]) * worldPerPx,
    ];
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
    const radians = Math.PI / 180 * 0.6;
    const yaw = reference.angles[0] + (Math.cos(screenRadians) * x + Math.sin(screenRadians) * y) * radians;
    const pitch = reference.angles[1] + (-Math.sin(screenRadians) * x + Math.cos(screenRadians) * y) * radians;
    const nextYaw = this.angles[0] + (yaw - this.angles[0]) * 0.28;
    const nextPitch = this.angles[1] + (pitch - this.angles[1]) * 0.28;
    if (Math.abs(nextYaw - this.angles[0]) + Math.abs(nextPitch - this.angles[1]) > 0.0008) {
      this.look(nextYaw, nextPitch);
    }
  }

  applyView() {
    this.onViewChange({
      zoom: this.zoom,
      pan: [...this.pan],
      minZoom: this.cameraMode === "free" ? 0.1 : MIN_ZOOM,
      maxZoom: this.cameraMode === "free" ? 20 : MAX_ZOOM,
    });
    this.invalidate();
  }

  setZoom(zoom, anchorX = 0, anchorY = 0) {
    const factor = this.zoom > 0 ? zoom / this.zoom : 1;
    this.magnify(factor, anchorX, anchorY);
  }

  magnify(factor, anchorX = 0, anchorY = 0) {
    if (this.cameraMode === "free") {
      this.dolly(factor);
      return;
    }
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
    if (this.cameraMode === "free") {
      this.orbitDistance = this.baseOrbitDistance;
      this.zoom = 1;
      this.applyView();
      return;
    }
    this.zoom = 1;
    this.pan = [0, 0];
    this.applyView();
  }

  reset() {
    this.motionReference = null;
    this.angles = [0, 0];
    this.zoom = 1;
    this.pan = [0, 0];
    this.orbitTarget = [...this.focusCenter];
    this.orbitDistance = this.baseOrbitDistance;
    this.pendingSort = null;
    const pose = this.currentPose();
    this.sortSync(pose.viewDir, activeSplatCount(this.scene, this.showBackground, 0), pose.cameraPos);
    this.applyView();
  }

  maxTiltForSize(width, height) {
    if (!this.scene) return MAX_TILT;
    if (Number.isFinite(this.scene.max_tilt_deg) && this.scene.max_tilt_deg > 0) {
      return Math.min((this.scene.max_tilt_deg * Math.PI) / 180, MAX_TILT_CAP);
    }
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
    this.exporting = {
      width,
      height,
      clearColor,
      savedAngles: [...this.angles],
      savedCameraMode: this.cameraMode,
      savedTarget: [...this.orbitTarget],
      savedDistance: this.orbitDistance,
      savedZoom: this.zoom,
      savedPan: [...this.pan],
    };
    this.cameraMode = "framed";
    this.zoom = 1;
    this.pan = [0, 0];
  }

  setExportAngles(angles) {
    this.angles = [...angles];
    this.sortSync();
    this.draw();
  }

  endExport() {
    if (!this.exporting) return;
    this.angles = this.exporting.savedAngles;
    this.cameraMode = this.exporting.savedCameraMode;
    this.orbitTarget = this.exporting.savedTarget;
    this.orbitDistance = this.exporting.savedDistance;
    this.zoom = this.exporting.savedZoom;
    this.pan = this.exporting.savedPan;
    this.exporting = null;
    this.sortSync();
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
    const pipeline = this.ensurePipeline(this.shDegree);
    const u = pipeline.uniforms;
    const pose = this.currentPose();
    const desiredCount = activeSplatCount(scene, this.showBackground, this.angles[0]);
    if (!exportState && this.needsResort(desiredCount, pose.viewDir, pose.cameraPos)) {
      this.requestSort(pose.viewDir, desiredCount, pose.cameraPos);
    }

    gl.useProgram(pipeline.program);
    gl.bindVertexArray(this.vao);
    gl.viewport(0, 0, width, height);
    const bg = exportState ? exportState.clearColor : [0, 0, 0, 0];
    gl.clearColor(bg[0], bg[1], bg[2], bg[3]);
    gl.clear(gl.COLOR_BUFFER_BIT);

    gl.uniform2f(u.frame, width, height);
    gl.uniform2f(u.pan, this.cameraMode === "free" ? 0 : this.pan[0] * width, this.cameraMode === "free" ? 0 : this.pan[1] * height);
    gl.uniform3f(u.ndcToCamera, this.ndcToCamera[0], this.ndcToCamera[1], this.ndcToCamera[2]);
    gl.uniformMatrix3fv(u.worldToCamera, false, pose.worldToCamera);
    gl.uniform3fv(u.cameraPos, pose.cameraPos);
    gl.uniform1f(u.focal, scene.focal * fit * (this.cameraMode === "free" ? 1 : this.zoom));
    gl.uniform1ui(u.texWidthMask, this.texWidthMask);
    gl.uniform1ui(u.texWidthShift, this.texWidthShift);
    gl.uniform1ui(u.subjectSplats, this.subjectSplats);
    gl.uniform1f(u.bgAlpha, this.orbitMode === "360" ? (this.showBackground ? bgFadeAlpha(this.angles[0]) : 0) : 1.0);
    gl.uniform1f(u.ewaFilter, this.ewaFilter);
    gl.uniform1f(u.useMipComp, this.useMipComp);
    gl.uniform1f(u.nearPlane, NEAR_CULL_Z);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.posTex);
    gl.uniform1i(u.posTex, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.geomTex);
    gl.uniform1i(u.geomTex, 1);
    if (this.shDegree >= 1) {
      gl.uniform3fv(u.shScales, this.shScales);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.shTextures[0]);
      gl.uniform1i(u.shTex0, 2);
    }
    if (this.shDegree >= 2) {
      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, this.shTextures[1]);
      gl.uniform1i(u.shTex1, 3);
    }
    if (this.shDegree >= 3) {
      gl.activeTexture(gl.TEXTURE4);
      gl.bindTexture(gl.TEXTURE_2D, this.shTextures[2]);
      gl.uniform1i(u.shTex2, 4);
    }

    if (this.sortedActiveCount > 0) {
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.sortedActiveCount);
    }
    gl.bindVertexArray(null);
  }
}
