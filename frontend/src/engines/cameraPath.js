/**
 * Pure camera motion presets and centripetal Catmull-Rom spline math.
 * Zero Three.js or DOM dependencies so Node tests can run directly.
 */

export const CAMERA_PRESETS = [
  {
    id: "subtle_drift",
    label: "Subtle Drift",
    description: "Gentle horizontal slider sway that loops seamlessly.",
  },
  {
    id: "living_still",
    label: "Living Still",
    description: "Static tripod — only lights, water, mist, and props animate.",
  },
  {
    id: "slow_push",
    label: "Slow Push-In",
    description: "Calm breathing dolly push-in and pull-back.",
  },
  {
    id: "gentle_arc",
    label: "Gentle Arc",
    description: "Shallow horizontal orbit around the scene focus depth.",
  },
  {
    id: "ken_burns",
    label: "Ken Burns",
    description: "Smooth lateral drift with slight forward push.",
  },
];

export const PATH_LOOP_MODES = [
  { id: "ping_pong", label: "Ping-Pong" },
  { id: "closed", label: "Closed Loop" },
  { id: "one_way", label: "One-Way" },
];

export const DEFAULT_CAMERA_MOTION = {
  mode: "preset",
  preset: "subtle_drift",
  intensity: 0.35,
  loop_mode: "ping_pong",
  keyframes: [],
};

const VALID_MODES = new Set(["preset", "custom_path"]);
const VALID_PRESETS = new Set(CAMERA_PRESETS.map((p) => p.id));
const VALID_LOOPS = new Set(PATH_LOOP_MODES.map((m) => m.id));
const EPS = 1e-6;
const ARC_SAMPLES_PER_SEG = 48;

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function smootherstep(t) {
  const u = clamp(t, 0, 1);
  return u * u * u * (u * (u * 6 - 15) + 10);
}

function sub3(a, b) {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function add3(a, b) {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

function scale3(v, s) {
  return [v[0] * s, v[1] * s, v[2] * s];
}

function dot3(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function cross3(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function len3(v) {
  return Math.hypot(v[0], v[1], v[2]);
}

function norm3(v, fallback = [0, 0, -1]) {
  const l = len3(v);
  return l > EPS ? [v[0] / l, v[1] / l, v[2] / l] : [...fallback];
}

function lerp3(a, b, t) {
  return [
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t,
  ];
}

function toVec3(raw, fallback) {
  if (Array.isArray(raw) && raw.length === 3) {
    const x = Number(raw[0]);
    const y = Number(raw[1]);
    const z = Number(raw[2]);
    if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
      return [x, y, z];
    }
  }
  return [...fallback];
}

function clonePose(pose) {
  return {
    position: toVec3(pose?.position, [0, 0, 0]),
    target: toVec3(pose?.target, [0, 0, -20]),
    fov: clamp(Number(pose?.fov) || 45, 5, 140),
  };
}

export function normalizeCameraMotion(raw) {
  if (!raw || typeof raw !== "object") {
    return { ...DEFAULT_CAMERA_MOTION, keyframes: [] };
  }
  const mode = VALID_MODES.has(raw.mode) ? raw.mode : "preset";
  const preset = VALID_PRESETS.has(raw.preset) ? raw.preset : "subtle_drift";
  const loopMode = VALID_LOOPS.has(raw.loop_mode) ? raw.loop_mode : "ping_pong";
  const intensityRaw = Number(raw.intensity);
  const intensity = Number.isFinite(intensityRaw)
    ? clamp(intensityRaw, 0, 1)
    : DEFAULT_CAMERA_MOTION.intensity;
  const keyframes = Array.isArray(raw.keyframes)
    ? raw.keyframes
        .filter((kf) => kf && typeof kf === "object")
        .map((kf, idx) => ({
          id: String(kf.id || `kf_${idx + 1}`),
          position: toVec3(kf.position, [0, 0, 0]),
          target: toVec3(kf.target, [0, 0, -20]),
          fov: clamp(Number(kf.fov) || 45, 5, 140),
        }))
    : [];
  return { mode, preset, intensity, loop_mode: loopMode, keyframes };
}

function computeBasis(homePose) {
  const toTarget = sub3(homePose.target, homePose.position);
  const dist = Math.max(0.5, len3(toTarget));
  const forward = norm3(toTarget, [0, 0, -1]);
  const worldUp = Math.abs(dot3(forward, [0, 1, 0])) > 0.96 ? [0, 0, 1] : [0, 1, 0];
  const right = norm3(cross3(forward, worldUp), [1, 0, 0]);
  const up = norm3(cross3(right, forward), [0, 1, 0]);
  return { forward, right, up, dist };
}

function orbitAroundTarget(target, basis, yaw, pitch) {
  const cosP = Math.cos(pitch);
  const sinP = Math.sin(pitch);
  const cosY = Math.cos(yaw);
  const sinY = Math.sin(yaw);
  // Direction from target back toward camera.
  const dir = add3(
    add3(
      scale3(basis.forward, -cosP * cosY),
      scale3(basis.right, cosP * sinY),
    ),
    scale3(basis.up, sinP),
  );
  return add3(target, scale3(dir, basis.dist));
}

export function evaluatePresetPose(homePose, opts = {}, u = 0) {
  const home = clonePose(homePose);
  const preset = VALID_PRESETS.has(opts.preset) ? opts.preset : "subtle_drift";
  const intensity = clamp(
    Number.isFinite(Number(opts.intensity)) ? Number(opts.intensity) : 0.35,
    0,
    1,
  );
  const loopMode = VALID_LOOPS.has(opts.loopMode ?? opts.loop_mode)
    ? (opts.loopMode ?? opts.loop_mode)
    : "ping_pong";
  const t = clamp(u, 0, 1);

  if (preset === "living_still" || intensity <= 0) {
    return home;
  }

  const basis = computeBasis(home);
  const fovRad = (home.fov * Math.PI) / 180;
  const baseMaxAngle = Math.min(0.14, fovRad * 0.16);
  const amp = baseMaxAngle * intensity;
  const theta = t * Math.PI * 2;

  if (preset === "subtle_drift") {
    const yaw = amp * Math.sin(theta);
    const pitch = amp * 0.08 * (1 - Math.cos(theta));
    return {
      position: orbitAroundTarget(home.target, basis, yaw, pitch),
      target: home.target,
      fov: home.fov,
    };
  }

  if (preset === "slow_push") {
    const s = 0.5 - 0.5 * Math.cos(theta);
    const offset = basis.dist * 0.14 * intensity * s;
    return {
      position: add3(home.position, scale3(basis.forward, offset)),
      target: home.target,
      fov: home.fov,
    };
  }

  if (preset === "gentle_arc") {
    const yaw = amp * 1.15 * Math.sin(theta);
    const pitch = -amp * 0.18 * (Math.cos(theta) - 1);
    return {
      position: orbitAroundTarget(home.target, basis, yaw, pitch),
      target: home.target,
      fov: home.fov,
    };
  }

  // ken_burns
  const s = loopMode === "one_way" ? smootherstep(t) : 0.5 - 0.5 * Math.cos(theta);
  const yaw = (s - 0.5) * amp * 1.2;
  const push = basis.dist * 0.06 * intensity * s;
  const orbited = orbitAroundTarget(home.target, basis, yaw, 0);
  return {
    position: add3(orbited, scale3(basis.forward, push)),
    target: home.target,
    fov: home.fov,
  };
}

function knotStep(p0, p1) {
  return Math.max(1e-4, Math.sqrt(len3(sub3(p1, p0))));
}

function catmullRomCentripetal3(p0, p1, p2, p3, u) {
  const t0 = 0;
  const t1 = t0 + knotStep(p0, p1);
  const t2 = t1 + knotStep(p1, p2);
  const t3 = t2 + knotStep(p2, p3);
  const t = t1 + clamp(u, 0, 1) * (t2 - t1);

  const a1 = add3(
    scale3(p0, (t1 - t) / (t1 - t0)),
    scale3(p1, (t - t0) / (t1 - t0)),
  );
  const a2 = add3(
    scale3(p1, (t2 - t) / (t2 - t1)),
    scale3(p2, (t - t1) / (t2 - t1)),
  );
  const a3 = add3(
    scale3(p2, (t3 - t) / (t3 - t2)),
    scale3(p3, (t - t2) / (t3 - t2)),
  );

  const b1 = add3(
    scale3(a1, (t2 - t) / (t2 - t0)),
    scale3(a2, (t - t0) / (t2 - t0)),
  );
  const b2 = add3(
    scale3(a2, (t3 - t) / (t3 - t1)),
    scale3(a3, (t - t1) / (t3 - t1)),
  );

  return add3(
    scale3(b1, (t2 - t) / (t2 - t1)),
    scale3(b2, (t - t1) / (t2 - t1)),
  );
}

function catmullRomScalar(v0, v1, v2, v3, u) {
  const t = clamp(u, 0, 1);
  const t2 = t * t;
  const t3 = t2 * t;
  return (
    0.5 *
    (2 * v1 +
      (-v0 + v2) * t +
      (2 * v0 - 5 * v1 + 4 * v2 - v3) * t2 +
      (-v0 + 3 * v1 - 3 * v2 + v3) * t3)
  );
}

function sampleRawSpline(keyframes, closed, segIndex, localU) {
  const n = keyframes.length;
  const idx = (i) => {
    if (closed) return ((i % n) + n) % n;
    return clamp(i, 0, n - 1);
  };
  const k0 = keyframes[idx(segIndex - 1)];
  const k1 = keyframes[idx(segIndex)];
  const k2 = keyframes[idx(segIndex + 1)];
  const k3 = keyframes[idx(segIndex + 2)];
  return {
    position: catmullRomCentripetal3(k0.position, k1.position, k2.position, k3.position, localU),
    target: catmullRomCentripetal3(k0.target, k1.target, k2.target, k3.target, localU),
    fov: clamp(catmullRomScalar(k0.fov, k1.fov, k2.fov, k3.fov, localU), 5, 140),
  };
}

export function buildArcLengthSpline(keyframes, closed = false) {
  const list = Array.isArray(keyframes) ? keyframes.map(clonePose) : [];
  const isClosed = Boolean(closed) && list.length >= 3;
  const segCount = list.length < 2 ? 0 : isClosed ? list.length : list.length - 1;
  const cumulative = [0];
  let totalLength = 0;

  if (segCount > 0) {
    let prev = list[0].position;
    for (let seg = 0; seg < segCount; seg += 1) {
      for (let s = 1; s <= ARC_SAMPLES_PER_SEG; s += 1) {
        const pt = sampleRawSpline(list, isClosed, seg, s / ARC_SAMPLES_PER_SEG).position;
        totalLength += len3(sub3(pt, prev));
        cumulative.push(totalLength);
        prev = pt;
      }
    }
  }

  return { keyframes: list, closed: isClosed, segCount, cumulative, totalLength };
}

function evaluateSplineAtFraction(spline, s) {
  const { keyframes, closed, segCount, cumulative, totalLength } = spline;
  if (keyframes.length === 0) return null;
  if (keyframes.length === 1) return clonePose(keyframes[0]);
  const f = clamp(s, 0, 1);
  if (f <= 0) return clonePose(keyframes[0]);
  if (f >= 1) return clonePose(closed ? keyframes[0] : keyframes[keyframes.length - 1]);

  if (keyframes.length === 2 && !closed) {
    const a = keyframes[0];
    const b = keyframes[1];
    return {
      position: lerp3(a.position, b.position, f),
      target: lerp3(a.target, b.target, f),
      fov: a.fov + (b.fov - a.fov) * f,
    };
  }

  // Fallback to uniform parameter spacing when camera position doesn't move
  // (e.g., pure pan/zoom keyframes at the same tripod point).
  let param = f * segCount;
  if (totalLength > 1e-4) {
    const targetDist = f * totalLength;
    let lo = 0;
    let hi = cumulative.length - 1;
    while (lo < hi - 1) {
      const mid = (lo + hi) >> 1;
      if (cumulative[mid] < targetDist) lo = mid;
      else hi = mid;
    }
    const d0 = cumulative[lo];
    const d1 = cumulative[hi];
    const alpha = d1 > d0 ? (targetDist - d0) / (d1 - d0) : 0;
    param = ((lo + alpha) / ARC_SAMPLES_PER_SEG);
  }

  const seg = Math.min(segCount - 1, Math.floor(param));
  const localU = clamp(param - seg, 0, 1);
  return sampleRawSpline(keyframes, closed, seg, localU);
}

export function evaluateKeyframePath(keyframes, loopMode, u, homePose) {
  const home = clonePose(homePose);
  const list = Array.isArray(keyframes) ? keyframes.map(clonePose) : [];
  if (list.length === 0) return home;
  if (list.length === 1) return clonePose(list[0]);

  const effectiveMode =
    loopMode === "closed" && list.length < 3 ? "ping_pong" : loopMode;
  const closed = effectiveMode === "closed";
  const spline = buildArcLengthSpline(list, closed);
  const t = clamp(u, 0, 1);

  let s = t;
  if (effectiveMode === "ping_pong") {
    s = 0.5 - 0.5 * Math.cos(t * Math.PI * 2);
  } else if (effectiveMode === "one_way") {
    s = smootherstep(t);
  }

  return evaluateSplineAtFraction(spline, s) || home;
}

export function evaluateCameraMotion(cameraMotion, homePose, u) {
  const motion = normalizeCameraMotion(cameraMotion);
  const home = clonePose(homePose);
  if (motion.mode === "custom_path" && motion.keyframes.length > 0) {
    return evaluateKeyframePath(motion.keyframes, motion.loop_mode, u, home);
  }
  return evaluatePresetPose(home, motion, u);
}

export function sampleCameraPathPositions(cameraMotion, homePose, sampleCount = 96) {
  const motion = normalizeCameraMotion(cameraMotion);
  const count = Math.max(2, Math.round(sampleCount));
  if (motion.mode === "custom_path" && motion.keyframes.length >= 2) {
    const closed = motion.loop_mode === "closed" && motion.keyframes.length >= 3;
    const spline = buildArcLengthSpline(motion.keyframes, closed);
    const pts = [];
    for (let i = 0; i <= count; i += 1) {
      const pose = evaluateSplineAtFraction(spline, i / count);
      if (pose) pts.push(pose.position);
    }
    return pts;
  }
  const pts = [];
  for (let i = 0; i <= count; i += 1) {
    pts.push(evaluateCameraMotion(motion, homePose, i / count).position);
  }
  return pts;
}
