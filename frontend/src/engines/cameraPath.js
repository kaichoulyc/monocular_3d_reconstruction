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

export const DEFAULT_OVERLAY_TRANSITION = {
  enabled: false,
  intro_s: 1.2,
  outro_enabled: false,
  outro_s: 1.2,
};

export const DEFAULT_CAMERA_MOTION = {
  mode: "preset",
  preset: "subtle_drift",
  intensity: 0.35,
  loop_mode: "ping_pong",
  smoothness: 0.5,
  start_hold_s: 0,
  end_hold_s: 0,
  overlay_transition: { ...DEFAULT_OVERLAY_TRANSITION },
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

function clampFinite(raw, fallback, lo, hi) {
  const num = Number(raw);
  return Number.isFinite(num) ? clamp(num, lo, hi) : fallback;
}

export function normalizeOverlayTransition(raw) {
  if (!raw || typeof raw !== "object") {
    return { ...DEFAULT_OVERLAY_TRANSITION };
  }
  return {
    enabled: Boolean(raw.enabled),
    intro_s: clampFinite(raw.intro_s, DEFAULT_OVERLAY_TRANSITION.intro_s, 0.2, 6),
    outro_enabled: Boolean(raw.outro_enabled),
    outro_s: clampFinite(raw.outro_s, DEFAULT_OVERLAY_TRANSITION.outro_s, 0.2, 6),
  };
}

export function normalizeCameraMotion(raw) {
  if (!raw || typeof raw !== "object") {
    return {
      ...DEFAULT_CAMERA_MOTION,
      overlay_transition: { ...DEFAULT_OVERLAY_TRANSITION },
      keyframes: [],
    };
  }
  const mode = VALID_MODES.has(raw.mode) ? raw.mode : "preset";
  const preset = VALID_PRESETS.has(raw.preset) ? raw.preset : "subtle_drift";
  const loopMode = VALID_LOOPS.has(raw.loop_mode) ? raw.loop_mode : "ping_pong";
  const intensity = clampFinite(
    raw.intensity,
    DEFAULT_CAMERA_MOTION.intensity,
    0,
    1,
  );
  const smoothness = clampFinite(
    raw.smoothness,
    DEFAULT_CAMERA_MOTION.smoothness,
    0,
    1,
  );
  const startHoldS = clampFinite(
    raw.start_hold_s,
    DEFAULT_CAMERA_MOTION.start_hold_s,
    0,
    10,
  );
  const endHoldS = clampFinite(
    raw.end_hold_s,
    DEFAULT_CAMERA_MOTION.end_hold_s,
    0,
    10,
  );
  const overlayTransition = normalizeOverlayTransition(raw.overlay_transition);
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
  return {
    mode,
    preset,
    intensity,
    loop_mode: loopMode,
    smoothness,
    start_hold_s: startHoldS,
    end_hold_s: endHoldS,
    overlay_transition: overlayTransition,
    keyframes,
  };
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
  const easedPhase = opts.easeEndpoints ? smootherstep(t) : t;
  const theta = easedPhase * Math.PI * 2;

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
    const s = 0.5 - 0.5 * Math.cos(t * Math.PI * 2);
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
  const s =
    loopMode === "one_way"
      ? smootherstep(t)
      : 0.5 - 0.5 * Math.cos(t * Math.PI * 2);
  const yaw = (s - 0.5) * amp * 1.2;
  const push = basis.dist * 0.06 * intensity * s;
  const orbited = orbitAroundTarget(home.target, basis, yaw, 0);
  return {
    position: add3(orbited, scale3(basis.forward, push)),
    target: home.target,
    fov: home.fov,
  };
}

function solveTridiagonal(lower, diag, upper, rhs) {
  const n = diag.length;
  const cPrime = new Array(n);
  const dPrime = new Array(n);
  cPrime[0] = n > 1 ? upper[0] / diag[0] : 0;
  dPrime[0] = rhs[0] / diag[0];
  for (let i = 1; i < n; i += 1) {
    const denom = diag[i] - lower[i] * cPrime[i - 1];
    cPrime[i] = i < n - 1 ? upper[i] / denom : 0;
    dPrime[i] = (rhs[i] - lower[i] * dPrime[i - 1]) / denom;
  }
  const x = new Array(n);
  x[n - 1] = dPrime[n - 1];
  for (let i = n - 2; i >= 0; i -= 1) {
    x[i] = dPrime[i] - cPrime[i] * x[i + 1];
  }
  return x;
}

function solveNaturalBSplineControlPoints(values) {
  const n = values.length;
  if (n < 3) return [...values];
  const m = n - 2;
  const lower = new Array(m).fill(1);
  const diag = new Array(m).fill(4);
  const upper = new Array(m).fill(1);
  const rhs = new Array(m);
  for (let k = 0; k < m; k += 1) {
    rhs[k] = 6 * values[k + 1];
  }
  rhs[0] -= values[0];
  rhs[m - 1] -= values[n - 1];
  const interior = solveTridiagonal(lower, diag, upper, rhs);
  return [values[0], ...interior, values[n - 1]];
}

function solvePeriodicBSplineControlPoints(values) {
  const n = values.length;
  if (n < 3) return [...values];
  const lower = new Array(n).fill(1);
  const diag = new Array(n).fill(4);
  const upper = new Array(n).fill(1);
  diag[0] = 3;
  diag[n - 1] = 3;
  const rhs = values.map((v) => 6 * v);
  const u = new Array(n).fill(0);
  u[0] = 1;
  u[n - 1] = 1;
  const y = solveTridiagonal(lower, diag, upper, rhs);
  const z = solveTridiagonal(lower, diag, upper, u);
  const factor = (y[0] + y[n - 1]) / (1 + z[0] + z[n - 1]);
  return y.map((yi, i) => yi - factor * z[i]);
}

function buildSmoothedControlPoints1D(values, closed, smoothness) {
  const n = values.length;
  if (n < 3) return [...values];
  const s = clamp(smoothness, 0, 1);
  const qInterp = closed
    ? solvePeriodicBSplineControlPoints(values)
    : solveNaturalBSplineControlPoints(values);
  const q = values.map((v, i) => qInterp[i] * (1 - s) + v * s);
  if (closed) {
    // Pin B(0) = B(1) = values[0] while keeping exact C2 periodicity.
    q[0] = (6 * values[0] - q[n - 1] - q[1]) / 4;
  }
  return q;
}

function ctrlAt1D(q, i, closed) {
  const n = q.length;
  if (closed) return q[((i % n) + n) % n];
  if (i < 0) return 2 * q[0] - q[1];
  if (i >= n) return 2 * q[n - 1] - q[n - 2];
  return q[i];
}

function evalCubicBSpline1D(q, closed, seg, u) {
  const t = clamp(u, 0, 1);
  const t2 = t * t;
  const t3 = t2 * t;
  const inv = 1 - t;
  const b0 = (inv * inv * inv) / 6;
  const b1 = (3 * t3 - 6 * t2 + 4) / 6;
  const b2 = (-3 * t3 + 3 * t2 + 3 * t + 1) / 6;
  const b3 = t3 / 6;
  return (
    b0 * ctrlAt1D(q, seg - 1, closed) +
    b1 * ctrlAt1D(q, seg, closed) +
    b2 * ctrlAt1D(q, seg + 1, closed) +
    b3 * ctrlAt1D(q, seg + 2, closed)
  );
}

function sampleRawBSpline(controls, closed, segIndex, localU, fallbackDir) {
  const position = [
    evalCubicBSpline1D(controls.posX, closed, segIndex, localU),
    evalCubicBSpline1D(controls.posY, closed, segIndex, localU),
    evalCubicBSpline1D(controls.posZ, closed, segIndex, localU),
  ];
  let target = [
    evalCubicBSpline1D(controls.tgtX, closed, segIndex, localU),
    evalCubicBSpline1D(controls.tgtY, closed, segIndex, localU),
    evalCubicBSpline1D(controls.tgtZ, closed, segIndex, localU),
  ];
  if (len3(sub3(target, position)) < 1e-3) {
    target = add3(position, scale3(fallbackDir, 1e-2));
  }
  const fov = clamp(
    evalCubicBSpline1D(controls.fov, closed, segIndex, localU),
    5,
    140,
  );
  return { position, target, fov };
}

function computePoseStepDistance(prev, next, refDist) {
  const dp = len3(sub3(next.position, prev.position));
  const dirPrev = norm3(sub3(prev.target, prev.position));
  const dirNext = norm3(sub3(next.target, next.position));
  const dAngle = Math.acos(clamp(dot3(dirPrev, dirNext), -1, 1));
  const dFovRad = (Math.abs(next.fov - prev.fov) * Math.PI) / 180;
  return Math.hypot(dp, dAngle * refDist * 0.55, dFovRad * refDist * 0.45);
}

export function buildArcLengthSpline(keyframes, closed = false, smoothness = 0.5) {
  const list = Array.isArray(keyframes) ? keyframes.map(clonePose) : [];
  const isClosed = Boolean(closed) && list.length >= 3;
  const smooth = clampFinite(smoothness, DEFAULT_CAMERA_MOTION.smoothness, 0, 1);
  const segCount = list.length < 2 ? 0 : isClosed ? list.length : list.length - 1;
  const cumulative = [0];
  let totalLength = 0;

  let controls = null;
  let fallbackDir = [0, 0, -1];
  if (list.length >= 1) {
    fallbackDir = norm3(sub3(list[0].target, list[0].position), [0, 0, -1]);
  }
  if (segCount > 0) {
    controls = {
      posX: buildSmoothedControlPoints1D(list.map((k) => k.position[0]), isClosed, smooth),
      posY: buildSmoothedControlPoints1D(list.map((k) => k.position[1]), isClosed, smooth),
      posZ: buildSmoothedControlPoints1D(list.map((k) => k.position[2]), isClosed, smooth),
      tgtX: buildSmoothedControlPoints1D(list.map((k) => k.target[0]), isClosed, smooth),
      tgtY: buildSmoothedControlPoints1D(list.map((k) => k.target[1]), isClosed, smooth),
      tgtZ: buildSmoothedControlPoints1D(list.map((k) => k.target[2]), isClosed, smooth),
      fov: buildSmoothedControlPoints1D(list.map((k) => k.fov), isClosed, smooth),
    };
    const meanDist =
      list.reduce((sum, kf) => sum + len3(sub3(kf.target, kf.position)), 0) /
      list.length;
    const refDist = Math.max(1.0, meanDist);
    let prev = sampleRawBSpline(controls, isClosed, 0, 0, fallbackDir);
    for (let seg = 0; seg < segCount; seg += 1) {
      for (let s = 1; s <= ARC_SAMPLES_PER_SEG; s += 1) {
        const pt = sampleRawBSpline(
          controls,
          isClosed,
          seg,
          s / ARC_SAMPLES_PER_SEG,
          fallbackDir,
        );
        totalLength += computePoseStepDistance(prev, pt, refDist);
        cumulative.push(totalLength);
        prev = pt;
      }
    }
  }

  return {
    keyframes: list,
    closed: isClosed,
    smoothness: smooth,
    controls,
    fallbackDir,
    segCount,
    cumulative,
    totalLength,
  };
}

function evaluateSplineAtFraction(spline, s) {
  const { keyframes, closed, controls, fallbackDir, segCount, cumulative, totalLength } =
    spline;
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
    param = (lo + alpha) / ARC_SAMPLES_PER_SEG;
  }

  const seg = Math.min(segCount - 1, Math.floor(param));
  const localU = clamp(param - seg, 0, 1);
  return sampleRawBSpline(controls, closed, seg, localU, fallbackDir);
}

function mapLoopFraction(effectiveMode, u, easeLoopEndpoints) {
  const t = clamp(u, 0, 1);
  if (effectiveMode === "ping_pong") {
    return 0.5 - 0.5 * Math.cos(t * Math.PI * 2);
  }
  if (effectiveMode === "one_way" || easeLoopEndpoints) {
    return smootherstep(t);
  }
  return t;
}

export function evaluateKeyframePath(keyframes, loopMode, u, homePose, opts = {}) {
  const home = clonePose(homePose);
  const list = Array.isArray(keyframes) ? keyframes.map(clonePose) : [];
  if (list.length === 0) return home;
  if (list.length === 1) return clonePose(list[0]);

  const smoothness =
    typeof opts === "number"
      ? clampFinite(opts, DEFAULT_CAMERA_MOTION.smoothness, 0, 1)
      : clampFinite(opts?.smoothness, DEFAULT_CAMERA_MOTION.smoothness, 0, 1);
  const easeLoopEndpoints =
    typeof opts === "object" && opts !== null ? Boolean(opts.easeLoopEndpoints) : false;

  const effectiveMode =
    loopMode === "closed" && list.length < 3 ? "ping_pong" : loopMode;
  const closed = effectiveMode === "closed";
  const spline = buildArcLengthSpline(list, closed, smoothness);
  const s = mapLoopFraction(effectiveMode, u, easeLoopEndpoints);

  return evaluateSplineAtFraction(spline, s) || home;
}

export function resolveMotionTimeline(motionDurationSec, cameraMotion) {
  const motion = normalizeCameraMotion(cameraMotion);
  const motionSec = Math.max(0.5, Number(motionDurationSec) || 6);
  const startHoldSec = motion.start_hold_s;
  const endHoldSec = motion.end_hold_s;
  return {
    motionSec,
    startHoldSec,
    endHoldSec,
    totalDurationSec: startHoldSec + motionSec + endHoldSec,
  };
}

export function remapHoldTimeToCameraU(tSec, timeline) {
  const startHoldSec = Math.max(0, Number(timeline?.startHoldSec) || 0);
  const motionSec = Math.max(0.5, Number(timeline?.motionSec) || 6);
  const t = Number(tSec) || 0;
  if (t <= startHoldSec) return 0;
  if (t >= startHoldSec + motionSec) return 1;
  return (t - startHoldSec) / motionSec;
}

export function evaluateOverlayOpacity(tSec, timeline, overlayTransition) {
  const ov = normalizeOverlayTransition(overlayTransition);
  if (!ov.enabled) return 0;
  const t = Math.max(0, Number(tSec) || 0);
  const startHoldSec = Math.max(0, Number(timeline?.startHoldSec) || 0);
  const endHoldSec = Math.max(0, Number(timeline?.endHoldSec) || 0);
  const totalSec = Math.max(
    0.5,
    Number(timeline?.totalDurationSec) || startHoldSec + 6 + endHoldSec,
  );

  const introS = ov.intro_s;
  const introStart = Math.max(0, startHoldSec - introS);
  const introEnd = introStart + introS;
  let introAlpha = 0;
  if (t <= introStart) introAlpha = 1;
  else if (t < introEnd) introAlpha = 1 - smootherstep((t - introStart) / introS);

  let outroAlpha = 0;
  if (ov.outro_enabled) {
    const outroS = ov.outro_s;
    const outroStart = Math.max(0, Math.min(totalSec - outroS, totalSec - endHoldSec));
    const outroEnd = outroStart + outroS;
    if (t >= outroEnd) outroAlpha = 1;
    else if (t > outroStart) outroAlpha = smootherstep((t - outroStart) / outroS);
  }

  return clamp(Math.max(introAlpha, outroAlpha), 0, 1);
}

export function createCameraMotionSampler(
  cameraMotion,
  homePose,
  motionDurationSec = 6,
) {
  const motion = normalizeCameraMotion(cameraMotion);
  const home = clonePose(homePose);
  const timeline = resolveMotionTimeline(motionDurationSec, motion);
  const hasHolds = timeline.startHoldSec > 0 || timeline.endHoldSec > 0;
  const useCustom = motion.mode === "custom_path" && motion.keyframes.length > 0;
  const effectiveMode =
    motion.loop_mode === "closed" && motion.keyframes.length < 3
      ? "ping_pong"
      : motion.loop_mode;
  const isOneWay =
    effectiveMode === "one_way" &&
    (useCustom || motion.preset === "ken_burns");
  const spline =
    useCustom && motion.keyframes.length >= 2
      ? buildArcLengthSpline(
          motion.keyframes,
          effectiveMode === "closed",
          motion.smoothness,
        )
      : null;

  const evaluateAtU = (u) => {
    if (useCustom) {
      if (motion.keyframes.length === 1) return clonePose(motion.keyframes[0]);
      const s = mapLoopFraction(effectiveMode, u, hasHolds);
      return evaluateSplineAtFraction(spline, s) || home;
    }
    return evaluatePresetPose(
      home,
      { ...motion, easeEndpoints: hasHolds },
      u,
    );
  };

  return {
    motion,
    timeline,
    isOneWay,
    evaluateAtU,
    evaluateAtTime: (tSec) => evaluateAtU(remapHoldTimeToCameraU(tSec, timeline)),
    overlayOpacityAtTime: (tSec) =>
      evaluateOverlayOpacity(tSec, timeline, motion.overlay_transition),
  };
}

export function evaluateCameraMotion(cameraMotion, homePose, u) {
  const motion = normalizeCameraMotion(cameraMotion);
  const home = clonePose(homePose);
  if (motion.mode === "custom_path" && motion.keyframes.length > 0) {
    return evaluateKeyframePath(motion.keyframes, motion.loop_mode, u, home, {
      smoothness: motion.smoothness,
    });
  }
  return evaluatePresetPose(home, motion, u);
}

export function sampleCameraPathPositions(cameraMotion, homePose, sampleCount = 96) {
  const motion = normalizeCameraMotion(cameraMotion);
  const count = Math.max(2, Math.round(sampleCount));
  if (motion.mode === "custom_path" && motion.keyframes.length >= 2) {
    const closed = motion.loop_mode === "closed" && motion.keyframes.length >= 3;
    const spline = buildArcLengthSpline(motion.keyframes, closed, motion.smoothness);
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
