import assert from "node:assert/strict";
import test from "node:test";

import {
  CAMERA_PRESETS,
  evaluateCameraMotion,
  evaluateKeyframePath,
  evaluatePresetPose,
  normalizeCameraMotion,
  sampleCameraPathPositions,
} from "../frontend/src/engines/cameraPath.js";

const HOME = {
  position: [0, 0, 0],
  target: [0, 0, -20],
  fov: 45,
};

function dist3(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

test("normalizeCameraMotion fills defaults and clamps intensity and fov", () => {
  const def = normalizeCameraMotion(null);
  assert.equal(def.mode, "preset");
  assert.equal(def.preset, "subtle_drift");
  assert.equal(def.intensity, 0.35);
  assert.equal(def.loop_mode, "ping_pong");
  assert.deepEqual(def.keyframes, []);

  const weird = normalizeCameraMotion({
    mode: "invalid",
    preset: "nope",
    intensity: 2.5,
    loop_mode: "bogus",
    keyframes: [{ id: "k1", position: [1, 2, 3], target: [0, 0, -10], fov: 200 }],
  });
  assert.equal(weird.mode, "preset");
  assert.equal(weird.preset, "subtle_drift");
  assert.equal(weird.intensity, 1);
  assert.equal(weird.loop_mode, "ping_pong");
  assert.equal(weird.keyframes[0].fov, 140);
});

test("all camera presets loop seamlessly at u=0 and u=1", () => {
  for (const preset of CAMERA_PRESETS) {
    const a = evaluatePresetPose(
      HOME,
      { preset: preset.id, intensity: 0.4, loopMode: "ping_pong" },
      0,
    );
    const b = evaluatePresetPose(
      HOME,
      { preset: preset.id, intensity: 0.4, loopMode: "ping_pong" },
      1,
    );
    assert.ok(dist3(a.position, b.position) < 1e-6, `${preset.id} pos mismatch`);
    assert.ok(dist3(a.target, b.target) < 1e-6, `${preset.id} target mismatch`);
    assert.equal(a.fov, b.fov);
  }
});

test("living_still and zero intensity stay locked at home pose", () => {
  const still = evaluatePresetPose(
    HOME,
    { preset: "living_still", intensity: 1.0 },
    0.37,
  );
  assert.deepEqual(still.position, HOME.position);
  assert.deepEqual(still.target, HOME.target);

  const zero = evaluatePresetPose(
    HOME,
    { preset: "gentle_arc", intensity: 0 },
    0.25,
  );
  assert.deepEqual(zero.position, HOME.position);
});

test("custom keyframe path handles ping_pong, closed, and one_way modes", () => {
  const kfs = [
    { id: "a", position: [0, 0, 0], target: [0, 0, -20], fov: 45 },
    { id: "b", position: [4, 1, -2], target: [0, 0, -20], fov: 40 },
    { id: "c", position: [8, 0, -4], target: [1, 0, -20], fov: 35 },
    { id: "d", position: [2, -1, -6], target: [0, 0, -20], fov: 50 },
  ];

  // Ping-pong loops and reaches the last keyframe at u=0.5.
  const pp0 = evaluateKeyframePath(kfs, "ping_pong", 0, HOME);
  const ppMid = evaluateKeyframePath(kfs, "ping_pong", 0.5, HOME);
  const pp1 = evaluateKeyframePath(kfs, "ping_pong", 1, HOME);
  assert.ok(dist3(pp0.position, kfs[0].position) < 1e-6);
  assert.ok(dist3(ppMid.position, kfs[3].position) < 1e-6);
  assert.ok(dist3(pp1.position, kfs[0].position) < 1e-6);

  // Closed loop starts and ends at first keyframe.
  const cl0 = evaluateKeyframePath(kfs, "closed", 0, HOME);
  const cl1 = evaluateKeyframePath(kfs, "closed", 1, HOME);
  assert.ok(dist3(cl0.position, kfs[0].position) < 1e-6);
  assert.ok(dist3(cl1.position, kfs[0].position) < 1e-6);

  // One-way starts at first keyframe and ends at last keyframe.
  const ow0 = evaluateKeyframePath(kfs, "one_way", 0, HOME);
  const ow1 = evaluateKeyframePath(kfs, "one_way", 1, HOME);
  assert.ok(dist3(ow0.position, kfs[0].position) < 1e-6);
  assert.ok(dist3(ow1.position, kfs[3].position) < 1e-6);
});

test("arc-length spline maintains near-constant speed across uneven segments", () => {
  const kfs = [
    { id: "a", position: [0, 0, 0], target: [0, 0, -20], fov: 45 },
    { id: "b", position: [1, 0, 0], target: [0, 0, -20], fov: 45 },
    { id: "c", position: [11, 0, 0], target: [0, 0, -20], fov: 45 },
  ];
  const pts = sampleCameraPathPositions(
    { mode: "custom_path", loop_mode: "one_way", keyframes: kfs },
    HOME,
    20,
  );
  const steps = [];
  for (let i = 1; i < pts.length; i += 1) {
    steps.push(dist3(pts[i - 1], pts[i]));
  }
  const minStep = Math.min(...steps);
  const maxStep = Math.max(...steps);
  assert.ok(
    maxStep / Math.max(1e-6, minStep) < 1.35,
    `Expected near-uniform arc-length steps, got ${minStep.toFixed(3)}..${maxStep.toFixed(3)}`,
  );
});

test("evaluateCameraMotion falls back to preset when custom_path has no keyframes", () => {
  const motion = { mode: "custom_path", preset: "living_still", keyframes: [] };
  const pose = evaluateCameraMotion(motion, HOME, 0.4);
  assert.deepEqual(pose.position, HOME.position);
});
