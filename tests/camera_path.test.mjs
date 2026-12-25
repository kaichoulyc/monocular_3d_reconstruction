import assert from "node:assert/strict";
import test from "node:test";

import {
  CAMERA_PRESETS,
  createCameraMotionSampler,
  evaluateCameraMotion,
  evaluateKeyframePath,
  evaluateOverlayOpacity,
  evaluatePresetPose,
  normalizeCameraMotion,
  resolveMotionTimeline,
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

test("normalizeCameraMotion clamps smoothness, holds, and overlay_transition", () => {
  const def = normalizeCameraMotion(null);
  assert.equal(def.smoothness, 0.5);
  assert.equal(def.start_hold_s, 0);
  assert.equal(def.end_hold_s, 0);
  assert.deepEqual(def.overlay_transition, {
    enabled: false,
    intro_s: 1.2,
    outro_enabled: false,
    outro_s: 1.2,
  });

  const clamped = normalizeCameraMotion({
    smoothness: 4,
    start_hold_s: -2,
    end_hold_s: 99,
    overlay_transition: {
      enabled: 1,
      intro_s: 0.01,
      outro_enabled: true,
      outro_s: 40,
    },
  });
  assert.equal(clamped.smoothness, 1);
  assert.equal(clamped.start_hold_s, 0);
  assert.equal(clamped.end_hold_s, 10);
  assert.equal(clamped.overlay_transition.enabled, true);
  assert.equal(clamped.overlay_transition.intro_s, 0.2);
  assert.equal(clamped.overlay_transition.outro_enabled, true);
  assert.equal(clamped.overlay_transition.outro_s, 6);
});

test("C2 spline pins endpoints and maintains continuous acceleration for all smoothness", () => {
  const kfs = [
    { id: "a", position: [0, 0, 0], target: [0, 0, -20], fov: 45 },
    { id: "b", position: [4, 2, -2], target: [0, 0, -20], fov: 42 },
    { id: "c", position: [9, -1, -5], target: [1, 0, -20], fov: 38 },
    { id: "d", position: [3, 1, -8], target: [0, 0, -20], fov: 48 },
  ];

  for (const smoothness of [0, 0.5, 1]) {
    // Open path endpoint pinning
    const p0 = evaluateKeyframePath(kfs, "one_way", 0, HOME, { smoothness });
    const p1 = evaluateKeyframePath(kfs, "one_way", 1, HOME, { smoothness });
    assert.ok(dist3(p0.position, kfs[0].position) < 1e-6);
    assert.ok(dist3(p1.position, kfs[3].position) < 1e-6);

    // Closed path endpoint pinning & C2 continuity across seam
    const c0 = evaluateKeyframePath(kfs, "closed", 0, HOME, { smoothness });
    const c1 = evaluateKeyframePath(kfs, "closed", 1, HOME, { smoothness });
    assert.ok(dist3(c0.position, kfs[0].position) < 1e-6);
    assert.ok(dist3(c1.position, kfs[0].position) < 1e-6);

    const pts = sampleCameraPathPositions(
      { mode: "custom_path", loop_mode: "one_way", smoothness, keyframes: kfs },
      HOME,
      200,
    );
    let maxAccelJump = 0;
    for (let i = 2; i < pts.length - 1; i += 1) {
      const aPrev = [
        pts[i][0] - 2 * pts[i - 1][0] + pts[i - 2][0],
        pts[i][1] - 2 * pts[i - 1][1] + pts[i - 2][1],
        pts[i][2] - 2 * pts[i - 1][2] + pts[i - 2][2],
      ];
      const aNext = [
        pts[i + 1][0] - 2 * pts[i][0] + pts[i - 1][0],
        pts[i + 1][1] - 2 * pts[i][1] + pts[i - 1][1],
        pts[i + 1][2] - 2 * pts[i][2] + pts[i - 1][2],
      ];
      maxAccelJump = Math.max(maxAccelJump, dist3(aPrev, aNext));
    }
    assert.ok(
      maxAccelJump < 0.01,
      `Expected smooth C2 acceleration at smoothness=${smoothness}, got jump=${maxAccelJump}`,
    );
  }
});

test("higher smoothness rounds sharp interior corner while keeping endpoints pinned", () => {
  const corner = [
    { id: "a", position: [0, 0, 0], target: [0, 0, -20], fov: 45 },
    { id: "b", position: [10, 0, 0], target: [0, 0, -20], fov: 45 },
    { id: "c", position: [10, 0, -10], target: [0, 0, -20], fov: 45 },
  ];
  const sharpPts = sampleCameraPathPositions(
    { mode: "custom_path", loop_mode: "one_way", smoothness: 0, keyframes: corner },
    HOME,
    200,
  );
  const smoothPts = sampleCameraPathPositions(
    { mode: "custom_path", loop_mode: "one_way", smoothness: 1, keyframes: corner },
    HOME,
    200,
  );
  const sharpDist = Math.min(...sharpPts.map((p) => dist3(p, corner[1].position)));
  const smoothDist = Math.min(...smoothPts.map((p) => dist3(p, corner[1].position)));
  assert.ok(sharpDist < 0.05, `smoothness=0 should pass through corner, got ${sharpDist}`);
  assert.ok(
    smoothDist > sharpDist + 0.8,
    `smoothness=1 should round corner inward (sharp=${sharpDist}, smooth=${smoothDist})`,
  );
  // Endpoints still pinned at smoothness=1
  const end0 = evaluateKeyframePath(corner, "one_way", 0, HOME, { smoothness: 1 });
  const end1 = evaluateKeyframePath(corner, "one_way", 1, HOME, { smoothness: 1 });
  assert.ok(dist3(end0.position, corner[0].position) < 1e-6);
  assert.ok(dist3(end1.position, corner[2].position) < 1e-6);
});

test("rotation-aware arc-length prevents pan whips when position stays fixed", () => {
  const kfs = [
    { id: "a", position: [0, 0, 0], target: [0, 0, -20], fov: 45 },
    { id: "b", position: [0, 0, 0], target: [20 * Math.tan(Math.PI / 3), 0, -20], fov: 45 },
    { id: "c", position: [12, 0, 0], target: [20 * Math.tan(Math.PI / 3) + 12, 0, -20], fov: 45 },
  ];
  const sampler = createCameraMotionSampler(
    { mode: "custom_path", loop_mode: "one_way", smoothness: 0, keyframes: kfs },
    HOME,
    6,
  );
  // At u=0.25 (still inside the pan segment), camera should be actively rotating
  // instead of having snapped past the entire rotation in 1 frame.
  const pStart = sampler.evaluateAtU(0);
  const pQuarter = sampler.evaluateAtU(0.25);
  const panDiff = dist3(pQuarter.target, pStart.target);
  assert.ok(panDiff > 1.0, `Expected smooth rotation progress at u=0.25, got ${panDiff}`);
});

test("additive start and end holds preserve duration and zero boundary velocity", () => {
  const kfs = [
    { id: "a", position: [0, 0, 0], target: [0, 0, -20], fov: 45 },
    { id: "b", position: [6, 0, -4], target: [0, 0, -20], fov: 45 },
    { id: "c", position: [2, 2, -8], target: [0, 0, -20], fov: 45 },
  ];
  const motion = {
    mode: "custom_path",
    loop_mode: "closed",
    start_hold_s: 1.5,
    end_hold_s: 2.0,
    smoothness: 0.5,
    keyframes: kfs,
  };
  const timeline = resolveMotionTimeline(6, motion);
  assert.equal(timeline.motionSec, 6);
  assert.equal(timeline.startHoldSec, 1.5);
  assert.equal(timeline.endHoldSec, 2.0);
  assert.equal(timeline.totalDurationSec, 9.5);

  const sampler = createCameraMotionSampler(motion, HOME, 6);
  assert.ok(dist3(sampler.evaluateAtTime(0).position, kfs[0].position) < 1e-6);
  assert.ok(dist3(sampler.evaluateAtTime(1.5).position, kfs[0].position) < 1e-6);
  assert.ok(dist3(sampler.evaluateAtTime(7.5).position, kfs[0].position) < 1e-6);
  assert.ok(dist3(sampler.evaluateAtTime(9.5).position, kfs[0].position) < 1e-6);

  // Zero velocity leaving start hold and entering end hold for closed & preset modes
  const dt = 0.01;
  const vLeaveClosed = dist3(
    sampler.evaluateAtTime(1.5 + dt).position,
    sampler.evaluateAtTime(1.5).position,
  ) / dt;
  const vEnterClosed = dist3(
    sampler.evaluateAtTime(7.5).position,
    sampler.evaluateAtTime(7.5 - dt).position,
  ) / dt;
  assert.ok(vLeaveClosed < 1e-3, `Closed exit vel too high: ${vLeaveClosed}`);
  assert.ok(vEnterClosed < 1e-3, `Closed enter vel too high: ${vEnterClosed}`);

  const presetSampler = createCameraMotionSampler(
    { mode: "preset", preset: "subtle_drift", intensity: 0.5, start_hold_s: 1, end_hold_s: 1 },
    HOME,
    4,
  );
  const vLeavePreset = dist3(
    presetSampler.evaluateAtTime(1 + dt).position,
    presetSampler.evaluateAtTime(1).position,
  ) / dt;
  assert.ok(vLeavePreset < 1e-3, `Preset exit vel too high: ${vLeavePreset}`);
});

test("evaluateOverlayOpacity handles intro, outro, and hold alignments", () => {
  const timeline = { motionSec: 6, startHoldSec: 2, endHoldSec: 2, totalDurationSec: 10 };
  assert.equal(evaluateOverlayOpacity(0, timeline, { enabled: false }), 0);

  // startHold (2s) > intro (1s): solid photo during [0, 1], dissolves [1, 2], clear after 2
  const introOnly = { enabled: true, intro_s: 1.0, outro_enabled: false, outro_s: 1.0 };
  assert.equal(evaluateOverlayOpacity(0, timeline, introOnly), 1);
  assert.equal(evaluateOverlayOpacity(1.0, timeline, introOnly), 1);
  const midIntro = evaluateOverlayOpacity(1.5, timeline, introOnly);
  assert.ok(midIntro > 0.49 && midIntro < 0.51, `Expected ~0.5 mid-fade, got ${midIntro}`);
  assert.equal(evaluateOverlayOpacity(2.0, timeline, introOnly), 0);
  assert.equal(evaluateOverlayOpacity(9.9, timeline, introOnly), 0);

  // startHold (0s) < intro (1.2s): dissolves immediately [0, 1.2]
  const noHold = { motionSec: 6, startHoldSec: 0, endHoldSec: 0, totalDurationSec: 6 };
  const ovImmediate = { enabled: true, intro_s: 1.2, outro_enabled: true, outro_s: 1.2 };
  assert.equal(evaluateOverlayOpacity(0, noHold, ovImmediate), 1);
  assert.ok(evaluateOverlayOpacity(0.6, noHold, ovImmediate) > 0.4 && evaluateOverlayOpacity(0.6, noHold, ovImmediate) < 0.6);
  assert.equal(evaluateOverlayOpacity(1.2, noHold, ovImmediate), 0);
  assert.equal(evaluateOverlayOpacity(4.8, noHold, ovImmediate), 0);
  assert.ok(evaluateOverlayOpacity(5.4, noHold, ovImmediate) > 0.4 && evaluateOverlayOpacity(5.4, noHold, ovImmediate) < 0.6);
  assert.equal(evaluateOverlayOpacity(6.0, noHold, ovImmediate), 1);

  // endHold (2s) > outro (1s): fades back [8, 9], holds solid [9, 10]
  const both = { enabled: true, intro_s: 1.0, outro_enabled: true, outro_s: 1.0 };
  assert.equal(evaluateOverlayOpacity(8.0, timeline, both), 0);
  const midOutro = evaluateOverlayOpacity(8.5, timeline, both);
  assert.ok(midOutro > 0.49 && midOutro < 0.51);
  assert.equal(evaluateOverlayOpacity(9.0, timeline, both), 1);
  assert.equal(evaluateOverlayOpacity(10.0, timeline, both), 1);
});
