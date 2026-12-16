import assert from "node:assert/strict";
import test from "node:test";

import {
  MAX_TILT,
  MAX_ZOOM,
  MIN_ZOOM,
  TILT_COVERAGE,
  clampPan,
  clampTilt,
  clampZoom,
  zoomAroundPoint,
} from "../web/viewer.js";

test("clampZoom enforces [0.5, 4] bounds", () => {
  assert.equal(clampZoom(0.1), MIN_ZOOM);
  assert.equal(clampZoom(0.5), 0.5);
  assert.equal(clampZoom(1.75), 1.75);
  assert.equal(clampZoom(8), MAX_ZOOM);
});

test("clampPan centers at <= 1x and bounds pan proportionally above 1x", () => {
  assert.deepEqual(clampPan(0.3, -0.4, 0.5), [0, 0]);
  assert.deepEqual(clampPan(0.3, -0.4, 1), [0, 0]);
  assert.deepEqual(clampPan(0.8, -0.8, 2), [0.5, -0.5]);
  assert.deepEqual(clampPan(0.25, -0.3, 2), [0.25, -0.3]);
});

test("zoomAroundPoint keeps the anchored cursor point fixed", () => {
  const anchorX = 0.25;
  const anchorY = -0.25;
  const zoomedIn = zoomAroundPoint(0, 0, 1, 2, anchorX, anchorY);
  assert.equal(zoomedIn.zoom, 2);
  assert.deepEqual(zoomedIn.pan, [-0.25, 0.25]);

  const zoomedOut = zoomAroundPoint(
    zoomedIn.pan[0],
    zoomedIn.pan[1],
    zoomedIn.zoom,
    0.5,
    anchorX,
    anchorY,
  );
  assert.equal(zoomedOut.zoom, 1);
  assert.deepEqual(zoomedOut.pan, [0, 0]);
});

test("clampTilt caps rotation at MAX_TILT and scales diagonal/long-focal tilt", () => {
  const [yaw, pitch] = clampTilt(1, 0, 1000, 1000, 1000);
  assert.ok(Math.abs(yaw - MAX_TILT) < 1e-12);
  assert.equal(pitch, 0);
  assert.ok(yaw > Math.PI / 40);

  const [diagYaw, diagPitch] = clampTilt(1, 1, 1000, 1000, 1000);
  assert.ok(Math.hypot(diagYaw, diagPitch) <= MAX_TILT + 1e-12);

  const [teleYaw, telePitch] = clampTilt(1, 0, 1000, 1000, 2000);
  const expectedTele = Math.atan((TILT_COVERAGE * 1000) / 2000);
  assert.ok(Math.abs(teleYaw - expectedTele) < 1e-12);
  assert.equal(telePitch, 0);
});
