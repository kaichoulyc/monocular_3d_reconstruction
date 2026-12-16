import assert from "node:assert/strict";
import test from "node:test";

import {
  exportVideoSize,
  loopOrbitAngles,
  pickVideoMimeType,
} from "../web/video_export.js";

test("pickVideoMimeType prefers MP4, falls back to WebM, and handles none", () => {
  const mp4 = pickVideoMimeType(
    type => type === "video/mp4;codecs=avc1.42E01E" || type === "video/webm;codecs=vp9",
  );
  assert.deepEqual(mp4, { mimeType: "video/mp4;codecs=avc1.42E01E", ext: "mp4" });

  const webm = pickVideoMimeType(type => type === "video/webm;codecs=vp8");
  assert.deepEqual(webm, { mimeType: "video/webm;codecs=vp8", ext: "webm" });

  const none = pickVideoMimeType(() => false);
  assert.deepEqual(none, { mimeType: "", ext: "webm" });
});

test("exportVideoSize enforces even dimensions and caps maxEdge without upscaling", () => {
  const smallOdd = exportVideoSize(801, 603, 1280);
  assert.deepEqual(smallOdd, { width: 802, height: 604 });
  assert.equal(smallOdd.width % 2, 0);
  assert.equal(smallOdd.height % 2, 0);

  const large = exportVideoSize(4000, 3000, 1280);
  assert.deepEqual(large, { width: 1280, height: 960 });
  assert.equal(large.width % 2, 0);
  assert.equal(large.height % 2, 0);

  const portrait = exportVideoSize(1501, 3001, 1280);
  assert.equal(portrait.height, 1280);
  assert.equal(portrait.width % 2, 0);
  assert.ok(Math.abs(portrait.width / portrait.height - 1501 / 3001) < 0.01);
});

test("loopOrbitAngles is periodic, bounded by maxAngle, and has 2D parallax", () => {
  const maxAngle = Math.PI / 20;
  const start = loopOrbitAngles(0, maxAngle);
  const end = loopOrbitAngles(1, maxAngle);
  assert.ok(Math.abs(start[0] - end[0]) < 1e-12);
  assert.ok(Math.abs(start[1] - end[1]) < 1e-12);

  let maxAbsYaw = 0;
  let maxAbsPitch = 0;
  for (let i = 0; i < 64; i += 1) {
    const [yaw, pitch] = loopOrbitAngles(i / 64, maxAngle);
    assert.ok(Math.hypot(yaw, pitch) <= maxAngle + 1e-12);
    maxAbsYaw = Math.max(maxAbsYaw, Math.abs(yaw));
    maxAbsPitch = Math.max(maxAbsPitch, Math.abs(pitch));
  }
  assert.ok(maxAbsYaw > 0.1);
  assert.ok(maxAbsPitch > 0.05);
});
