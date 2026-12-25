import assert from "node:assert/strict";
import test from "node:test";

import {
  WEBCODECS_H264_CODECS,
  exportVideoSize,
  loopOrbitAngles,
  pickVideoMimeType,
  pickWebCodecsConfig,
  presetOrbitAngles,
  recommendedVideoBitrate,
  recordLoopVideo,
} from "../web/video_export.js";

test("pickVideoMimeType prefers MP4 H.264 levels, falls back to WebM, and handles none", () => {
  const highMp4 = pickVideoMimeType(
    type => type === "video/mp4;codecs=avc1.640028" || type === "video/webm;codecs=vp9",
  );
  assert.deepEqual(highMp4, { mimeType: "video/mp4;codecs=avc1.640028", ext: "mp4" });

  const baseMp4 = pickVideoMimeType(
    type => type === "video/mp4;codecs=avc1.42E01E" || type === "video/webm;codecs=vp9",
  );
  assert.deepEqual(baseMp4, { mimeType: "video/mp4;codecs=avc1.42E01E", ext: "mp4" });

  const webm = pickVideoMimeType(type => type === "video/webm;codecs=vp8");
  assert.deepEqual(webm, { mimeType: "video/webm;codecs=vp8", ext: "webm" });

  const none = pickVideoMimeType(() => false);
  assert.deepEqual(none, { mimeType: "", ext: "webm" });
});

test("pickWebCodecsConfig returns first supported H.264 config or null", async () => {
  const supported = await pickWebCodecsConfig(1280, 720, 30, 8_000_000, async cfg => ({
    supported: cfg.codec === "avc1.420028",
    config: { ...cfg },
  }));
  assert.equal(supported?.codec, "avc1.420028");
  assert.equal(supported?.avc?.format, "avc");

  const none = await pickWebCodecsConfig(1280, 720, 30, 8_000_000, async () => ({
    supported: false,
  }));
  assert.equal(none, null);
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

test("recordLoopVideo encodes exact frames via WebCodecs and closes VideoFrames", async () => {
  let encodedFrames = 0;
  let closedFrames = 0;
  let finalized = false;
  let exportEnded = false;
  const anglesLog = [];

  class FakeVideoFrame {
    constructor(_canvas, init) {
      this.timestamp = init.timestamp;
    }
    close() {
      closedFrames += 1;
    }
  }

  class FakeVideoEncoder {
    static async isConfigSupported(cfg) {
      return { supported: cfg.codec === "avc1.42E01F", config: cfg };
    }
    constructor({ output }) {
      this.output = output;
      this.state = "unconfigured";
      this.encodeQueueSize = 0;
    }
    configure() {
      this.state = "configured";
    }
    encode(frame) {
      encodedFrames += 1;
      const meta =
        encodedFrames === 1
          ? { decoderConfig: { codec: "avc1.42E01F", description: new Uint8Array([1, 66, 0, 31]) } }
          : {};
      this.output({ byteLength: 4 }, meta);
      assert.ok(Number.isFinite(frame.timestamp));
    }
    async flush() {}
    close() {
      this.state = "closed";
    }
  }

  class FakeMuxer {
    constructor({ target }) {
      this.target = target;
      this.chunks = 0;
    }
    addVideoChunk() {
      this.chunks += 1;
    }
    finalize() {
      finalized = true;
      this.target.buffer = new Uint8Array([0, 0, 0, 24, 102, 116, 121, 112]).buffer;
    }
  }

  class FakeArrayBufferTarget {
    constructor() {
      this.buffer = new ArrayBuffer(0);
    }
  }

  const viewer = {
    scene: { width: 800, height: 600 },
    canvas: {},
    maxTiltForSize: () => Math.PI / 20,
    beginExport: () => {},
    setExportAngles: angles => anglesLog.push(angles),
    endExport: () => {
      exportEnded = true;
    },
  };

  const result = await recordLoopVideo(viewer, {
    durationMs: 1000,
    fps: 10,
    VideoEncoderCtor: FakeVideoEncoder,
    VideoFrameCtor: FakeVideoFrame,
    loadMuxer: async () => ({ Muxer: FakeMuxer, ArrayBufferTarget: FakeArrayBufferTarget }),
  });

  assert.equal(encodedFrames, 10);
  assert.equal(closedFrames, 10);
  assert.equal(anglesLog.length, 10);
  assert.equal(finalized, true);
  assert.equal(exportEnded, true);
  assert.equal(result.ext, "mp4");
  assert.equal(result.mimeType, "video/mp4");
  assert.equal(result.blob.size, 8);
});

test("recordLoopVideo transcodes WebM MediaRecorder output to MP4 via server fallback", async () => {
  const prevRaf = globalThis.requestAnimationFrame;
  globalThis.requestAnimationFrame = cb => setTimeout(() => cb(performance.now() + 5000), 0);

  class FakeMediaRecorder {
    static isTypeSupported(type) {
      return type === "video/webm;codecs=vp9";
    }
    constructor() {
      this.state = "inactive";
      this.mimeType = "video/webm;codecs=vp9";
    }
    start() {
      this.state = "recording";
    }
    stop() {
      this.state = "inactive";
      this.ondataavailable?.({ data: new Blob(["webm-data"], { type: "video/webm" }) });
      this.onstop?.();
    }
  }

  const viewer = {
    scene: { width: 800, height: 600 },
    canvas: { captureStream: () => ({ getTracks: () => [{ stop: () => {} }] }) },
    maxTiltForSize: () => Math.PI / 20,
    beginExport: () => {},
    setExportAngles: () => {},
    endExport: () => {},
  };

  let transcodedType = "";
  try {
    const result = await recordLoopVideo(viewer, {
      durationMs: 100,
      VideoEncoderCtor: undefined,
      MediaRecorderCtor: FakeMediaRecorder,
      transcodeToMp4Impl: async blob => {
        transcodedType = blob.type;
        return {
          blob: new Blob(["mp4-data"], { type: "video/mp4" }),
          ext: "mp4",
          mimeType: "video/mp4",
        };
      },
    });
    assert.equal(transcodedType, "video/webm;codecs=vp9");
    assert.equal(result.ext, "mp4");
    assert.equal(result.mimeType, "video/mp4");
    assert.equal(await result.blob.text(), "mp4-data");
  } finally {
    globalThis.requestAnimationFrame = prevRaf;
  }
});

test("recordLoopVideo falls back to MediaRecorder + MP4 transcode when WebCodecs omits decoderConfig", async () => {
  const prevRaf = globalThis.requestAnimationFrame;
  globalThis.requestAnimationFrame = cb => setTimeout(() => cb(performance.now() + 5000), 0);
  let finalizeCalled = false;

  class FakeVideoFrame {
    constructor(_canvas, init) {
      this.timestamp = init.timestamp;
    }
    close() {}
  }

  class NullDecoderConfigEncoder {
    static async isConfigSupported(cfg) {
      return { supported: cfg.codec === "avc1.42E01F", config: cfg };
    }
    constructor({ output }) {
      this.output = output;
      this.state = "unconfigured";
      this.encodeQueueSize = 0;
    }
    configure() {
      this.state = "configured";
    }
    encode() {
      this.output({ byteLength: 4 }, {});
    }
    async flush() {}
    close() {
      this.state = "closed";
    }
  }

  class FakeMuxer {
    addVideoChunk() {}
    finalize() {
      finalizeCalled = true;
    }
  }

  class FakeArrayBufferTarget {
    constructor() {
      this.buffer = new ArrayBuffer(0);
    }
  }

  class FakeMediaRecorder {
    static isTypeSupported(type) {
      return type === "video/webm;codecs=vp9";
    }
    constructor() {
      this.state = "inactive";
      this.mimeType = "video/webm;codecs=vp9";
    }
    start() {
      this.state = "recording";
    }
    stop() {
      this.state = "inactive";
      this.ondataavailable?.({ data: new Blob(["webm-fallback"], { type: "video/webm" }) });
      this.onstop?.();
    }
  }

  const viewer = {
    scene: { width: 800, height: 600 },
    canvas: { captureStream: () => ({ getTracks: () => [{ stop: () => {} }] }) },
    maxTiltForSize: () => Math.PI / 20,
    beginExport: () => {},
    setExportAngles: () => {},
    endExport: () => {},
  };

  try {
    const result = await recordLoopVideo(viewer, {
      durationMs: 100,
      fps: 10,
      VideoEncoderCtor: NullDecoderConfigEncoder,
      VideoFrameCtor: FakeVideoFrame,
      MediaRecorderCtor: FakeMediaRecorder,
      loadMuxer: async () => ({ Muxer: FakeMuxer, ArrayBufferTarget: FakeArrayBufferTarget }),
      transcodeToMp4Impl: async () => ({
        blob: new Blob(["mp4-from-fallback"], { type: "video/mp4" }),
        ext: "mp4",
        mimeType: "video/mp4",
      }),
    });
    assert.equal(finalizeCalled, false);
    assert.equal(result.ext, "mp4");
    assert.equal(result.mimeType, "video/mp4");
    assert.equal(await result.blob.text(), "mp4-from-fallback");
  } finally {
    globalThis.requestAnimationFrame = prevRaf;
  }
});

test("H.264 High Level 5.1/5.2 probing, bitrate scaling, and presetOrbitAngles", async () => {
  assert.ok(WEBCODECS_H264_CODECS.includes("avc1.640034"));
  assert.ok(WEBCODECS_H264_CODECS.includes("avc1.640033"));

  const b1080 = recommendedVideoBitrate(1920, 1080, 30, "high");
  const b4k = recommendedVideoBitrate(3840, 2160, 30, "high");
  assert.ok(b1080 >= 20_000_000 && b1080 <= 30_000_000);
  assert.ok(b4k > b1080 * 2);

  const highCfg = await pickWebCodecsConfig(3840, 2160, 30, b4k, async cfg => ({
    supported: cfg.codec === "avc1.640033" && cfg.bitrateMode === undefined,
    config: { ...cfg },
  }));
  assert.equal(highCfg?.codec, "avc1.640033");

  const maxAngle = 0.16;
  assert.deepEqual(presetOrbitAngles(0.3, maxAngle, { preset: "living_still" }), [0, 0]);
  const s0 = presetOrbitAngles(0, maxAngle, { preset: "subtle_drift", intensity: 0.35 });
  const s1 = presetOrbitAngles(1, maxAngle, { preset: "subtle_drift", intensity: 0.35 });
  assert.ok(Math.abs(s0[0] - s1[0]) < 1e-12);
  assert.ok(Math.abs(s0[1] - s1[1]) < 1e-12);
  const peak = presetOrbitAngles(0.25, maxAngle, { preset: "subtle_drift", intensity: 0.35 });
  assert.ok(Math.abs(peak[0]) < maxAngle * 0.4);
});

test("recordLoopVideo extends duration additively with startHoldSec and endHoldSec", async () => {
  const anglesLog = [];

  class FakeVideoFrame {
    constructor(_canvas, init) {
      this.timestamp = init.timestamp;
    }
    close() {}
  }

  class FakeVideoEncoder {
    static async isConfigSupported(cfg) {
      return { supported: cfg.codec === "avc1.42E01F", config: cfg };
    }
    constructor({ output }) {
      this.output = output;
      this.state = "unconfigured";
      this.encodeQueueSize = 0;
    }
    configure() {
      this.state = "configured";
    }
    encode() {
      this.output(
        { byteLength: 4 },
        { decoderConfig: { codec: "avc1.42E01F", description: new Uint8Array([1, 66, 0, 31]) } },
      );
    }
    async flush() {}
    close() {
      this.state = "closed";
    }
  }

  class FakeMuxer {
    constructor({ target }) {
      this.target = target;
    }
    addVideoChunk() {}
    finalize() {
      this.target.buffer = new Uint8Array([0, 0, 0, 24]).buffer;
    }
  }

  class FakeArrayBufferTarget {
    constructor() {
      this.buffer = new ArrayBuffer(0);
    }
  }

  const viewer = {
    scene: { width: 800, height: 600 },
    canvas: {},
    maxTiltForSize: () => Math.PI / 20,
    beginExport: () => {},
    setExportAngles: angles => anglesLog.push(angles),
    endExport: () => {},
  };

  await recordLoopVideo(viewer, {
    durationMs: 1000,
    startHoldSec: 0.5,
    endHoldSec: 0.5,
    fps: 10,
    preset: "subtle_drift",
    intensity: 0.5,
    VideoEncoderCtor: FakeVideoEncoder,
    VideoFrameCtor: FakeVideoFrame,
    loadMuxer: async () => ({ Muxer: FakeMuxer, ArrayBufferTarget: FakeArrayBufferTarget }),
  });

  // 0.5s + 1.0s + 0.5s = 2.0s @ 10fps => 20 frames
  assert.equal(anglesLog.length, 20);
  // First 5 frames (t = 0.0..0.4s <= 0.5s) held at [0, 0]
  for (let i = 0; i <= 5; i += 1) {
    assert.ok(Math.hypot(anglesLog[i][0], anglesLog[i][1]) < 1e-12, `frame ${i} should hold start`);
  }
  // Last 5 frames (t = 1.5..1.9s >= 1.5s) held at [0, 0]
  for (let i = 15; i < 20; i += 1) {
    assert.ok(Math.hypot(anglesLog[i][0], anglesLog[i][1]) < 1e-12, `frame ${i} should hold end`);
  }
  // Middle frame should move smoothly away from origin
  assert.ok(Math.abs(anglesLog[8][0]) > 1e-3);
});
