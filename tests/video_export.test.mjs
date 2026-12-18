import assert from "node:assert/strict";
import test from "node:test";

import {
  exportVideoSize,
  loopOrbitAngles,
  pickVideoMimeType,
  pickWebCodecsConfig,
  recordLoopVideo,
  turntableOrbitAngles,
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

test("turntableOrbitAngles sweeps full 360 yaw with subtle pitch wave", () => {
  assert.deepEqual(turntableOrbitAngles(0), [0, 0]);

  const [yawHalf, pitchHalf] = turntableOrbitAngles(0.5);
  assert.ok(Math.abs(yawHalf - Math.PI) < 1e-12);
  assert.ok(Math.abs(pitchHalf) < 1e-12);

  const [yawEnd, pitchEnd] = turntableOrbitAngles(1);
  assert.ok(Math.abs(yawEnd - Math.PI * 2) < 1e-12);
  assert.ok(Math.abs(pitchEnd) < 1e-12);

  const [yawQuarter, pitchQuarter] = turntableOrbitAngles(0.25, 0.08);
  assert.ok(Math.abs(yawQuarter - Math.PI / 2) < 1e-12);
  assert.ok(Math.abs(pitchQuarter + 0.08) < 1e-12);
});

test("recordLoopVideo defaults to 6s turntable loop when orbit_mode is 360", async () => {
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
      const meta =
        anglesLog.length === 1
          ? { decoderConfig: { codec: "avc1.42E01F", description: new Uint8Array([1, 66, 0, 31]) } }
          : {};
      this.output({ byteLength: 4 }, meta);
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
    scene: { width: 800, height: 600, orbit_mode: "360" },
    canvas: {},
    beginExport: () => {},
    setExportAngles: angles => anglesLog.push(angles),
    endExport: () => {},
  };

  const result = await recordLoopVideo(viewer, {
    fps: 30,
    VideoEncoderCtor: FakeVideoEncoder,
    VideoFrameCtor: FakeVideoFrame,
    loadMuxer: async () => ({ Muxer: FakeMuxer, ArrayBufferTarget: FakeArrayBufferTarget }),
  });

  assert.equal(anglesLog.length, 180);
  assert.deepEqual(anglesLog[0], [0, 0]);
  assert.ok(Math.abs(anglesLog[90][0] - Math.PI) < 1e-12);
  assert.equal(result.ext, "mp4");
});
