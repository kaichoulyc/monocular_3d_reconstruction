import assert from "node:assert/strict";
import test from "node:test";

import {
  SPV1_HEADER_BYTES,
  SplatViewer,
  buildVertexShader,
  computeEwaMipCompensation,
  countingSortSplats,
  decodeSmallestThreeQuat,
  encodeSmallestThreeQuat,
  evaluateShColor,
  freeOrbitCameraPose,
  parseSpv1Header,
  sortSplatsDepth,
} from "../web/viewer.js";

function makeSpv1Buffer(count, shDegree = 0, options = {}) {
  const texWidth = 2048;
  const texHeight = Math.max(1, Math.ceil(count / texWidth));
  const texels = texWidth * texHeight;
  const totalBytes = SPV1_HEADER_BYTES + texels * 16 * (2 + shDegree);
  const buf = new ArrayBuffer(totalBytes);
  const view = new DataView(buf);
  view.setUint8(0, "S".charCodeAt(0));
  view.setUint8(1, "P".charCodeAt(0));
  view.setUint8(2, "V".charCodeAt(0));
  view.setUint8(3, "1".charCodeAt(0));
  view.setUint32(4, 1, true);
  view.setUint32(8, count, true);
  view.setUint32(12, shDegree, true);
  view.setUint32(16, (options.antialiased === false ? 0 : 1) | 2, true);
  view.setUint32(20, count, true);
  view.setFloat32(24, options.ewaFilter ?? 0.3, true);
  view.setFloat32(28, options.shScales?.[0] ?? 0.2, true);
  view.setFloat32(32, options.shScales?.[1] ?? 0.1, true);
  view.setFloat32(36, options.shScales?.[2] ?? 0.05, true);
  view.setUint32(40, texWidth, true);
  view.setUint32(44, texHeight, true);

  const pos = new Float32Array(buf, SPV1_HEADER_BYTES, texels * 4);
  for (let i = 0; i < count; i += 1) {
    pos[i * 4] = 0;
    pos[i * 4 + 1] = 0;
    pos[i * 4 + 2] = i + 1;
    pos[i * 4 + 3] = 0.9;
  }
  return buf;
}

function createMockGl() {
  const uniforms = new Map();
  const uniformValues = new Map();
  const uploadedTextures = [];
  const subDataUploads = [];
  let nextId = 1;
  const gl = {
    VERTEX_SHADER: 1,
    FRAGMENT_SHADER: 2,
    COMPILE_STATUS: 3,
    LINK_STATUS: 4,
    ARRAY_BUFFER: 5,
    FLOAT: 6,
    UNSIGNED_BYTE: 7,
    UNSIGNED_INT: 8,
    BLEND: 9,
    ONE: 10,
    ONE_MINUS_SRC_ALPHA: 11,
    TEXTURE_2D: 12,
    TEXTURE_MIN_FILTER: 13,
    TEXTURE_MAG_FILTER: 14,
    TEXTURE_WRAP_S: 15,
    TEXTURE_WRAP_T: 16,
    NEAREST: 17,
    CLAMP_TO_EDGE: 18,
    RGBA32UI: 19,
    RGBA_INTEGER: 20,
    STATIC_DRAW: 21,
    DYNAMIC_DRAW: 22,
    COLOR_BUFFER_BIT: 23,
    TRIANGLE_STRIP: 24,
    TEXTURE0: 25,
    TEXTURE1: 26,
    TEXTURE2: 27,
    TEXTURE3: 28,
    TEXTURE4: 29,
    RGBA32F: 30,
    RGBA: 31,
    getParameter: () => 4096,
    createShader: () => ({ id: nextId++ }),
    shaderSource: () => {},
    compileShader: () => {},
    getShaderParameter: () => true,
    createProgram: () => ({ id: nextId++ }),
    attachShader: () => {},
    linkProgram: () => {},
    deleteShader: () => {},
    getProgramParameter: () => true,
    getUniformLocation: (program, name) => {
      const token = { programId: program.id, name };
      uniforms.set(token, name);
      return token;
    },
    createVertexArray: () => ({ id: nextId++ }),
    bindVertexArray: () => {},
    createBuffer: () => ({ id: nextId++ }),
    bindBuffer: () => {},
    bufferData: () => {},
    bufferSubData: (_target, _offset, data) => {
      subDataUploads.push(Array.from(data));
    },
    enableVertexAttribArray: () => {},
    vertexAttribPointer: () => {},
    vertexAttribIPointer: () => {},
    vertexAttribDivisor: () => {},
    createTexture: () => ({ id: nextId++ }),
    bindTexture: () => {},
    texParameteri: () => {},
    texImage2D: (_target, _level, internalFormat) => {
      uploadedTextures.push(internalFormat);
    },
    activeTexture: () => {},
    enable: () => {},
    blendFunc: () => {},
    useProgram: () => {},
    viewport: () => {},
    clearColor: () => {},
    clear: () => {},
    uniform2f: (loc, a, b) => uniformValues.set(uniforms.get(loc), [a, b]),
    uniform3f: (loc, a, b, c) => uniformValues.set(uniforms.get(loc), [a, b, c]),
    uniform3fv: (loc, v) => uniformValues.set(uniforms.get(loc), [...v]),
    uniform1f: (loc, v) => uniformValues.set(uniforms.get(loc), v),
    uniform1i: (loc, v) => uniformValues.set(uniforms.get(loc), v),
    uniform1ui: (loc, v) => uniformValues.set(uniforms.get(loc), v),
    uniformMatrix3fv: (loc, _t, v) => uniformValues.set(uniforms.get(loc), [...v]),
    drawArraysInstanced: () => {},
  };
  return { gl, uniformValues, uploadedTextures, subDataUploads };
}

test("parseSpv1Header validates magic, payload size, and metadata", () => {
  assert.equal(parseSpv1Header(new ArrayBuffer(32)), null);
  const valid = makeSpv1Buffer(5, 3, { ewaFilter: 0.3 });
  const header = parseSpv1Header(valid);
  assert.equal(header.count, 5);
  assert.equal(header.shDegree, 3);
  assert.equal(header.antialiased, true);
  assert.equal(header.metric, true);
  assert.ok(Math.abs(header.ewaFilter - 0.3) < 1e-6);

  assert.throws(() => parseSpv1Header(valid.slice(0, 128)));
});

test("smallest-three quaternion round-trip matches across all largest indices", () => {
  const cases = [
    [0.9238795, 0.3826834, 0, 0],
    [0.2, 0.9, -0.3, 0.244949],
    [-0.1, 0.2, -0.95, 0.217945],
    [0.1, -0.2, 0.1, 0.969536],
  ];
  for (const [w, x, y, z] of cases) {
    const n = Math.hypot(w, x, y, z);
    const q = [w / n, x / n, y / n, z / n];
    const dec = decodeSmallestThreeQuat(encodeSmallestThreeQuat(q[0], q[1], q[2], q[3]));
    const dot = Math.abs(q[0] * dec[0] + q[1] * dec[1] + q[2] * dec[2] + q[3] * dec[3]);
    assert.ok(dot > 0.9999, `dot=${dot}`);
  }
});

test("evaluateShColor matches analytic SH bands 0..3", () => {
  const dc = [0.5, 0.5, 0.5];
  const coeffs = new Float32Array(45);
  // c1 (z basis, index 3..5) = [0.2, -0.1, 0.3]
  coeffs[3] = 0.2;
  coeffs[4] = -0.1;
  coeffs[5] = 0.3;
  // c5 (2z^2 - x^2 - y^2, index 15..17) = [0.1, 0, 0]
  coeffs[15] = 0.1;
  // c11 (z*(2z^2-3x^2-3y^2), index 33..35) = [0.2, 0, 0]
  coeffs[33] = 0.2;

  const rgb = evaluateShColor(dc, coeffs, 3, [0, 0, 1]);
  const expectedR = 0.5 + 0.4886025119029199 * 0.2 + 0.31539156525252005 * 2 * 0.1 + 0.3731763325901154 * 2 * 0.2;
  assert.ok(Math.abs(rgb[0] - expectedR) < 1e-6);
  assert.ok(Math.abs(rgb[1] - (0.5 - 0.4886025119029199 * 0.1)) < 1e-6);
  assert.ok(Math.abs(rgb[2] - (0.5 + 0.4886025119029199 * 0.3)) < 1e-6);
});

test("computeEwaMipCompensation attenuates sub-pixel splats and preserves large ones", () => {
  const tiny = computeEwaMipCompensation(0.02, 0, 0.02, 0.3);
  const large = computeEwaMipCompensation(100, 0, 100, 0.3);
  assert.ok(tiny < 0.1, `tiny=${tiny}`);
  assert.ok(large > 0.995, `large=${large}`);
});

test("sortSplatsDepth keeps close foreground ordered beside 10km sky and culls behind camera", () => {
  const pts = new Float32Array([
    0, 0, -2,     // 0: behind camera -> culled
    0, 0, 2.0,    // 1: closer fg
    0, 0, 2.01,   // 2: farther fg
    0, 0, 10000,  // 3: sky outlier
  ]);
  const res = sortSplatsDepth(pts, 4, [0, 0, 1], [0, 0, 0]);
  assert.equal(res.count, 3);
  assert.deepEqual(Array.from(res.order.subarray(0, 3)), [3, 2, 1]);
});

test("SplatViewer uploads SPV1 SH-3 textures, sorts in tilt mode, and preserves Free 3D export state", () => {
  const prevResize = globalThis.ResizeObserver;
  const prevRaf = globalThis.requestAnimationFrame;
  const prevCancelRaf = globalThis.cancelAnimationFrame;
  const prevWindow = globalThis.window;
  const prevWorker = globalThis.Worker;

  globalThis.ResizeObserver = class { observe() {} };
  globalThis.requestAnimationFrame = () => 1;
  globalThis.cancelAnimationFrame = () => {};
  globalThis.window = { devicePixelRatio: 1 };
  globalThis.Worker = undefined;

  try {
    const { gl, uniformValues, uploadedTextures } = createMockGl();
    const canvas = {
      clientWidth: 400,
      clientHeight: 400,
      width: 400,
      height: 400,
      hidden: false,
      parentElement: { style: { setProperty: () => {} } },
      getContext: () => gl,
      addEventListener: () => {},
    };
    const viewer = new SplatViewer(canvas, err => { throw new Error(err); });
    const data = makeSpv1Buffer(4, 3, { ewaFilter: 0.3 });
    viewer.setScene(
      { splats: 4, width: 400, height: 400, focal: 400, depth: 2.5, orbit_mode: "tilt", max_tilt_deg: 12 },
      data,
    );
    // 1 RGBA32F posTex + 1 RGBA32UI geomTex + 3 RGBA32UI shTex0..2
    assert.deepEqual(uploadedTextures, [30, 19, 19, 19, 19]);
    assert.equal(viewer.shDegree, 3);
    assert.equal(viewer.sortedActiveCount, 4);
    viewer.draw();
    assert.equal(uniformValues.get("useMipComp"), 1);

    // Toggle framed -> free preserves camera position with zero jump.
    const framedPose = viewer.currentPose();
    viewer.setCameraMode("free");
    const freePose = viewer.currentPose();
    assert.ok(Math.hypot(
      framedPose.cameraPos[0] - freePose.cameraPos[0],
      framedPose.cameraPos[1] - freePose.cameraPos[1],
      framedPose.cameraPos[2] - freePose.cameraPos[2],
    ) < 1e-6);

    viewer.look(Math.PI, 0.5);
    viewer.dolly(2.0);
    const savedYaw = viewer.angles[0];
    const savedDist = viewer.orbitDistance;

    viewer.beginExport(400, 400);
    assert.equal(viewer.cameraMode, "framed");
    viewer.setExportAngles([0.1, 0]);
    viewer.endExport();

    assert.equal(viewer.cameraMode, "free");
    assert.equal(viewer.angles[0], savedYaw);
    assert.ok(Math.abs(viewer.orbitDistance - savedDist) < 1e-6);

    const p = freeOrbitCameraPose([0, 0, 5], 5, 0, 0);
    assert.deepEqual(p.cameraPos, [0, 0, 0]);
  } finally {
    globalThis.ResizeObserver = prevResize;
    globalThis.requestAnimationFrame = prevRaf;
    globalThis.cancelAnimationFrame = prevCancelRaf;
    globalThis.window = prevWindow;
    globalThis.Worker = prevWorker;
  }
});

test("SplatViewer honors default_camera_mode free and orbit_distance on world-centered scenes", () => {
  const prevResize = globalThis.ResizeObserver;
  const prevRaf = globalThis.requestAnimationFrame;
  const prevCancelRaf = globalThis.cancelAnimationFrame;
  const prevWindow = globalThis.window;
  const prevWorker = globalThis.Worker;

  globalThis.ResizeObserver = class { observe() {} };
  globalThis.requestAnimationFrame = () => 1;
  globalThis.cancelAnimationFrame = () => {};
  globalThis.window = { devicePixelRatio: 1 };
  globalThis.Worker = undefined;

  try {
    const { gl } = createMockGl();
    const canvas = {
      clientWidth: 640,
      clientHeight: 480,
      width: 640,
      height: 480,
      hidden: false,
      parentElement: { style: { setProperty: () => {} } },
      getContext: () => gl,
      addEventListener: () => {},
    };
    const viewer = new SplatViewer(canvas, err => { throw new Error(err); });
    const data = makeSpv1Buffer(4, 0, { ewaFilter: 0.15 });
    const posView = new Float32Array(data, SPV1_HEADER_BYTES, 16);
    // Shift points to world origin around (10, -2, -5).
    for (let i = 0; i < 4; i += 1) {
      posView[i * 4] = 10;
      posView[i * 4 + 1] = -2;
      posView[i * 4 + 2] = -5 + i * 0.5;
    }
    viewer.setScene(
      {
        splats: 4,
        width: 1280,
        height: 960,
        focal: 1000,
        depth: 8,
        focus_center: [10, -2, -4.25],
        orbit_distance: 8,
        default_camera_mode: "free",
      },
      data,
    );
    assert.equal(viewer.cameraMode, "free");
    assert.equal(viewer.orbitDistance, 8);
    assert.deepEqual(viewer.orbitTarget, [10, -2, -4.25]);
    const pose = viewer.currentPose();
    assert.deepEqual(pose.cameraPos, [10, -2, -12.25]);
    // All 4 splats are in front of z=-12.25 looking along +Z.
    assert.equal(viewer.sortedActiveCount, 4);
  } finally {
    globalThis.ResizeObserver = prevResize;
    globalThis.requestAnimationFrame = prevRaf;
    globalThis.cancelAnimationFrame = prevCancelRaf;
    globalThis.window = prevWindow;
    globalThis.Worker = prevWorker;
  }
});

test("buildVertexShader avoids duplicate local declarations across SH degrees 0..3", () => {
  const declRe = /^\s*(?:float|int|uint|vec[234]|ivec[234]|uvec[234]|mat[234])\s+([^;=]+?)\s*=/;
  for (const shDegree of [0, 1, 2, 3]) {
    const src = buildVertexShader(shDegree);
    const mainBody = src.slice(src.indexOf("void main()"));
    const seen = new Set();
    let braces = 0;
    for (const line of mainBody.split("\n")) {
      const m = line.match(declRe);
      if (m) {
        for (const part of m[1].split(",")) {
          const name = part.trim().split(/\s+/)[0];
          assert.equal(seen.has(name), false, `SH-${shDegree} redeclares '${name}'`);
          seen.add(name);
        }
      }
      for (const ch of line) {
        if (ch === "{") braces += 1;
        else if (ch === "}") braces -= 1;
      }
    }
    assert.equal(braces, 0, `SH-${shDegree} has unbalanced braces`);
    assert.equal(/vec4\s+[ad]0\b/.test(mainBody), false);
  }
});

test("countingSortSplats orders splats back-to-front along viewDir", () => {
  const zPoints = new Float32Array([
    0, 0, 1,
    0, 0, 2,
    0, 0, 3,
    0, 0, 4,
  ]);
  assert.deepEqual(
    Array.from(countingSortSplats(zPoints, 4, [0, 0, 1])),
    [3, 2, 1, 0],
  );
  assert.deepEqual(
    Array.from(countingSortSplats(zPoints, 4, [0, 0, -1])),
    [0, 1, 2, 3],
  );

  const xPoints = new Float32Array([
    2, 0, 0,
    -1, 0, 0,
    4, 0, 0,
    0, 0, 0,
  ]);
  assert.deepEqual(
    Array.from(countingSortSplats(xPoints, 4, [1, 0, 0])),
    [2, 0, 3, 1],
  );

  const out = new Uint32Array(4);
  countingSortSplats(xPoints, 2, [1, 0, 0], out);
  assert.deepEqual(Array.from(out.subarray(0, 2)), [0, 1]);

  const equalDepth = new Float32Array([1, 0, 5, 2, 0, 5, 3, 0, 5]);
  assert.deepEqual(
    Array.from(countingSortSplats(equalDepth, 3, [0, 0, 1])),
    [0, 1, 2],
  );
});

test("SplatViewer ignores stale worker replies across reset and setScene", () => {
  const prevResize = globalThis.ResizeObserver;
  const prevRaf = globalThis.requestAnimationFrame;
  const prevCancelRaf = globalThis.cancelAnimationFrame;
  const prevWindow = globalThis.window;
  const prevWorker = globalThis.Worker;

  const workerMessages = [];
  let activeWorker = null;

  class FakeWorker {
    constructor() {
      this.onmessage = null;
      this.onerror = null;
      activeWorker = this;
    }
    postMessage(msg) {
      workerMessages.push(msg);
    }
  }

  globalThis.ResizeObserver = class {
    observe() {}
  };
  globalThis.requestAnimationFrame = () => 1;
  globalThis.cancelAnimationFrame = () => {};
  globalThis.window = { devicePixelRatio: 1 };
  globalThis.Worker = FakeWorker;

  try {
    const { gl, subDataUploads } = createMockGl();
    const canvas = {
      clientWidth: 400,
      clientHeight: 400,
      width: 400,
      height: 400,
      hidden: false,
      parentElement: { style: { setProperty: () => {} } },
      getContext: () => gl,
      addEventListener: () => {},
    };

    const viewer = new SplatViewer(canvas, err => {
      throw new Error(err);
    });
    const scene1 = {
      splats: 4,
      focus_center: [0, 0, 2.5],
      width: 400,
      height: 400,
      focal: 400,
      depth: 2.5,
      default_camera_mode: "free",
    };
    const data1 = makeSpv1Buffer(4, 0, { ewaFilter: 0.15 });
    const posView = new Float32Array(data1, SPV1_HEADER_BYTES, 16);
    for (let i = 0; i < 4; i += 1) {
      posView[i * 4 + 2] = i + 1;
    }

    viewer.setScene(scene1, data1);

    // Trigger an in-flight worker sort, then reset synchronously.
    viewer.angles = [Math.PI / 3, 0];
    viewer.draw();
    const preResetMsg = workerMessages.filter(m => m.type === "sort").at(-1);
    assert.equal(viewer.sortInFlight, true);
    viewer.reset();
    assert.equal(viewer.sortedActiveCount, 4);
    assert.deepEqual(viewer.sortedViewDir, [0, 0, 1]);
    const uploadsAfterReset = subDataUploads.length;

    activeWorker.onmessage({
      data: {
        type: "sorted",
        generation: preResetMsg.generation,
        epoch: preResetMsg.epoch,
        activeCount: 4,
        viewDir: preResetMsg.viewDir,
        order: new Uint32Array([0, 1, 2, 3]),
      },
    });
    assert.equal(subDataUploads.length, uploadsAfterReset);
    assert.deepEqual(viewer.sortedViewDir, [0, 0, 1]);

    // Stale reply from Scene 1 must NOT clear sortInFlight for Scene 2.
    viewer.angles = [Math.PI / 4, 0];
    viewer.draw();
    const scene1InFlight = workerMessages.filter(m => m.type === "sort").at(-1);
    assert.equal(viewer.sortInFlight, true);

    const scene2 = { ...scene1, splats: 4 };
    viewer.setScene(scene2, data1);
    assert.equal(viewer.sortInFlight, false);

    viewer.angles = [Math.PI / 2, 0];
    viewer.draw();
    const scene2InFlight = workerMessages.filter(m => m.type === "sort").at(-1);
    assert.equal(viewer.sortInFlight, true);

    activeWorker.onmessage({
      data: {
        type: "sorted",
        generation: scene1InFlight.generation,
        epoch: scene1InFlight.epoch,
        activeCount: 4,
        viewDir: scene1InFlight.viewDir,
        order: new Uint32Array([3, 2, 1, 0]),
      },
    });
    assert.equal(viewer.sortInFlight, true);

    const sortCountBeforeDrag = workerMessages.filter(m => m.type === "sort").length;
    viewer.angles = [Math.PI, 0];
    viewer.draw();
    assert.equal(workerMessages.filter(m => m.type === "sort").length, sortCountBeforeDrag);
    assert.ok(viewer.pendingSort);

    activeWorker.onmessage({
      data: {
        type: "sorted",
        generation: scene2InFlight.generation,
        epoch: scene2InFlight.epoch,
        activeCount: 4,
        viewDir: scene2InFlight.viewDir,
        order: new Uint32Array([1, 2, 3, 0]),
      },
    });
    assert.equal(workerMessages.filter(m => m.type === "sort").length, sortCountBeforeDrag + 1);
    assert.equal(viewer.sortInFlight, true);
  } finally {
    globalThis.ResizeObserver = prevResize;
    globalThis.requestAnimationFrame = prevRaf;
    globalThis.cancelAnimationFrame = prevCancelRaf;
    globalThis.window = prevWindow;
    globalThis.Worker = prevWorker;
  }
});

test("SplatViewer falls back to synchronous sort permanently after worker.onerror", () => {
  const prevResize = globalThis.ResizeObserver;
  const prevRaf = globalThis.requestAnimationFrame;
  const prevCancelRaf = globalThis.cancelAnimationFrame;
  const prevWindow = globalThis.window;
  const prevWorker = globalThis.Worker;

  const workerMessages = [];
  let workerInstantiations = 0;
  let activeWorker = null;
  let rafCallbacks = 0;
  let nextRafCb = null;

  class FakeWorker {
    constructor() {
      workerInstantiations += 1;
      this.onmessage = null;
      this.onerror = null;
      this.terminated = false;
      activeWorker = this;
    }
    postMessage(msg) {
      workerMessages.push(msg);
    }
    terminate() {
      this.terminated = true;
    }
  }

  globalThis.ResizeObserver = class {
    observe() {}
  };
  globalThis.requestAnimationFrame = cb => {
    rafCallbacks += 1;
    nextRafCb = cb;
    return rafCallbacks;
  };
  globalThis.cancelAnimationFrame = () => {
    nextRafCb = null;
  };
  globalThis.window = { devicePixelRatio: 1 };
  globalThis.Worker = FakeWorker;

  try {
    const { gl, subDataUploads } = createMockGl();
    const canvas = {
      clientWidth: 400,
      clientHeight: 400,
      width: 400,
      height: 400,
      hidden: false,
      parentElement: { style: { setProperty: () => {} } },
      getContext: () => gl,
      addEventListener: () => {},
    };

    const viewer = new SplatViewer(canvas, err => {
      throw new Error(err);
    });
    const scene = {
      splats: 4,
      focus_center: [0, 0, 2.5],
      width: 400,
      height: 400,
      focal: 400,
      depth: 2.5,
      default_camera_mode: "free",
    };
    const data = makeSpv1Buffer(4, 0, { ewaFilter: 0.15 });
    const posView = new Float32Array(data, SPV1_HEADER_BYTES, 16);
    for (let i = 0; i < 4; i += 1) {
      posView[i * 4 + 2] = i + 1;
    }

    viewer.setScene(scene, data);
    assert.equal(workerInstantiations, 1);
    if (nextRafCb) {
      const cb = nextRafCb;
      nextRafCb = null;
      cb();
    }

    viewer.angles = [Math.PI / 4, 0];
    viewer.draw();
    assert.equal(viewer.sortInFlight, true);

    viewer.angles = [Math.PI / 2, 0];
    viewer.draw();
    assert.ok(viewer.pendingSort);

    const uploadsBeforeError = subDataUploads.length;
    const rafBeforeError = rafCallbacks;

    activeWorker.onerror(new Error("worker crashed"));

    assert.equal(activeWorker.terminated, true);
    assert.equal(viewer.sortWorkerFailed, true);
    assert.equal(viewer.sortWorker, null);
    assert.equal(viewer.sortInFlight, false);
    assert.equal(viewer.inFlightEpoch, 0);
    assert.equal(viewer.pendingSort, null);
    assert.equal(subDataUploads.length, uploadsBeforeError + 1);
    assert.ok(rafCallbacks > rafBeforeError);

    const msgCountAfterError = workerMessages.length;
    viewer.angles = [Math.PI, 0];
    viewer.draw();
    assert.equal(workerInstantiations, 1);
    assert.equal(workerMessages.length, msgCountAfterError);
    assert.equal(viewer.sortInFlight, false);
    assert.equal(viewer.sortedActiveCount, 4);

    viewer.setScene(scene, data);
    assert.equal(workerInstantiations, 1);
  } finally {
    globalThis.ResizeObserver = prevResize;
    globalThis.requestAnimationFrame = prevRaf;
    globalThis.cancelAnimationFrame = prevCancelRaf;
    globalThis.window = prevWindow;
    globalThis.Worker = prevWorker;
  }
});

test("SplatViewer disables Mip-AA opacity crush on lifted layered SPV1 scenes", () => {
  const prevResize = globalThis.ResizeObserver;
  const prevRaf = globalThis.requestAnimationFrame;
  const prevCancelRaf = globalThis.cancelAnimationFrame;
  const prevWindow = globalThis.window;

  globalThis.ResizeObserver = class {
    observe() {}
  };
  globalThis.requestAnimationFrame = () => 1;
  globalThis.cancelAnimationFrame = () => {};
  globalThis.window = { devicePixelRatio: 1, addEventListener: () => {} };

  try {
    const { gl } = createMockGl();
    const canvas = {
      width: 640,
      height: 480,
      clientWidth: 640,
      clientHeight: 480,
      parentElement: { style: { setProperty: () => {} } },
      getContext: () => gl,
      addEventListener: () => {},
    };
    const viewer = new SplatViewer(canvas, err => { throw new Error(err); });
    const layeredData = makeSpv1Buffer(4, 0, { ewaFilter: 0.15, antialiased: true });
    viewer.setScene(
      { splats: 4, width: 400, height: 600, focal: 2000, depth: 15, mode: "layered" },
      layeredData,
    );
    assert.equal(viewer.useMipComp, 0);
    assert.equal(viewer.ewaFilter, 0.1);

    const refinedData = makeSpv1Buffer(4, 3, { ewaFilter: 0.3, antialiased: true });
    viewer.setScene(
      { splats: 4, width: 400, height: 600, focal: 600, depth: 15, mode: "full" },
      refinedData,
    );
    assert.equal(viewer.useMipComp, 1);
    assert.ok(Math.abs(viewer.ewaFilter - 0.3) < 1e-6);
  } finally {
    globalThis.ResizeObserver = prevResize;
    globalThis.requestAnimationFrame = prevRaf;
    globalThis.cancelAnimationFrame = prevCancelRaf;
    globalThis.window = prevWindow;
  }
});
