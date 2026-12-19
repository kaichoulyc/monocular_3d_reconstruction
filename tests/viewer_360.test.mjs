import assert from "node:assert/strict";
import test from "node:test";

import {
  MAX_ORBIT_PITCH,
  SplatViewer,
  activeSplatCount,
  bgFadeAlpha,
  clampOrbitAngles,
  clampTilt,
  countingSortSplats,
} from "../web/viewer.js";

const DEG = Math.PI / 180;

test("clampOrbitAngles preserves yaw and clamps pitch to +/-75 deg in 360 mode", () => {
  assert.ok(Math.abs(MAX_ORBIT_PITCH - 75 * DEG) < 1e-12);

  const [yawPos, pitchPos] = clampOrbitAngles(
    Math.PI * 3,
    Math.PI,
    "360",
    1000,
    1000,
    800,
  );
  assert.equal(yawPos, Math.PI * 3);
  assert.equal(pitchPos, MAX_ORBIT_PITCH);

  const [yawNeg, pitchNeg] = clampOrbitAngles(
    -Math.PI * 2.5,
    -Math.PI,
    "360",
    1000,
    1000,
    800,
  );
  assert.equal(yawNeg, -Math.PI * 2.5);
  assert.equal(pitchNeg, -MAX_ORBIT_PITCH);

  const [tiltYaw, tiltPitch] = clampOrbitAngles(
    1,
    0.5,
    "tilt",
    1000,
    1000,
    800,
  );
  assert.deepEqual(
    [tiltYaw, tiltPitch],
    clampTilt(1, 0.5, 1000, 1000, 800),
  );
});

test("bgFadeAlpha wraps yaw and smoothsteps from 1 to 0 across 75..105 deg", () => {
  assert.equal(bgFadeAlpha(0), 1);
  assert.equal(bgFadeAlpha(75 * DEG), 1);
  assert.equal(bgFadeAlpha(-75 * DEG), 1);
  assert.ok(Math.abs(bgFadeAlpha(90 * DEG) - 0.5) < 1e-12);
  assert.ok(Math.abs(bgFadeAlpha(-90 * DEG) - 0.5) < 1e-12);
  assert.equal(bgFadeAlpha(105 * DEG), 0);
  assert.equal(bgFadeAlpha(-105 * DEG), 0);
  assert.equal(bgFadeAlpha(Math.PI), 0);
  assert.equal(bgFadeAlpha(-Math.PI), 0);
  assert.equal(bgFadeAlpha(Math.PI * 2), 1);
  assert.equal(bgFadeAlpha(-Math.PI * 2), 1);
  assert.equal(bgFadeAlpha(Math.PI * 3), 0);
  assert.equal(bgFadeAlpha(-Math.PI * 3), 0);

  const fade85 = bgFadeAlpha(85 * DEG);
  const fade95 = bgFadeAlpha(95 * DEG);
  assert.ok(fade85 > 0.5 && fade85 < 1);
  assert.ok(fade95 > 0 && fade95 < 0.5);
});

test("activeSplatCount slices to subject_splats when hidden or behind 105 deg", () => {
  const scene = { splats: 1000, subject_splats: 700, orbit_mode: "360" };
  assert.equal(activeSplatCount(scene, true, 0), 1000);
  assert.equal(activeSplatCount(scene, true, 90 * DEG), 1000);
  assert.equal(activeSplatCount(scene, true, Math.PI), 700);
  assert.equal(activeSplatCount(scene, true, -Math.PI), 700);
  assert.equal(activeSplatCount(scene, false, 0), 700);

  const noInpaint = { splats: 1000, subject_splats: 1000, orbit_mode: "360" };
  assert.equal(activeSplatCount(noInpaint, true, 0), 1000);
  assert.equal(activeSplatCount(noInpaint, false, 0), 1000);
  assert.equal(activeSplatCount(noInpaint, true, Math.PI), 1000);

  const clamped = { splats: 1000, subject_splats: 1200, orbit_mode: "360" };
  assert.equal(activeSplatCount(clamped, false, 0), 1000);

  const tiltScene = { splats: 1000, subject_splats: 700, orbit_mode: "tilt" };
  assert.equal(activeSplatCount(tiltScene, false, Math.PI), 1000);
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

function createMockGl() {
  const uniforms = new Map();
  const uniformValues = new Map();
  const drawCalls = [];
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
    MAX_TEXTURE_SIZE: 32,
    getParameter: param => (param === 32 ? 4096 : 0),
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
    texImage2D: () => {},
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
    drawArraysInstanced: (_mode, _first, _count, instances) => {
      drawCalls.push({ instances, bgAlpha: uniformValues.get("bgAlpha") });
    },
  };
  return { gl, uniformValues, drawCalls, subDataUploads };
}

function makeTestSplatBuffer(points) {
  const buf = new ArrayBuffer(points.length * 32);
  const view = new DataView(buf);
  points.forEach(([x, y, z], i) => {
    const off = i * 32;
    view.setFloat32(off, x, true);
    view.setFloat32(off + 4, y, true);
    view.setFloat32(off + 8, z, true);
    view.setFloat32(off + 12, 0.01, true);
    view.setFloat32(off + 16, 0.01, true);
    view.setFloat32(off + 20, 0.01, true);
    view.setUint8(off + 27, 255);
  });
  return buf;
}

test("SplatViewer handles 360 setShowBackground and setExportAngles synchronously", () => {
  const prevResize = globalThis.ResizeObserver;
  const prevRaf = globalThis.requestAnimationFrame;
  const prevCancelRaf = globalThis.cancelAnimationFrame;
  const prevWindow = globalThis.window;
  const prevWorker = globalThis.Worker;

  globalThis.ResizeObserver = class {
    observe() {}
  };
  globalThis.requestAnimationFrame = () => 1;
  globalThis.cancelAnimationFrame = () => {};
  globalThis.window = { devicePixelRatio: 1 };
  globalThis.Worker = undefined;

  try {
    const { gl, uniformValues, drawCalls, subDataUploads } = createMockGl();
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
    const data = makeTestSplatBuffer([
      [0, 0, 1],
      [0, 0, 2],
      [0, 0, 3],
      [0, 0, 4],
    ]);
    viewer.setScene(
      {
        splats: 4,
        subject_splats: 2,
        orbit_mode: "360",
        focus_center: [0.1, -0.2, 2.5],
        width: 400,
        height: 400,
        focal: 400,
        depth: 2.5,
      },
      data,
    );

    assert.deepEqual(subDataUploads.at(-1), [3, 2, 1, 0]);
    assert.equal(viewer.sortedActiveCount, 4);

    viewer.beginExport(400, 400);
    viewer.setExportAngles([Math.PI, 0]);
    assert.deepEqual(subDataUploads.at(-1), [0, 1]);
    assert.equal(drawCalls.at(-1).instances, 2);
    assert.equal(drawCalls.at(-1).bgAlpha, 0);
    const camPos = uniformValues.get("cameraPos");
    assert.ok(Math.abs(camPos[0] - 0.2) < 1e-12);
    assert.ok(Math.abs(camPos[1] - 0) < 1e-12);
    assert.ok(Math.abs(camPos[2] - 5) < 1e-12);

    viewer.setExportAngles([Math.PI / 2, 0]);
    assert.equal(drawCalls.at(-1).instances, 4);
    assert.ok(Math.abs(drawCalls.at(-1).bgAlpha - 0.5) < 1e-12);
    viewer.endExport();

    viewer.setShowBackground(false);
    assert.deepEqual(subDataUploads.at(-1), [1, 0]);
    assert.equal(viewer.sortedActiveCount, 2);
  } finally {
    globalThis.ResizeObserver = prevResize;
    globalThis.requestAnimationFrame = prevRaf;
    globalThis.cancelAnimationFrame = prevCancelRaf;
    globalThis.window = prevWindow;
    globalThis.Worker = prevWorker;
  }
});

test("SplatViewer ignores stale worker replies across setShowBackground, reset, and setScene", () => {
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
      subject_splats: 2,
      orbit_mode: "360",
      focus_center: [0, 0, 2.5],
      width: 400,
      height: 400,
      focal: 400,
      depth: 2.5,
    };
    const data1 = makeTestSplatBuffer([
      [0, 0, 1],
      [0, 0, 2],
      [0, 0, 3],
      [0, 0, 4],
    ]);

    viewer.setScene(scene1, data1);

    // (a) Trigger an in-flight worker sort for yaw = 45 deg, then toggle background + reset synchronously.
    viewer.angles = [Math.PI / 4, 0];
    viewer.draw();
    const sortMsgs = workerMessages.filter(m => m.type === "sort");
    assert.equal(sortMsgs.length, 1);
    const staleMsg = sortMsgs[0];
    assert.equal(viewer.sortInFlight, true);

    viewer.setShowBackground(false);
    assert.equal(viewer.sortedActiveCount, 2);
    assert.deepEqual(subDataUploads.at(-1), [1, 0]);
    const uploadsBeforeStale = subDataUploads.length;

    // Stale worker reply arrives after setShowBackground/reset: must NOT overwrite sorted state.
    activeWorker.onmessage({
      data: {
        type: "sorted",
        generation: staleMsg.generation,
        epoch: staleMsg.epoch,
        activeCount: 4,
        viewDir: staleMsg.viewDir,
        order: new Uint32Array([3, 2, 1, 0]),
      },
    });
    assert.equal(viewer.sortedActiveCount, 2);
    assert.equal(subDataUploads.length, uploadsBeforeStale);
    assert.equal(viewer.sortInFlight, false);

    // Also test stale reply after reset().
    viewer.setShowBackground(true);
    viewer.angles = [Math.PI / 3, 0];
    viewer.draw();
    const preResetMsg = workerMessages.filter(m => m.type === "sort").at(-1);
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

    // (b) Stale reply from Scene 1 must NOT clear sortInFlight for a newer Scene 2 dispatch.
    viewer.angles = [Math.PI / 4, 0];
    viewer.draw();
    const scene1InFlight = workerMessages.filter(m => m.type === "sort").at(-1);
    assert.equal(viewer.sortInFlight, true);

    const scene2 = { ...scene1, splats: 4, subject_splats: 3 };
    viewer.setScene(scene2, data1);
    assert.equal(viewer.sortInFlight, false);

    viewer.angles = [Math.PI / 2, 0];
    viewer.draw();
    const scene2InFlight = workerMessages.filter(m => m.type === "sort").at(-1);
    assert.equal(viewer.sortInFlight, true);

    // Deliver Scene 1's stale reply while Scene 2's sort is still in flight.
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

    // Subsequent drag on Scene 2 must coalesce into pendingSort instead of dispatching concurrently.
    const sortCountBeforeDrag = workerMessages.filter(m => m.type === "sort").length;
    viewer.angles = [Math.PI, 0];
    viewer.draw();
    assert.equal(workerMessages.filter(m => m.type === "sort").length, sortCountBeforeDrag);
    assert.ok(viewer.pendingSort);

    // Deliver Scene 2's in-flight reply -> clears sortInFlight, uploads Scene 2 order, and dispatches coalesced sort.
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
      subject_splats: 2,
      orbit_mode: "360",
      focus_center: [0, 0, 2.5],
      width: 400,
      height: 400,
      focal: 400,
      depth: 2.5,
    };
    const data = makeTestSplatBuffer([
      [0, 0, 1],
      [0, 0, 2],
      [0, 0, 3],
      [0, 0, 4],
    ]);

    viewer.setScene(scene, data);
    assert.equal(workerInstantiations, 1);
    if (nextRafCb) {
      const cb = nextRafCb;
      nextRafCb = null;
      cb();
    }

    // Dispatch an async sort and coalesce a pending sort while in flight.
    viewer.angles = [Math.PI / 4, 0];
    viewer.draw();
    assert.equal(viewer.sortInFlight, true);

    viewer.angles = [Math.PI / 2, 0];
    viewer.draw();
    assert.ok(viewer.pendingSort);

    const uploadsBeforeError = subDataUploads.length;
    const rafBeforeError = rafCallbacks;

    // Simulate worker failure -> terminates worker, clears flight state, sorts synchronously.
    activeWorker.onerror(new Error("worker crashed"));

    assert.equal(activeWorker.terminated, true);
    assert.equal(viewer.sortWorkerFailed, true);
    assert.equal(viewer.sortWorker, null);
    assert.equal(viewer.sortInFlight, false);
    assert.equal(viewer.inFlightEpoch, 0);
    assert.equal(viewer.pendingSort, null);
    assert.equal(subDataUploads.length, uploadsBeforeError + 1);
    assert.ok(rafCallbacks > rafBeforeError);

    // Subsequent drags must sort synchronously without recreating a broken Worker.
    const msgCountAfterError = workerMessages.length;
    viewer.angles = [Math.PI, 0];
    viewer.draw();
    assert.equal(workerInstantiations, 1);
    assert.equal(workerMessages.length, msgCountAfterError);
    assert.equal(viewer.sortInFlight, false);
    assert.equal(viewer.sortedActiveCount, 2);
    assert.deepEqual(subDataUploads.at(-1), [0, 1]);

    viewer.angles = [-Math.PI / 2, 0];
    viewer.draw();
    assert.equal(workerInstantiations, 1);
    assert.equal(viewer.sortInFlight, false);
    assert.equal(viewer.sortedActiveCount, 4);

    // Reloading a scene after worker failure must not respawn the failed worker.
    viewer.setScene(scene, data);
    assert.equal(workerInstantiations, 1);
    if (nextRafCb) {
      const cb = nextRafCb;
      nextRafCb = null;
      cb();
    }
    assert.equal(viewer.sortWorker, null);
  } finally {
    globalThis.ResizeObserver = prevResize;
    globalThis.requestAnimationFrame = prevRaf;
    globalThis.cancelAnimationFrame = prevCancelRaf;
    globalThis.window = prevWindow;
    globalThis.Worker = prevWorker;
  }
});
