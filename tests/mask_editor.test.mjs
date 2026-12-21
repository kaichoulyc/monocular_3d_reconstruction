import assert from "node:assert/strict";
import test from "node:test";

import {
  MaskEditor,
  applyBrushStroke,
  applyDefocusPreview,
  applyEdgePreview,
  clampDefocusStrength,
  clampEdgeParams,
  combineMaskWithSam,
  unionMasks,
} from "../web/mask_editor.js";

function createMockCanvas(width = 8, height = 8) {
  const imageData = {
    width,
    height,
    data: new Uint8ClampedArray(width * height * 4),
  };
  const ctx = {
    clearRect() {},
    drawImage() {},
    getImageData() {
      return {
        width: imageData.width,
        height: imageData.height,
        data: new Uint8ClampedArray(imageData.data),
      };
    },
    putImageData(next) {
      imageData.data.set(next.data);
    },
    createImageData(w, h) {
      return { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) };
    },
    beginPath() {},
    arc() {},
    stroke() {},
    save() {},
    restore() {},
  };
  return {
    width,
    height,
    style: {},
    addEventListener() {},
    removeEventListener() {},
    getContext() {
      return ctx;
    },
    getBoundingClientRect() {
      return { left: 0, top: 0, width: 100, height: 100 };
    },
    toBlob(cb) {
      cb(new Blob([new Uint8Array([1, 2, 3])], { type: "image/png" }));
    },
    _imageData: imageData,
  };
}

test("clampEdgeParams clamps grow to [-10, 10] and feather to [0, 30]", () => {
  assert.deepEqual(clampEdgeParams(-25, -5), { grow: -10, feather: 0 });
  assert.deepEqual(clampEdgeParams(25, 18), { grow: 10, feather: 18 });
  assert.deepEqual(clampEdgeParams(25, 45), { grow: 10, feather: 30 });
  assert.deepEqual(clampEdgeParams(3.6, 2.2), { grow: 4, feather: 2 });
  assert.deepEqual(clampEdgeParams(Number.NaN, undefined), {
    grow: 0,
    feather: 0,
  });
});

test("applyEdgePreview produces smooth wide feathering across boundaries", () => {
  const width = 120;
  const height = 120;
  const alpha = new Uint8ClampedArray(width * height).fill(0);
  for (let y = 30; y < 90; y += 1) {
    for (let x = 30; x < 90; x += 1) {
      alpha[y * width + x] = 255;
    }
  }
  const softened = applyEdgePreview(alpha, width, height, 0, 20);
  assert.ok(softened[60 * width + 60] > 240);
  assert.ok(softened[60 * width + 30] > 20 && softened[60 * width + 30] < 235);
  assert.ok(softened[60 * width + 20] > 0);
  assert.equal(softened[0], 0);
});

test("applyBrushStroke sets alpha=255 for add and alpha=0 for erase within radius", () => {
  const width = 5;
  const height = 5;
  const buf = new Uint8ClampedArray(width * height).fill(0);

  applyBrushStroke(buf, width, height, 2, 2, 1, "add");
  // Center and 4-neighbors are within distance <= 1
  assert.equal(buf[2 * width + 2], 255);
  assert.equal(buf[1 * width + 2], 255);
  assert.equal(buf[3 * width + 2], 255);
  assert.equal(buf[2 * width + 1], 255);
  assert.equal(buf[2 * width + 3], 255);
  // Diagonal corner (1,1) has distance sqrt(2) > 1
  assert.equal(buf[1 * width + 1], 0);

  applyBrushStroke(buf, width, height, 2, 2, 0, "erase");
  assert.equal(buf[2 * width + 2], 0);
  assert.equal(buf[1 * width + 2], 255);
});

test("MaskEditor undo restores prior buffer and reset restores initial auto-mask", () => {
  const canvas = createMockCanvas(4, 4);
  const editor = new MaskEditor(canvas, {
    createOffscreenCanvas: (w, h) => createMockCanvas(w, h),
  });

  const initialAlpha = new Uint8ClampedArray(16).fill(0);
  initialAlpha[0] = 255;
  editor.loadFromBuffers({
    width: 4,
    height: 4,
    photoRgba: new Uint8ClampedArray(4 * 4 * 4).fill(200),
    maskAlpha: initialAlpha,
  });

  assert.equal(editor.isDirty(), false);

  editor.setTool("add");
  editor.setBrushSize(1);
  editor.beginStroke(2, 2);
  editor.endStroke();

  assert.equal(editor.isDirty(), true);
  assert.equal(editor.getMaskAlpha()[2 * 4 + 2], 255);

  editor.beginStroke(3, 3);
  editor.endStroke();
  assert.equal(editor.getMaskAlpha()[3 * 4 + 3], 255);

  // Undo second stroke
  assert.equal(editor.undo(), true);
  assert.equal(editor.getMaskAlpha()[3 * 4 + 3], 0);
  assert.equal(editor.getMaskAlpha()[2 * 4 + 2], 255);
  assert.equal(editor.isDirty(), true);

  // Reset restores initial auto-mask and clears isDirty()
  editor.beginStroke(1, 1);
  editor.endStroke();
  editor.reset();
  assert.equal(editor.isDirty(), false);
  assert.deepEqual(editor.getMaskAlpha(), initialAlpha);
});

test("clampDefocusStrength clamps to [0, 1] and defaults invalid values to 0.5", () => {
  assert.equal(clampDefocusStrength(-0.4), 0);
  assert.equal(clampDefocusStrength(1.8), 1);
  assert.equal(clampDefocusStrength(0.25), 0.25);
  assert.equal(clampDefocusStrength(0), 0);
  assert.equal(clampDefocusStrength(Number.NaN), 0.5);
  assert.equal(clampDefocusStrength(undefined), 0.5);
  assert.equal(clampDefocusStrength(null), 0.5);
  assert.equal(clampDefocusStrength(""), 0.5);
});

function makeCheckerRgba(width, height, cell = 2) {
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const o = (y * width + x) * 4;
      const even = (Math.floor(x / cell) + Math.floor(y / cell)) % 2 === 0;
      rgba[o] = even ? 20 : 230;
      rgba[o + 1] = even ? 40 : 220;
      rgba[o + 2] = even ? 200 : 40;
      rgba[o + 3] = 255;
    }
  }
  return rgba;
}

function bgGradientEnergy(rgba, width, height, alpha) {
  let sum = 0;
  let count = 0;
  for (let y = 0; y < height - 1; y += 1) {
    for (let x = 0; x < width - 1; x += 1) {
      const i = y * width + x;
      if (alpha[i] !== 0 || alpha[i + 1] !== 0 || alpha[i + width] !== 0) {
        continue;
      }
      const o = i * 4;
      const ox = (i + 1) * 4;
      const oy = (i + width) * 4;
      sum += Math.abs(rgba[ox] - rgba[o]) + Math.abs(rgba[oy] - rgba[o]);
      count += 1;
    }
  }
  return sum / Math.max(count, 1);
}

test("applyDefocusPreview keeps subject sharp, blurs background monotonically, and avoids color halos", () => {
  const width = 192;
  const height = 192;
  const rgba = makeCheckerRgba(width, height, 4);
  const alpha = new Uint8ClampedArray(width * height).fill(0);
  for (let y = 60; y < 132; y += 1) {
    for (let x = 60; x < 132; x += 1) {
      alpha[y * width + x] = 255;
    }
  }

  const out0 = applyDefocusPreview(rgba, alpha, width, height, 0);
  assert.deepEqual(out0, rgba);

  const outLow = applyDefocusPreview(rgba, alpha, width, height, 0.25);
  const outHigh = applyDefocusPreview(rgba, alpha, width, height, 0.9);
  for (let y = 60; y < 132; y += 1) {
    for (let x = 60; x < 132; x += 1) {
      const o = (y * width + x) * 4;
      assert.equal(outHigh[o], rgba[o]);
      assert.equal(outHigh[o + 1], rgba[o + 1]);
      assert.equal(outHigh[o + 2], rgba[o + 2]);
    }
  }

  const e0 = bgGradientEnergy(out0, width, height, alpha);
  const eLow = bgGradientEnergy(outLow, width, height, alpha);
  const eHigh = bgGradientEnergy(outHigh, width, height, alpha);
  assert.ok(e0 > eLow, `expected ${e0} > ${eLow}`);
  assert.ok(eLow > eHigh, `expected ${eLow} > ${eHigh}`);

  // Halo-free check: red subject on blue background leaks zero red into bg.
  const haloRgba = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i += 1) {
    const o = i * 4;
    const isFg = alpha[i] === 255;
    haloRgba[o] = isFg ? 255 : 0;
    haloRgba[o + 1] = 0;
    haloRgba[o + 2] = isFg ? 0 : 255;
    haloRgba[o + 3] = 255;
  }
  const haloOut = applyDefocusPreview(haloRgba, alpha, width, height, 0.8);
  let maxBgRed = 0;
  for (let i = 0; i < width * height; i += 1) {
    if (alpha[i] === 0 && haloOut[i * 4] > maxBgRed) {
      maxBgRed = haloOut[i * 4];
    }
  }
  assert.equal(maxBgRed, 0);
});

test("MaskEditor supports defocus view and persists defocusStrength in state snapshots", () => {
  const canvas = createMockCanvas(8, 8);
  const editor = new MaskEditor(canvas, {
    createOffscreenCanvas: (w, h) => createMockCanvas(w, h),
  });
  const alpha = new Uint8ClampedArray(64).fill(0);
  alpha[0] = 255;
  editor.loadFromBuffers({
    width: 8,
    height: 8,
    photoRgba: makeCheckerRgba(8, 8, 1),
    maskAlpha: alpha,
  });

  editor.setView("defocus");
  editor.setDefocusStrength(0.75);
  assert.equal(editor.view, "defocus");
  assert.equal(editor.defocusStrength, 0.75);

  const exported = editor.exportState();
  assert.equal(exported.defocusStrength, 0.75);
  assert.equal(exported.view, "defocus");

  editor.setView("overlay");
  editor.setDefocusStrength(0.1);
  editor.restoreState(exported);
  assert.equal(editor.view, "defocus");
  assert.equal(editor.defocusStrength, 0.75);
});

test("combineMaskWithSam supports add, remove, and replace modes", () => {
  const base = new Uint8ClampedArray([200, 0, 255, 100]);
  const sam = new Uint8ClampedArray([100, 255, 255, 0]);

  assert.deepEqual(
    combineMaskWithSam(base, sam, "add"),
    new Uint8ClampedArray([200, 255, 255, 100]),
  );
  assert.deepEqual(
    combineMaskWithSam(base, sam, "remove"),
    new Uint8ClampedArray([122, 0, 0, 100]),
  );
  assert.deepEqual(
    combineMaskWithSam(base, sam, "replace"),
    new Uint8ClampedArray([100, 255, 255, 0]),
  );
});

test("unionMasks takes pixel-wise maximum across instance masks", () => {
  const a = new Uint8ClampedArray([10, 200, 0, 50]);
  const b = new Uint8ClampedArray([80, 120, 255, 0]);
  assert.deepEqual(
    unionMasks([a, b], 4),
    new Uint8ClampedArray([80, 200, 255, 50]),
  );
  assert.deepEqual(unionMasks([], 4), new Uint8ClampedArray([0, 0, 0, 0]));
});

test("MaskEditor SAM selection renders cyan highlight, hover-previews actions, and applies as one undo step", () => {
  const canvas = createMockCanvas(4, 4);
  const editor = new MaskEditor(canvas, {
    createOffscreenCanvas: (w, h) => createMockCanvas(w, h),
  });
  const base = new Uint8ClampedArray(16).fill(255);
  editor.loadFromBuffers({
    width: 4,
    height: 4,
    photoRgba: new Uint8ClampedArray(16 * 4).fill(180),
    maskAlpha: base,
  });

  const sam = new Uint8ClampedArray(16).fill(0);
  sam[5] = 255;
  sam[6] = 255;
  editor.setInteractionMode("sam");
  editor.setSamPreviewMask(sam);
  assert.equal(editor.hasSamPreview(), true);
  assert.equal(editor.isDirty(), false);

  // Cyan contour outline is drawn for selected pixels before hovering an action.
  assert.equal(canvas._imageData.data[5 * 4], 103);
  assert.equal(canvas._imageData.data[5 * 4 + 1], 232);
  assert.equal(canvas._imageData.data[5 * 4 + 2], 249);

  // Hovering "remove" previews the resulting mask overlay tint on pixel 5.
  editor.setSamHoverAction("remove");
  assert.notEqual(canvas._imageData.data[5 * 4 + 2], 249);
  assert.equal(editor.getMaskAlpha()[5], 255);

  // Clearing hover restores the cyan selection highlight.
  editor.setSamHoverAction(null);
  assert.equal(canvas._imageData.data[5 * 4], 103);

  const snap = editor.exportState();
  assert.equal(snap.interactionMode, "sam");
  assert.equal("samAction" in snap, false);
  assert.equal(snap.samPreviewAlpha[5], 255);

  editor.clearSamSelection();
  assert.equal(editor.hasSamPreview(), false);
  editor.restoreState(snap);
  assert.equal(editor.hasSamPreview(), true);

  assert.equal(editor.applySamSelection("remove"), true);
  assert.equal(editor.hasSamPreview(), false);
  assert.equal(editor.isDirty(), true);
  assert.equal(editor.getMaskAlpha()[5], 0);
  assert.equal(editor.getMaskAlpha()[0], 255);

  assert.equal(editor.undo(), true);
  assert.deepEqual(editor.getMaskAlpha(), base);
});

test("MaskEditor replaceWorkingMask commits as one undo step and clears SAM state", () => {
  const canvas = createMockCanvas(4, 4);
  const editor = new MaskEditor(canvas, {
    createOffscreenCanvas: (w, h) => createMockCanvas(w, h),
  });
  const base = new Uint8ClampedArray(16).fill(0);
  base[0] = 255;
  editor.loadFromBuffers({
    width: 4,
    height: 4,
    photoRgba: new Uint8ClampedArray(16 * 4).fill(180),
    maskAlpha: base,
  });

  const sam = new Uint8ClampedArray(16).fill(0);
  sam[1] = 255;
  editor.setInteractionMode("sam");
  editor.setSamPreviewMask(sam);
  assert.equal(editor.hasSamPreview(), true);

  // Wrong-length buffer is ignored safely.
  assert.equal(editor.replaceWorkingMask(new Uint8ClampedArray(4)), false);
  assert.equal(editor.isDirty(), false);

  const refined = new Uint8ClampedArray(16).fill(128);
  assert.equal(editor.replaceWorkingMask(refined), true);
  assert.equal(editor.hasSamPreview(), false);
  assert.equal(editor.isDirty(), true);
  assert.equal(editor.canUndo(), true);
  assert.deepEqual(editor.getMaskAlpha(), refined);

  assert.equal(editor.undo(), true);
  assert.deepEqual(editor.getMaskAlpha(), base);
  assert.equal(editor.isDirty(), false);
});
