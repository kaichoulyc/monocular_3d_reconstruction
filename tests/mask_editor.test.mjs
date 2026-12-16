import assert from "node:assert/strict";
import test from "node:test";

import {
  MaskEditor,
  applyBrushStroke,
  clampEdgeParams,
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

test("clampEdgeParams clamps grow to [-10, 10] and feather to [0, 10]", () => {
  assert.deepEqual(clampEdgeParams(-25, -5), { grow: -10, feather: 0 });
  assert.deepEqual(clampEdgeParams(25, 18), { grow: 10, feather: 10 });
  assert.deepEqual(clampEdgeParams(3.6, 2.2), { grow: 4, feather: 2 });
  assert.deepEqual(clampEdgeParams(Number.NaN, undefined), {
    grow: 0,
    feather: 0,
  });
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
