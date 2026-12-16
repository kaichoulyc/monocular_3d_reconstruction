export function clampEdgeParams(grow, feather) {
  const g = Number.isFinite(Number(grow)) ? Math.round(Number(grow)) : 0;
  const f = Number.isFinite(Number(feather)) ? Math.round(Number(feather)) : 0;
  return {
    grow: Math.max(-10, Math.min(10, g)),
    feather: Math.max(0, Math.min(10, f)),
  };
}

export function applyBrushStroke(alpha, width, height, cx, cy, radius, tool) {
  const value = tool === "erase" ? 0 : 255;
  const r = Math.max(0, radius);
  const r2 = r * r;
  const minX = Math.max(0, Math.floor(cx - r));
  const maxX = Math.min(width - 1, Math.ceil(cx + r));
  const minY = Math.max(0, Math.floor(cy - r));
  const maxY = Math.min(height - 1, Math.ceil(cy + r));

  for (let y = minY; y <= maxY; y += 1) {
    const dy = y - cy;
    const row = y * width;
    for (let x = minX; x <= maxX; x += 1) {
      const dx = x - cx;
      if (dx * dx + dy * dy <= r2) {
        alpha[row + x] = value;
      }
    }
  }
}

function morph1D(src, width, height, radius, isDilate, horizontal) {
  const dst = new Uint8ClampedArray(src.length);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      let best = isDilate ? 0 : 255;
      for (let k = -radius; k <= radius; k += 1) {
        const sx = horizontal ? Math.max(0, Math.min(width - 1, x + k)) : x;
        const sy = horizontal ? y : Math.max(0, Math.min(height - 1, y + k));
        const val = src[sy * width + sx];
        if (isDilate ? val > best : val < best) best = val;
      }
      dst[y * width + x] = best;
    }
  }
  return dst;
}

function blur1D(src, width, height, radius, horizontal) {
  const dst = new Uint8ClampedArray(src.length);
  const win = radius * 2 + 1;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      let sum = 0;
      for (let k = -radius; k <= radius; k += 1) {
        const sx = horizontal ? Math.max(0, Math.min(width - 1, x + k)) : x;
        const sy = horizontal ? y : Math.max(0, Math.min(height - 1, y + k));
        sum += src[sy * width + sx];
      }
      dst[y * width + x] = Math.round(sum / win);
    }
  }
  return dst;
}

export function applyEdgePreview(alpha, width, height, grow, feather) {
  const { grow: g, feather: f } = clampEdgeParams(grow, feather);
  if (g === 0 && f === 0) return alpha;
  let current = alpha;
  if (g !== 0) {
    const r = Math.abs(g);
    const dilate = g > 0;
    current = morph1D(current, width, height, r, dilate, true);
    current = morph1D(current, width, height, r, dilate, false);
  }
  if (f > 0) {
    current = blur1D(current, width, height, f, true);
    current = blur1D(current, width, height, f, false);
  }
  return current;
}

export class MaskEditor {
  constructor(canvas, options = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.createOffscreenCanvas =
      options.createOffscreenCanvas ??
      ((w, h) => {
        const c = document.createElement("canvas");
        c.width = w;
        c.height = h;
        return c;
      });
    this.onChange = options.onChange ?? (() => {});

    this.width = 0;
    this.height = 0;
    this.photoRgba = null;
    this.initialAlpha = null;
    this.workingAlpha = null;
    this.undoStack = [];
    this.maxUndo = 20;

    this.tool = "add";
    this.brushSize = 24;
    this.view = "overlay";
    this.edgeGrow = 0;
    this.edgeFeather = 1;
    this.cachedImageData = null;
    this.dirty = false;
    this.drawing = false;
    this.lastPt = null;
    this.hoverPt = null;

    this._onPointerDown = (e) => this.#handlePointerDown(e);
    this._onPointerMove = (e) => this.#handlePointerMove(e);
    this._onPointerUp = () => this.endStroke();
    this._onPointerLeave = () => {
      this.hoverPt = null;
      this.endStroke();
      this.render();
    };

    if (this.canvas?.addEventListener) {
      this.canvas.addEventListener("pointerdown", this._onPointerDown);
      this.canvas.addEventListener("pointermove", this._onPointerMove);
      this.canvas.addEventListener("pointerup", this._onPointerUp);
      this.canvas.addEventListener("pointercancel", this._onPointerUp);
      this.canvas.addEventListener("pointerleave", this._onPointerLeave);
    }
  }

  destroy() {
    if (this.canvas?.removeEventListener) {
      this.canvas.removeEventListener("pointerdown", this._onPointerDown);
      this.canvas.removeEventListener("pointermove", this._onPointerMove);
      this.canvas.removeEventListener("pointerup", this._onPointerUp);
      this.canvas.removeEventListener("pointercancel", this._onPointerUp);
      this.canvas.removeEventListener("pointerleave", this._onPointerLeave);
    }
  }

  load(photoImg, maskImg) {
    const w = photoImg.naturalWidth || photoImg.width;
    const h = photoImg.naturalHeight || photoImg.height;
    const photoCanvas = this.createOffscreenCanvas(w, h);
    const photoCtx = photoCanvas.getContext("2d");
    photoCtx.drawImage(photoImg, 0, 0, w, h);
    const photoData = photoCtx.getImageData(0, 0, w, h).data;

    const maskCanvas = this.createOffscreenCanvas(w, h);
    const maskCtx = maskCanvas.getContext("2d");
    maskCtx.drawImage(maskImg, 0, 0, w, h);
    const maskRgba = maskCtx.getImageData(0, 0, w, h).data;

    const maskAlpha = new Uint8ClampedArray(w * h);
    for (let i = 0; i < maskAlpha.length; i += 1) {
      maskAlpha[i] = maskRgba[i * 4];
    }

    this.loadFromBuffers({
      width: w,
      height: h,
      photoRgba: new Uint8ClampedArray(photoData),
      maskAlpha,
    });
  }

  loadFromBuffers({ width, height, photoRgba, maskAlpha }) {
    this.width = width;
    this.height = height;
    this.photoRgba = new Uint8ClampedArray(photoRgba);
    this.initialAlpha = new Uint8ClampedArray(maskAlpha);
    this.workingAlpha = new Uint8ClampedArray(maskAlpha);
    this.undoStack = [];
    this.dirty = false;
    this.drawing = false;
    this.lastPt = null;
    this.canvas.width = width;
    this.canvas.height = height;
    this.cachedImageData = null;
    this.render();
    this.onChange();
  }

  exportState() {
    if (!this.workingAlpha) return null;
    return {
      width: this.width,
      height: this.height,
      photoRgba: new Uint8ClampedArray(this.photoRgba),
      initialAlpha: new Uint8ClampedArray(this.initialAlpha),
      workingAlpha: new Uint8ClampedArray(this.workingAlpha),
      undoStack: this.undoStack.map((buf) => new Uint8ClampedArray(buf)),
      dirty: this.dirty,
      edgeGrow: this.edgeGrow,
      edgeFeather: this.edgeFeather,
      view: this.view,
      tool: this.tool,
      brushSize: this.brushSize,
    };
  }

  restoreState(state) {
    this.width = state.width;
    this.height = state.height;
    this.photoRgba = new Uint8ClampedArray(state.photoRgba);
    this.initialAlpha = new Uint8ClampedArray(state.initialAlpha);
    this.workingAlpha = new Uint8ClampedArray(state.workingAlpha);
    this.undoStack = state.undoStack.map((buf) => new Uint8ClampedArray(buf));
    this.dirty = state.dirty;
    this.edgeGrow = state.edgeGrow;
    this.edgeFeather = state.edgeFeather;
    this.view = state.view;
    this.tool = state.tool;
    this.brushSize = state.brushSize;
    this.canvas.width = state.width;
    this.canvas.height = state.height;
    this.cachedImageData = null;
    this.render();
    this.onChange();
  }

  setTool(tool) {
    this.tool = tool === "erase" ? "erase" : "add";
  }

  setBrushSize(px) {
    const size = Number(px);
    this.brushSize = Number.isFinite(size) ? Math.max(1, Math.min(200, size)) : 24;
    this.render();
  }

  setView(view) {
    this.view = view === "cutout" ? "cutout" : "overlay";
    this.cachedImageData = null;
    this.render();
  }

  setEdgeParams(grow, feather) {
    const clamped = clampEdgeParams(grow, feather);
    this.edgeGrow = clamped.grow;
    this.edgeFeather = clamped.feather;
    this.cachedImageData = null;
    this.render();
  }

  isDirty() {
    return this.dirty;
  }

  canUndo() {
    return this.undoStack.length > 0;
  }

  getMaskAlpha() {
    return this.workingAlpha;
  }

  beginStroke(x, y) {
    if (!this.workingAlpha) return;
    if (this.undoStack.length >= this.maxUndo) {
      this.undoStack.shift();
    }
    this.undoStack.push(new Uint8ClampedArray(this.workingAlpha));
    this.drawing = true;
    this.lastPt = { x, y };
    this.#paintAt(x, y);
    this.dirty = true;
    this.cachedImageData = null;
    this.render();
    this.onChange();
  }

  strokeTo(x, y) {
    if (!this.drawing || !this.workingAlpha) return;
    const prev = this.lastPt ?? { x, y };
    const dx = x - prev.x;
    const dy = y - prev.y;
    const dist = Math.hypot(dx, dy);
    const radius = Math.max(0.5, this.brushSize / 2);
    const step = Math.max(1, radius * 0.35);
    const steps = Math.max(1, Math.ceil(dist / step));
    for (let i = 1; i <= steps; i += 1) {
      const t = i / steps;
      this.#paintAt(prev.x + dx * t, prev.y + dy * t);
    }
    this.lastPt = { x, y };
    this.cachedImageData = null;
    this.render();
  }

  endStroke() {
    this.drawing = false;
    this.lastPt = null;
  }

  undo() {
    if (this.undoStack.length === 0) return false;
    this.workingAlpha = this.undoStack.pop();
    this.dirty = this.undoStack.length > 0 || !this.#buffersEqual(this.workingAlpha, this.initialAlpha);
    this.cachedImageData = null;
    this.render();
    this.onChange();
    return true;
  }

  reset() {
    if (!this.initialAlpha) return;
    this.workingAlpha = new Uint8ClampedArray(this.initialAlpha);
    this.undoStack = [];
    this.dirty = false;
    this.cachedImageData = null;
    this.render();
    this.onChange();
  }

  exportMaskBlob() {
    if (!this.workingAlpha) {
      return Promise.reject(new Error("No mask loaded."));
    }
    const offscreen = this.createOffscreenCanvas(this.width, this.height);
    const ctx = offscreen.getContext("2d");
    const imgData = ctx.createImageData(this.width, this.height);
    const out = imgData.data;
    for (let i = 0; i < this.workingAlpha.length; i += 1) {
      const v = this.workingAlpha[i];
      const o = i * 4;
      out[o] = v;
      out[o + 1] = v;
      out[o + 2] = v;
      out[o + 3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);
    return new Promise((resolve, reject) => {
      offscreen.toBlob((blob) => {
        if (blob) resolve(blob);
        else reject(new Error("Failed to export mask PNG."));
      }, "image/png");
    });
  }

  render() {
    if (!this.photoRgba || !this.workingAlpha || !this.width || !this.height) return;
    if (!this.cachedImageData) {
      const displayAlpha = applyEdgePreview(
        this.workingAlpha,
        this.width,
        this.height,
        this.edgeGrow,
        this.edgeFeather,
      );
      const imgData = this.ctx.createImageData(this.width, this.height);
      const out = imgData.data;
      const src = this.photoRgba;

      if (this.view === "cutout") {
        for (let y = 0; y < this.height; y += 1) {
          for (let x = 0; x < this.width; x += 1) {
            const i = y * this.width + x;
            const o = i * 4;
            const a = displayAlpha[i] / 255;
            const checker = ((x >> 4) + (y >> 4)) & 1 ? 36 : 52;
            out[o] = Math.round(src[o] * a + checker * (1 - a));
            out[o + 1] = Math.round(src[o + 1] * a + checker * (1 - a));
            out[o + 2] = Math.round(src[o + 2] * a + checker * (1 - a));
            out[o + 3] = 255;
          }
        }
      } else {
        for (let i = 0; i < displayAlpha.length; i += 1) {
          const o = i * 4;
          const a = displayAlpha[i] / 255;
          const tint = (1 - a) * 0.58;
          const keep = 1 - tint;
          out[o] = Math.round(src[o] * keep + 165 * tint);
          out[o + 1] = Math.round(src[o + 1] * keep + 28 * tint);
          out[o + 2] = Math.round(src[o + 2] * keep + 46 * tint);
          out[o + 3] = 255;
        }
      }
      this.cachedImageData = imgData;
    }

    this.ctx.putImageData(this.cachedImageData, 0, 0);

    if (this.hoverPt) {
      this.ctx.save();
      this.ctx.beginPath();
      this.ctx.arc(
        this.hoverPt.x,
        this.hoverPt.y,
        Math.max(1, this.brushSize / 2),
        0,
        Math.PI * 2,
      );
      this.ctx.strokeStyle = this.tool === "erase" ? "#ff6b6b" : "#77d6ad";
      this.ctx.lineWidth = Math.max(1.5, Math.min(this.width, this.height) * 0.003);
      this.ctx.stroke();
      this.ctx.restore();
    }
  }

  #paintAt(x, y) {
    const radius = Math.max(0.5, this.brushSize / 2);
    applyBrushStroke(
      this.workingAlpha,
      this.width,
      this.height,
      x,
      y,
      radius,
      this.tool,
    );
  }

  #buffersEqual(a, b) {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i += 1) {
      if (a[i] !== b[i]) return false;
    }
    return true;
  }

  #canvasCoords(event) {
    const rect = this.canvas.getBoundingClientRect();
    if (!rect.width || !rect.height || !this.width || !this.height) return null;
    const scale = Math.min(rect.width / this.width, rect.height / this.height);
    const drawW = this.width * scale;
    const drawH = this.height * scale;
    const offsetX = rect.left + (rect.width - drawW) / 2;
    const offsetY = rect.top + (rect.height - drawH) / 2;
    return {
      x: (event.clientX - offsetX) / scale,
      y: (event.clientY - offsetY) / scale,
    };
  }

  #handlePointerDown(event) {
    if (event.button !== 0 && event.pointerType === "mouse") return;
    const pt = this.#canvasCoords(event);
    if (!pt) return;
    this.hoverPt = pt;
    this.canvas.setPointerCapture?.(event.pointerId);
    this.beginStroke(pt.x, pt.y);
  }

  #handlePointerMove(event) {
    const pt = this.#canvasCoords(event);
    if (!pt) return;
    this.hoverPt = pt;
    if (this.drawing) {
      this.strokeTo(pt.x, pt.y);
    } else {
      this.render();
    }
  }
}
