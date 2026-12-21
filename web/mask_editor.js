export function clampEdgeParams(grow, feather) {
  const g = Number.isFinite(Number(grow)) ? Math.round(Number(grow)) : 0;
  const f = Number.isFinite(Number(feather)) ? Math.round(Number(feather)) : 0;
  return {
    grow: Math.max(-10, Math.min(10, g)),
    feather: Math.max(0, Math.min(30, f)),
  };
}

export function clampDefocusStrength(strength) {
  if (strength === null || strength === undefined || strength === "") {
    return 0.5;
  }
  const v = Number(strength);
  if (!Number.isFinite(v)) return 0.5;
  return Math.max(0, Math.min(1, v));
}

export function combineMaskWithSam(baseAlpha, samAlpha, action = "add") {
  const len = Math.min(baseAlpha.length, samAlpha.length);
  const out = new Uint8ClampedArray(baseAlpha.length);
  if (action === "replace") {
    for (let i = 0; i < len; i += 1) {
      out[i] = samAlpha[i];
    }
    return out;
  }
  if (action === "remove") {
    for (let i = 0; i < baseAlpha.length; i += 1) {
      const s = i < len ? samAlpha[i] / 255 : 0;
      out[i] = Math.round(baseAlpha[i] * (1 - s));
    }
    return out;
  }
  for (let i = 0; i < baseAlpha.length; i += 1) {
    const s = i < len ? samAlpha[i] : 0;
    out[i] = Math.max(baseAlpha[i], s);
  }
  return out;
}

export function unionMasks(maskList, length) {
  const out = new Uint8ClampedArray(length);
  if (!Array.isArray(maskList) || maskList.length === 0) return out;
  for (const mask of maskList) {
    if (!mask) continue;
    const n = Math.min(length, mask.length);
    for (let i = 0; i < n; i += 1) {
      if (mask[i] > out[i]) out[i] = mask[i];
    }
  }
  return out;
}

function boxBlur1DFloat4(src, dst, width, height, radius, horizontal) {
  const win = radius * 2 + 1;
  const inv = 1 / win;
  if (horizontal) {
    for (let y = 0; y < height; y += 1) {
      const rowOff = y * width * 4;
      let s0 = 0;
      let s1 = 0;
      let s2 = 0;
      let s3 = 0;
      for (let k = -radius; k <= radius; k += 1) {
        const sx = Math.max(0, Math.min(width - 1, k));
        const idx = rowOff + sx * 4;
        s0 += src[idx];
        s1 += src[idx + 1];
        s2 += src[idx + 2];
        s3 += src[idx + 3];
      }
      for (let x = 0; x < width; x += 1) {
        const outIdx = rowOff + x * 4;
        dst[outIdx] = s0 * inv;
        dst[outIdx + 1] = s1 * inv;
        dst[outIdx + 2] = s2 * inv;
        dst[outIdx + 3] = s3 * inv;
        const removeX = Math.max(0, Math.min(width - 1, x - radius));
        const addX = Math.max(0, Math.min(width - 1, x + radius + 1));
        const rIdx = rowOff + removeX * 4;
        const aIdx = rowOff + addX * 4;
        s0 += src[aIdx] - src[rIdx];
        s1 += src[aIdx + 1] - src[rIdx + 1];
        s2 += src[aIdx + 2] - src[rIdx + 2];
        s3 += src[aIdx + 3] - src[rIdx + 3];
      }
    }
    return;
  }

  const stride = width * 4;
  for (let x = 0; x < width; x += 1) {
    const colOff = x * 4;
    let s0 = 0;
    let s1 = 0;
    let s2 = 0;
    let s3 = 0;
    for (let k = -radius; k <= radius; k += 1) {
      const sy = Math.max(0, Math.min(height - 1, k));
      const idx = sy * stride + colOff;
      s0 += src[idx];
      s1 += src[idx + 1];
      s2 += src[idx + 2];
      s3 += src[idx + 3];
    }
    for (let y = 0; y < height; y += 1) {
      const outIdx = y * stride + colOff;
      dst[outIdx] = s0 * inv;
      dst[outIdx + 1] = s1 * inv;
      dst[outIdx + 2] = s2 * inv;
      dst[outIdx + 3] = s3 * inv;
      const removeY = Math.max(0, Math.min(height - 1, y - radius));
      const addY = Math.max(0, Math.min(height - 1, y + radius + 1));
      const rIdx = removeY * stride + colOff;
      const aIdx = addY * stride + colOff;
      s0 += src[aIdx] - src[rIdx];
      s1 += src[aIdx + 1] - src[rIdx + 1];
      s2 += src[aIdx + 2] - src[rIdx + 2];
      s3 += src[aIdx + 3] - src[rIdx + 3];
    }
  }
}

export function applyDefocusPreview(photoRgba, alpha, width, height, strength) {
  const s = clampDefocusStrength(strength);
  const out = new Uint8ClampedArray(width * height * 4);
  if (width <= 0 || height <= 0) return out;

  if (s <= 0) {
    for (let i = 0; i < width * height; i += 1) {
      const o = i * 4;
      out[o] = photoRgba[o];
      out[o + 1] = photoRgba[o + 1];
      out[o + 2] = photoRgba[o + 2];
      out[o + 3] = 255;
    }
    return out;
  }

  const maxEdge = Math.max(width, height);
  const sigma = Math.max(0.5, maxEdge * 0.025 * Math.pow(s, 1.35));
  const maxWorkEdge = 512;
  const sigmaScale = sigma > 6 ? 6 / sigma : 1;
  const capScale = maxEdge > maxWorkEdge ? maxWorkEdge / maxEdge : 1;
  const scale = Math.min(1, sigmaScale, capScale);
  const workW = Math.max(1, Math.min(width, Math.round(width * scale)));
  const workH = Math.max(1, Math.min(height, Math.round(height * scale)));

  const workLen = workW * workH * 4;
  const bufA = new Float32Array(workLen);
  const bufB = new Float32Array(workLen);
  const counts = new Float32Array(workW * workH);

  // Area-downsample weighted RGB and background weight onto the working grid.
  for (let y = 0; y < height; y += 1) {
    const wy = Math.min(workH - 1, Math.floor((y * workH) / height));
    const srcRow = y * width;
    const dstRow = wy * workW;
    for (let x = 0; x < width; x += 1) {
      const wx = Math.min(workW - 1, Math.floor((x * workW) / width));
      const si = srcRow + x;
      const so = si * 4;
      const di = dstRow + wx;
      const dio = di * 4;
      const bgW = Math.max(0, Math.min(1, 1 - (alpha[si] / 255) * 1.5));
      bufA[dio] += photoRgba[so] * bgW;
      bufA[dio + 1] += photoRgba[so + 1] * bgW;
      bufA[dio + 2] += photoRgba[so + 2] * bgW;
      bufA[dio + 3] += bgW;
      counts[di] += 1;
    }
  }
  for (let i = 0; i < workW * workH; i += 1) {
    const c = counts[i];
    if (c > 0) {
      const o = i * 4;
      const inv = 1 / c;
      bufA[o] *= inv;
      bufA[o + 1] *= inv;
      bufA[o + 2] *= inv;
      bufA[o + 3] *= inv;
    }
  }

  const effScale = Math.sqrt((workW / width) * (workH / height));
  const sigmaWork = sigma * effScale;
  const radius = Math.max(
    1,
    Math.round(Math.sqrt(1.5 * sigmaWork * sigmaWork + 0.25) - 0.5),
  );

  // Two-pass separable O(1) sliding-window box blur approximates Gaussian.
  boxBlur1DFloat4(bufA, bufB, workW, workH, radius, true);
  boxBlur1DFloat4(bufB, bufA, workW, workH, radius, false);
  boxBlur1DFloat4(bufA, bufB, workW, workH, radius, true);
  boxBlur1DFloat4(bufB, bufA, workW, workH, radius, false);

  // Normalize background RGB and store fallback blend weight in channel 3.
  for (let i = 0; i < workW * workH; i += 1) {
    const o = i * 4;
    const den = bufA[o + 3];
    const safeDen = Math.max(den, 1e-4);
    bufA[o] /= safeDen;
    bufA[o + 1] /= safeDen;
    bufA[o + 2] /= safeDen;
    bufA[o + 3] = Math.min(1, den / 1e-3);
  }

  // Bilinearly upsample normalized blurred background behind sharp full-res FG.
  const xRatio = workW / width;
  const yRatio = workH / height;
  for (let y = 0; y < height; y += 1) {
    const fy = Math.max(0, Math.min(workH - 1, (y + 0.5) * yRatio - 0.5));
    const y0 = Math.floor(fy);
    const y1 = Math.min(workH - 1, y0 + 1);
    const ty = fy - y0;
    const itY = 1 - ty;
    const row0 = y0 * workW;
    const row1 = y1 * workW;
    const srcRow = y * width;

    for (let x = 0; x < width; x += 1) {
      const fx = Math.max(0, Math.min(workW - 1, (x + 0.5) * xRatio - 0.5));
      const x0 = Math.floor(fx);
      const x1 = Math.min(workW - 1, x0 + 1);
      const tx = fx - x0;
      const itX = 1 - tx;

      const w00 = itX * itY;
      const w10 = tx * itY;
      const w01 = itX * ty;
      const w11 = tx * ty;

      const o00 = (row0 + x0) * 4;
      const o10 = (row0 + x1) * 4;
      const o01 = (row1 + x0) * 4;
      const o11 = (row1 + x1) * 4;

      const bgR = bufA[o00] * w00 + bufA[o10] * w10 + bufA[o01] * w01 + bufA[o11] * w11;
      const bgG =
        bufA[o00 + 1] * w00 +
        bufA[o10 + 1] * w10 +
        bufA[o01 + 1] * w01 +
        bufA[o11 + 1] * w11;
      const bgB =
        bufA[o00 + 2] * w00 +
        bufA[o10 + 2] * w10 +
        bufA[o01 + 2] * w01 +
        bufA[o11 + 2] * w11;
      const mix =
        bufA[o00 + 3] * w00 +
        bufA[o10 + 3] * w10 +
        bufA[o01 + 3] * w01 +
        bufA[o11 + 3] * w11;

      const si = srcRow + x;
      const so = si * 4;
      const sr = photoRgba[so];
      const sg = photoRgba[so + 1];
      const sb = photoRgba[so + 2];
      const effR = bgR * mix + sr * (1 - mix);
      const effG = bgG * mix + sg * (1 - mix);
      const effB = bgB * mix + sb * (1 - mix);
      const a = alpha[si] / 255;
      const ia = 1 - a;

      out[so] = Math.round(sr * a + effR * ia);
      out[so + 1] = Math.round(sg * a + effG * ia);
      out[so + 2] = Math.round(sb * a + effB * ia);
      out[so + 3] = 255;
    }
  }
  return out;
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
  if (radius <= 0 || width <= 0 || height <= 0) {
    dst.set(src);
    return dst;
  }
  const win = radius * 2 + 1;
  if (horizontal) {
    for (let y = 0; y < height; y += 1) {
      const rowOff = y * width;
      let sum = 0;
      for (let k = -radius; k <= radius; k += 1) {
        sum += src[rowOff + Math.max(0, Math.min(width - 1, k))];
      }
      for (let x = 0; x < width; x += 1) {
        dst[rowOff + x] = Math.round(sum / win);
        const remX = Math.max(0, Math.min(width - 1, x - radius));
        const addX = Math.max(0, Math.min(width - 1, x + radius + 1));
        sum += src[rowOff + addX] - src[rowOff + remX];
      }
    }
    return dst;
  }
  for (let x = 0; x < width; x += 1) {
    let sum = 0;
    for (let k = -radius; k <= radius; k += 1) {
      sum += src[Math.max(0, Math.min(height - 1, k)) * width + x];
    }
    for (let y = 0; y < height; y += 1) {
      dst[y * width + x] = Math.round(sum / win);
      const remY = Math.max(0, Math.min(height - 1, y - radius));
      const addY = Math.max(0, Math.min(height - 1, y + radius + 1));
      sum += src[addY * width + x] - src[remY * width + x];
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
    // 2-pass separable box blur closely approximates a Gaussian edge feather.
    const r = Math.max(1, Math.round(f * 0.65));
    current = blur1D(current, width, height, r, true);
    current = blur1D(current, width, height, r, false);
    current = blur1D(current, width, height, r, true);
    current = blur1D(current, width, height, r, false);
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
    this.onSamPointsChange = options.onSamPointsChange ?? (() => {});

    this.width = 0;
    this.height = 0;
    this.photoRgba = null;
    this.initialAlpha = null;
    this.workingAlpha = null;
    this.undoStack = [];
    this.maxUndo = 20;

    this.interactionMode = "brush";
    this.samHoverAction = null;
    this.samClickLabel = 1;
    this.samPoints = [];
    this.samPreviewAlpha = null;

    this.tool = "add";
    this.brushSize = 24;
    this.view = "overlay";
    this.defocusStrength = 0.5;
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
    this._onContextMenu = (e) => {
      if (this.interactionMode === "sam") e.preventDefault();
    };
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
      this.canvas.addEventListener("contextmenu", this._onContextMenu);
    }
  }

  destroy() {
    if (this.canvas?.removeEventListener) {
      this.canvas.removeEventListener("pointerdown", this._onPointerDown);
      this.canvas.removeEventListener("pointermove", this._onPointerMove);
      this.canvas.removeEventListener("pointerup", this._onPointerUp);
      this.canvas.removeEventListener("pointercancel", this._onPointerUp);
      this.canvas.removeEventListener("pointerleave", this._onPointerLeave);
      this.canvas.removeEventListener("contextmenu", this._onContextMenu);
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
    this.samPoints = [];
    this.samPreviewAlpha = null;
    this.samHoverAction = null;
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
      defocusStrength: this.defocusStrength,
      view: this.view,
      tool: this.tool,
      brushSize: this.brushSize,
      interactionMode: this.interactionMode,
      samClickLabel: this.samClickLabel,
      samPoints: this.samPoints.map((p) => ({ ...p })),
      samPreviewAlpha: this.samPreviewAlpha
        ? new Uint8ClampedArray(this.samPreviewAlpha)
        : null,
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
    this.defocusStrength = clampDefocusStrength(state.defocusStrength);
    this.view = state.view;
    this.tool = state.tool;
    this.brushSize = state.brushSize;
    this.interactionMode = state.interactionMode === "sam" ? "sam" : "brush";
    this.samHoverAction = null;
    this.samClickLabel = state.samClickLabel === 0 ? 0 : 1;
    this.samPoints = Array.isArray(state.samPoints)
      ? state.samPoints.map((p) => ({ ...p }))
      : [];
    this.samPreviewAlpha = state.samPreviewAlpha
      ? new Uint8ClampedArray(state.samPreviewAlpha)
      : null;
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
    if (view === "cutout" || view === "defocus") {
      this.view = view;
    } else {
      this.view = "overlay";
    }
    this.cachedImageData = null;
    this.render();
  }

  setDefocusStrength(strength) {
    this.defocusStrength = clampDefocusStrength(strength);
    this.cachedImageData = null;
    this.render();
  }

  setInteractionMode(mode) {
    this.interactionMode = mode === "sam" ? "sam" : "brush";
    this.endStroke();
    this.render();
    this.onChange();
  }

  setSamHoverAction(action) {
    const next =
      action === "add" || action === "remove" || action === "replace"
        ? action
        : null;
    if (this.samHoverAction === next) return;
    this.samHoverAction = next;
    this.cachedImageData = null;
    this.render();
  }

  setSamClickLabel(label) {
    this.samClickLabel = label === 0 ? 0 : 1;
    this.onChange();
  }

  getSamPoints() {
    return this.samPoints.map((p) => ({ ...p }));
  }

  hasSamPreview() {
    return Boolean(this.samPreviewAlpha);
  }

  setSamPreviewMask(alpha) {
    this.samPreviewAlpha = alpha ? new Uint8ClampedArray(alpha) : null;
    this.cachedImageData = null;
    this.render();
    this.onChange();
  }

  removeLastSamPoint() {
    if (this.samPoints.length === 0) return false;
    this.samPoints.pop();
    if (this.samPoints.length === 0) {
      this.samPreviewAlpha = null;
      this.cachedImageData = null;
    }
    this.render();
    this.onChange();
    this.onSamPointsChange(this.getSamPoints());
    return true;
  }

  clearSamSelection() {
    this.samPoints = [];
    this.samPreviewAlpha = null;
    this.samHoverAction = null;
    this.cachedImageData = null;
    this.render();
    this.onChange();
  }

  applySamSelection(action = "add") {
    if (!this.samPreviewAlpha || !this.workingAlpha) return false;
    const resolved =
      action === "remove" || action === "replace" ? action : "add";
    if (this.undoStack.length >= this.maxUndo) {
      this.undoStack.shift();
    }
    this.undoStack.push(new Uint8ClampedArray(this.workingAlpha));
    this.workingAlpha = combineMaskWithSam(
      this.workingAlpha,
      this.samPreviewAlpha,
      resolved,
    );
    this.dirty = true;
    this.samPoints = [];
    this.samPreviewAlpha = null;
    this.samHoverAction = null;
    this.cachedImageData = null;
    this.render();
    this.onChange();
    return true;
  }

  replaceWorkingMask(alpha) {
    if (
      !this.workingAlpha ||
      !alpha ||
      alpha.length !== this.workingAlpha.length
    ) {
      return false;
    }
    if (this.undoStack.length >= this.maxUndo) {
      this.undoStack.shift();
    }
    this.undoStack.push(new Uint8ClampedArray(this.workingAlpha));
    this.workingAlpha = new Uint8ClampedArray(alpha);
    this.dirty = true;
    this.samPoints = [];
    this.samPreviewAlpha = null;
    this.samHoverAction = null;
    this.cachedImageData = null;
    this.render();
    this.onChange();
    return true;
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
    this.samPoints = [];
    this.samPreviewAlpha = null;
    this.samHoverAction = null;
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
      const previewingAction = Boolean(
        this.samPreviewAlpha && this.samHoverAction,
      );
      const effectiveAlpha = previewingAction
        ? combineMaskWithSam(
            this.workingAlpha,
            this.samPreviewAlpha,
            this.samHoverAction,
          )
        : this.workingAlpha;
      const displayAlpha = applyEdgePreview(
        effectiveAlpha,
        this.width,
        this.height,
        this.edgeGrow,
        this.edgeFeather,
      );
      const imgData = this.ctx.createImageData(this.width, this.height);
      const out = imgData.data;
      const src = this.photoRgba;

      if (this.view === "defocus") {
        const defocused = applyDefocusPreview(
          src,
          displayAlpha,
          this.width,
          this.height,
          this.defocusStrength,
        );
        out.set(defocused);
      } else if (this.view === "cutout") {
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

      if (this.samPreviewAlpha && !previewingAction) {
        const sel = this.samPreviewAlpha;
        const w = this.width;
        const h = this.height;
        for (let y = 0; y < h; y += 1) {
          const row = y * w;
          for (let x = 0; x < w; x += 1) {
            const i = row + x;
            const sv = sel[i];
            if (sv <= 16) continue;
            const o = i * 4;
            const isEdge =
              sv >= 128 &&
              (x === 0 ||
                x === w - 1 ||
                y === 0 ||
                y === h - 1 ||
                sel[i - 1] < 128 ||
                sel[i + 1] < 128 ||
                sel[i - w] < 128 ||
                sel[i + w] < 128);
            if (isEdge) {
              out[o] = 103;
              out[o + 1] = 232;
              out[o + 2] = 249;
              out[o + 3] = 255;
            } else {
              const t = (sv / 255) * 0.36;
              const k = 1 - t;
              out[o] = Math.round(out[o] * k + 34 * t);
              out[o + 1] = Math.round(out[o + 1] * k + 211 * t);
              out[o + 2] = Math.round(out[o + 2] * k + 238 * t);
            }
          }
        }
      }
      this.cachedImageData = imgData;
    }

    this.ctx.putImageData(this.cachedImageData, 0, 0);

    if (this.interactionMode === "brush" && this.hoverPt) {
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

    if (this.samPoints.length > 0 && this.ctx.fill && this.ctx.moveTo) {
      const pinR = Math.max(6, Math.min(this.width, this.height) * 0.011);
      const lineW = Math.max(1.5, pinR * 0.24);
      const glyph = pinR * 0.48;
      this.ctx.save();
      for (const pt of this.samPoints) {
        this.ctx.beginPath();
        this.ctx.arc(pt.x, pt.y, pinR, 0, Math.PI * 2);
        this.ctx.fillStyle = pt.label === 1 ? "#06b6d4" : "#f59e0b";
        this.ctx.fill();
        this.ctx.lineWidth = lineW;
        this.ctx.strokeStyle = "#ffffff";
        this.ctx.stroke();

        this.ctx.beginPath();
        this.ctx.moveTo(pt.x - glyph, pt.y);
        this.ctx.lineTo(pt.x + glyph, pt.y);
        if (pt.label === 1) {
          this.ctx.moveTo(pt.x, pt.y - glyph);
          this.ctx.lineTo(pt.x, pt.y + glyph);
        }
        this.ctx.lineWidth = Math.max(1.5, pinR * 0.22);
        this.ctx.strokeStyle = "#ffffff";
        this.ctx.stroke();
      }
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
    if (this.interactionMode === "sam") {
      if (event.pointerType === "mouse" && event.button !== 0 && event.button !== 2) {
        return;
      }
      const pt = this.#canvasCoords(event);
      if (!pt) return;
      if (pt.x < 0 || pt.y < 0 || pt.x >= this.width || pt.y >= this.height) {
        return;
      }
      const hitR = Math.max(10, Math.min(this.width, this.height) * 0.018);
      const hitR2 = hitR * hitR;
      const existingIdx = this.samPoints.findIndex((p) => {
        const dx = p.x - pt.x;
        const dy = p.y - pt.y;
        return dx * dx + dy * dy <= hitR2;
      });
      if (existingIdx >= 0) {
        this.samPoints.splice(existingIdx, 1);
      } else {
        const label = event.button === 2 ? 0 : this.samClickLabel;
        this.samPoints.push({ x: pt.x, y: pt.y, label });
      }
      if (this.samPoints.length === 0) {
        this.samPreviewAlpha = null;
        this.cachedImageData = null;
      }
      this.render();
      this.onChange();
      this.onSamPointsChange(this.getSamPoints());
      return;
    }
    if (event.button !== 0 && event.pointerType === "mouse") return;
    const pt = this.#canvasCoords(event);
    if (!pt) return;
    this.hoverPt = pt;
    this.canvas.setPointerCapture?.(event.pointerId);
    this.beginStroke(pt.x, pt.y);
  }

  #handlePointerMove(event) {
    if (this.interactionMode === "sam") {
      return;
    }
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
