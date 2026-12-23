import { useCallback, useEffect, useRef, useState } from "react";
import { Brush, Eraser, Navigation, RotateCcw, Sparkles, Undo2, X } from "lucide-react";
import { Slider } from "@/components/ui/slider";

const MAX_EDIT_EDGE = 768;

function drawArrows(ctx, flowData, width, height) {
  const step = Math.max(24, Math.round(Math.min(width, height) / 18));
  ctx.save();
  ctx.strokeStyle = "rgba(56, 189, 248, 0.9)";
  ctx.fillStyle = "rgba(56, 189, 248, 0.9)";
  ctx.lineWidth = 1.6;
  for (let y = Math.floor(step / 2); y < height; y += step) {
    for (let x = Math.floor(step / 2); x < width; x += step) {
      const idx = (y * width + x) * 4;
      const mask = flowData[idx + 3] / 255;
      if (mask < 0.08) continue;
      const vx = (flowData[idx] - 128) / 127;
      const vy = (flowData[idx + 1] - 128) / 127;
      const mag = Math.hypot(vx, vy);
      if (mag < 0.06) continue;
      const len = Math.min(step * 0.44, mag * step * 0.48);
      const ex = x + (vx / mag) * len;
      const ey = y + (vy / mag) * len;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(ex, ey);
      ctx.stroke();
      const ang = Math.atan2(ey - y, ex - x);
      const head = 4.5;
      ctx.beginPath();
      ctx.moveTo(ex, ey);
      ctx.lineTo(ex - head * Math.cos(ang - 0.55), ey - head * Math.sin(ang - 0.55));
      ctx.lineTo(ex - head * Math.cos(ang + 0.55), ey - head * Math.sin(ang + 0.55));
      ctx.closePath();
      ctx.fill();
    }
  }
  ctx.restore();
}

export default function FlowBrushEditor({
  open,
  onClose,
  sourceUrl,
  flowMapUrl,
  waterConfig,
  mistConfig,
  onSaveFlowMap,
  onUpdateWater,
  onUpdateMist,
  onExtractAiFlow,
  aiAvailable,
  aiBusy,
}) {
  const canvasRef = useRef(null);
  const srcImgRef = useRef(null);
  const flowBufRef = useRef(null);
  const undoStackRef = useRef([]);
  const lastPtRef = useRef(null);
  const paintingRef = useRef(false);
  const [size, setSize] = useState({ w: 512, h: 384 });
  const [tool, setTool] = useState("flow"); // flow | mask_add | mask_erase | turb
  const [brushSize, setBrushSize] = useState(32);
  const [saving, setSaving] = useState(false);

  const redraw = useCallback(() => {
    const canvas = canvasRef.current;
    const flowBuf = flowBufRef.current;
    if (!canvas || !flowBuf) return;
    const { w, h } = flowBuf;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, w, h);
    if (srcImgRef.current) {
      ctx.drawImage(srcImgRef.current, 0, 0, w, h);
    }
    // Render translucent cyan mask + warm foam overlay
    const overlay = ctx.createImageData(w, h);
    const fd = flowBuf.data;
    const od = overlay.data;
    for (let i = 0; i < fd.length; i += 4) {
      const m = fd[i + 3];
      const turb = fd[i + 2];
      if (m > 10) {
        od[i] = Math.min(255, Math.round(20 + turb * 0.85));
        od[i + 1] = Math.min(255, Math.round(145 + turb * 0.35));
        od[i + 2] = 225;
        od[i + 3] = Math.round(m * 0.32);
      }
    }
    const off = document.createElement("canvas");
    off.width = w;
    off.height = h;
    off.getContext("2d").putImageData(overlay, 0, 0);
    ctx.drawImage(off, 0, 0);
    drawArrows(ctx, fd, w, h);
  }, []);

  const loadInitialBuffers = useCallback(async () => {
    if (!open) return;
    let w = 512;
    let h = 384;
    if (sourceUrl) {
      const img = new window.Image();
      img.crossOrigin = "anonymous";
      await new Promise((res) => {
        img.onload = res;
        img.onerror = res;
        img.src = sourceUrl;
      });
      if (img.naturalWidth > 0) {
        srcImgRef.current = img;
        const scale = Math.min(1, MAX_EDIT_EDGE / Math.max(img.naturalWidth, img.naturalHeight));
        w = Math.max(64, Math.round(img.naturalWidth * scale));
        h = Math.max(64, Math.round(img.naturalHeight * scale));
      }
    }
    const off = document.createElement("canvas");
    off.width = w;
    off.height = h;
    const octx = off.getContext("2d");
    if (flowMapUrl) {
      const fimg = new window.Image();
      fimg.crossOrigin = "anonymous";
      await new Promise((res) => {
        fimg.onload = res;
        fimg.onerror = res;
        fimg.src = `${flowMapUrl}?t=${Date.now()}`;
      });
      if (fimg.naturalWidth > 0) {
        octx.drawImage(fimg, 0, 0, w, h);
      }
    } else {
      octx.fillStyle = "rgba(128,128,0,0)";
      octx.fillRect(0, 0, w, h);
    }
    const imgData = octx.getImageData(0, 0, w, h);
    flowBufRef.current = { w, h, data: new Uint8ClampedArray(imgData.data) };
    undoStackRef.current = [];
    setSize({ w, h });
    requestAnimationFrame(redraw);
  }, [open, sourceUrl, flowMapUrl, redraw]);

  useEffect(() => {
    if (open) void loadInitialBuffers();
  }, [open, loadInitialBuffers]);

  if (!open) return null;

  const getPt = (evt) => {
    const rect = canvasRef.current.getBoundingClientRect();
    const { w, h } = flowBufRef.current || size;
    return {
      x: ((evt.clientX - rect.left) / Math.max(1, rect.width)) * w,
      y: ((evt.clientY - rect.top) / Math.max(1, rect.height)) * h,
    };
  };

  const applyBrush = (pt, prev) => {
    const buf = flowBufRef.current;
    if (!buf) return;
    const { w, h, data } = buf;
    const r = Math.max(4, brushSize);
    const r2 = r * r;
    const dx = prev ? pt.x - prev.x : 0;
    const dy = prev ? pt.y - prev.y : 0;
    const dLen = Math.hypot(dx, dy);
    const nvx = dLen > 0.5 ? dx / dLen : 0;
    const nvy = dLen > 0.5 ? dy / dLen : 0;
    const x0 = Math.max(0, Math.floor(pt.x - r));
    const x1 = Math.min(w - 1, Math.ceil(pt.x + r));
    const y0 = Math.max(0, Math.floor(pt.y - r));
    const y1 = Math.min(h - 1, Math.ceil(pt.y + r));

    for (let y = y0; y <= y1; y += 1) {
      for (let x = x0; x <= x1; x += 1) {
        const dist2 = (x - pt.x) ** 2 + (y - pt.y) ** 2;
        if (dist2 > r2) continue;
        const falloff = 1 - Math.sqrt(dist2) / r;
        const i = (y * w + x) * 4;
        if (tool === "mask_add") {
          data[i + 3] = Math.min(255, Math.round(data[i + 3] + falloff * 180));
        } else if (tool === "mask_erase") {
          data[i + 3] = Math.max(0, Math.round(data[i + 3] - falloff * 220));
          if (data[i + 3] < 4) {
            data[i] = 128;
            data[i + 1] = 128;
            data[i + 2] = 0;
          }
        } else if (tool === "turb") {
          data[i + 2] = Math.min(255, Math.round(data[i + 2] + falloff * 110));
          if (data[i + 3] < 10) data[i + 3] = Math.round(falloff * 200);
        } else if (tool === "flow" && dLen > 0.5) {
          const curX = (data[i] - 128) / 127;
          const curY = (data[i + 1] - 128) / 127;
          const mix = 0.45 * falloff;
          const nx = curX * (1 - mix) + nvx * mix;
          const ny = curY * (1 - mix) + nvy * mix;
          data[i] = Math.max(0, Math.min(255, Math.round(128 + nx * 127)));
          data[i + 1] = Math.max(0, Math.min(255, Math.round(128 + ny * 127)));
          if (data[i + 3] < 10) data[i + 3] = Math.round(falloff * 180);
        }
      }
    }
    redraw();
  };

  const handlePointerDown = (evt) => {
    if (!flowBufRef.current) return;
    undoStackRef.current.push(new Uint8ClampedArray(flowBufRef.current.data));
    if (undoStackRef.current.length > 10) undoStackRef.current.shift();
    paintingRef.current = true;
    const pt = getPt(evt);
    lastPtRef.current = pt;
    applyBrush(pt, null);
  };

  const handlePointerMove = (evt) => {
    if (!paintingRef.current) return;
    const pt = getPt(evt);
    applyBrush(pt, lastPtRef.current);
    lastPtRef.current = pt;
  };

  const handlePointerUp = () => {
    paintingRef.current = false;
    lastPtRef.current = null;
  };

  const handleUndo = () => {
    const prev = undoStackRef.current.pop();
    if (!prev || !flowBufRef.current) return;
    flowBufRef.current.data.set(prev);
    redraw();
  };

  const handleSave = async () => {
    if (!flowBufRef.current) return;
    setSaving(true);
    try {
      const { w, h, data } = flowBufRef.current;
      const off = document.createElement("canvas");
      off.width = w;
      off.height = h;
      off.getContext("2d").putImageData(new ImageData(data, w, h), 0, 0);
      const blob = await new Promise((res) => off.toBlob(res, "image/png"));
      if (blob) await onSaveFlowMap(blob);
      onClose();
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
      <div className="flex max-h-[92vh] w-full max-w-5xl flex-col overflow-hidden rounded-xl border border-[var(--studio-border-strong)] bg-[var(--studio-surface)] shadow-2xl">
        <div className="flex items-center justify-between border-b border-[var(--studio-border)] px-4 py-2.5">
          <div>
            <h2 className="text-[13px] font-semibold text-[var(--studio-text)]">
              Water Flow Brush &amp; Mask Editor
            </h2>
            <p className="text-[11px] text-[var(--studio-muted)]">
              Paint water mask, drag flow arrows, or boost foam/turbulence for real-time GPU animation.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="inline-flex size-7 items-center justify-center rounded-md text-[var(--studio-muted)] hover:bg-[var(--studio-elevated)] hover:text-[var(--studio-text)]"
          >
            <X className="size-4" />
          </button>
        </div>

        <div className="flex min-h-0 flex-1 gap-3 p-3">
          <div className="flex min-w-0 flex-1 items-center justify-center overflow-hidden rounded-lg border border-[var(--studio-border)] bg-black/50">
            <canvas
              ref={canvasRef}
              width={size.w}
              height={size.h}
              onPointerDown={handlePointerDown}
              onPointerMove={handlePointerMove}
              onPointerUp={handlePointerUp}
              onPointerLeave={handlePointerUp}
              className="max-h-[70vh] max-w-full cursor-crosshair touch-none object-contain"
            />
          </div>

          <div className="flex w-60 shrink-0 flex-col gap-3 overflow-y-auto pr-1 text-[11.5px]">
            <div className="grid grid-cols-2 gap-1.5">
              {[
                { id: "flow", label: "Flow Dir", icon: Navigation },
                { id: "mask_add", label: "Add Mask", icon: Brush },
                { id: "mask_erase", label: "Erase Mask", icon: Eraser },
                { id: "turb", label: "Foam", icon: Sparkles },
              ].map((t) => {
                const Icon = t.icon;
                return (
                  <button
                    key={t.id}
                    type="button"
                    data-active={tool === t.id}
                    onClick={() => setTool(t.id)}
                    className="seg-btn flex h-8 items-center justify-center gap-1 border border-[var(--studio-border)] bg-[var(--studio-elevated)] text-[11px]"
                  >
                    <Icon className="size-3" />
                    {t.label}
                  </button>
                );
              })}
            </div>

            <div className="flex flex-col gap-1">
              <div className="flex justify-between text-[11px]">
                <span className="text-[var(--studio-muted)]">Brush size</span>
                <span className="font-mono-num">{brushSize}px</span>
              </div>
              <Slider
                min={6}
                max={96}
                step={2}
                value={[brushSize]}
                onValueChange={([v]) => setBrushSize(v)}
              />
            </div>

            <div className="flex flex-col gap-1.5 border-t border-[var(--studio-border)] pt-2">
              <span className="text-[10.5px] font-medium uppercase tracking-wide text-[var(--studio-muted)]">
                Water Preset
              </span>
              <div className="flex flex-col gap-1">
                {[
                  { id: "calm_lake", label: "Calm Lake (mirror)" },
                  { id: "rippling_river", label: "Rippling River" },
                  { id: "waterfall_cascade", label: "Waterfall Cascade" },
                ].map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    data-active={waterConfig?.preset === p.id}
                    onClick={() => onUpdateWater?.({ preset: p.id, enabled: true })}
                    className="seg-btn h-7 w-full border border-[var(--studio-border)] bg-[var(--studio-elevated)] px-2 text-left text-[11px]"
                  >
                    {p.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="flex flex-col gap-2 border-t border-[var(--studio-border)] pt-2">
              <label className="flex flex-col gap-1">
                <span className="flex justify-between text-[11px]">
                  <span className="text-[var(--studio-muted)]">Speed</span>
                  <span className="font-mono-num">{Number(waterConfig?.speed ?? 1).toFixed(1)}×</span>
                </span>
                <Slider
                  min={1}
                  max={4}
                  step={1}
                  value={[Math.round(Number(waterConfig?.speed ?? 1))]}
                  onValueChange={([v]) => onUpdateWater?.({ speed: v })}
                />
              </label>
              <label className="flex flex-col gap-1">
                <span className="flex justify-between text-[11px]">
                  <span className="text-[var(--studio-muted)]">Amplitude</span>
                  <span className="font-mono-num">{Number(waterConfig?.amplitude ?? 0.5).toFixed(2)}</span>
                </span>
                <Slider
                  min={0}
                  max={100}
                  step={5}
                  value={[Math.round(Number(waterConfig?.amplitude ?? 0.5) * 100)]}
                  onValueChange={([v]) => onUpdateWater?.({ amplitude: v / 100 })}
                />
              </label>
              <label className="flex flex-col gap-1">
                <span className="flex justify-between text-[11px]">
                  <span className="text-[var(--studio-muted)]">Mist Density</span>
                  <span className="font-mono-num">{Number(mistConfig?.density ?? 0.35).toFixed(2)}</span>
                </span>
                <Slider
                  min={0}
                  max={100}
                  step={5}
                  value={[Math.round(Number(mistConfig?.density ?? 0.35) * 100)]}
                  onValueChange={([v]) => onUpdateMist?.({ density: v / 100, enabled: v > 0 })}
                />
              </label>
            </div>

            {onExtractAiFlow && (
              <button
                type="button"
                disabled={!aiAvailable || aiBusy}
                onClick={async () => {
                  await onExtractAiFlow();
                  await loadInitialBuffers();
                }}
                className="h-8 w-full rounded-md border border-[var(--accent-border)] bg-[var(--accent-soft)] text-[11px] font-medium text-[var(--accent)] disabled:opacity-45"
              >
                {aiBusy ? "Running LTX-Video + RAFT…" : "AI Flow (LTX-Video + RAFT)"}
              </button>
            )}

            <div className="mt-auto flex flex-col gap-1.5 pt-2">
              <div className="flex gap-1.5">
                <button
                  type="button"
                  onClick={handleUndo}
                  className="flex h-7 flex-1 items-center justify-center gap-1 rounded border border-[var(--studio-border)] bg-[var(--studio-elevated)] text-[11px]"
                >
                  <Undo2 className="size-3" />
                  Undo
                </button>
                <button
                  type="button"
                  onClick={() => void loadInitialBuffers()}
                  className="flex h-7 flex-1 items-center justify-center gap-1 rounded border border-[var(--studio-border)] bg-[var(--studio-elevated)] text-[11px]"
                >
                  <RotateCcw className="size-3" />
                  Reset
                </button>
              </div>
              <button
                type="button"
                disabled={saving}
                onClick={() => void handleSave()}
                className="h-8 w-full rounded-md bg-[var(--accent)] text-[11.5px] font-semibold text-black disabled:opacity-50"
              >
                {saving ? "Saving…" : "Apply & Save Flow Map"}
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
