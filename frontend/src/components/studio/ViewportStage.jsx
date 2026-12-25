import { useEffect, useRef, useState } from "react";
import {
  Check,
  Crosshair,
  Grid3x3,
  ImageDown,
  Maximize2,
  RotateCcw,
  Smartphone,
  Undo2,
  Upload,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { Slider } from "@/components/ui/slider";
import { HybridEngine } from "@/engines/hybridEngine";
import { getAccentThreeHex } from "@/engines/hybridHelpers";
import { AxisGizmo } from "./AxisGizmo";
import FlowBrushEditor from "./FlowBrushEditor";

export function ViewportStage({ studio }) {
  const {
    dark,
    accent,
    zenMode,
    currentSource,
    viewTab,
    cameraMode,
    setCameraMode,
    zoomState,
    zoomIn,
    zoomOut,
    zoomReset,
    motionAvailable,
    motionActive,
    toggleMotion,
    resetView,
    compareOpacity,
    setCompareOpacity,
    photoAspect,
    setPhotoAspect,
    splatCanvasRef,
    maskCanvasRef,
    hybridEngineRef,
    hybridState,
    setHybridState,
    hybridActions,
    videoExport,
    setVideoExport,
    maskUi,
    maskAction,
    samBusy,
    chooseFiles,
  } = studio;

  const viewportRef = useRef(null);
  const hybridHostRef = useRef(null);
  const loadedHybridUrlRef = useRef(null);
  const previewOverlayImgRef = useRef(null);
  const compareOpacityRef = useRef(compareOpacity);
  compareOpacityRef.current = compareOpacity;
  const [draggingFiles, setDraggingFiles] = useState(false);
  const dragDepthRef = useRef(0);

  const hybridSceneUrl = currentSource?.hybridSceneUrl ?? null;
  const hasPhoto = Boolean(currentSource?.url && currentSource?.kind !== "splat");
  const isFreeSplat = viewTab === "scene" && cameraMode === "free";

  // Mount HybridEngine lazily when a scene with a hybrid bundle is active,
  // keep it mounted and paused across tab switches (zero WebGL churn).
  useEffect(() => {
    const host = hybridHostRef.current;
    if (!host || !hybridSceneUrl) {
      if (hybridEngineRef.current) {
        hybridEngineRef.current.dispose();
        hybridEngineRef.current = null;
        loadedHybridUrlRef.current = null;
      }
      return;
    }

    if (!hybridEngineRef.current) {
      hybridEngineRef.current = new HybridEngine(host, {
        accentHex: getAccentThreeHex(accent),
        bgHex: dark ? 0x0b0c0f : 0xe7e9ed,
        onObjectsChange: (objects) =>
          setHybridState((prev) => ({ ...prev, objects })),
        onSelect: (selectedObjectId) =>
          setHybridState((prev) => ({ ...prev, selectedObjectId })),
        onHover: (hoveredObjectId) =>
          setHybridState((prev) => ({ ...prev, hoveredObjectId })),
        onProjectedTag: (projectedTag) =>
          setHybridState((prev) => ({ ...prev, projectedTag })),
        onOrientation: (orientation) =>
          setHybridState((prev) => ({ ...prev, orientation })),
        onCameraMeta: (cameraMeta) =>
          setHybridState((prev) => ({ ...prev, cameraMeta })),
        onFps: (fps) => setHybridState((prev) => ({ ...prev, fps })),
        onLoading: (loading) =>
          setHybridState((prev) => ({ ...prev, loading })),
        onStatus: (status, statusError) =>
          setHybridState((prev) => ({ ...prev, status, statusError })),
        onEffectsLoaded: (effects) => {
          setHybridState((prev) => ({ ...prev, effects }));
          void hybridActions.loadSceneEffects();
        },
        onInstancesChange: (instanceCount) =>
          setHybridState((prev) => ({ ...prev, instanceCount })),
        onPlaceLight: (posCv) => hybridActions.placeLightAtCv(posCv),
        onCameraPreviewChange: (previewingCamera) =>
          setVideoExport((prev) => ({ ...prev, previewingCamera })),
        onPreviewOverlayOpacity: (alpha) => {
          const img = previewOverlayImgRef.current;
          if (!img) return;
          img.style.opacity =
            alpha === null ? String(compareOpacityRef.current) : String(alpha);
        },
      });
    }

    if (loadedHybridUrlRef.current !== hybridSceneUrl) {
      loadedHybridUrlRef.current = hybridSceneUrl;
      setHybridState((prev) => ({
        ...prev,
        viewMode: "hybrid",
        selectedObjectId: null,
        hoveredObjectId: null,
        projectedTag: null,
        objects: [],
        instanceCount: 0,
        status: "Loading hybrid scene…",
        statusError: false,
      }));
      void hybridEngineRef.current
        .loadScene(hybridSceneUrl)
        .then(() => hybridActions.loadSceneEffects());
    }
  }, [
    accent,
    dark,
    hybridActions,
    hybridEngineRef,
    hybridSceneUrl,
    setHybridState,
    setVideoExport,
  ]);

  // Pause HybridEngine rAF when another tab is active.
  useEffect(() => {
    hybridEngineRef.current?.setPaused(viewTab !== "hybrid");
  }, [hybridEngineRef, viewTab]);

  // Sync live accent & dark/light background color into Three.js helpers.
  useEffect(() => {
    hybridEngineRef.current?.setAccentHex(getAccentThreeHex(accent));
  }, [accent, hybridEngineRef]);

  useEffect(() => {
    hybridEngineRef.current?.setBackgroundHex(dark ? 0x0b0c0f : 0xe7e9ed);
  }, [dark, hybridEngineRef]);

  useEffect(() => {
    const img = previewOverlayImgRef.current;
    if (img && !videoExport?.previewingCamera) {
      img.style.opacity = String(compareOpacity);
    }
  }, [compareOpacity, videoExport?.previewingCamera]);

  // Dispose HybridEngine on full unmount.
  useEffect(() => {
    return () => {
      hybridEngineRef.current?.dispose();
      hybridEngineRef.current = null;
      loadedHybridUrlRef.current = null;
    };
  }, [hybridEngineRef]);

  const toggleFullscreen = async () => {
    const el = viewportRef.current;
    if (!el || !document.fullscreenEnabled) return;
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await el.requestFullscreen();
    } catch {
      // Ignore fullscreen denial.
    }
  };

  // Build top-left optical telemetry string
  const telemetryParts = [];
  if (viewTab === "hybrid") {
    const meta = hybridState.cameraMeta;
    if (meta?.focal_px && meta?.image_hw?.[1]) {
      const approxMm = Math.round((meta.focal_px / meta.image_hw[1]) * 36);
      telemetryParts.push(`f≈${approxMm}mm`);
    }
    if (meta?.streetSplats) {
      telemetryParts.push(
        meta.streetSplats >= 1_000_000
          ? `${(meta.streetSplats / 1_000_000).toFixed(2)}M SPLATS`
          : `${meta.streetSplats.toLocaleString()} SPLATS`,
      );
    }
    if (hybridState.objects.length) {
      telemetryParts.push(`${hybridState.objects.length} OBJ`);
    }
    if (Number.isFinite(hybridState.fps)) {
      telemetryParts.push(`${hybridState.fps} FPS`);
    }
  } else if (viewTab === "scene" && currentSource?.scene) {
    const s = currentSource.scene;
    if (Number.isFinite(s.splats)) {
      telemetryParts.push(
        s.splats >= 1_000_000
          ? `${(s.splats / 1_000_000).toFixed(2)}M SPLATS`
          : `${s.splats.toLocaleString()} SPLATS`,
      );
    }
    if (Number.isFinite(s.sh_degree) && s.sh_degree > 0) {
      telemetryParts.push(`SH-${s.sh_degree}`);
    }
    if (s.antialiased) telemetryParts.push("MIP-AA");
  } else if (viewTab === "mask") {
    telemetryParts.push("MASK EDITOR");
    if (maskUi.view === "defocus") {
      telemetryParts.push(
        `DEFOCUS ${Math.round((currentSource?.defocusStrength ?? 0.5) * 100)}%`,
      );
    }
    if (maskUi.interactionMode === "sam") {
      const samStatus = samBusy
        ? "RUNNING…"
        : maskUi.samPointCount > 0
          ? `${maskUi.samPointCount} PTS`
          : maskUi.hasSamPreview
            ? "SELECTED"
            : "CLICK TO SELECT";
      telemetryParts.push(`SAM 3 · ${samStatus}`);
    } else {
      telemetryParts.push(`${maskUi.tool.toUpperCase()} · ${maskUi.brushSize}px`);
    }
  } else if (currentSource) {
    telemetryParts.push(currentSource.isExample ? "EXAMPLE PHOTO" : "SOURCE PHOTO");
  }

  const selectedHybridObj = hybridState.objects.find(
    (o) => o.id === hybridState.selectedObjectId,
  );

  // Global drag-and-drop on viewport
  const onDragEnter = (e) => {
    e.preventDefault();
    dragDepthRef.current += 1;
    setDraggingFiles(true);
  };
  const onDragOver = (e) => {
    e.preventDefault();
  };
  const onDragLeave = (e) => {
    e.preventDefault();
    dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
    if (dragDepthRef.current === 0) setDraggingFiles(false);
  };
  const onDrop = (e) => {
    e.preventDefault();
    dragDepthRef.current = 0;
    setDraggingFiles(false);
    if (e.dataTransfer?.files?.length) chooseFiles(e.dataTransfer.files);
  };

  return (
    <section
      ref={viewportRef}
      id="stage"
      aria-label="Spatial viewport"
      className="studio-viewport"
      style={{ "--photo-aspect": String(photoAspect || 1) }}
      onDragEnter={onDragEnter}
      onDragOver={onDragOver}
      onDragLeave={onDragLeave}
      onDrop={onDrop}
    >
      {/* Subtle Optical Darkroom corner viewfinder ticks */}
      {!zenMode && (
        <div className="viewfinder-ticks" aria-hidden="true">
          <span className="tick-tl" />
          <span className="tick-tr" />
          <span className="tick-bl" />
          <span className="tick-br" />
        </div>
      )}

      {/* Photo View Layer */}
      {viewTab === "photo" && hasPhoto && (
        <div className="absolute inset-0 flex items-center justify-center overflow-hidden p-4">
          <img
            id="photo"
            src={currentSource.url}
            alt={
              currentSource.isExample
                ? "NASA astronaut Eileen Collins"
                : `Source photo ${currentSource.name}`
            }
            className="h-full w-full min-h-0 min-w-0 rounded object-contain"
            onLoad={(e) => {
              const img = e.currentTarget;
              if (img.naturalWidth && img.naturalHeight) {
                setPhotoAspect(img.naturalWidth / img.naturalHeight);
              }
            }}
          />
        </div>
      )}

      {/* Empty placeholder when photo view has no photo */}
      {viewTab === "photo" && !hasPhoto && (
        <div className="absolute inset-0 grid place-items-center p-6 text-center">
          <div className="max-w-xs space-y-2">
            <p className="text-sm font-medium text-[var(--studio-text)]">
              No source photo attached
            </p>
            <p className="text-xs text-[var(--studio-muted)]">
              Switch to 3D Splat or Hybrid 3D to inspect this scene.
            </p>
          </div>
        </div>
      )}

      {/* Mask Editor Layer */}
      <div
        className="absolute inset-0 flex items-center justify-center overflow-hidden p-4"
        hidden={viewTab !== "mask"}
      >
        <canvas
          id="mask-canvas"
          ref={maskCanvasRef}
          aria-label="Subject mask editor. Paint to add or erase the foreground subject."
          className="h-full w-full min-h-0 min-w-0 rounded object-contain"
        />
      </div>

      {/* 3D Splat WebGL2 Layer (kept mounted for zero context churn) */}
      <div
        className="splat-stage-wrap"
        data-framed={!isFreeSplat}
        hidden={viewTab !== "scene"}
      >
        <div className="scene-frame">
          <canvas
            id="canvas"
            ref={splatCanvasRef}
            tabIndex={0}
            aria-label="Interactive 3D scene. Drag to explore, scroll to zoom, Shift plus drag to pan."
          />
          {viewTab === "scene" && compareOpacity > 0 && hasPhoto && (
            <img
              src={currentSource.url}
              alt=""
              aria-hidden="true"
              className="pointer-events-none absolute inset-0 h-full w-full object-contain"
              style={{ opacity: compareOpacity }}
            />
          )}
        </div>
      </div>

      {/* Native Hybrid 3D Three.js + Spark Layer (zero iframe!) */}
      <div
        ref={hybridHostRef}
        id="hybrid-viewport"
        className="absolute inset-0 overflow-hidden"
        hidden={viewTab !== "hybrid"}
      />

      {/* Hybrid Original Photo Compare Overlay (vertical FOV aligned) */}
      {viewTab === "hybrid" &&
        hasPhoto &&
        (compareOpacity > 0 ||
          (videoExport?.previewingCamera &&
            hybridState.effects?.camera_motion?.overlay_transition?.enabled)) && (
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center overflow-hidden">
            <img
              ref={previewOverlayImgRef}
              src={currentSource.url}
              alt=""
              aria-hidden="true"
              className="h-full w-auto max-w-none select-none"
              style={{ opacity: compareOpacity }}
            />
          </div>
        )}

      {/* Floating 3D projected object tag in Hybrid mode */}
      {viewTab === "hybrid" && hybridState.projectedTag && (
        <div
          className="pointer-events-none absolute z-10 -translate-x-1/2 -translate-y-[calc(100%+8px)] rounded border px-1.5 py-0.5 text-[10.5px] font-medium shadow-md backdrop-blur-md"
          style={{
            left: `${hybridState.projectedTag.x}px`,
            top: `${hybridState.projectedTag.y}px`,
            background: "var(--studio-glass)",
            borderColor: hybridState.projectedTag.selected
              ? "var(--accent-border)"
              : "var(--studio-border-strong)",
            color: hybridState.projectedTag.selected
              ? "var(--accent)"
              : "var(--studio-text)",
          }}
        >
          <span className="font-mono-num">
            {hybridState.projectedTag.id} · {hybridState.projectedTag.depth_m.toFixed(1)}m
          </span>
        </div>
      )}

      {/* Top-Left Optical Telemetry Readout */}
      {!zenMode && telemetryParts.length > 0 && (
        <div className="studio-glass-pill pointer-events-none absolute top-4 left-4 z-10 flex items-center gap-2 rounded-md px-2.5 py-1 text-[10.5px] font-medium tracking-wide text-[var(--studio-muted)]">
          <span
            className="size-1.5 rounded-full"
            style={{
              background:
                viewTab === "hybrid" && hybridState.statusError
                  ? "var(--signal-err)"
                  : "var(--accent)",
            }}
          />
          <span className="font-mono-num text-[var(--studio-text)]" id="view-tag">
            {telemetryParts.join("  ·  ")}
          </span>
        </div>
      )}

      {/* Top-Right Interactive Axis Gizmo (Hybrid 3D) */}
      {!zenMode && viewTab === "hybrid" && (
        <div className="absolute top-4 right-4 z-10">
          <AxisGizmo
            orientation={hybridState.orientation}
            onPreset={(preset) => hybridActions.setCameraPreset(preset)}
          />
        </div>
      )}

      {/* Hybrid status banner while loading or on error */}
      {viewTab === "hybrid" && (hybridState.loading || hybridState.statusError) && (
        <div
          className="studio-glass-pill absolute top-14 left-4 z-10 max-w-md rounded-md px-3 py-1.5 text-[11px]"
          style={{
            color: hybridState.statusError ? "var(--signal-err)" : "var(--studio-text)",
          }}
        >
          {hybridState.status}
        </div>
      )}

      {/* Floating Bottom Glass HUD Pill */}
      {!zenMode && (viewTab === "hybrid" || viewTab === "scene" || viewTab === "mask") && (
        <div className="studio-glass-pill absolute bottom-4 left-1/2 z-10 flex max-w-[calc(100%-2rem)] -translate-x-1/2 items-center gap-2 rounded-full px-3 py-1.5">
          {viewTab === "hybrid" && (
            <>
              <div
                className="flex items-center gap-2 pr-1"
                title={
                  hasPhoto
                    ? "Original Photo Compare Overlay (C toggles 50%)"
                    : "No source photo available for overlay"
                }
              >
                <button
                  type="button"
                  disabled={!hasPhoto}
                  onClick={() =>
                    setCompareOpacity((v) => (v > 0 ? 0 : 0.5))
                  }
                  className="text-[10.5px] font-medium whitespace-nowrap text-[var(--studio-muted)] hover:text-[var(--studio-text)] disabled:opacity-40"
                >
                  Overlay{" "}
                  <span className="font-mono-num text-[var(--studio-text)]">
                    {Math.round(compareOpacity * 100)}%
                  </span>
                </button>
                <div className="w-20">
                  <Slider
                    min={0}
                    max={100}
                    step={1}
                    value={[Math.round(compareOpacity * 100)]}
                    disabled={!hasPhoto}
                    onValueChange={([val]) => setCompareOpacity(val / 100)}
                    aria-label="Original photo overlay opacity"
                  />
                </div>
              </div>

              <span className="h-4 w-px bg-[var(--studio-border-strong)]" />

              <button
                type="button"
                onClick={() => hybridActions.setWireframe(!hybridState.wireframe)}
                title="Toggle wireframe (W)"
                aria-pressed={hybridState.wireframe}
                className="inline-flex h-6 items-center gap-1 rounded-full px-2 text-[11px] font-medium text-[var(--studio-muted)] hover:bg-[var(--studio-elevated)] hover:text-[var(--studio-text)] aria-pressed:bg-[var(--accent-soft)] aria-pressed:text-[var(--accent)]"
              >
                <Grid3x3 className="size-3" />
                <span className="hidden sm:inline">Wire</span>
              </button>

              <button
                type="button"
                disabled={!selectedHybridObj}
                onClick={() =>
                  selectedHybridObj &&
                  hybridActions.focusObject(selectedHybridObj.id)
                }
                title="Fly to selected object (F)"
                className="inline-flex h-6 items-center gap-1 rounded-full px-2 text-[11px] font-medium text-[var(--studio-muted)] hover:bg-[var(--studio-elevated)] hover:text-[var(--studio-text)] disabled:opacity-35"
              >
                <Crosshair className="size-3" />
                <span className="hidden sm:inline">Focus</span>
              </button>

              <button
                type="button"
                onClick={resetView}
                title="Reset camera (R)"
                className="inline-flex h-6 items-center gap-1 rounded-full px-2 text-[11px] font-medium text-[var(--studio-muted)] hover:bg-[var(--studio-elevated)] hover:text-[var(--studio-text)]"
              >
                <RotateCcw className="size-3" />
                <span className="hidden sm:inline">Reset</span>
              </button>

              {selectedHybridObj && (
                <>
                  <span className="hidden h-4 w-px bg-[var(--studio-border-strong)] md:block" />
                  <span className="font-mono-num hidden text-[10.5px] text-[var(--accent)] md:inline">
                    {selectedHybridObj.id} · {selectedHybridObj.depth_m.toFixed(1)}m
                  </span>
                </>
              )}

              <button
                type="button"
                onClick={() => void toggleFullscreen()}
                title="Fullscreen viewport"
                className="inline-flex size-6 items-center justify-center rounded-full text-[var(--studio-muted)] hover:bg-[var(--studio-elevated)] hover:text-[var(--studio-text)]"
              >
                <Maximize2 className="size-3" />
              </button>
            </>
          )}

          {viewTab === "scene" && (
            <>
              <div className="seg-track" id="camera-mode-toggle">
                <button
                  id="camera-mode-framed"
                  type="button"
                  className="seg-btn h-6 px-2 text-[10.5px]"
                  data-active={cameraMode === "framed"}
                  onClick={() => setCameraMode("framed")}
                >
                  Framed
                </button>
                <button
                  id="camera-mode-free"
                  type="button"
                  className="seg-btn h-6 px-2 text-[10.5px]"
                  data-active={cameraMode === "free"}
                  onClick={() => setCameraMode("free")}
                >
                  Free 3D
                </button>
              </div>

              <span className="h-4 w-px bg-[var(--studio-border-strong)]" />

              <div className="flex items-center gap-0.5" id="zoom-controls">
                <button
                  id="zoom-out"
                  type="button"
                  aria-label="Zoom out"
                  disabled={zoomState.zoom <= zoomState.minZoom + 0.001}
                  onClick={zoomOut}
                  className="inline-flex size-6 items-center justify-center rounded-full text-[var(--studio-muted)] hover:bg-[var(--studio-elevated)] hover:text-[var(--studio-text)] disabled:opacity-35"
                >
                  <ZoomOut className="size-3" />
                </button>
                <button
                  id="zoom-reset"
                  type="button"
                  onClick={zoomReset}
                  className="font-mono-num min-w-[42px] rounded-full px-1 py-0.5 text-[10.5px] text-[var(--studio-text)] hover:bg-[var(--studio-elevated)]"
                >
                  {Math.round(zoomState.zoom * 100)}%
                </button>
                <button
                  id="zoom-in"
                  type="button"
                  aria-label="Zoom in"
                  disabled={zoomState.zoom >= zoomState.maxZoom - 0.001}
                  onClick={zoomIn}
                  className="inline-flex size-6 items-center justify-center rounded-full text-[var(--studio-muted)] hover:bg-[var(--studio-elevated)] hover:text-[var(--studio-text)] disabled:opacity-35"
                >
                  <ZoomIn className="size-3" />
                </button>
              </div>

              {hasPhoto && (
                <>
                  <span className="h-4 w-px bg-[var(--studio-border-strong)]" />
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() =>
                        setCompareOpacity((v) => (v > 0 ? 0 : 0.5))
                      }
                      className="text-[10.5px] font-medium whitespace-nowrap text-[var(--studio-muted)] hover:text-[var(--studio-text)]"
                    >
                      Overlay{" "}
                      <span className="font-mono-num text-[var(--studio-text)]">
                        {Math.round(compareOpacity * 100)}%
                      </span>
                    </button>
                    <div className="w-16">
                      <Slider
                        min={0}
                        max={100}
                        step={1}
                        value={[Math.round(compareOpacity * 100)]}
                        onValueChange={([val]) => setCompareOpacity(val / 100)}
                        aria-label="Original photo overlay opacity"
                      />
                    </div>
                  </div>
                </>
              )}

              {motionAvailable && (
                <button
                  id="phone-motion"
                  type="button"
                  aria-pressed={motionActive}
                  onClick={() => void toggleMotion()}
                  className="inline-flex h-6 items-center gap-1 rounded-full px-2 text-[11px] font-medium text-[var(--studio-muted)] hover:bg-[var(--studio-elevated)] hover:text-[var(--studio-text)] aria-pressed:bg-[var(--accent-soft)] aria-pressed:text-[var(--accent)]"
                >
                  <Smartphone className="size-3" />
                </button>
              )}

              <button
                id="reset"
                type="button"
                onClick={resetView}
                title="Reset view (R)"
                className="inline-flex size-6 items-center justify-center rounded-full text-[var(--studio-muted)] hover:bg-[var(--studio-elevated)] hover:text-[var(--studio-text)]"
              >
                <RotateCcw className="size-3" />
              </button>

              <button
                id="expand"
                type="button"
                onClick={() => void toggleFullscreen()}
                title="Fullscreen viewport"
                className="inline-flex size-6 items-center justify-center rounded-full text-[var(--studio-muted)] hover:bg-[var(--studio-elevated)] hover:text-[var(--studio-text)]"
              >
                <Maximize2 className="size-3" />
              </button>
            </>
          )}

          {viewTab === "mask" && (
            <>
              {maskUi.hasSamPreview && (
                <>
                  <button
                    type="button"
                    onMouseEnter={() => maskAction("samHoverAction", "add")}
                    onMouseLeave={() => maskAction("samHoverAction", null)}
                    onClick={() => maskAction("samApply", "add")}
                    className="inline-flex h-6 items-center gap-1 rounded-full bg-emerald-500/20 px-2.5 text-[11px] font-semibold text-emerald-700 hover:bg-emerald-500/30 dark:text-emerald-300"
                  >
                    <Check className="size-3" /> Add
                  </button>
                  <button
                    type="button"
                    onMouseEnter={() => maskAction("samHoverAction", "remove")}
                    onMouseLeave={() => maskAction("samHoverAction", null)}
                    onClick={() => maskAction("samApply", "remove")}
                    className="inline-flex h-6 items-center gap-1 rounded-full bg-rose-500/20 px-2.5 text-[11px] font-semibold text-rose-700 hover:bg-rose-500/30 dark:text-rose-300"
                  >
                    <X className="size-3" /> Remove
                  </button>
                  <button
                    type="button"
                    onMouseEnter={() => maskAction("samHoverAction", "replace")}
                    onMouseLeave={() => maskAction("samHoverAction", null)}
                    onClick={() => maskAction("samApply", "replace")}
                    className="inline-flex h-6 items-center rounded-full px-2 text-[11px] font-medium text-[var(--studio-text)] hover:bg-[var(--studio-elevated)]"
                  >
                    Replace
                  </button>
                  <button
                    type="button"
                    onClick={() => maskAction("samClear")}
                    className="inline-flex h-6 items-center rounded-full px-2 text-[11px] font-medium text-[var(--studio-muted)] hover:bg-[var(--studio-elevated)] hover:text-[var(--studio-text)]"
                  >
                    Clear
                  </button>
                  <span className="h-4 w-px bg-[var(--studio-border-strong)]" />
                </>
              )}
              <button
                type="button"
                disabled={!maskUi.canUndo}
                onClick={() => maskAction("undo")}
                className="inline-flex h-6 items-center gap-1 rounded-full px-2.5 text-[11px] font-medium text-[var(--studio-text)] hover:bg-[var(--studio-elevated)] disabled:opacity-35"
              >
                <Undo2 className="size-3" /> Undo
              </button>
              <button
                type="button"
                disabled={!maskUi.dirty}
                onClick={() => maskAction("reset")}
                className="inline-flex h-6 items-center gap-1 rounded-full px-2.5 text-[11px] font-medium text-[var(--studio-muted)] hover:bg-[var(--studio-elevated)] hover:text-[var(--studio-text)] disabled:opacity-35"
              >
                <RotateCcw className="size-3" /> Reset
              </button>
              <button
                type="button"
                disabled={currentSource?.exportingFocus || currentSource?.pending}
                onClick={() => maskAction("exportFocus")}
                className="inline-flex h-6 items-center gap-1 rounded-full px-2.5 text-[11px] font-medium text-[var(--studio-text)] hover:bg-[var(--studio-elevated)] disabled:opacity-35"
              >
                <ImageDown className="size-3" />{" "}
                {currentSource?.exportingFocus ? "Exporting…" : "Export PNG"}
              </button>
              <button
                type="button"
                onClick={() => maskAction("reconstruct")}
                className="inline-flex h-6 items-center gap-1 rounded-full bg-[var(--accent)] px-3 text-[11px] font-semibold text-[var(--accent-fg)] hover:opacity-90"
              >
                Reconstruct 3D
              </button>
            </>
          )}
        </div>
      )}

      {/* Flow Brush 2D Editor Modal */}
      <FlowBrushEditor
        open={Boolean(hybridState.flowBrushOpen)}
        onClose={() => hybridActions.setFlowBrushOpen(false)}
        sourceUrl={currentSource?.url || null}
        flowMapUrl={
          hybridSceneUrl && hybridState.effects?.water?.flow_map_file
            ? hybridSceneUrl.slice(0, hybridSceneUrl.lastIndexOf("/") + 1) +
              hybridState.effects.water.flow_map_file
            : null
        }
        waterConfig={hybridState.effects?.water}
        mistConfig={hybridState.effects?.mist}
        onSaveFlowMap={hybridActions.saveFlowMap}
        onUpdateWater={(patch) => {
          const cur = hybridState.effects || {};
          hybridActions.setEffects({
            ...cur,
            water: { ...(cur.water || {}), ...patch },
          });
        }}
        onUpdateMist={(patch) => {
          const cur = hybridState.effects || {};
          hybridActions.setEffects({
            ...cur,
            mist: { ...(cur.mist || {}), ...patch },
          });
        }}
        onExtractAiFlow={hybridActions.runAiWaterFlow}
        aiAvailable={hybridState.aiWaterFlowAvailable}
        aiBusy={hybridState.effectsBusyTask === "ai_flow"}
      />

      {/* Global drag-and-drop overlay */}
      {draggingFiles && (
        <div
          className="pointer-events-none absolute inset-3 z-30 flex flex-col items-center justify-center gap-2 rounded-xl border-2 border-dashed backdrop-blur-sm"
          style={{
            borderColor: "var(--accent)",
            background: "var(--accent-soft)",
          }}
        >
          <Upload className="size-8 text-[var(--accent)]" />
          <p className="text-sm font-semibold text-[var(--studio-text)]">
            Drop images or splats to open
          </p>
          <p className="text-[11px] text-[var(--studio-muted)]">
            JPEG, PNG, WebP · .ply, .splat, .spv1
          </p>
        </div>
      )}
    </section>
  );
}
