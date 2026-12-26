import { useMemo, useState } from "react";
import {
  AlertTriangle,
  Brush,
  Check,
  Cpu,
  Crosshair,
  Eraser,
  ExternalLink,
  ImageDown,
  Layers3,
  Loader2,
  RotateCcw,
  Scissors,
  Search,
  Sparkles,
  Undo2,
  X,
} from "lucide-react";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import {
  filterHybridObjects,
  summarizeObjectClasses,
} from "@/engines/hybridHelpers";
import { predictInferenceSeconds } from "@/state/useStudioStore";
import EffectsPanel from "./EffectsPanel";

function HybridInspector({ studio }) {
  const {
    hybridState,
    hybridActions,
    videoExport,
    setVideoExportOption,
    cancelVideoExport,
    currentSource,
    server,
  } = studio;
  const [subTab, setSubTab] = useState("effects");
  const [query, setQuery] = useState("");
  const [classFilter, setClassFilter] = useState("all");

  const classes = useMemo(
    () => summarizeObjectClasses(hybridState.objects),
    [hybridState.objects],
  );
  const filteredObjects = useMemo(
    () => filterHybridObjects(hybridState.objects, { query, classFilter }),
    [hybridState.objects, query, classFilter],
  );

  const hasFused = Boolean(hybridState.cameraMeta?.hasFused);
  const streetHasBackup = Boolean(hybridState.cameraMeta?.streetHasBackup);
  const hasPromptItems = hybridState.objects.some(
    (o) => o.source === "prompt" || o.isInstance,
  );
  const effectsBusy = Boolean(hybridState.effectsBusyTask);
  const blenderAvailable = Boolean(server?.blender_available);
  const blenderStandalone = Boolean(server?.standalone);
  const blenderBusy = hybridState.effectsBusyTask === "blender";

  return (
    <div className="flex flex-1 flex-col gap-2 overflow-hidden">
      <div className="px-3 pt-3">
        <div className="seg-track grid w-full grid-cols-2">
          <button
            type="button"
            className="seg-btn w-full text-[11px]"
            data-active={subTab === "objects"}
            onClick={() => setSubTab("objects")}
          >
            Objects ({hybridState.objects.length})
          </button>
          <button
            type="button"
            className="seg-btn w-full text-[11px]"
            data-active={subTab === "effects"}
            onClick={() => setSubTab("effects")}
          >
            Effects &amp; FX
          </button>
        </div>
      </div>

      {subTab === "effects" ? (
        <EffectsPanel
          effects={
            hybridState.effects || {
              schema_version: 1,
              loop_duration_s: 4.0,
              wind_sway: 1.0,
              wind_object_types: null,
              light_boost: 1.0,
              ray_speed: 1.0,
              lights: [],
              water: {},
              mist: {},
            }
          }
          playing={hybridState.effectsPlaying}
          placingLight={hybridState.placingLight}
          placeLightKind={hybridState.placeLightKind}
          busyTask={hybridState.effectsBusyTask}
          aiAvailable={hybridState.aiWaterFlowAvailable}
          selectedLightId={hybridState.selectedLightId}
          instanceCount={hybridState.instanceCount}
          onTogglePlay={hybridActions.togglePlay}
          onTogglePlaceLight={hybridActions.togglePlaceLight}
          onChangePlaceLightKind={hybridActions.setPlaceLightKind}
          onSelectLight={hybridActions.selectLight}
          onChangeEffects={hybridActions.setEffects}
          onSaveEffects={hybridActions.saveEffects}
          onAutoLights={hybridActions.runAutoLights}
          onExtractProps={hybridActions.runExtractProps}
          onAutoWater={hybridActions.runAutoWater}
          onAiWaterFlow={hybridActions.runAiWaterFlow}
          onOpenFlowBrush={() => hybridActions.setFlowBrushOpen(true)}
          onExportLoopMp4={hybridActions.exportHybridLoopMp4}
          videoExport={videoExport}
          hasHybrid={Boolean(currentSource?.hasHybrid)}
          hasScene={Boolean(currentSource?.hasScene)}
          hasPhoto={Boolean(currentSource?.url && currentSource?.kind !== "splat")}
          ffmpegAvailable={Boolean(server?.ffmpeg_available)}
          onChangeCameraMotion={hybridActions.setCameraMotion}
          onAddKeyframe={hybridActions.addCameraKeyframe}
          onInsertHomeKeyframe={hybridActions.insertHomeCameraKeyframe}
          onUpdateKeyframe={hybridActions.updateCameraKeyframe}
          onJumpKeyframe={hybridActions.jumpToCameraKeyframe}
          onDeleteKeyframe={hybridActions.deleteCameraKeyframe}
          onMoveKeyframe={hybridActions.moveCameraKeyframe}
          onClearKeyframes={hybridActions.clearCameraKeyframes}
          onToggleCameraPreview={hybridActions.toggleCameraPreview}
          onSetShowPathOverlay={hybridActions.setShowPathOverlay}
          onSetVideoExportOption={setVideoExportOption}
          onCancelExport={cancelVideoExport}
          objects={hybridState.objects}
          streetHasBackup={streetHasBackup}
          onTogglePromptGroup={hybridActions.setPromptGroupDisplay}
          onInspectCategory={(label) => {
            setClassFilter(label);
            setSubTab("objects");
          }}
          onRemovePromptGroup={hybridActions.removePromptGroup}
          onCutoutInpaintProps={hybridActions.runCutoutInpaintProps}
          onRestoreStreet={hybridActions.runRestoreStreet}
        />
      ) : (
        <div className="flex flex-1 flex-col gap-4 overflow-hidden">
      <div className="flex flex-col gap-3 px-3 pt-1">
        <div className="flex items-center justify-between">
          <span className="dock-label">Hybrid Inspector</span>
          {Number.isFinite(hybridState.fps) && (
            <span className="font-mono-num text-[10px] text-[var(--studio-muted)]">
              {hybridState.fps} FPS
            </span>
          )}
        </div>

        {/* View Mode 2x2 grid */}
        <div className="grid grid-cols-2 gap-1.5">
          {[
            { id: "hybrid", label: "Hybrid" },
            { id: "meshes", label: "Meshes Only" },
            { id: "street", label: "Street Splats" },
            { id: "fused", label: "Fused Splats", disabled: !hasFused },
          ].map((m) => (
            <button
              key={m.id}
              type="button"
              disabled={m.disabled}
              data-active={hybridState.viewMode === m.id}
              onClick={() => hybridActions.setViewMode(m.id)}
              className="seg-btn h-7 w-full border border-[var(--studio-border)] bg-[var(--studio-elevated)] text-[11px]"
            >
              {m.label}
            </button>
          ))}
        </div>

        {/* Shading */}
        <div className="flex flex-col gap-1.5">
          <span className="text-[11px] font-medium text-[var(--studio-muted)]">
            Shading
          </span>
          <div className="seg-track grid w-full grid-cols-2">
            <button
              type="button"
              className="seg-btn w-full text-[11px]"
              data-active={hybridState.shading === "unlit"}
              onClick={() => hybridActions.setShading("unlit")}
            >
              Unlit Photo
            </button>
            <button
              type="button"
              className="seg-btn w-full text-[11px]"
              data-active={hybridState.shading === "lit"}
              onClick={() => hybridActions.setShading("lit")}
            >
              Lit PBR
            </button>
          </div>
        </div>

        {/* Wireframe + Brightness */}
        <div className="flex items-center justify-between gap-2 text-[11.5px]">
          <label htmlFor="hybrid-wireframe" className="cursor-pointer">
            Wireframe
          </label>
          <Switch
            id="hybrid-wireframe"
            checked={hybridState.wireframe}
            onCheckedChange={(v) => hybridActions.setWireframe(v)}
          />
        </div>

        <div className="flex flex-col gap-1.5">
          <div className="flex items-center justify-between text-[11px]">
            <span className="text-[var(--studio-muted)]">Brightness</span>
            <span className="font-mono-num text-[var(--studio-text)]">
              {hybridState.brightness.toFixed(2)}×
            </span>
          </div>
          <Slider
            min={20}
            max={250}
            step={5}
            value={[Math.round(hybridState.brightness * 100)]}
            onValueChange={([v]) => hybridActions.setBrightness(v / 100)}
            aria-label="Mesh brightness"
          />
        </div>
      </div>

      {/* Scene Outliner */}
      <div className="flex min-h-0 flex-1 flex-col gap-2 border-t border-[var(--studio-border)] px-3 pt-3 pb-3">
        <div className="flex items-center justify-between">
          <span className="dock-label">
            Scene Outliner ({hybridState.objects.length})
          </span>
          <button
            type="button"
            onClick={() => hybridActions.resetAllLengths()}
            title="Reset all object lengths to 1.00×"
            className="text-[10.5px] font-medium text-[var(--studio-muted)] hover:text-[var(--accent)]"
          >
            Reset len
          </button>
        </div>

        {/* Search */}
        <div className="relative">
          <Search className="pointer-events-none absolute top-1/2 left-2 size-3 -translate-y-1/2 text-[var(--studio-muted)]" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter by id or class…"
            aria-label="Filter outliner objects"
            className="h-7 w-full rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg)] pr-2 pl-7 text-[11.5px] text-[var(--studio-text)] placeholder:text-[var(--studio-muted)] focus:border-[var(--accent-border)] focus:outline-none"
          />
        </div>

        {/* Class filter chips */}
        {classes.length > 0 && (
          <div className="flex flex-wrap gap-1">
            <button
              type="button"
              onClick={() => setClassFilter("all")}
              data-active={classFilter === "all"}
              className="seg-btn h-5 rounded-full border border-[var(--studio-border)] px-2 text-[10px]"
            >
              All
            </button>
            {classes.map((c) => (
              <button
                key={c.label}
                type="button"
                onClick={() => setClassFilter(c.label)}
                data-active={classFilter === c.label}
                className="seg-btn h-5 rounded-full border border-[var(--studio-border)] px-2 text-[10px] capitalize"
              >
                {c.label} ({c.count})
              </button>
            ))}
          </div>
        )}

        {/* Batch mode buttons */}
        {hybridState.objects.length > 0 && (
          <div className="grid grid-cols-3 gap-1">
            <button
              type="button"
              onClick={() => hybridActions.setAllObjectsDisplay("mesh")}
              className="h-6 rounded border border-[var(--studio-border)] bg-[var(--studio-elevated)] text-[10.5px] font-medium text-[var(--studio-text)] hover:border-[var(--studio-border-strong)]"
            >
              All Mesh
            </button>
            <button
              type="button"
              onClick={() => hybridActions.setAllObjectsDisplay("splat")}
              className="h-6 rounded border border-[var(--studio-border)] bg-[var(--studio-elevated)] text-[10.5px] font-medium text-[var(--studio-text)] hover:border-[var(--studio-border-strong)]"
            >
              All Splat
            </button>
            <button
              type="button"
              onClick={() => hybridActions.setAllObjectsDisplay("off")}
              className="h-6 rounded border border-[var(--studio-border)] bg-[var(--studio-elevated)] text-[10.5px] font-medium text-[var(--studio-muted)] hover:border-[var(--studio-border-strong)] hover:text-[var(--studio-text)]"
            >
              All Off
            </button>
          </div>
        )}

        {/* Object cards */}
        <div className="studio-scroll flex min-h-0 flex-1 flex-col gap-1.5 overflow-y-auto pr-0.5">
          {filteredObjects.length === 0 ? (
            <p className="py-4 text-center text-[11px] text-[var(--studio-muted)]">
              {hybridState.loading
                ? "Loading scene objects…"
                : "No matching objects."}
            </p>
          ) : (
            filteredObjects.map((item) => {
              const selected = hybridState.selectedObjectId === item.id;
              const hovered = hybridState.hoveredObjectId === item.id;
              return (
                <div
                  key={item.id}
                  data-selected={selected}
                  data-hovered={hovered}
                  onClick={() => hybridActions.selectObject(item.id)}
                  onDoubleClick={() => hybridActions.focusObject(item.id)}
                  className="outliner-card cursor-pointer"
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex min-w-0 items-center gap-1.5">
                      <strong className="font-mono-num truncate text-[11.5px] font-semibold">
                        {item.id}
                      </strong>
                      <span className="rounded bg-[var(--studio-bg)] px-1.5 py-px text-[9.5px] capitalize text-[var(--studio-muted)]">
                        {item.label}
                      </span>
                      {item.isInstance && (
                        <span className="shrink-0 rounded bg-[var(--studio-bg)] px-1 py-px text-[8.5px] uppercase text-[var(--studio-muted)]">
                          Inst
                        </span>
                      )}
                      {item.cutoutApplied && (
                        <span className="shrink-0 rounded bg-[var(--accent-soft)] px-1 py-px text-[8.5px] font-semibold uppercase text-[var(--accent)]">
                          Cut
                        </span>
                      )}
                    </div>
                    <div className="flex shrink-0 items-center gap-1">
                      <span className="font-mono-num text-[10.5px] text-[var(--studio-muted)]">
                        {item.depth_m.toFixed(1)}m
                      </span>
                      <button
                        type="button"
                        title="Fly to object (F)"
                        aria-label={`Focus ${item.id}`}
                        onClick={(e) => {
                          e.stopPropagation();
                          hybridActions.focusObject(item.id);
                        }}
                        className="inline-flex size-5 items-center justify-center rounded text-[var(--studio-muted)] hover:bg-[var(--studio-bg)] hover:text-[var(--accent)]"
                      >
                        <Crosshair className="size-3" />
                      </button>
                    </div>
                  </div>

                  {/* Per-object Mesh | Splat | Off */}
                  <div className="grid grid-cols-3 gap-1">
                    {["mesh", "splat", "off"].map((mode) => {
                      const disabled = mode === "splat" && !item.hasSplat;
                      const active = item.display === mode;
                      return (
                        <button
                          key={mode}
                          type="button"
                          disabled={disabled}
                          data-active={active}
                          title={
                            disabled
                              ? "Per-object splat file not exported"
                              : `Display as ${mode}`
                          }
                          onClick={(e) => {
                            e.stopPropagation();
                            hybridActions.selectObject(item.id);
                            hybridActions.setObjectDisplay(item.id, mode);
                          }}
                          className="seg-btn h-5 w-full border border-[var(--studio-border)] px-1 text-[10px] capitalize"
                        >
                          {mode === "splat" && item.splatLoading
                            ? "…"
                            : mode}
                        </button>
                      );
                    })}
                  </div>

                  {/* Inline Length slider for selected non-instanced object */}
                  {selected && !item.isInstance && (
                    <div
                      className="flex flex-col gap-1 border-t border-[var(--studio-border)] pt-1.5"
                      onClick={(e) => e.stopPropagation()}
                    >
                      <div className="flex items-center justify-between text-[10.5px]">
                        <span className="text-[var(--studio-muted)]">
                          Length (front-anchored)
                        </span>
                        <div className="flex items-center gap-1.5">
                          <span className="font-mono-num font-medium text-[var(--accent)]">
                            {item.lengthFactor.toFixed(2)}×
                          </span>
                          {Math.abs(item.lengthFactor - 1.0) > 0.005 && (
                            <button
                              type="button"
                              onClick={() =>
                                hybridActions.setObjectLength(item.id, 1.0)
                              }
                              className="text-[9.5px] text-[var(--studio-muted)] hover:text-[var(--studio-text)]"
                            >
                              1×
                            </button>
                          )}
                        </div>
                      </div>
                      <Slider
                        min={50}
                        max={250}
                        step={5}
                        value={[Math.round(item.lengthFactor * 100)]}
                        onValueChange={([v]) =>
                          hybridActions.setObjectLength(item.id, v / 100)
                        }
                        aria-label={`${item.id} length multiplier`}
                      />
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>

        {(hasPromptItems || streetHasBackup) && (
          <div className="flex flex-col gap-1 border-t border-[var(--studio-border)] pt-2">
            {hasPromptItems && (
              <button
                type="button"
                disabled={effectsBusy}
                onClick={() => hybridActions.runCutoutInpaintProps()}
                className="flex h-7 w-full items-center justify-center gap-1.5 rounded border border-[var(--accent-border)] bg-[var(--accent-soft)] text-[11px] font-medium text-[var(--accent)] disabled:opacity-45"
              >
                {hybridState.effectsBusyTask === "cutout" ? (
                  <Loader2 className="size-3 animate-spin" />
                ) : (
                  <Scissors className="size-3" />
                )}
                Cut out &amp; Inpaint Active
              </button>
            )}
            {streetHasBackup && (
              <button
                type="button"
                disabled={effectsBusy}
                onClick={() => hybridActions.runRestoreStreet()}
                className="flex h-6 w-full items-center justify-center gap-1.5 rounded border border-[var(--studio-border)] bg-[var(--studio-elevated)] text-[10.5px] font-medium text-[var(--studio-muted)] hover:text-[var(--studio-text)] disabled:opacity-45"
              >
                {hybridState.effectsBusyTask === "restore" ? (
                  <Loader2 className="size-3 animate-spin" />
                ) : (
                  <RotateCcw className="size-3" />
                )}
                Restore Street
              </button>
            )}
          </div>
        )}

        {/* Blender Export */}
        <div className="flex flex-col gap-1.5 border-t border-[var(--studio-border)] pt-2">
          <div className="flex items-center justify-between">
            <span className="dock-label">Blender</span>
            <span className="text-[9.5px] text-[var(--studio-muted)]">
              {blenderStandalone
                ? "CLI only"
                : blenderAvailable
                  ? "Detected"
                  : "Script mode"}
            </span>
          </div>
          <button
            type="button"
            disabled={effectsBusy || blenderStandalone}
            title={
              blenderStandalone
                ? "Run python -m splat_studio.scene_objects.blender_export <hybrid_dir>"
                : blenderAvailable
                  ? `Launch ${server?.blender_path || "Blender"} with this hybrid scene`
                  : "Blender not detected locally — downloads open_in_blender.py"
            }
            onClick={() => hybridActions.exportToBlender("auto")}
            className="flex h-7 w-full items-center justify-center gap-1.5 rounded border border-[var(--accent-border)] bg-[var(--accent-soft)] text-[11px] font-medium text-[var(--accent)] transition-opacity hover:opacity-90 disabled:opacity-45"
          >
            {blenderBusy ? (
              <Loader2 className="size-3 animate-spin" />
            ) : (
              <ExternalLink className="size-3" />
            )}
            Open in Blender
          </button>
          <div className="grid grid-cols-3 gap-1">
            <button
              type="button"
              disabled={effectsBusy || blenderStandalone}
              title="Download standalone open_in_blender.py importer script"
              onClick={() => hybridActions.exportToBlender("script")}
              className="h-6 rounded border border-[var(--studio-border)] bg-[var(--studio-elevated)] text-[10px] font-medium text-[var(--studio-text)] hover:border-[var(--studio-border-strong)] disabled:opacity-45"
            >
              .py Script
            </button>
            <button
              type="button"
              disabled={effectsBusy || blenderStandalone || !blenderAvailable}
              title={
                blenderAvailable
                  ? "Build hybrid_scene.blend headlessly and download"
                  : "Requires local Blender (set SPLAT_BLENDER_BIN)"
              }
              onClick={() => hybridActions.exportToBlender("build_blend")}
              className="h-6 rounded border border-[var(--studio-border)] bg-[var(--studio-elevated)] text-[10px] font-medium text-[var(--studio-text)] hover:border-[var(--studio-border-strong)] disabled:opacity-45"
            >
              .blend
            </button>
            <button
              type="button"
              disabled={
                effectsBusy ||
                blenderStandalone ||
                hybridState.objects.length === 0
              }
              title="Export all visible meshes & instances as one hybrid_meshes.glb"
              onClick={() => hybridActions.exportToBlender("glb")}
              className="h-6 rounded border border-[var(--studio-border)] bg-[var(--studio-elevated)] text-[10px] font-medium text-[var(--studio-text)] hover:border-[var(--studio-border-strong)] disabled:opacity-45"
            >
              Meshes .glb
            </button>
          </div>
        </div>
      </div>
        </div>
      )}
    </div>
  );
}

function SplatInspector({ studio }) {
  const {
    currentSource,
    cameraMode,
    setCameraMode,
  } = studio;
  const scene = currentSource?.scene;
  const inference = predictInferenceSeconds(scene);

  return (
    <div className="studio-scroll flex flex-1 flex-col gap-4 overflow-y-auto p-3">
      <div className="flex flex-col gap-2">
        <span className="dock-label">3D Camera</span>
        <div className="seg-track grid w-full grid-cols-2">
          <button
            type="button"
            className="seg-btn w-full text-[11px]"
            data-active={cameraMode === "framed"}
            onClick={() => setCameraMode("framed")}
          >
            Framed
          </button>
          <button
            type="button"
            className="seg-btn w-full text-[11px]"
            data-active={cameraMode === "free"}
            onClick={() => setCameraMode("free")}
          >
            Free 3D
          </button>
        </div>
        <p className="text-[10.5px] leading-snug text-[var(--studio-muted)]">
          {cameraMode === "free"
            ? "Drag to orbit 360° · scroll to dolly · Shift+drag to pan · WASD/arrows."
            : "Drag for bounded parallax depth · scroll to zoom · Shift+drag to pan."}
        </p>
      </div>

      <div className="flex flex-col gap-2 border-t border-[var(--studio-border)] pt-3">
        <span className="dock-label">Scene Details</span>
        <div className="rounded-lg border border-[var(--studio-border)] bg-[var(--studio-elevated)] p-3">
          <div className="text-[10.5px] text-[var(--studio-muted)]">
            Preview splats
          </div>
          <div className="font-mono-num mt-0.5 text-2xl font-semibold tracking-tight text-[var(--studio-text)]">
            {scene?.splats?.toLocaleString() ?? "—"}
          </div>
        </div>
        <div className="grid grid-cols-2 gap-1.5">
          <div className="rounded-md border border-[var(--studio-border)] bg-[var(--studio-elevated)] p-2">
            <div className="text-[10px] text-[var(--studio-muted)]">Predicted</div>
            <div className="font-mono-num mt-0.5 text-xs font-semibold">
              {scene?.predicted?.toLocaleString() ?? "—"}
            </div>
          </div>
          <div className="rounded-md border border-[var(--studio-border)] bg-[var(--studio-elevated)] p-2">
            <div className="text-[10px] text-[var(--studio-muted)]">Inference</div>
            <div className="font-mono-num mt-0.5 text-xs font-semibold">
              {Number.isFinite(inference) ? `${inference.toFixed(1)} s` : "—"}
            </div>
          </div>
          <div className="rounded-md border border-[var(--studio-border)] bg-[var(--studio-elevated)] p-2">
            <div className="text-[10px] text-[var(--studio-muted)]">SH Degree</div>
            <div className="font-mono-num mt-0.5 text-xs font-semibold">
              {Number.isFinite(scene?.sh_degree) ? `SH-${scene.sh_degree}` : "—"}
            </div>
          </div>
          <div className="rounded-md border border-[var(--studio-border)] bg-[var(--studio-elevated)] p-2">
            <div className="text-[10px] text-[var(--studio-muted)]">Anti-Alias</div>
            <div className="font-mono-num mt-0.5 text-xs font-semibold">
              {scene?.antialiased ? "Mip-AA" : "Standard"}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

function MaskInspector({ studio }) {
  const {
    server,
    currentSource,
    maskUi,
    maskAction,
    samBusy,
    birefBusy,
    samText,
    samInstances,
    selectedInstanceIds,
    runSamText,
  } = studio;
  if (!currentSource) return null;
  const isSamMode = maskUi.interactionMode === "sam";
  const samReady = Boolean(server.sam3_available);

  return (
    <div className="studio-scroll flex flex-1 flex-col gap-3.5 overflow-y-auto p-3">
      <span className="dock-label">Mask Inspector</span>

      {currentSource.noSubjectDetected && (
        <div
          role="status"
          className="flex gap-2 rounded-md border border-[var(--signal-err)]/40 bg-[var(--signal-err)]/10 p-2.5 text-[11px] leading-snug text-[var(--signal-err)]"
        >
          <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
          <span>
            No clear subject detected. Paint the subject manually or switch to Full Scene.
          </span>
        </div>
      )}

      <div className="flex flex-col gap-1.5">
        <span className="text-[11px] text-[var(--studio-muted)]">Preview</span>
        <div className="seg-track grid w-full grid-cols-3">
          <button
            type="button"
            className="seg-btn w-full px-1 text-[11px]"
            data-active={maskUi.view === "overlay"}
            onClick={() => maskAction("view", "overlay")}
          >
            Overlay
          </button>
          <button
            type="button"
            className="seg-btn w-full px-1 text-[11px]"
            data-active={maskUi.view === "cutout"}
            onClick={() => maskAction("view", "cutout")}
          >
            Cutout
          </button>
          <button
            type="button"
            className="seg-btn w-full px-1 text-[11px]"
            data-active={maskUi.view === "defocus"}
            onClick={() => maskAction("view", "defocus")}
          >
            Defocus
          </button>
        </div>
      </div>

      <div className="flex flex-col gap-1.5">
        <span className="text-[11px] text-[var(--studio-muted)]">Tool Mode</span>
        <div className="seg-track grid w-full grid-cols-2">
          <button
            type="button"
            className="seg-btn w-full text-[11px]"
            data-active={!isSamMode}
            onClick={() => maskAction("interactionMode", "brush")}
          >
            <Brush className="size-3" /> Brush
          </button>
          <button
            id="mask-mode-sam"
            type="button"
            disabled={!samReady}
            title={
              samReady
                ? "Refine mask with SAM 3 points or text concepts"
                : server.sam3_detail || "SAM 3 unavailable"
            }
            className="seg-btn w-full text-[11px] disabled:opacity-40"
            data-active={isSamMode}
            onClick={() => maskAction("interactionMode", "sam")}
          >
            <Sparkles className="size-3" /> SAM 3
          </button>
        </div>
      </div>

      {!isSamMode ? (
        <div className="flex flex-col gap-1.5">
          <span className="text-[11px] text-[var(--studio-muted)]">Brush Tool</span>
          <div className="seg-track grid w-full grid-cols-2">
            <button
              type="button"
              className="seg-btn w-full text-[11px]"
              data-active={maskUi.tool === "add"}
              onClick={() => maskAction("tool", "add")}
            >
              <Brush className="size-3" /> Add
            </button>
            <button
              type="button"
              className="seg-btn w-full text-[11px]"
              data-active={maskUi.tool === "erase"}
              onClick={() => maskAction("tool", "erase")}
            >
              <Eraser className="size-3" /> Erase
            </button>
          </div>
        </div>
      ) : (
        <div className="flex flex-col gap-2.5 rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg)] p-2.5">
          <div className="flex flex-col gap-1">
            <div className="flex items-center justify-between text-[10.5px]">
              <span className="font-medium text-[var(--studio-text)]">
                1. Select object
              </span>
              <span className="font-mono-num text-[var(--studio-muted)]">
                {maskUi.samPointCount} {maskUi.samPointCount === 1 ? "pin" : "pins"}
              </span>
            </div>
            <div className="seg-track grid w-full grid-cols-2">
              <button
                type="button"
                className="seg-btn w-full text-[10.5px]"
                data-active={maskUi.samClickLabel === 1}
                onClick={() => maskAction("samClickLabel", 1)}
              >
                <span className="size-2 rounded-full bg-cyan-500" />
                Pick
              </button>
              <button
                type="button"
                className="seg-btn w-full text-[10.5px]"
                data-active={maskUi.samClickLabel === 0}
                onClick={() => maskAction("samClickLabel", 0)}
              >
                <span className="size-2 rounded-full bg-amber-500" />
                Trim
              </button>
            </div>
            <p className="text-[10px] leading-snug text-[var(--studio-muted)]">
              Left-click to pick · Right-click to trim selection · Click pin to remove.
            </p>
            <div className="grid grid-cols-2 gap-1">
              <button
                type="button"
                disabled={maskUi.samPointCount === 0 || samBusy}
                onClick={() => maskAction("samUndoPoint")}
                className="h-6 rounded border border-[var(--studio-border)] bg-[var(--studio-elevated)] text-[10.5px] font-medium disabled:opacity-40"
              >
                Undo pin
              </button>
              <button
                type="button"
                disabled={
                  (maskUi.samPointCount === 0 && !maskUi.hasSamPreview) || samBusy
                }
                onClick={() => maskAction("samClear")}
                className="h-6 rounded border border-[var(--studio-border)] bg-[var(--studio-elevated)] text-[10.5px] font-medium disabled:opacity-40"
              >
                Clear
              </button>
            </div>
          </div>

          <form
            className="flex flex-col gap-1.5 border-t border-[var(--studio-border)] pt-2"
            onSubmit={(e) => {
              e.preventDefault();
              void runSamText(samText);
            }}
          >
            <span className="text-[10.5px] text-[var(--studio-muted)]">
              Find by concept (instances)
            </span>
            <div className="flex gap-1">
              <input
                type="text"
                value={samText}
                onChange={(e) => maskAction("samText", e.target.value)}
                placeholder="e.g. person, car, bag…"
                aria-label="SAM 3 concept prompt"
                className="h-7 min-w-0 flex-1 rounded-md border border-[var(--studio-border)] bg-[var(--studio-elevated)] px-2 text-[11px] text-[var(--studio-text)] placeholder:text-[var(--studio-muted)] focus:border-[var(--accent-border)] focus:outline-none"
              />
              <button
                type="submit"
                disabled={samBusy || !samText.trim()}
                className="h-7 shrink-0 rounded-md border border-[var(--studio-border)] bg-[var(--studio-elevated)] px-2.5 text-[11px] font-medium text-[var(--studio-text)] hover:border-[var(--studio-border-strong)] disabled:opacity-40"
              >
                Find
              </button>
            </div>
            {samInstances.length > 0 && (
              <div className="flex flex-col gap-1 pt-0.5">
                <div className="flex items-center justify-between text-[10px] text-[var(--studio-muted)]">
                  <span>{samInstances.length} found</span>
                  <div className="flex gap-2">
                    <button
                      type="button"
                      onClick={() => maskAction("samSelectAllInstances")}
                      className="hover:text-[var(--accent)]"
                    >
                      All
                    </button>
                    <button
                      type="button"
                      onClick={() => maskAction("samSelectNoneInstances")}
                      className="hover:text-[var(--accent)]"
                    >
                      None
                    </button>
                  </div>
                </div>
                <div className="flex flex-wrap gap-1">
                  {samInstances.map((inst) => {
                    const active = selectedInstanceIds.includes(inst.index);
                    return (
                      <button
                        key={inst.index}
                        type="button"
                        data-active={active}
                        onClick={() =>
                          maskAction("samToggleInstance", inst.index)
                        }
                        className="seg-btn font-mono-num h-5 rounded-full border border-[var(--studio-border)] px-2 text-[10px]"
                      >
                        #{inst.index + 1} · {Math.round(inst.score * 100)}%
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </form>

          {samBusy && (
            <div className="flex items-center gap-1.5 text-[10.5px] text-[var(--accent)]">
              <Loader2 className="size-3 animate-spin" />
              <span>Running SAM 3…</span>
            </div>
          )}

          {maskUi.hasSamPreview && (
            <div className="flex flex-col gap-1.5 border-t border-[var(--studio-border)] pt-2">
              <span className="text-[10.5px] font-medium text-[var(--studio-text)]">
                2. Apply to subject
              </span>
              <p className="text-[10px] leading-snug text-[var(--studio-muted)]">
                Hover an action to preview it on the mask.
              </p>
              <button
                id="sam-apply-add"
                type="button"
                onMouseEnter={() => maskAction("samHoverAction", "add")}
                onMouseLeave={() => maskAction("samHoverAction", null)}
                onFocus={() => maskAction("samHoverAction", "add")}
                onBlur={() => maskAction("samHoverAction", null)}
                onClick={() => maskAction("samApply", "add")}
                className="flex h-7 w-full items-center justify-center gap-1.5 rounded-md border border-emerald-500/40 bg-emerald-500/15 text-[11px] font-semibold text-emerald-700 hover:bg-emerald-500/25 dark:text-emerald-300"
              >
                <Check className="size-3" /> Add to Subject
              </button>
              <button
                id="sam-apply-remove"
                type="button"
                onMouseEnter={() => maskAction("samHoverAction", "remove")}
                onMouseLeave={() => maskAction("samHoverAction", null)}
                onFocus={() => maskAction("samHoverAction", "remove")}
                onBlur={() => maskAction("samHoverAction", null)}
                onClick={() => maskAction("samApply", "remove")}
                className="flex h-7 w-full items-center justify-center gap-1.5 rounded-md border border-rose-500/40 bg-rose-500/15 text-[11px] font-semibold text-rose-700 hover:bg-rose-500/25 dark:text-rose-300"
              >
                <X className="size-3" /> Remove from Subject
              </button>
              <button
                id="sam-apply-replace"
                type="button"
                onMouseEnter={() => maskAction("samHoverAction", "replace")}
                onMouseLeave={() => maskAction("samHoverAction", null)}
                onFocus={() => maskAction("samHoverAction", "replace")}
                onBlur={() => maskAction("samHoverAction", null)}
                onClick={() => maskAction("samApply", "replace")}
                className="flex h-7 w-full items-center justify-center gap-1.5 rounded-md border border-[var(--studio-border-strong)] bg-[var(--studio-elevated)] text-[11px] font-medium text-[var(--studio-text)] hover:border-[var(--accent-border)]"
              >
                Replace Subject
              </button>
              <button
                type="button"
                onClick={() => maskAction("samClear")}
                className="h-6 w-full rounded text-[10.5px] font-medium text-[var(--studio-muted)] hover:bg-[var(--studio-elevated)] hover:text-[var(--studio-text)]"
              >
                Clear selection
              </button>
            </div>
          )}
        </div>
      )}

      <div className="flex items-center justify-between text-[11.5px]">
        <label htmlFor="mask-inpaint-switch" className="cursor-pointer">
          Inpaint background
        </label>
        <Switch
          id="mask-inpaint-switch"
          checked={currentSource.inpaintBg}
          onCheckedChange={(v) => maskAction("inpaintBg", v)}
        />
      </div>

      <div className="flex flex-col gap-2.5 border-t border-[var(--studio-border)] pt-3">
        {!isSamMode && (
          <div className="flex flex-col gap-1.5">
            <div className="flex items-center justify-between text-[11px]">
              <span className="text-[var(--studio-muted)]">Brush size</span>
              <span className="font-mono-num">{maskUi.brushSize}px</span>
            </div>
            <Slider
              min={4}
              max={80}
              step={2}
              value={[maskUi.brushSize]}
              onValueChange={([v]) => maskAction("brushSize", v)}
              aria-label="Mask brush size"
            />
          </div>
        )}

        <div className="flex flex-col gap-1.5">
          <div className="flex items-center justify-between text-[11px]">
            <span className="text-[var(--studio-muted)]">Edge grow</span>
            <span className="font-mono-num">
              {currentSource.edgeGrow > 0
                ? `+${currentSource.edgeGrow}`
                : currentSource.edgeGrow}
              px
            </span>
          </div>
          <Slider
            min={-10}
            max={10}
            step={1}
            value={[currentSource.edgeGrow]}
            onValueChange={([v]) => maskAction("edgeGrow", v)}
            aria-label="Mask edge grow"
          />
        </div>

        <div className="flex flex-col gap-1.5">
          <div className="flex items-center justify-between text-[11px]">
            <span className="text-[var(--studio-muted)]">Edge softness</span>
            <span className="font-mono-num">{currentSource.edgeFeather}px</span>
          </div>
          <Slider
            min={0}
            max={30}
            step={1}
            value={[currentSource.edgeFeather]}
            onValueChange={([v]) => maskAction("edgeFeather", v)}
            aria-label="Mask edge softness"
          />
        </div>

        <div className="flex flex-col gap-1 pt-0.5">
          <button
            id="refine-birefnet"
            type="button"
            disabled={birefBusy || samBusy || currentSource.pending}
            onClick={() => maskAction("refineBiRefNet")}
            className="flex h-7 w-full items-center justify-center gap-1.5 rounded-md border border-[var(--studio-border)] bg-[var(--studio-elevated)] text-[11px] font-medium text-[var(--studio-text)] hover:border-[var(--studio-border-strong)] disabled:opacity-40"
          >
            {birefBusy ? (
              <Loader2 className="size-3.5 animate-spin" />
            ) : (
              <Sparkles className="size-3.5" />
            )}
            <span>
              {birefBusy ? "Refining edges…" : "Refine Edges (BiRefNet)"}
            </span>
          </button>
          <p className="text-[10px] leading-snug text-[var(--studio-muted)]">
            Reruns BiRefNet tightly on your fixed subject for fine hair &amp; edge matting.
          </p>
        </div>
      </div>

      <div className="flex flex-col gap-2 border-t border-[var(--studio-border)] pt-3">
        <div className="flex flex-col gap-1.5">
          <div className="flex items-center justify-between text-[11px]">
            <span className="text-[var(--studio-muted)]">Background defocus</span>
            <span className="font-mono-num">
              {Math.round((currentSource.defocusStrength ?? 0.5) * 100)}%
            </span>
          </div>
          <Slider
            min={0}
            max={100}
            step={1}
            value={[Math.round((currentSource.defocusStrength ?? 0.5) * 100)]}
            onValueChange={([v]) => maskAction("defocusStrength", v / 100)}
            aria-label="Background defocus strength"
          />
        </div>
        <p className="text-[10.5px] leading-snug text-[var(--studio-muted)]">
          Blurs non-subject regions for 2D PNG export. 3D scene stays sharp.
        </p>
        <button
          id="export-focus-image"
          type="button"
          disabled={currentSource.exportingFocus || currentSource.pending}
          onClick={() => maskAction("exportFocus")}
          className="flex h-7 w-full items-center justify-center gap-1.5 rounded-md border border-[var(--studio-border)] bg-[var(--studio-elevated)] text-[11px] font-medium text-[var(--studio-text)] hover:border-[var(--studio-border-strong)] disabled:opacity-40"
        >
          <ImageDown className="size-3.5" />
          <span>
            {currentSource.exportingFocus ? "Exporting PNG…" : "Export Focus PNG"}
          </span>
        </button>
      </div>

      <div className="grid grid-cols-2 gap-1.5">
        <button
          type="button"
          disabled={!maskUi.canUndo}
          onClick={() => maskAction("undo")}
          className="flex h-7 items-center justify-center gap-1 rounded-md border border-[var(--studio-border)] bg-[var(--studio-elevated)] text-[11px] font-medium disabled:opacity-40"
        >
          <Undo2 className="size-3" /> Undo
        </button>
        <button
          type="button"
          disabled={!maskUi.dirty}
          onClick={() => maskAction("reset")}
          className="flex h-7 items-center justify-center gap-1 rounded-md border border-[var(--studio-border)] bg-[var(--studio-elevated)] text-[11px] font-medium disabled:opacity-40"
        >
          <RotateCcw className="size-3" /> Reset
        </button>
      </div>

      <div className="mt-auto flex flex-col gap-1.5 border-t border-[var(--studio-border)] pt-3">
        <button
          type="button"
          onClick={() => maskAction("reconstruct")}
          className="flex h-8 w-full items-center justify-center gap-1.5 rounded-md bg-[var(--accent)] text-[12px] font-semibold text-[var(--accent-fg)] hover:opacity-90"
        >
          <Layers3 className="size-3.5" /> Reconstruct 3D
        </button>
        <button
          type="button"
          onClick={() => maskAction("switchFull")}
          className="h-7 w-full rounded-md border border-[var(--studio-border)] bg-[var(--studio-elevated)] text-[11px] font-medium text-[var(--studio-muted)] hover:text-[var(--studio-text)]"
        >
          Switch to Full Scene
        </button>
      </div>
    </div>
  );
}

function PhotoInspector({ studio }) {
  const { server, currentSource } = studio;
  return (
    <div className="studio-scroll flex flex-1 flex-col gap-4 overflow-y-auto p-3">
      <div className="flex flex-col gap-2">
        <span className="dock-label">Inspector</span>
        <div className="rounded-lg border border-[var(--studio-border)] bg-[var(--studio-elevated)] p-3 text-[11.5px] leading-relaxed text-[var(--studio-muted)]">
          {currentSource?.isExample
            ? "Click the built-in Eileen Collins sample in the left dock to inspect a full 3D Gaussian Splat scene, or drop your own photo."
            : "Choose Focus (subject mask + inpainting) or Full Scene (MoGe-3 + Full-SH 3DGS + optional SAM 3D UV meshes) and click Generate Scene."}
        </div>
      </div>

      <div className="flex flex-col gap-2 border-t border-[var(--studio-border)] pt-3">
        <span className="dock-label flex items-center gap-1.5">
          <Cpu className="size-3" /> Runtime
        </span>
        <dl className="space-y-1.5 text-[11.5px]">
          <div className="flex justify-between">
            <dt className="text-[var(--studio-muted)]">Device</dt>
            <dd className="font-mono-num">
              {server.checked
                ? server.device
                  ? `PyTorch (${server.device.toUpperCase()})`
                  : "Offline"
                : "Checking…"}
            </dd>
          </div>
          <div className="flex justify-between">
            <dt className="text-[var(--studio-muted)]">Full-SH gs-refine</dt>
            <dd className="font-mono-num">
              {server.gs_refine_available ? "Available" : "Fallback"}
            </dd>
          </div>
          <div className="flex justify-between">
            <dt className="text-[var(--studio-muted)]">SAM 3D Objects</dt>
            <dd className="font-mono-num">
              {server.sam3d_available ? "Available" : "Unavailable"}
            </dd>
          </div>
          <div className="flex justify-between" title={server.sam3_detail || ""}>
            <dt className="text-[var(--studio-muted)]">SAM 3 Refine</dt>
            <dd className="font-mono-num">
              {server.sam3_available ? "Available" : "Unavailable"}
            </dd>
          </div>
        </dl>
      </div>
    </div>
  );
}

export function RightInspector({ studio }) {
  const { rightInspectorOpen, zenMode, viewTab } = studio;
  const open = rightInspectorOpen && !zenMode;

  return (
    <aside
      aria-label="Context inspector"
      className={`studio-dock studio-dock-right ${open ? "" : "is-closed"}`}
    >
      {viewTab === "hybrid" && <HybridInspector studio={studio} />}
      {viewTab === "scene" && <SplatInspector studio={studio} />}
      {viewTab === "mask" && <MaskInspector studio={studio} />}
      {viewTab === "photo" && <PhotoInspector studio={studio} />}
    </aside>
  );
}
