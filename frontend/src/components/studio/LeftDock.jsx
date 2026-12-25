import { useEffect, useRef } from "react";
import {
  ArrowDownToLine,
  Box,
  Film,
  FolderOpen,
  Layers3,
  RefreshCw,
  Trash2,
  Upload,
} from "lucide-react";
import { Switch } from "@/components/ui/switch";

const SAMPLE_URL = "/assets/example.webp";

export function LeftDock({ studio }) {
  const {
    leftDockOpen,
    zenMode,
    isStandaloneHybrid,
    sourceList,
    selectedId,
    selectSource,
    removeSource,
    chooseFiles,
    autosaves,
    refreshAutosaves,
    loadAutosaveFolder,
    importAutosaveFiles,
    server,
    currentSource,
    effectiveReconMode,
    setSelectedMode,
    reconLocked,
    fullQuality,
    setFullQuality,
    fullAutoObjects,
    setFullAutoObjects,
    fullExportMeshes,
    setFullExportMeshes,
    fullObjectPreset,
    setFullObjectPreset,
    runGeneration,
    hasActiveGeneration,
    downloadPly,
    downloadVideo,
    cancelVideoExport,
    videoExport,
  } = studio;

  const fileInputRef = useRef(null);
  const splatInputRef = useRef(null);
  const autosaveInputRef = useRef(null);

  useEffect(() => {
    if (autosaveInputRef.current) {
      autosaveInputRef.current.webkitdirectory = true;
      autosaveInputRef.current.directory = true;
    }
  }, []);

  const canGenerate =
    Boolean(currentSource?.canGenerate) &&
    server.ready &&
    !hasActiveGeneration &&
    !currentSource?.hasScene &&
    !currentSource?.pending &&
    currentSource?.phase !== "awaiting_mask";

  const hasExports = Boolean(
    currentSource?.downloadUrl ||
      currentSource?.plyUrl ||
      currentSource?.hasScene,
  );

  const open = leftDockOpen && !zenMode;

  return (
    <aside
      aria-label="Sources and reconstruction"
      className={`studio-dock studio-dock-left ${open ? "" : "is-closed"}`}
    >
      <div className="studio-scroll flex flex-1 flex-col gap-4 overflow-y-auto p-3">
        {/* Hidden file inputs */}
        <input
          id="file"
          ref={fileInputRef}
          type="file"
          accept="image/jpeg,image/png,image/webp"
          multiple
          hidden
          onChange={(e) => {
            chooseFiles(e.target.files);
            e.target.value = "";
          }}
        />
        <input
          id="splat-file"
          ref={splatInputRef}
          type="file"
          accept=".ply,.splat,.spv1"
          multiple
          hidden
          onChange={(e) => {
            chooseFiles(e.target.files);
            e.target.value = "";
          }}
        />
        <input
          id="autosave-folder"
          ref={autosaveInputRef}
          type="file"
          multiple
          hidden
          onChange={(e) => {
            void importAutosaveFiles(e.target.files);
            e.target.value = "";
          }}
        />

        {/* Sources */}
        <section className="flex flex-col gap-2">
          <div className="flex items-center justify-between">
            <span className="dock-label">Sources</span>
            <span className="font-mono-num text-[10px] text-[var(--studio-muted)]">
              {sourceList.length}
            </span>
          </div>

          <div className="grid grid-cols-3 gap-1.5" id="drop">
            <button
              id="upload"
              type="button"
              onClick={() => fileInputRef.current?.click()}
              title="Upload images (JPEG, PNG, WebP)"
              className="flex flex-col items-center justify-center gap-1 rounded-md border border-[var(--studio-border)] bg-[var(--studio-elevated)] px-1.5 py-2 text-[10.5px] font-medium text-[var(--studio-text)] transition-colors hover:border-[var(--studio-border-strong)]"
            >
              <Upload className="size-3.5 text-[var(--studio-muted)]" />
              <span>Photo</span>
            </button>
            <button
              id="import-splat"
              type="button"
              onClick={() => splatInputRef.current?.click()}
              title="Import .ply, .splat, or .spv1"
              className="flex flex-col items-center justify-center gap-1 rounded-md border border-[var(--studio-border)] bg-[var(--studio-elevated)] px-1.5 py-2 text-[10.5px] font-medium text-[var(--studio-text)] transition-colors hover:border-[var(--studio-border-strong)]"
            >
              <Box className="size-3.5 text-[var(--studio-muted)]" />
              <span>Splat</span>
            </button>
            <button
              id="load-autosave-folder"
              type="button"
              onClick={() => autosaveInputRef.current?.click()}
              title="Load autosave folder"
              className="flex flex-col items-center justify-center gap-1 rounded-md border border-[var(--studio-border)] bg-[var(--studio-elevated)] px-1.5 py-2 text-[10.5px] font-medium text-[var(--studio-text)] transition-colors hover:border-[var(--studio-border-strong)]"
            >
              <FolderOpen className="size-3.5 text-[var(--studio-muted)]" />
              <span>Folder</span>
            </button>
          </div>

          <ul className="flex flex-col gap-1" aria-label="Active sources">
            {sourceList.map((item) => {
              const active = selectedId === item.id;
              const thumbUrl = item.isExample ? SAMPLE_URL : item.url;
              return (
                <li
                  key={item.id}
                  className="group relative flex items-center gap-1"
                >
                  <button
                    id={item.isExample ? "example" : undefined}
                    type="button"
                    aria-pressed={active}
                    onClick={() => selectSource(item.id)}
                    className="source-card-btn"
                  >
                    {thumbUrl && item.kind !== "splat" ? (
                      <img
                        src={thumbUrl}
                        alt=""
                        className="h-8 w-10 shrink-0 rounded object-cover ring-1 ring-white/10"
                        loading="lazy"
                      />
                    ) : (
                      <span className="grid h-8 w-10 shrink-0 place-items-center rounded bg-[var(--studio-bg)] text-[var(--studio-muted)] ring-1 ring-[var(--studio-border)]">
                        {item.hasHybrid ? (
                          <Layers3 className="size-3.5 text-[var(--accent)]" />
                        ) : (
                          <Box className="size-3.5" />
                        )}
                      </span>
                    )}
                    <span className="min-w-0 flex-1">
                      <strong className="block truncate text-[12px] font-medium leading-tight">
                        {item.name}
                      </strong>
                      <small className="block truncate text-[10.5px] text-[var(--studio-muted)]">
                        {item.status}
                      </small>
                    </span>
                  </button>
                  {item.removable && (
                    <button
                      type="button"
                      aria-label={`Remove ${item.name}`}
                      onClick={() => removeSource(item.id)}
                      className="inline-flex size-6 shrink-0 items-center justify-center rounded text-[var(--studio-muted)] opacity-60 transition-opacity hover:bg-[var(--studio-elevated)] hover:text-[var(--signal-err)] hover:opacity-100 group-hover:opacity-100"
                    >
                      <Trash2 className="size-3" />
                    </button>
                  )}
                </li>
              );
            })}
          </ul>
        </section>

        {/* Saved scenes (Autosave from main) */}
        {(autosaves.enabled || autosaves.items.length > 0) && (
          <section className="flex flex-col gap-2 border-t border-[var(--studio-border)] pt-3">
            <div className="flex items-center justify-between">
              <span className="dock-label">Saved scenes</span>
              <button
                id="refresh-autosaves"
                type="button"
                aria-label="Refresh saved scenes"
                title="Refresh saved scenes"
                onClick={() => void refreshAutosaves()}
                className="inline-flex size-5 items-center justify-center rounded text-[var(--studio-muted)] hover:bg-[var(--studio-elevated)] hover:text-[var(--studio-text)]"
              >
                <RefreshCw className="size-3" />
              </button>
            </div>
            {autosaves.items.length === 0 ? (
              <p className="text-[11px] text-[var(--studio-muted)]">
                Generated scenes autosave here.
              </p>
            ) : (
              <ul
                className="studio-scroll flex max-h-44 flex-col gap-1 overflow-y-auto pr-0.5"
                aria-label="Saved scenes"
              >
                {autosaves.items.map((item) => {
                  const modeText = item.mode === "layered" ? "Focus" : "Full";
                  const parts = [modeText];
                  if (Number.isFinite(item.splats)) {
                    parts.push(
                      item.splats >= 1_000_000
                        ? `${(item.splats / 1_000_000).toFixed(2)}M`
                        : item.splats.toLocaleString(),
                    );
                  }
                  return (
                    <li key={item.folder}>
                      <button
                        type="button"
                        onClick={() => void loadAutosaveFolder(item.folder)}
                        className="source-card-btn"
                      >
                        {item.source_url ? (
                          <img
                            src={item.source_url}
                            alt=""
                            className="h-7 w-9 shrink-0 rounded object-cover ring-1 ring-white/10"
                            loading="lazy"
                          />
                        ) : (
                          <span className="grid h-7 w-9 shrink-0 place-items-center rounded bg-[var(--studio-bg)] text-[var(--studio-muted)] ring-1 ring-[var(--studio-border)]">
                            <Box className="size-3.5" />
                          </span>
                        )}
                        <span className="min-w-0 flex-1">
                          <span className="flex items-center gap-1">
                            <strong
                              className="truncate text-[11.5px] font-medium"
                              title={item.folder}
                            >
                              {item.name}
                            </strong>
                            {item.has_hybrid && (
                              <span className="shrink-0 rounded bg-[var(--accent-soft)] px-1 py-px text-[9px] font-semibold uppercase tracking-wide text-[var(--accent)]">
                                Hybrid
                              </span>
                            )}
                          </span>
                          <small className="font-mono-num block truncate text-[10px] text-[var(--studio-muted)]">
                            {parts.join(" · ")}
                          </small>
                        </span>
                      </button>
                    </li>
                  );
                })}
              </ul>
            )}
          </section>
        )}

        {/* Reconstruction controls (hidden only in pure static standalone mode) */}
        {!(isStandaloneHybrid && !server.ready) && (
          <section className="flex flex-col gap-3 border-t border-[var(--studio-border)] pt-3">
            <span className="dock-label">Reconstruction</span>

            <div className="seg-track grid w-full grid-cols-2">
              <button
                id="mode-layered"
                type="button"
                className="seg-btn w-full"
                data-active={effectiveReconMode === "layered"}
                disabled={reconLocked}
                onClick={() => setSelectedMode("layered")}
              >
                Focus
              </button>
              <button
                id="mode-full"
                type="button"
                className="seg-btn w-full"
                data-active={effectiveReconMode === "full"}
                disabled={reconLocked}
                onClick={() => setSelectedMode("full")}
              >
                Full Scene
              </button>
            </div>

            {effectiveReconMode === "full" && (
              <div className="flex flex-col gap-2.5" id="full-options-panel">
                <div className="seg-track grid w-full grid-cols-3">
                  {[
                    { id: "fast", label: "Fast", title: "Fast (1024px)" },
                    { id: "high", label: "High", title: "High (2560px)" },
                    { id: "full", label: "Full", title: "Full Frame" },
                  ].map((q) => (
                    <button
                      key={q.id}
                      id={`full-quality-${q.id}`}
                      type="button"
                      title={q.title}
                      className="seg-btn w-full px-1 text-[11px]"
                      data-active={fullQuality === q.id}
                      disabled={reconLocked}
                      onClick={() => setFullQuality(q.id)}
                    >
                      {q.label}
                    </button>
                  ))}
                </div>

                <label
                  htmlFor="full-auto-objects"
                  className="flex cursor-pointer items-center justify-between gap-2 text-[11.5px]"
                >
                  <span className={reconLocked || !server.sam3d_available ? "text-[var(--studio-muted)]" : ""}>
                    SAM 3D Objects
                  </span>
                  <Switch
                    id="full-auto-objects"
                    checked={fullAutoObjects}
                    disabled={reconLocked || !server.sam3d_available}
                    onCheckedChange={(checked) => setFullAutoObjects(checked)}
                  />
                </label>

                {fullAutoObjects && (
                  <div className="flex flex-col gap-2 rounded-md border border-[var(--studio-border)] bg-[var(--studio-bg)] p-2">
                    <label
                      htmlFor="full-export-meshes"
                      className="flex cursor-pointer items-center justify-between gap-2 text-[11.5px]"
                    >
                      <span>UV PNG Meshes</span>
                      <Switch
                        id="full-export-meshes"
                        checked={fullExportMeshes}
                        disabled={reconLocked || !server.sam3d_available}
                        onCheckedChange={(checked) => setFullExportMeshes(checked)}
                      />
                    </label>
                    <div className="seg-track grid w-full grid-cols-3">
                      {[
                        { id: "vehicles", label: "Vehicles" },
                        { id: "street", label: "Street" },
                        { id: "all", label: "All" },
                      ].map((p) => (
                        <button
                          key={p.id}
                          id={`full-preset-${p.id}`}
                          type="button"
                          className="seg-btn w-full px-1 text-[10.5px]"
                          data-active={fullObjectPreset === p.id}
                          disabled={reconLocked}
                          onClick={() => setFullObjectPreset(p.id)}
                        >
                          {p.label}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                <p className="text-[10.5px] leading-snug text-[var(--studio-muted)]">
                  {server.gs_refine_available
                    ? "MoGe-3 · Full-SH 3DGS · Tiled Difix"
                    : "Quick MoGe-3 fallback (CUDA gs-refine unavailable)"}
                </p>
              </div>
            )}

            <button
              id="generate"
              type="button"
              disabled={!canGenerate}
              onClick={() => void runGeneration(currentSource?.id)}
              className="flex h-8 w-full items-center justify-center gap-1.5 rounded-md bg-[var(--accent)] px-3 text-[12px] font-semibold text-[var(--accent-fg)] transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40"
            >
              <Layers3 className="size-3.5" />
              <span>
                {currentSource?.pending && Number.isFinite(currentSource.progress)
                  ? `Generating ${Math.round(currentSource.progress)}%`
                  : "Generate Scene"}
              </span>
            </button>

            {currentSource?.pending && (
              <div
                className={`h-1 w-full rounded-full bg-[var(--studio-control)] ${
                  Number.isFinite(currentSource.progress) ? "overflow-hidden" : "indeterminate-bar"
                }`}
              >
                {Number.isFinite(currentSource.progress) && (
                  <div
                    className="h-full rounded-full bg-[var(--accent)] transition-all"
                    style={{ width: `${Math.max(4, Math.min(100, currentSource.progress))}%` }}
                  />
                )}
              </div>
            )}
          </section>
        )}

        {/* Exports */}
        {hasExports && (
          <section className="flex flex-col gap-1.5 border-t border-[var(--studio-border)] pt-3">
            <span className="dock-label">Exports</span>
            {currentSource.downloadUrl && (
              <a
                id="download-scene"
                href={currentSource.downloadUrl}
                download={`${(currentSource.name || "scene").replace(/\.[^.]+$/, "")}.splat`}
                className="flex h-7 items-center gap-2 rounded-md border border-[var(--studio-border)] bg-[var(--studio-elevated)] px-2.5 text-[11.5px] font-medium text-[var(--studio-text)] transition-colors hover:border-[var(--studio-border-strong)]"
              >
                <ArrowDownToLine className="size-3.5 text-[var(--studio-muted)]" />
                <span>Download .splat</span>
              </a>
            )}
            {currentSource.plyUrl && (
              <button
                id="download-ply"
                type="button"
                disabled={currentSource.exporting}
                onClick={() => void downloadPly()}
                className="flex h-7 items-center gap-2 rounded-md border border-[var(--studio-border)] bg-[var(--studio-elevated)] px-2.5 text-[11.5px] font-medium text-[var(--studio-text)] transition-colors hover:border-[var(--studio-border-strong)] disabled:opacity-50"
              >
                <ArrowDownToLine className="size-3.5 text-[var(--studio-muted)]" />
                <span id="download-ply-label">
                  {currentSource.exporting ? "Preparing PLY…" : "Download .ply"}
                </span>
              </button>
            )}
            {(currentSource.hasScene || currentSource.hasHybrid) && (
              <div className="flex items-center gap-1">
                <button
                  id="download-video"
                  type="button"
                  disabled={videoExport?.exporting || currentSource.exportingVideo}
                  onClick={() => void downloadVideo()}
                  className="flex h-7 flex-1 items-center gap-2 rounded-md border border-[var(--studio-border)] bg-[var(--studio-elevated)] px-2.5 text-[11.5px] font-medium text-[var(--studio-text)] transition-colors hover:border-[var(--studio-border-strong)] disabled:opacity-50"
                >
                  <Film className="size-3.5 text-[var(--studio-muted)]" />
                  <span id="download-video-label" className="truncate">
                    {videoExport?.exporting
                      ? videoExport.phase === "encoding"
                        ? "Encoding MP4…"
                        : videoExport.totalFrames > 0
                          ? `Frame ${videoExport.frame}/${videoExport.totalFrames}`
                          : `Exporting ${Math.round((videoExport.progress || 0) * 100)}%`
                      : currentSource.hasHybrid
                        ? "Export Hybrid MP4"
                        : "Export Loop MP4"}
                  </span>
                </button>
                {videoExport?.exporting && (
                  <button
                    type="button"
                    aria-label="Cancel video export"
                    title="Cancel video export"
                    onClick={cancelVideoExport}
                    className="flex h-7 items-center rounded-md border border-[var(--studio-border)] bg-[var(--studio-elevated)] px-2 text-[11px] font-medium text-[var(--studio-muted)] hover:border-red-400 hover:text-red-400"
                  >
                    Stop
                  </button>
                )}
              </div>
            )}
          </section>
        )}
      </div>
    </aside>
  );
}
