import type { Manifest, PhotoEntry, PlaceEntry } from "../types/manifest";
import type { DirectorHost, FinaleDurations } from "../types/state";
import {
  DEFAULT_FINALE_DURATIONS,
  evaluateFinaleState,
  getTotalFinaleDuration,
  resolveExportDims,
  type ExportPreset,
} from "../video/FinaleTimeline";
import {
  exportFinaleVideo,
  isWebCodecsH264Supported,
  type ExportProgress,
} from "../video/VideoExporter";

const PRESET_OPTIONS: ReadonlyArray<{ value: ExportPreset; label: string }> = [
  { value: "1080p", label: "1080p (16:9)" },
  { value: "vertical", label: "Vertical (9:16)" },
  { value: "1440p", label: "1440p (16:9)" },
  { value: "4k", label: "4K (16:9)" },
  { value: "match", label: "Match Photo" },
];

const FPS_OPTIONS: ReadonlyArray<24 | 30 | 60> = [24, 30, 60];

const DURATION_FIELDS: ReadonlyArray<{
  key: keyof FinaleDurations;
  label: string;
}> = [
  { key: "holdFullSec", label: "Hold Full (s)" },
  { key: "collapseToContainerSec", label: "Collapse (s)" },
  { key: "containerHoldSec", label: "Container (s)" },
  { key: "mergeToPinSec", label: "Merge (s)" },
  { key: "outroSpinSec", label: "Outro (s)" },
];

function createEl<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className?: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  if (className) {
    el.className = className;
  }
  if (text !== undefined) {
    el.textContent = text;
  }
  return el;
}

function triggerBlobDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.style.display = "none";
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/**
 * Mounts the floating collapsible Director Mode panel (`?director=1`) for
 * deterministic timeline scrubbing and MP4/WebM finale export.
 * Returns a cleanup disposer.
 */
export function mountDirectorPanel(
  app: DirectorHost,
  manifest: Manifest,
): () => void {
  const panel = createEl("aside", "director-panel");
  panel.setAttribute("aria-label", "Director Mode");

  const header = createEl("div", "director-header");
  const titleWrap = createEl("div", "director-title-wrap");
  titleWrap.append(
    createEl("span", "director-badge", "DIR"),
    createEl("span", "director-title", "Director Mode"),
  );
  const collapseBtn = createEl("button", "director-toggle-btn", "−");
  collapseBtn.type = "button";
  collapseBtn.title = "Collapse Director panel";
  header.append(titleWrap, collapseBtn);

  const body = createEl("div", "director-body");

  const codecNotice = createEl("div", "director-notice is-hidden");
  body.appendChild(codecNotice);

  // Place & Photo selectors
  const placeSelect = createEl("select", "director-select");
  const photoSelect = createEl("select", "director-select");

  const placeRow = createEl("label", "director-field");
  placeRow.append(createEl("span", "director-label", "Place"), placeSelect);
  const photoRow = createEl("label", "director-field");
  photoRow.append(createEl("span", "director-label", "Start Photo"), photoSelect);
  body.append(placeRow, photoRow);

  // Preset & FPS row
  const presetSelect = createEl("select", "director-select");
  for (const preset of PRESET_OPTIONS) {
    const opt = createEl("option", undefined, preset.label);
    opt.value = preset.value;
    presetSelect.appendChild(opt);
  }
  const fpsSelect = createEl("select", "director-select");
  for (const fps of FPS_OPTIONS) {
    const opt = createEl("option", undefined, `${fps} fps`);
    opt.value = String(fps);
    if (fps === 30) {
      opt.selected = true;
    }
    fpsSelect.appendChild(opt);
  }

  const presetRow = createEl("div", "director-grid-2");
  const presetField = createEl("label", "director-field");
  presetField.append(createEl("span", "director-label", "Preset"), presetSelect);
  const fpsField = createEl("label", "director-field");
  fpsField.append(createEl("span", "director-label", "Frame Rate"), fpsSelect);
  presetRow.append(presetField, fpsField);
  body.appendChild(presetRow);

  // Dims readout + bitrate
  const dimsRow = createEl("div", "director-grid-2");
  const dimsReadout = createEl("div", "director-readout", "1920 × 1080");
  const dimsField = createEl("div", "director-field");
  dimsField.append(createEl("span", "director-label", "Output Size"), dimsReadout);

  const bitrateInput = createEl("input", "director-input");
  bitrateInput.type = "number";
  bitrateInput.min = "1";
  bitrateInput.max = "120";
  bitrateInput.step = "1";
  bitrateInput.value = "16";
  const bitrateField = createEl("label", "director-field");
  bitrateField.append(createEl("span", "director-label", "Bitrate (Mbps)"), bitrateInput);
  dimsRow.append(dimsField, bitrateField);
  body.appendChild(dimsRow);

  // Durations
  const durations: FinaleDurations = { ...DEFAULT_FINALE_DURATIONS };
  const durationGrid = createEl("div", "director-durations");
  const durationInputs = new Map<keyof FinaleDurations, HTMLInputElement>();
  for (const field of DURATION_FIELDS) {
    const input = createEl("input", "director-input");
    input.type = "number";
    input.min = "0";
    input.max = "30";
    input.step = "0.1";
    input.value = String(durations[field.key]);
    const label = createEl("label", "director-field");
    label.append(createEl("span", "director-label", field.label), input);
    durationInputs.set(field.key, input);
    durationGrid.appendChild(label);
  }
  body.appendChild(durationGrid);

  // Checkboxes
  const togglesWrap = createEl("div", "director-toggles");
  const bridgeCheck = createEl("input");
  bridgeCheck.type = "checkbox";
  bridgeCheck.checked = true;
  const arcsCheck = createEl("input");
  arcsCheck.type = "checkbox";
  arcsCheck.checked = true;
  const pillCheck = createEl("input");
  pillCheck.type = "checkbox";
  pillCheck.checked = false;

  const makeToggle = (input: HTMLInputElement, text: string): HTMLLabelElement => {
    const label = createEl("label", "director-check");
    label.append(input, createEl("span", undefined, text));
    return label;
  };
  togglesWrap.append(
    makeToggle(bridgeCheck, "Bridge from #000000"),
    makeToggle(arcsCheck, "Show arcs"),
    makeToggle(pillCheck, "Show place pill (state/preview only)"),
  );
  const pillNote = createEl(
    "div",
    "director-hint",
    "Note: DOM overlays (place pills & titles) are excluded from canvas-only MP4/WebM exports.",
  );
  togglesWrap.appendChild(pillNote);
  body.appendChild(togglesWrap);

  // Scrubber & preview controls
  const scrubWrap = createEl("div", "director-scrub");
  const scrubMeta = createEl("div", "director-scrub-meta");
  const phaseLabel = createEl("span", "director-phase", "Live interactive");
  const timeLabel = createEl("span", "director-time", "0.00s / 10.00s");
  scrubMeta.append(phaseLabel, timeLabel);

  const scrubber = createEl("input", "director-slider");
  scrubber.type = "range";
  scrubber.min = "0";
  scrubber.step = "0.01";
  scrubber.value = "0";
  scrubber.max = String(getTotalFinaleDuration(durations));

  const scrubBtns = createEl("div", "director-btn-row");
  const previewBtn = createEl("button", "director-btn", "Preview");
  previewBtn.type = "button";
  const exitPreviewBtn = createEl("button", "director-btn is-ghost", "Live View");
  exitPreviewBtn.type = "button";
  scrubBtns.append(previewBtn, exitPreviewBtn);
  scrubWrap.append(scrubMeta, scrubber, scrubBtns);
  body.appendChild(scrubWrap);

  // Export actions & progress
  const actionRow = createEl("div", "director-btn-row");
  const exportBtn = createEl("button", "director-btn is-primary", "Export MP4");
  exportBtn.type = "button";
  const cancelBtn = createEl("button", "director-btn is-danger is-hidden", "Cancel");
  cancelBtn.type = "button";
  actionRow.append(exportBtn, cancelBtn);
  body.appendChild(actionRow);

  const progressTrack = createEl("div", "director-progress is-hidden");
  const progressFill = createEl("div", "director-progress-fill");
  progressTrack.appendChild(progressFill);
  const statusEl = createEl("div", "director-status");
  body.append(progressTrack, statusEl);

  panel.append(header, body);
  document.body.appendChild(panel);

  let collapsed = false;
  let previewing = false;
  let previewRafId: number | null = null;
  let previewStartMs = 0;
  let previewStartOffsetSec = 0;
  let previewPreloadedKey = "";
  let exportAbort: AbortController | null = null;
  let disposed = false;

  const getSelectedPlace = (): PlaceEntry | undefined =>
    manifest.places.find((p) => p.id === placeSelect.value) ?? manifest.places[0];

  const getSelectedPhoto = (): PhotoEntry | undefined => {
    const place = getSelectedPlace();
    if (!place) {
      return undefined;
    }
    return place.photos.find((p) => p.id === photoSelect.value) ?? place.photos[0];
  };

  const getResolvedDims = () => {
    const photo = getSelectedPhoto();
    const preset = presetSelect.value as ExportPreset;
    return resolveExportDims(preset, photo?.width ?? 1920, photo?.height ?? 1080);
  };

  const updateCodecSupportBanner = async (): Promise<void> => {
    const dims = getResolvedDims();
    const fps = Number(fpsSelect.value) as 24 | 30 | 60;
    const bitrateBps = Math.max(1, Number(bitrateInput.value) || 16) * 1_000_000;
    const supported = await isWebCodecsH264Supported(
      dims.width,
      dims.height,
      fps,
      bitrateBps,
    );
    if (disposed) {
      return;
    }
    if (supported) {
      codecNotice.classList.add("is-hidden");
      exportBtn.textContent = "Export MP4";
    } else {
      codecNotice.classList.remove("is-hidden");
      codecNotice.textContent =
        "WebCodecs H.264 is unavailable in this browser — export will fall back to WebM (MediaRecorder).";
      exportBtn.textContent = "Export WebM";
    }
  };

  const updateDimsAndBounds = (): void => {
    const dims = getResolvedDims();
    dimsReadout.textContent = `${dims.width} × ${dims.height}`;
    const total = Math.max(0.1, getTotalFinaleDuration(durations));
    scrubber.max = String(total);
    if (Number(scrubber.value) > total) {
      scrubber.value = String(total);
    }
    const t = Number(scrubber.value) || 0;
    timeLabel.textContent = `${t.toFixed(2)}s / ${total.toFixed(2)}s`;
    void updateCodecSupportBanner();
  };

  const populatePhotos = (place: PlaceEntry | undefined): void => {
    photoSelect.innerHTML = "";
    if (!place) {
      return;
    }
    for (const photo of place.photos) {
      const opt = createEl("option", undefined, photo.title || photo.id);
      opt.value = photo.id;
      photoSelect.appendChild(opt);
    }
    updateDimsAndBounds();
  };

  for (const place of manifest.places) {
    const opt = createEl("option", undefined, `${place.name} (${place.region})`);
    opt.value = place.id;
    placeSelect.appendChild(opt);
  }
  populatePhotos(manifest.places[0]);

  const stopPreviewPlayback = (): void => {
    if (previewRafId !== null) {
      cancelAnimationFrame(previewRafId);
      previewRafId = null;
    }
    previewBtn.textContent = "Preview";
  };

  const exitPreviewToLive = (): void => {
    stopPreviewPlayback();
    if (!previewing) {
      return;
    }
    previewing = false;
    phaseLabel.textContent = "Live interactive";
    app.restoreInteractiveViewport();
    app.pauseInteractiveLoop(false);
  };

  const renderScrubTime = async (timeSec: number): Promise<boolean> => {
    const place = getSelectedPlace();
    const photo = getSelectedPhoto();
    if (!place || !photo) {
      return false;
    }
    const preloadKey = `${place.id}::${photo.id}`;
    if (!previewing) {
      previewing = true;
      app.pauseInteractiveLoop(true);
    }
    if (previewPreloadedKey !== preloadKey) {
      statusEl.textContent = "Preloading place clouds…";
      try {
        await app.preloadPlaceForDirector(place.id, photo.id);
        previewPreloadedKey = preloadKey;
        statusEl.textContent = "";
      } catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        statusEl.textContent = `Preload failed: ${message}`;
        exitPreviewToLive();
        return false;
      }
    }
    if (disposed || exportAbort || !previewing) {
      return false;
    }
    const total = getTotalFinaleDuration(durations);
    const clamped = Math.max(0, Math.min(total, timeSec));
    scrubber.value = String(clamped);
    timeLabel.textContent = `${clamped.toFixed(2)}s / ${total.toFixed(2)}s`;

    const evalState = evaluateFinaleState(clamped, durations, {
      placeId: place.id,
      photoId: photo.id,
      targetLatDeg: place.lat,
      targetLonDeg: place.lon,
      bridgeFromBlack: bridgeCheck.checked,
      showArcs: arcsCheck.checked,
      showPlacePillOnGlobe: pillCheck.checked,
    });
    phaseLabel.textContent = evalState.phase;
    app.renderAtEvalState(evalState);
    return true;
  };

  const handleToggleCollapse = (): void => {
    collapsed = !collapsed;
    panel.classList.toggle("is-collapsed", collapsed);
    collapseBtn.textContent = collapsed ? "+" : "−";
  };

  const handleStartPreview = async (): Promise<void> => {
    if (previewRafId !== null) {
      stopPreviewPlayback();
      return;
    }
    if (exportAbort) {
      return;
    }
    const total = getTotalFinaleDuration(durations);
    previewStartOffsetSec = Number(scrubber.value) >= total ? 0 : Number(scrubber.value);
    const ok = await renderScrubTime(previewStartOffsetSec);
    if (!ok || disposed || exportAbort || !previewing) {
      stopPreviewPlayback();
      return;
    }
    previewStartMs = performance.now();
    previewBtn.textContent = "Pause";

    const step = (nowMs: number) => {
      if (disposed || exportAbort || !previewing) {
        stopPreviewPlayback();
        return;
      }
      const elapsed = previewStartOffsetSec + (nowMs - previewStartMs) * 0.001;
      const limit = getTotalFinaleDuration(durations);
      if (elapsed >= limit) {
        void renderScrubTime(limit);
        stopPreviewPlayback();
        return;
      }
      previewRafId = requestAnimationFrame(step);
      void renderScrubTime(elapsed).then((stepOk) => {
        if (!stepOk) {
          stopPreviewPlayback();
        }
      });
    };
    previewRafId = requestAnimationFrame(step);
  };

  const setExportBusy = (busy: boolean): void => {
    exportBtn.disabled = busy;
    previewBtn.disabled = busy;
    exitPreviewBtn.disabled = busy;
    scrubber.disabled = busy;
    cancelBtn.classList.toggle("is-hidden", !busy);
    progressTrack.classList.toggle("is-hidden", !busy);
  };

  const handleExport = async (): Promise<void> => {
    const place = getSelectedPlace();
    const photo = getSelectedPhoto();
    if (!place || !photo || exportAbort) {
      return;
    }

    stopPreviewPlayback();
    previewing = false;
    const dims = getResolvedDims();
    const fps = Number(fpsSelect.value) as 24 | 30 | 60;
    const bitrateMbps = Math.max(1, Number(bitrateInput.value) || 16);

    const controller = new AbortController();
    exportAbort = controller;
    setExportBusy(true);
    progressFill.style.width = "0%";
    statusEl.textContent = "Preparing export…";

    const onProgress = (progress: ExportProgress): void => {
      const pct = Math.round(progress.fraction * 100);
      progressFill.style.width = `${pct}%`;
      if (progress.phase === "preparing") {
        statusEl.textContent = `Preparing (${progress.codecLabel})…`;
      } else if (progress.phase === "encoding") {
        statusEl.textContent = `Encoding ${progress.frameIndex}/${progress.totalFrames} (${pct}%)`;
      } else {
        statusEl.textContent = "Finalizing video container…";
      }
    };

    try {
      const result = await exportFinaleVideo(
        app,
        {
          placeId: place.id,
          startPhotoId: photo.id,
          durations: { ...durations },
          width: dims.width,
          height: dims.height,
          fps,
          bitrateMbps,
          showPlacePillOnGlobe: pillCheck.checked,
          bridgeFromBlack: bridgeCheck.checked,
          showArcs: arcsCheck.checked,
          onCaptureVisibilityChange: (capturing) => {
            panel.classList.toggle("is-capturing", capturing);
          },
        },
        onProgress,
        controller.signal,
      );
      triggerBlobDownload(result.blob, result.filename);
      statusEl.textContent = result.usedFallback
        ? `Saved ${result.filename} (WebM fallback)`
        : `Saved ${result.filename}`;
    } catch (error) {
      if (error instanceof DOMException && error.name === "AbortError") {
        statusEl.textContent = "Export cancelled.";
      } else {
        const message = error instanceof Error ? error.message : String(error);
        statusEl.textContent = `Export failed: ${message}`;
      }
    } finally {
      exportAbort = null;
      panel.classList.remove("is-capturing");
      setExportBusy(false);
    }
  };

  collapseBtn.addEventListener("click", handleToggleCollapse);
  placeSelect.addEventListener("change", () => populatePhotos(getSelectedPlace()));
  photoSelect.addEventListener("change", updateDimsAndBounds);
  presetSelect.addEventListener("change", updateDimsAndBounds);
  fpsSelect.addEventListener("change", updateDimsAndBounds);
  bitrateInput.addEventListener("change", updateDimsAndBounds);

  for (const [key, input] of durationInputs) {
    input.addEventListener("input", () => {
      const parsed = Number(input.value);
      durations[key] = Number.isFinite(parsed) && parsed >= 0 ? parsed : 0;
      updateDimsAndBounds();
    });
  }

  scrubber.addEventListener("input", () => {
    stopPreviewPlayback();
    void renderScrubTime(Number(scrubber.value) || 0);
  });
  previewBtn.addEventListener("click", () => void handleStartPreview());
  exitPreviewBtn.addEventListener("click", exitPreviewToLive);
  exportBtn.addEventListener("click", () => void handleExport());
  cancelBtn.addEventListener("click", () => exportAbort?.abort());

  updateDimsAndBounds();

  return () => {
    disposed = true;
    exportAbort?.abort();
    exitPreviewToLive();
    panel.remove();
  };
}
